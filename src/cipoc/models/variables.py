from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator

from .base import ConfidenceLevel, confidence_field
from .notes import TextSpan, CancerStatus
from .scoping import HistologyScope


class VariableInfo(BaseModel):
    """ Information about a variable """
    item_id: int = Field(description="Item ID number.")
    name: str | None = Field(default=None, description="Variable name.")
    description: str | None = Field(default=None, description="Variable description.")
    data_type: str | None = Field(default=None, description="Data type defined by the data dictionary.")
    length: int | None = Field(default=None, description="Maximum field length defined by the data dictionary.")
    allowable_values: str | None = Field(default=None, description="Allowable values defined by the data dictionary.")
    format: str | None = Field(default=None, description="Format for coded value as defined by the data dictionary and/or instructions.")
    valid_codes: str | dict | list[dict] | None = Field(default=None, description="Valid codes from the data dictionary, optionally scoped by gross primary site.")
    coding_instructions: str | None = Field(default=None, description="Coding instructions from the NAACCR data dictionary, when present.")
    histology_scope: HistologyScope | None = Field(default=None, description="Histology (522) only: the site group's families and the ICD-O-3 block fallback for the two-step extraction. Prompts never show it; see prompt_variable.")
    model_config = ConfigDict(protected_namespaces=())


class VariableGroupInfo(BaseModel):
    name: str | None = Field(default=None, description="Variable group name (optional).")
    group_id: str | None = Field(default=None, description="Variable group ID (optional).")
    variables: list[VariableInfo] = Field(description="List of variables in group with variable-level information.")
    extract_as_group: bool = Field(default=False, description="Extract the entire group together (True) or individually (False).")


class CorpusGate(str, Enum):
    """Deterministic gate conditions evaluated against note-corpus characteristics."""
    METASTASIS_PRESENT = "metastasis_present"
    TREATMENT_PRESENT = "treatment_present"
    LYMPH_NODES_REMOVED = "lymph_nodes_removed"


class SiteApplicability(BaseModel):
    """A leaf's restrictions are OR alternatives; use all_of for conjunction.

    Composite nodes use either any_of or all_of, without leaf restrictions.
    Unknown facts keep scope open unless the expression is definitively false.
    """
    gross_primary_sites: list[str] = Field(default_factory=list, description="Tissue-level primary sites the group applies to.")
    primary_sites: list[Annotated[str, Field(pattern=r"^C[0-9]{3}(-C[0-9]{3})?$")]] = Field(default_factory=list, description="ICD-O-3 topography codes or inclusive ranges, e.g. C440-C449.")
    histology_families: list[str] = Field(default_factory=list, description="3-digit histology prefixes, e.g. 872 for 8720-8729. A coded histology matches by its first 3 digits, independent of site. Preserved as serialized, so older labels still load; config loading rejects anything else.")
    any_of: list["SiteApplicability"] = Field(default_factory=list, description="OR alternatives; excludes only when every alternative is definitively false.")
    all_of: list["SiteApplicability"] = Field(default_factory=list, description="AND conditions; any definitively false condition excludes this alternative.")

    @field_validator("primary_sites")
    @classmethod
    def _ordered_site_ranges(cls, values: list[str]) -> list[str]:
        for value in values:
            low, _, high = value.partition("-")
            if high and low > high:
                raise ValueError(f"Primary-site range is reversed: {value}")
        return values

    @model_validator(mode="after")
    def _unambiguous_expression(self):
        leaf = bool(self.gross_primary_sites or self.primary_sites or self.histology_families)
        if sum((leaf, bool(self.any_of), bool(self.all_of))) > 1:
            raise ValueError("Use leaf restrictions, any_of, or all_of, not a mixture.")
        return self


class NoteFilter(BaseModel):
    """Deterministic note-level hard filter narrowing a group's candidate notes."""
    note_types: list[str] = Field(default_factory=list, description="Allowed note types; a note passes when its type case-insensitively equals one of these. Empty means any type.")
    keywords: list[str] = Field(default_factory=list, description="Keyword stems; a note passes when any stem is a case-insensitive substring of one of its flags or of its summary. Empty means no keyword restriction.")
    cancer_status: list[CancerStatus] = Field(default_factory=list, description="Allowed cancer temporality statuses; a note passes when its cancer_status set intersects these. Empty means no status restriction.")
    within_days: int | None = Field(default=None, description="Maximum absolute distance in days between the note date and the case temporal anchor. Requires an anchor at evaluation time and is skipped when none is supplied. None means no date restriction.")


class TargetGroup(VariableGroupInfo):
    """A planned extraction group: a variable group plus deterministic orchestration gating."""
    stage: str | None = Field(default=None, description="A name from the config's `stages` list. Each stage waits until every group in the stages before it is terminal; None runs right away.")
    gate: list[CorpusGate] | None = Field(default=None, description="Corpus conditions that must all hold for the group to be extracted. None or empty means ungated.")
    applies_to: SiteApplicability | None = Field(default=None, description="Site/histology restriction; None means the group applies to all cases.")
    note_filter: NoteFilter | None = Field(default=None, description="Deterministic note-level hard filter narrowing the group's candidate notes before retrieval; None means no per-note filtering.")
    replaces: dict[int, list[int]] = Field(default_factory=dict, description="Older equivalents in the group, by item ID, each with the group's items it stands in for in the diagnosis years before they were collected, e.g. Grade (440) for 3843 and 3844. Read from a variable's `replaces` in the config.")

    def to_variable_group(self) -> VariableGroupInfo:
        """Project down to the plain extractor/snapshot view, dropping gating fields."""
        return VariableGroupInfo(
            group_id=self.group_id,
            name=self.name,
            variables=self.variables,
            extract_as_group=self.extract_as_group,
        )


class DefaultCodes(BaseModel):
    """An item's default codes, each null where the item has none."""
    name: str | None = Field(default=None, description="The item's name, for people reading the file.")
    absent: str | None = Field(default=None, description="No-value code, taken when the notes never mention the item or its group's corpus gate wasn't met, e.g. '00' for no chemotherapy.")
    unknown: str | None = Field(default=None, description="Unknown code, taken when the notes discuss the item without settling a code, or never mention an item that has no no-value code.")
    model_config = ConfigDict(extra="forbid")

    @field_validator("absent", "unknown")
    @classmethod
    def check_code(cls, value: str | None) -> str | None:
        if value is not None and (not value or any(character.isspace() for character in value)):
            raise ValueError(f"A default code must be non-empty with no whitespace, not {value!r}.")
        return value


class DefaultCodeTable(BaseModel):
    """The default codes for variables the notes don't settle, keyed by item ID.

    Every configured item has an entry, a pair of nulls when it has no default,
    so a missing entry is a mistake rather than a choice.
    """
    items: dict[int, DefaultCodes] = Field(description="Each item's default codes.")
    ssf_equivalents: DefaultCodes = Field(default_factory=DefaultCodes, description="The defaults for a CS Site-Specific Factor extracted in place of a requested item. An SSF listed in items takes its own entry instead.")
    model_config = ConfigDict(extra="forbid")

    def codes_for(self, item_id: int, *, ssf_equivalent: bool = False) -> DefaultCodes | None:
        """The item's default codes, or None when it has no entry."""
        if item_id in self.items:
            return self.items[item_id]
        return self.ssf_equivalents if ssf_equivalent else None


class VariableOutput(BaseModel):
    """ Structured output for an extracted variable """
    item_id: int = Field(description="Item ID number.")
    value: str | None = Field(description="Coded value for the variable. Must be selected from the valid codes and in the appropriate format. Return `None` if the notes don't support a code, including when they don't mention the variable.")
    explanation: str = Field(description="Reasoning used for assigning the selected value.")
    most_important_note: int | str | None = Field(description="Exact note_id of the supplied note containing the strongest evidence for the extracted value, or, for a null value, the note that discusses the variable most directly. Return the identifier, never quoted text, a note title, or an explanation. Preserve string IDs and leading zeroes. Return null when spans is empty.")
    spans: list[TextSpan] = Field(description="List of text span(s) in the clinical note that provide evidence for this claim. For a null value, the text that discusses the variable without settling a code; empty when the notes don't mention the variable. A span containing newline characters should be split into multiple spans at the newlines.")
    presence_confidence: ConfidenceLevel = confidence_field()


class VariableGroupOutput(BaseModel):
    variables: list[VariableOutput] = Field(description="List of coded values for each variable in group with explanations and confidence level.")


class HistologyFamilyChoice(BaseModel):
    """ Structured output of the histology family step, over the site's families or the ICD-O-3 blocks """
    families: list[str] = Field(description="Keys of every offered choice that could hold the tumor's histology, exactly as offered. Choose more than one when the notes describe a mixed histology or leave the choice uncertain. Return an empty list when none fits or the notes don't document a histology.")
    none_of_these: bool = Field(description="True when the notes document a histology that none of the offered choices fits; false when a choice fits or the notes don't document a histology.")
    reasoning: str = Field(description="Reasoning for the choice, citing the histology the notes describe.")
    presence_confidence: ConfidenceLevel = confidence_field()


class HistologyCodeOutput(BaseModel):
    """ Structured output of the histology code step """
    pair: str | None = Field(description="The chosen code/behavior pair exactly as offered, like '8500/3'. It codes both Histologic Type (522) and Behavior (523). Return `None` if no offered pair is supported by the notes.")
    explanation: str = Field(description=VariableOutput.model_fields["explanation"].description)
    most_important_note: int | str | None = Field(description=VariableOutput.model_fields["most_important_note"].description)
    spans: list[TextSpan] = Field(description=VariableOutput.model_fields["spans"].description)
    presence_confidence: ConfidenceLevel = confidence_field()


class HistologySelection(BaseModel):
    """How the two histology steps reached a Histology (522) result."""
    families: list[str] = Field(default_factory=list, description="The site group's families the code step chose from. Empty when the ICD-O-3 block fallback ran or nothing was chosen.")
    blocks: list[str] = Field(default_factory=list, description="The ICD-O-3 morphology blocks the fallback's code step chose from, when the site's families didn't fit.")
    reasoning: str = Field(description="The family step's reasoning, followed by the fallback's when it ran.")
    listed: bool | None = Field(default=None, description="Whether the coded pair is on the site group's list. None when no histology was coded.")


class ValidatedVariableOutput(VariableOutput):
    """A VariableOutput carrying the pipeline's validation verdict."""
    is_valid: bool = Field(description="Whether the emitted result passed validation; False means it exhausted its repair attempts still failing.")
    validation_errors: list[str] = Field(default_factory=list)
    extraction_attempts: int = 0
    histology: HistologySelection | None = Field(default=None, description="Histology (522) from the two-step extraction: the families or blocks chosen, the reasoning, and whether the pair is on the site's list.")


class ValidatedVariableGroupOutput(VariableGroupOutput):
    variables: list[ValidatedVariableOutput] = Field(description="List of coded values for each variable in group, with validation verdicts.")
