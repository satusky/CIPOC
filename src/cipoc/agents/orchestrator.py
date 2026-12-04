import json
import hashlib
import time
from collections import Counter
from datetime import datetime, timezone
from functools import cached_property
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

from operator import add
from typing import Any, Callable, Mapping, Sequence
from typing_extensions import Annotated, Literal
from pydantic import BaseModel, Field, model_validator

from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Send
from langgraph.graph.message import add_messages
from langchain.messages import AnyMessage, HumanMessage, SystemMessage

from cipoc.llm import BaseAgentModel
from cipoc.tools import build_corpus_descriptors, build_corpus_digests, VariableValueValidator, build_variable_group, load_data_dictionary, load_group_hierarchy, load_stages, load_variable_groups, evaluate_note_filter, eligible_groups, pending_group, resolve_leftovers, out_of_year_results, with_ssf_equivalents, ssf_equivalent_results, discriminator_results, with_discriminator_variables, overlay_schema_variable, derive_case_facts, candidate_gross_sites, not_found_results, to_case_results, build_report, load_scoping_dictionary, check_primary_site_coverage, check_histology_pairs, histology_pairs, build_histology_scope, lookup_variable_info, tissue_site_codes, checkpoint_one_stop_reason, checkpoint_two_stop_reason, stop_pending_results, load_default_codes, check_default_codes, default_code_candidates, default_code_results
from cipoc.tools.scoping import HISTOLOGY_ITEM
from cipoc.utils import CipocConfig, ObservabilityCollector, run_graph_stream
from cipoc.utils.progress.events import ProgressEvent
from cipoc.utils.progress.runner import validate_graph_concurrency
from cipoc.models import (
    Case,
    CaseFacts,
    CaseReport,
    CaseVariableResult,
    ClinicalNote,
    ConfidenceLevel,
    DefaultCodeTable,
    NoteDigest,
    NoteCorpusDescriptors,
    NoteSelectionProvenance,
    NoteSelectionUnevaluatedCode,
    OrchestratorConfigFingerprint,
    OrchestratorRunCorpus,
    OrchestratorRunError,
    OrchestratorRunFailure,
    OrchestratorRunInfo,
    OrchestratorRunInputs,
    OrchestratorRunResult,
    RunObservability,
    TargetGroup,
    VariableGroupOutput,
    VariableInfo,
    VariableGroupInfo,
    VariableOutput,
    VariableStatus,
    ProcessedClinicalNote,
    CancerStatus,
    ExtractionStop,
    ReportabilityStop,
    ScopingDictionary,
    SsfEquivalent,
    confidence_field,
)

from .base import BaseAgent
from .extractor import ExtractorAgent, ExtractorInput, ExtractorState
from .note_scanner import NoteScannerAgent, ScannerState
from .note_retriever import NoteRetrieverAgent, RetrieverInput

ORCHESTRATOR_SYSTEM_PROMPT = ""

def index_notes(note_corpus: dict[int | str, ProcessedClinicalNote]) -> dict[int | str, str | None]:
    return {note_id: processed_note.summary for note_id, processed_note in note_corpus.items()}

def dict_merge_reducer(left: dict, right: dict) -> dict:
    return {**left, **right}


class CaseState(BaseModel):
    case_facts: CaseFacts | None = Field(
        default=None,
        description="Data-dictionary scoping facts; derived during the run, absent until then.",
    )
    target_variables: list[TargetGroup] = Field(
        default_factory=list,
        description="Variable groups planned for extraction; set once at initialization.",
    )
    structured_data: dict[int, str] = Field(
        default_factory=dict,
        description="Caller-supplied coded values keyed by NAACCR item ID; seeded at init and never extracted.",
    )
    variable_results: Annotated[dict[int, CaseVariableResult], dict_merge_reducer] = Field(
        default_factory=dict,
        description="Per-variable orchestration results keyed by item ID; written concurrently by extraction branches.",
    )
    note_selection: Annotated[dict[str, NoteSelectionProvenance], dict_merge_reducer] = Field(
        default_factory=dict,
        description="Per-group note-selection provenance merged from extraction branches.",
    )
    fatal_blocker: str | None = Field(
        default=None,
        description="Reason no further extraction can be attempted for this case.",
    )
    reportability_stop: ReportabilityStop | None = Field(
        default=None,
        description="Set once, by the reportability checkpoint that closed the case's pending variables.",
    )
    report: CaseReport | None = Field(
        default=None,
        description="Review roll-up assembled at finalization; absent until then.",
    )
    ssf_equivalents: Annotated[dict[int, SsfEquivalent], dict_merge_reducer] = Field(
        default_factory=dict,
        description="CS Site-Specific Factors extracted in place of requested items, keyed by the SSF's item ID; written by plan_extraction.",
    )
    note_corpus: Annotated[dict[int | str, ClinicalNote | ProcessedClinicalNote], dict_merge_reducer] = Field(
        default_factory=dict,
        description="Dictionary of processed clinical notes keyed by note ID."
    )
    note_digests: dict[int | str, NoteDigest] = Field(
        default_factory=dict,
        description="Dictionary of note digests keyed by note ID. Written once by "
        "characterize_corpus; the extract branch reads a copy under its own "
        "branch_note_digests channel, so nothing writes this concurrently.",
    )
    note_corpus_descriptors: NoteCorpusDescriptors | None = Field(
        default=None,
        description="Corpus-level characterization produced by the note scan.",
    )
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)

    @property
    def outstanding_item_ids(self) -> set[int]:
        """Item IDs still awaiting a result -- the graph's continue/stop signal."""
        return {
            item_id
            for item_id, result in self.variable_results.items()
            if result.status == VariableStatus.PENDING
        }

    def to_case(self) -> Case:
        """Assemble the validated durable snapshot from live graph state."""
        return Case(
            case_facts=self.case_facts,
            variable_results=dict(self.variable_results),
            note_selection=dict(self.note_selection),
            fatal_blocker=self.fatal_blocker,
            reportability_stop=self.reportability_stop,
            report=self.report,
            ssf_equivalents=dict(self.ssf_equivalents),
        )


class ExtractorBranchInput(BaseModel):
    requested_variables: TargetGroup
    # Named distinctly from the parent CaseState channels: these are read-only
    # inputs seeded via Send, so keeping the names disjoint stops the subgraph
    # from echoing them back on fan-in (only variable_results should flow back).
    branch_note_corpus: dict[int | str, ProcessedClinicalNote]
    branch_note_digests: dict[int | str, NoteDigest]


class ExtractBranchState(ExtractorBranchInput):
    """Per-group state for the extract subgraph (retrieve_notes -> extract).

    ``variable_results`` and ``note_selection`` share parent ``CaseState`` keys
    and reducers, so each branch's outputs merge back into the case as the fan-out
    joins. The note inputs deliberately do not share parent channel names.
    """
    retrieved_note_ids: list[int | str] = Field(default_factory=list)
    variable_results: Annotated[dict[int, CaseVariableResult], dict_merge_reducer] = Field(
        default_factory=dict,
    )
    note_selection: Annotated[dict[str, NoteSelectionProvenance], dict_merge_reducer] = Field(
        default_factory=dict,
    )


class OrchestratorInput(BaseModel):
    """The only channel a caller seeds: raw notes keyed by note ID.

    Notes enter as ``ClinicalNote`` and are upgraded to ``ProcessedClinicalNote``
    in place during the scan. Everything else (targets, case facts, results) is
    derived during the run, so it is deliberately absent from the input contract.
    """
    note_corpus: dict[int | str, ClinicalNote] = Field(default_factory=dict)
    structured_data: dict[int, str] = Field(
        default_factory=dict,
        description="Optional known coded values keyed by NAACCR item ID; seeded as structured-data results, skipping extraction.",
    )

    @model_validator(mode="after")
    def validate_note_identity(self):
        if not self.note_corpus:
            raise ValueError("At least one clinical note is required; structured-only runs are not supported.")
        seen: set[str] = set()
        for key, note in self.note_corpus.items():
            canonical = str(key)
            if canonical in seen:
                raise ValueError("Note corpus contains duplicate canonical note IDs.")
            if canonical != str(note.note_id):
                raise ValueError("Note corpus key does not match its note ID.")
            seen.add(canonical)
        return self


class OrchestratorOutput(BaseModel):
    """Exactly the channels ``CaseState.to_case()`` consumes to build the snapshot."""
    case_facts: CaseFacts | None = None
    target_variables: list[TargetGroup] = Field(default_factory=list)
    variable_results: dict[int, CaseVariableResult] = Field(default_factory=dict)
    note_selection: dict[str, NoteSelectionProvenance] = Field(default_factory=dict)
    fatal_blocker: str | None = None
    reportability_stop: ReportabilityStop | None = None
    report: CaseReport | None = None
    ssf_equivalents: dict[int, SsfEquivalent] = Field(default_factory=dict)


def run_recursion_limit(stages: Sequence[str]) -> int:
    """Supersteps a run may take, which LangGraph caps at 25 by default.

    The scan takes five (initialize, scan_notes, note_branch,
    characterize_corpus, finalize_case). Each stage takes a planning pass,
    extraction and the merge, plus a check_state round trip for every way
    planning settles items without extracting them: by year, by SSF, by
    discriminator, and as leftovers. Sixteen per stage leaves room to spare,
    and the discriminator file's four stages need more than the default.
    """
    return 10 + 16 * len(stages)


class OrchestratorAgent(BaseAgent):
    """Extracts coded variables from clinical notes."""
    _state = CaseState
    _input_schema = OrchestratorInput
    _output_schema = OrchestratorOutput

    def __init__(self, llm: BaseAgentModel | None = None, *, config: CipocConfig | None = None, **kwargs):
        self._value_validator = VariableValueValidator()
        super().__init__(agent_type="orchestrator", llm=llm, config=config, **kwargs)
        self._scanner = NoteScannerAgent(config=self._config)
        self._retriever = NoteRetrieverAgent(config=self._config)
        self._extractor = ExtractorAgent(config=self._config)
        variable_groups_path = self._config.documents().variable_groups_path
        self._variable_groups_path = variable_groups_path
        self._target_variables = load_variable_groups(variable_groups_path)
        self._stages = load_stages(variable_groups_path)
        self._target_group_hierarchy = load_group_hierarchy(variable_groups_path)
        # Config groups carry only item_id/name; the NAACCR dictionary supplies
        # metadata and the scoping dictionary supplies case-scoped codes.
        self._data_dictionary_path = self._config.documents().data_dictionary_path
        self._site_data_dictionary_path = self._config.documents().site_data_dictionary_path
        self._default_codes_path = self._config.documents().default_codes_path

    @cached_property
    def _data_dictionary(self) -> dict:
        """The NAACCR data dictionary, read once per agent on first use.

        Deferred for the same reason as ``_site_dictionary``.
        """
        return load_data_dictionary(getattr(self, "_data_dictionary_path", None))

    @cached_property
    def _site_dictionary(self) -> ScopingDictionary | None:
        """The scoping dictionary, read once per agent on first use.

        Deferred rather than read here so that a missing file still fails the run
        that needs it, not construction; ``run()`` digests the same file first.
        Its tissues must cover exactly the NAACCR dictionary's Primary Site codes,
        and its histology lists may only offer the NAACCR dictionary's histology
        pairs.
        """
        path = getattr(self, "_site_data_dictionary_path", None)
        if path is None:
            return None
        scoping = load_scoping_dictionary(path)
        check_primary_site_coverage(
            scoping, lookup_variable_info(400, self._data_dictionary).valid_codes or {}
        )
        check_histology_pairs(scoping, self._histology_pairs)
        return scoping

    @cached_property
    def _default_codes(self) -> DefaultCodeTable | None:
        """The no-value and unknown codes, read once per agent on first use.

        Deferred like ``_site_dictionary``. Each code must be one of its item's
        NAACCR codes, so a typo fails the run instead of leaving the variable
        blank in every case. None when the config turns default codes off.
        """
        path = getattr(self, "_default_codes_path", None)
        if path is None:
            return None
        table = load_default_codes(path)
        check_default_codes(table, self._data_dictionary, self._value_validator)
        return table

    @cached_property
    def _tissue_codes(self) -> dict[str, frozenset[str]]:
        """Each tissue's Primary Site codes, which ``site_applies`` narrows by."""
        return tissue_site_codes(self._site_dictionary)

    @cached_property
    def _histology_pairs(self) -> dict[str, str]:
        """Histology (522)'s code/behavior pairs and descriptions, for the block fallback."""
        return histology_pairs(self._data_dictionary)

    # --- Graph wiring (compiled once per instance) ---
    def _wire_graph(self, workflow: StateGraph) -> None:
        extract_branch = self._build_extract_branch()

        workflow.add_node("initialize", self.initialize)
        workflow.add_node("scan_notes", self.scan_notes, destinations=("note_branch",))
        workflow.add_node("note_branch", self.note_branch)
        workflow.add_node("characterize_corpus", self.characterize_corpus)
        workflow.add_node("check_state", self.check_state)
        workflow.add_node("plan_extraction", self.plan_extraction, destinations=("extract_branch", "check_state"))
        workflow.add_node("extract_branch", extract_branch)
        workflow.add_node("merge_and_update", self.merge_and_update)
        workflow.add_node("finalize_case", self.finalize_case)

        # Edges
        workflow.add_edge(START, "initialize")
        workflow.add_edge("initialize", "scan_notes")
        workflow.add_edge("note_branch", "characterize_corpus")
        workflow.add_edge("characterize_corpus", "check_state")
        workflow.add_conditional_edges(
            "check_state",
            self.route_from_check,
            ["plan_extraction", "finalize_case"],
        )
        workflow.add_edge("extract_branch", "merge_and_update")
        workflow.add_edge("merge_and_update", "check_state")
        workflow.add_edge("finalize_case", END)

    def _build_extract_branch(self) -> CompiledStateGraph:
        """Per-group extract subgraph: deterministic hard filter + retriever soft
        filter (retrieve_notes) -> extractor (extract). Compiled once, fanned out
        from plan_extraction via Send."""
        branch = StateGraph(ExtractBranchState)
        branch.add_node("retrieve_notes", self.retrieve_notes)
        branch.add_node("extract", self.extract)
        branch.add_edge(START, "retrieve_notes")
        branch.add_edge("retrieve_notes", "extract")
        branch.add_edge("extract", END)
        return branch.compile()

    # --- Nodes (bound methods: (state) -> dict) ---
    # Initial nodes
    def initialize(self, state: CaseState) -> dict:
        """Seed the persona, the extraction plan, and one result per variable.

        Variables with a caller-supplied structured value start terminal
        (STRUCTURED_DATA) and are never sent to the extractor; the rest start
        PENDING. Any seeded value that is also a scoping fact is folded into
        case_facts up front so it can scope dependent groups even when no
        extraction ever runs for that group.
        """
        # Direct graph callers must obey the same input invariants as run().
        OrchestratorInput(note_corpus=state.note_corpus, structured_data=state.structured_data)
        structured = state.structured_data or {}
        results: dict[int, CaseVariableResult] = {}
        for group in self._target_variables:
            for variable in group.variables:
                item_id = variable.item_id
                value = structured.get(item_id)
                if value is not None:
                    results[item_id] = CaseVariableResult(
                        item_id=item_id,
                        status=VariableStatus.STRUCTURED_DATA,
                        value=str(value),
                    )
                else:
                    results[item_id] = CaseVariableResult(item_id=item_id)
        return {
            "messages": [SystemMessage(ORCHESTRATOR_SYSTEM_PROMPT)],
            "target_variables": self._target_variables,
            "variable_results": results,
            "case_facts": derive_case_facts(state.case_facts, results),
        }

    def scan_notes(self, state: CaseState) -> Command:
        """Deploy note scanner subagents to characterize note corpus"""
        sends = [Send("note_branch", note) for note in state.note_corpus.values()]
        return Command(goto=sends)
    
    def note_branch(self, note: ClinicalNote):
        processed_note = self._scanner.run(note, progress=False)
        if not isinstance(processed_note, ProcessedClinicalNote):
            raise TypeError("Scanner must return a completed ProcessedClinicalNote.")
        if str(processed_note.note_id) != str(note.note_id):
            raise ValueError("Scanner changed the input note identity.")
        processed_note = processed_note.model_copy(update={"note_id": note.note_id})
        return {"note_corpus": {note.note_id: processed_note}}
    
    def characterize_corpus(self, state: CaseState) -> dict:
        """Roll the scanned notes up into corpus descriptors and digests, infer
        candidate gross sites from the mentions, and run reportability checkpoint
        1. A case that isn't reportable has every PENDING variable closed as
        NOT_APPLICABLE, flagged ``stopped_by`` with the evidence recorded once
        in ``reportability_stop``, so ``route_from_check`` finalizes it. That's
        a normal outcome, not a ``fatal_blocker``.
        """
        descriptors = build_corpus_descriptors(state.note_corpus)
        digests = build_corpus_digests(state.note_corpus)
        # Checkpoint 1 reads the caller-supplied facts, before characterization
        # adds a gross site of its own.
        stop_reason = checkpoint_one_stop_reason(state.case_facts, state.note_corpus)
        case_facts = state.case_facts
        if case_facts is None or not (
            case_facts.primary_site
            or case_facts.gross_primary_site
            or case_facts.candidate_gross_sites
        ):
            candidates = candidate_gross_sites(state.note_corpus)
            if candidates:
                # The Workbench validates the gross site as text, so it holds
                # only a lone candidate.
                case_facts = (case_facts or CaseFacts()).model_copy(
                    update={
                        "candidate_gross_sites": candidates,
                        "gross_primary_site": candidates[0] if len(candidates) == 1 else None,
                    }
                )
        update = {
            "note_corpus_descriptors": descriptors,
            "note_digests": digests,
            "case_facts": case_facts,
        }
        if stop_reason is not None:
            update["reportability_stop"] = ReportabilityStop(checkpoint=1, reason=stop_reason)
            update["variable_results"] = stop_pending_results(
                state.variable_results, ExtractionStop.NOT_REPORTABLE
            )
        return update

    def check_state(self, state: CaseState) -> dict:
        """Loop hub (flow Step 4). Pure pass-through: the branch decision lives
        in ``route_from_check``. Kept as a node rather than an inline edge because
        both the initial characterization and every post-extraction merge route
        here, so the branch is declared once instead of at each predecessor.
        """
        return {}

    def route_from_check(
        self, state: CaseState
    ) -> Literal["plan_extraction", "finalize_case"]:
        """Continue while work remains and nothing fatal has stopped the case;
        otherwise finalize. ``plan_extraction`` owns flipping any leftover PENDING
        that can never be extracted (gated/blocked) to a terminal status, so this
        router can branch purely on the outstanding set without looping forever.
        """
        if state.fatal_blocker is not None or not state.outstanding_item_ids:
            return "finalize_case"
        return "plan_extraction"

    def _scope_group(self, group: TargetGroup, case_facts: CaseFacts | None) -> TargetGroup:
        """Fill each variable's data-dictionary metadata and site-scoped codes,
        preserving the group's gating/filter fields.

        ``build_variable_group`` returns a plain ``VariableGroupInfo`` (no gating),
        so its enriched variables are merged back onto the pending ``TargetGroup``
        by item ID; the original ordering is kept. Missing or unusable dictionary
        metadata fails explicitly before the group makes model calls. With a
        site dictionary, Histology (522) also gets its ``histology_scope`` for the
        coded Primary Site, or the unknown primary's when none is coded, limited
        to the codes the diagnosis year's algorithm accepts.

        A variable that arrives with its own codes comes from a staging schema:
        a CS Site-Specific Factor standing in for a requested item
        (``with_ssf_equivalents``), or a schema discriminator with its table
        (``with_discriminator_variables``). It keeps the schema's name,
        description and codes, and takes only the format and length from the
        NAACCR dictionary (``overlay_schema_variable``).
        """
        enriched = build_variable_group(
            [variable.item_id for variable in group.variables],
            self._data_dictionary,
            case_facts=case_facts,
            site_dictionary=self._site_dictionary,
            schema_codes={
                variable.item_id: variable.valid_codes
                for variable in group.variables
                if variable.valid_codes is not None
            },
        )
        enriched_by_id = {variable.item_id: variable for variable in enriched.variables}
        for variable in group.variables:
            if variable.valid_codes is not None:
                enriched_by_id[variable.item_id] = overlay_schema_variable(
                    enriched_by_id[variable.item_id], variable
                )
        histology = enriched_by_id.get(HISTOLOGY_ITEM)
        if histology is not None and self._site_dictionary is not None:
            # Histology is chosen in two steps from the coded site's list, so it
            # carries that list and the block fallback instead of narrowed codes.
            enriched_by_id[HISTOLOGY_ITEM] = histology.model_copy(update={
                "histology_scope": build_histology_scope(
                    self._site_dictionary,
                    case_facts.primary_site if case_facts else None,
                    self._histology_pairs,
                    case_facts.date_of_diagnosis if case_facts else None,
                ),
            })
        return group.model_copy(
            update={
                "variables": [
                    enriched_by_id[variable.item_id]
                    for variable in group.variables
                ]
            }
        )

    def plan_extraction(self, state: CaseState) -> Command:
        """Flow Step 5. Fan out every currently-eligible group to the extract
        branch; at the fixed point (nothing eligible) resolve the leftovers so
        check_state finalizes. Note-level filtering is intentionally NOT here -- it
        is per-group and happens inside the branch.

        Reportability checkpoint 2 runs first. Every route to a later stage passes
        through here, whether the histology stage closed by extraction, at plan
        time, or from structured data, so a case it shows isn't reportable stops
        before any later-stage group is planned.

        Next, once Date of Diagnosis (390) gives a year, every PENDING item the
        site dictionary doesn't collect for that year ends NOT_APPLICABLE. Like
        the checkpoint, that goes back through check_state, so planning resumes
        from the closed results: a closed item is never extracted, and a group
        left with none pending is terminal and releases the next stage.

        In a CS or TNM year, an item a schema held in a Site-Specific Factor waits
        until its group is ready, when the earlier stages have coded the site and
        histology. It's then replaced by the case's SSF, BLOCKED when the
        candidate schemas disagree, or closed like the others
        (``ssf_equivalent_results``), again through check_state. Each SSF is
        recorded in ``ssf_equivalents`` and planned as part of its group
        (``with_ssf_equivalents``), so it's extracted with the group and keeps
        the run open while it's PENDING.

        With the discriminator variable groups file, the schema discriminators
        (3926, 3927, 2879) run in their own stage after histology. Each one the
        case's candidate schemas don't differ by ends NOT_APPLICABLE
        (``discriminator_results``), again through check_state, and the rest are
        sent with their table's codes (``with_discriminator_variables``). A coded
        discriminator is a case fact, so the dependent stage's schemas narrow to
        the one it picks.
        """
        if state.reportability_stop is None:
            stop_reason = checkpoint_two_stop_reason(
                state.case_facts, state.target_variables, state.variable_results
            )
            if stop_reason is not None:
                return Command(goto="check_state", update={
                    "reportability_stop": ReportabilityStop(checkpoint=2, reason=stop_reason),
                    "variable_results": stop_pending_results(
                        state.variable_results, ExtractionStop.NOT_REPORTABLE
                    ),
                })
        groups = with_ssf_equivalents(
            state.target_variables, state.ssf_equivalents, self._site_dictionary
        )
        closed = out_of_year_results(
            groups,
            state.variable_results,
            self._site_dictionary,
            state.case_facts.date_of_diagnosis if state.case_facts else None,
        )
        if closed:
            return Command(goto="check_state", update={"variable_results": closed})
        ready = eligible_groups(
            groups,
            state.variable_results,
            state.note_corpus_descriptors,
            state.case_facts,
            stages=self._stages,
            tissue_codes=self._tissue_codes,
        )
        settled, equivalents = ssf_equivalent_results(
            ready,
            groups,
            state.variable_results,
            self._site_dictionary,
            state.case_facts,
            state.ssf_equivalents,
            state.structured_data,
        )
        if settled:
            return Command(goto="check_state", update={
                "variable_results": settled, "ssf_equivalents": equivalents,
            })
        unneeded = discriminator_results(
            ready, state.variable_results, self._site_dictionary, state.case_facts
        )
        if unneeded:
            return Command(goto="check_state", update={"variable_results": unneeded})
        ready = with_discriminator_variables(
            ready, state.variable_results, self._site_dictionary, state.case_facts
        )
        if ready:
            # Extract only each group's still-pending variables, so structured-data
            # seeds (or values coded on an earlier pass) are never re-extracted.
            # Enrich against the current case facts here (post-scan, and after any
            # earlier pass has coded scoping facts) so the extractor sees valid
            # codes, format, and case-scoped coding instructions.
            return Command(goto=[
                Send("extract_branch", ExtractBranchState(
                    requested_variables=self._scope_group(
                        pending_group(group, state.variable_results),
                        state.case_facts,
                    ),
                    branch_note_corpus=state.note_corpus,
                    branch_note_digests=state.note_digests,
                ))
                for group in ready
            ])
        return Command(
            goto="check_state",
            update={"variable_results": resolve_leftovers(
                groups,
                state.variable_results,
                state.note_corpus_descriptors,
                state.case_facts,
                stages=self._stages,
                tissue_codes=self._tissue_codes,
            )},
        )

    # --- Extract subgraph nodes ---
    @staticmethod
    def _retrieve_prep(
        state: ExtractBranchState,
    ) -> tuple[RetrieverInput | None, NoteSelectionProvenance]:
        """Build the retriever request and durable deterministic funnel record."""
        group = state.requested_variables
        if group.group_id is None:
            raise ValueError("A group reaching note retrieval must have a group_id.")

        candidate_note_ids: list[int | str] = []
        rejected_note_ids = {}
        unevaluated_checks: list[NoteSelectionUnevaluatedCode] = []

        for note in state.branch_note_corpus.values():
            evaluation = evaluate_note_filter(note, group.note_filter, anchor=None)
            if evaluation.passes:
                candidate_note_ids.append(note.note_id)
            else:
                rejected_note_ids[note.note_id] = evaluation.rejection_reasons
            for check in evaluation.unevaluated_checks:
                if check not in unevaluated_checks:
                    unevaluated_checks.append(check)

        # Unevaluated checks are properties of the configured funnel, so retain
        # them even when the incoming corpus itself is empty.
        if not state.branch_note_corpus and group.note_filter is not None:
            if group.note_filter.keywords:
                unevaluated_checks.append(
                    NoteSelectionUnevaluatedCode.KEYWORD_FILTER_DISABLED
                )
            if group.note_filter.within_days is not None:
                unevaluated_checks.append(
                    NoteSelectionUnevaluatedCode.TEMPORAL_ANCHOR_UNAVAILABLE
                )

        selection = NoteSelectionProvenance(
            group_id=group.group_id,
            requested_item_ids=[variable.item_id for variable in group.variables],
            candidate_note_ids=candidate_note_ids,
            rejected_note_ids=rejected_note_ids,
            unevaluated_checks=unevaluated_checks,
        )
        if not candidate_note_ids:
            return None, selection

        candidate_ids = set(candidate_note_ids)
        return RetrieverInput(
            requested_variables=group.to_variable_group(),
            available_digests={
                note_id: digest
                for note_id, digest in state.branch_note_digests.items()
                if note_id in candidate_ids
            },
        ), selection

    @staticmethod
    def _retrieve_result(
        request: RetrieverInput | None,
        selection: NoteSelectionProvenance,
        relevant_ids: list[int | str] | None,
    ) -> dict:
        """Restrict model output to offered IDs and finish the durable record."""
        offered_ids = {
            str(note_id): note_id for note_id in request.available_digests
        } if request is not None else {}
        selected_ids: list[int | str] = []
        discarded_ids: list[int | str] = []
        for proposal in relevant_ids or []:
            if str(proposal) not in offered_ids:
                discarded_ids.append(proposal)
            else:
                original_id = offered_ids[str(proposal)]
                if original_id not in selected_ids:
                    selected_ids.append(original_id)
        completed = selection.model_copy(
            update={
                "selected_note_ids": selected_ids,
                "discarded_note_ids": discarded_ids,
            }
        )
        return {
            "retrieved_note_ids": selected_ids,
            "note_selection": {f"group:{selection.group_id}": completed},
        }

    def retrieve_notes(self, state: ExtractBranchState) -> dict:
        """Narrow the corpus for one group through the two-stage selection funnel:
        the deterministic hard filter on the group's own NoteFilter, then the
        retriever soft filter judging relevance to the group's variables."""
        request, selection = self._retrieve_prep(state)
        if request is None:
            return self._retrieve_result(request, selection, None)
        # Soft filter: the retriever ranks the surviving digests for this group's
        # variables and returns None when nothing is plausibly relevant.
        relevant_ids = self._retriever.run(request, progress=False)
        return self._retrieve_result(request, selection, relevant_ids)

    def extract(self, state: ExtractBranchState) -> dict:
        """Extract the group's variables from the retrieved notes and fold the
        validated output into per-item orchestration results."""
        group = state.requested_variables.to_variable_group()
        if not state.retrieved_note_ids:
            # No relevant notes survived selection: nothing to read, so record a
            # clean miss for every requested variable instead of calling the LLM.
            return {"variable_results": not_found_results(
                group, "No relevant notes were selected for this variable."
            )}
        notes = [state.branch_note_corpus[note_id] for note_id in state.retrieved_note_ids]
        output = self._extractor.run(
            ExtractorInput(requested_variables=group, notes=notes),
            progress=False,
        )
        return {"variable_results": to_case_results(group, output.extracted_values)}

    def merge_and_update(self, state: CaseState) -> dict:
        """Flow Step 7. The extract branches have already merged their per-item
        results into ``variable_results`` (shared reducer); fold those newly coded
        values into ``case_facts`` so the next planning pass can scope dependent
        groups against real coded values. Returns nothing to write when no new
        fact was learned, leaving the existing facts untouched.
        """
        updated = derive_case_facts(state.case_facts, state.variable_results)
        if updated is state.case_facts:
            return {}
        return {"case_facts": updated}

    def finalize_case(self, state: CaseState) -> dict:
        """Flow Step 8. All variables are terminal (or a fatal blocker stopped the
        run). First, each variable the notes didn't settle takes its default
        code, where it has one the case's codes accept (``_default_code_results``).
        Then the results roll into a review report flagging errors, invalid
        extractions, low-confidence values, and more than one candidate gross
        site. ``to_case()`` then folds this into the durable ``Case`` snapshot
        returned to the caller."""
        defaults = self._default_code_results(state)
        report = build_report({**state.variable_results, **defaults}, state.case_facts)
        if not defaults:
            return {"report": report}
        return {"report": report, "variable_results": defaults}

    def _default_code_results(self, state: CaseState) -> dict[int, CaseVariableResult]:
        """The ``DEFAULT_CODE`` results for the variables the notes didn't settle.

        Applied here, after every variable is terminal, so case facts, gates and
        stage release never see a default. Each candidate is scoped against the
        final case facts, as ``plan_extraction`` scopes a group, and an SSF
        equivalent keeps its schema's codes, so a default is offered only when
        the case's own code list accepts it.
        """
        table = self._default_codes
        if table is None:
            return {}
        ssf_item_ids = set(state.ssf_equivalents)
        candidates = set(default_code_candidates(
            state.variable_results, table, ssf_item_ids=ssf_item_ids
        ))
        if not candidates:
            return {}
        scoped: dict[int, VariableInfo] = {}
        groups = with_ssf_equivalents(
            state.target_variables, state.ssf_equivalents, self._site_dictionary
        )
        for group in groups:
            wanted = [variable for variable in group.variables if variable.item_id in candidates]
            if wanted:
                group = self._scope_group(group.model_copy(update={"variables": wanted}), state.case_facts)
                scoped.update((variable.item_id, variable) for variable in group.variables)
        return default_code_results(
            state.variable_results,
            scoped,
            table,
            ssf_item_ids=ssf_item_ids,
            validator=self._value_validator,
        )


    # --- Public API ---
    @staticmethod
    def _sha256_digest(path: Path | str | None) -> str | None:
        if path is None:
            return None
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return f"sha256:{digest.hexdigest()}"

    @staticmethod
    def _retry_fingerprint(policy: Any) -> dict[str, Any]:
        values = policy._asdict() if hasattr(policy, "_asdict") else vars(policy)
        result = {}
        for name, value in values.items():
            if callable(value):
                module = getattr(value, "__module__", "")
                qualified_name = getattr(value, "__qualname__", repr(value))
                value = f"{module}.{qualified_name}" if module else qualified_name
            result[name] = value
        return result

    def _config_fingerprint(self) -> OrchestratorConfigFingerprint:
        components = {
            "orchestrator": self,
            "note_scanner": self._scanner,
            "note_retriever": self._retriever,
            "extractor": self._extractor,
        }
        safe_fields = {
            "provider": (str,), "model": (str,),
            "structured_output_method": (str,), "endpoint_compatibility": (str,),
            "max_concurrency": (int,), "use_responses_api": (bool,),
            "reasoning_effort": (str,), "temperature": (int, float),
            "top_p": (int, float), "frequency_penalty": (int, float),
            "presence_penalty": (int, float), "max_tokens": (int,),
            "max_completion_tokens": (int,), "seed": (int,),
        }
        agent_llm_config = {}
        for name, component in components.items():
            settings = component._llm_config
            safe = {}
            # Project before serialization: arbitrary extras can contain both
            # credentials and unserializable SDK objects. URLs can contain secrets too.
            for key, allowed_types in safe_fields.items():
                if not hasattr(settings, key):
                    continue
                value = getattr(settings, key)
                if value is not None and type(value) not in allowed_types:
                    raise ValueError(f"Invalid type for fingerprint setting {key}.")
                safe[key] = value
            if hasattr(settings, "reasoning"):
                reasoning = settings.reasoning
                safe["reasoning"] = None
                if reasoning is not None:
                    safe_reasoning = {}
                    for key, choices in {
                        "effort": {"low", "medium", "high"},
                        "summary": {"detailed", "auto"},
                    }.items():
                        value = reasoning.get(key) if isinstance(reasoning, Mapping) else getattr(reasoning, key, None)
                        if value is not None and (type(value) is not str or value not in choices):
                            raise ValueError(f"Invalid reasoning fingerprint setting {key}.")
                        safe_reasoning[key] = value
                    safe["reasoning"] = safe_reasoning
            agent_llm_config[name] = safe
        retry = {
            name: self._retry_fingerprint(component._retry_policy)
            for name, component in components.items()
        }

        prompt_dir = Path(__file__).resolve().parents[1] / "prompts"
        prompt_digests = {
            prompt_path.name: self._sha256_digest(prompt_path)
            for prompt_path in sorted(prompt_dir.glob("*.py"))
        }
        try:
            cipoc_version = version("cipoc")
        except PackageNotFoundError:
            cipoc_version = None

        return OrchestratorConfigFingerprint(
            agent_llm_config=agent_llm_config,
            retry=retry,
            max_extraction_attempts=ExtractorState.model_fields[
                "max_extraction_attempts"
            ].default,
            variable_groups_digest=self._sha256_digest(self._variable_groups_path),
            data_dictionary_digest=self._sha256_digest(self._data_dictionary_path),
            site_data_dictionary_digest=self._sha256_digest(
                self._site_data_dictionary_path
            ),
            default_codes_digest=self._sha256_digest(
                getattr(self, "_default_codes_path", None)
            ),
            prompt_digests=prompt_digests,
            cipoc_version=cipoc_version,
        )

    @staticmethod
    def _corpus_from_state(
        state: Mapping[str, Any] | None,
    ) -> OrchestratorRunCorpus | None:
        if state is None:
            return None
        return OrchestratorRunCorpus(
            note_corpus=state.get("note_corpus", {}),
            note_digests=state.get("note_digests", {}),
            note_corpus_descriptors=state.get("note_corpus_descriptors"),
        )

    @staticmethod
    def _failure_corpus(
        state: Mapping[str, Any] | None,
        completed: Mapping[int | str, ProcessedClinicalNote],
        original_notes: list[ClinicalNote],
    ) -> OrchestratorRunCorpus | None:
        state = state or {}
        available = {
            str(key): note for key, note in state.get("note_corpus", {}).items()
            if isinstance(note, ProcessedClinicalNote)
        }
        available.update({str(key): note for key, note in completed.items()})
        notes = {
            original.note_id: available[str(original.note_id)]
            for original in original_notes if str(original.note_id) in available
        }
        if not notes:
            return None
        characterized = (
            len(notes) == len(original_notes)
            and state.get("note_corpus_descriptors") is not None
        )
        return OrchestratorRunCorpus(
            note_corpus=notes,
            note_digests=state.get("note_digests", {}) if characterized else {},
            note_corpus_descriptors=state.get("note_corpus_descriptors") if characterized else None,
        )

    def run(
        self,
        raw_notes: list[dict],
        structured_data: dict[int, str] | None = None,
        *,
        progress: bool = True,
        max_concurrency: int | None = None,
        capture_llm_content: bool = True,
        max_content_chars: int | None = None,
        pause_before_summary: bool = True,
        config: Mapping[str, Any] | None = None,
        event_observer: Callable[[ProgressEvent], None] | None = None,
    ) -> OrchestratorRunResult:
        """Extract the configured variable groups from ``raw_notes``.

        ``structured_data`` optionally supplies already-known coded values keyed
        by NAACCR item ID; those variables are seeded as structured-data results
        and skip extraction. Empty note lists are rejected, even when structured
        values are supplied. Set ``progress`` to false to run without rendering
        the live progress display. ``max_concurrency`` controls LangGraph's
        parallel task limit. Prompt/response capture can be disabled independently
        from model metadata and usage collection. Returns the complete versioned
        run artifact; graph failures raise ``OrchestratorRunError`` with a partial
        failure artifact.
        """
        if not isinstance(raw_notes, list):
            raise TypeError("raw_notes must be a list.")
        if structured_data is not None and not isinstance(structured_data, Mapping):
            raise TypeError("structured_data must be a mapping or None.")
        if not isinstance(progress, bool):
            raise TypeError("progress must be a boolean.")
        if not isinstance(capture_llm_content, bool):
            raise TypeError("capture_llm_content must be a boolean.")
        if not isinstance(pause_before_summary, bool):
            raise TypeError("pause_before_summary must be a boolean.")
        if config is not None and not isinstance(config, Mapping):
            raise TypeError("config must be a mapping or None.")
        if event_observer is not None and not callable(event_observer):
            raise TypeError("event_observer must be callable or None.")
        if max_concurrency is not None and (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
        ):
            raise TypeError("max_concurrency must be an integer or None.")
        if max_concurrency is not None and max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1.")
        if max_content_chars is not None and (
            isinstance(max_content_chars, bool)
            or not isinstance(max_content_chars, int)
        ):
            raise TypeError("max_content_chars must be an integer or None.")
        if max_content_chars is not None and max_content_chars < 0:
            raise ValueError("max_content_chars must be non-negative.")

        if not raw_notes:
            raise ValueError("At least one clinical note is required; structured-only runs are not supported.")
        notes = [ClinicalNote.model_validate(note) for note in raw_notes]
        seen_ids: dict[str, int] = {}
        for position, note in enumerate(notes):
            canonical = str(note.note_id)
            if canonical in seen_ids:
                raise ValueError(
                    f"Duplicate canonical note ID at input positions {seen_ids[canonical]} and {position}."
                )
            seen_ids[canonical] = position
        validated_input = OrchestratorInput(
            note_corpus={note.note_id: note for note in notes},
            structured_data={} if structured_data is None else structured_data,
        )
        graph_input = {
            "note_corpus": validated_input.note_corpus,
            "structured_data": validated_input.structured_data,
        }
        run_inputs = OrchestratorRunInputs(
            target_variables=self._target_variables,
            structured_data=validated_input.structured_data,
        )
        graph_config = dict(config or {})
        graph_config.setdefault("recursion_limit", run_recursion_limit(self._stages))
        configured_concurrency = graph_config.get("max_concurrency")
        if max_concurrency is not None:
            graph_config["max_concurrency"] = max_concurrency
        elif configured_concurrency is not None and (
            isinstance(configured_concurrency, bool)
            or not isinstance(configured_concurrency, int)
            or configured_concurrency < 1
        ):
            raise ValueError("config max_concurrency must be a positive integer.")
        validate_graph_concurrency(self._graph, graph_config, subgraphs=True)

        run_id = uuid4()
        started_at = datetime.now(timezone.utc)
        started_monotonic = time.monotonic()
        fingerprint = self._config_fingerprint()
        collector = ObservabilityCollector(
            capture_llm_content=capture_llm_content,
            max_content_chars=max_content_chars,
        )
        observed_config = collector.graph_config(graph_config)
        last_root_state: Mapping[str, Any] | None = None

        def observe(event: ProgressEvent) -> None:
            nonlocal last_root_state
            collector.observe(event)
            if event.kind == "values" and event.is_root:
                last_root_state = event.payload
            if event_observer is not None:
                event_observer(event)

        run_error: Exception | None = None
        full_state: CaseState | None = None
        corpus: OrchestratorRunCorpus | None = None
        try:
            final_state = run_graph_stream(
                self._graph,
                graph_input,
                config=observed_config,
                subgraphs=True,
                progress=progress,
                description="Orchestrator",
                target_groups=self._target_variables,
                group_hierarchy=self._target_group_hierarchy,
                tissue_codes=self._tissue_codes,
                pause_before_summary=pause_before_summary,
                event_observer=observe,
            )
            full_state = CaseState.model_validate(final_state)
            expected_items = {
                variable.item_id for group in self._target_variables for variable in group.variables
            }
            if (
                expected_items - full_state.variable_results.keys()
                or full_state.outstanding_item_ids or full_state.report is None
            ):
                raise RuntimeError("Graph terminated before all requested variables were finalized.")
            if (
                {str(key) for key in full_state.note_corpus} != set(seen_ids)
                or any(not isinstance(note, ProcessedClinicalNote) for note in full_state.note_corpus.values())
            ):
                raise RuntimeError("Completed graph did not retain every processed input note.")
            corpus = self._corpus_from_state(final_state)
            if corpus is None:
                raise RuntimeError("Completed graph produced no corpus state.")
        except Exception as error:
            run_error = error

        # Finalize only after graph cleanup has joined its running workers.
        # Never repeat a failing snapshot while building the failure envelope.
        try:
            observability = RunObservability.model_validate(collector.snapshot())
        except Exception as error:
            observability = RunObservability(
                llm_content_captured=capture_llm_content,
                max_content_chars=max_content_chars,
                collection_status="unavailable",
                collection_issues=[{
                    "code": "telemetry_finalization_error",
                    "message": f"Telemetry finalization failed ({type(error).__name__}); usage is unavailable.",
                }],
                llm_usage_summary=None,
            )
            if run_error is None:
                run_error = error

        run_info = OrchestratorRunInfo(
            run_id=run_id,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc),
            duration_seconds=time.monotonic() - started_monotonic,
            status="failed" if run_error is not None else "completed",
            config_fingerprint=fingerprint,
        )
        if run_error is None:
            try:
                return OrchestratorRunResult(
                    run=run_info, case=full_state.to_case(), inputs=run_inputs,
                    corpus=corpus, observability=observability,
                )
            except Exception as error:
                run_error = error
                run_info = run_info.model_copy(update={"status": "failed"})

        try:
            partial_corpus = self._failure_corpus(last_root_state, collector.completed_notes(), notes)
        except Exception as error:
            partial_corpus = None
            values = observability.model_dump()
            values["collection_status"] = (
                "unavailable" if observability.collection_status == "unavailable" else "partial"
            )
            values["collection_issues"].append({
                "code": "failure_corpus_error",
                "message": f"Partial corpus assembly failed ({type(error).__name__}).",
            })
            observability = RunObservability.model_validate(values)
        failure = OrchestratorRunFailure(
            run=run_info, inputs=run_inputs, corpus=partial_corpus,
            observability=observability,
            error=f"{type(run_error).__name__}: {run_error}",
        )
        raise OrchestratorRunError(failure) from run_error


if __name__ == "__main__":
    # End-to-end pipeline smoke run: scan -> characterize -> plan -> retrieve ->
    # extract -> finalize over the shared note bundle fixture.
    import argparse

    parser = argparse.ArgumentParser(description="Run the orchestrator end-to-end.")
    parser.add_argument(
        "--structured-data",
        default=None,
        help=(
            "Known coded values keyed by NAACCR item ID, either an inline JSON "
            "object or a path to a JSON file. Seeded as structured-data results, "
            "skipping extraction."
        ),
    )
    args = parser.parse_args()

    structured_data = None
    if args.structured_data is not None:
        raw = args.structured_data
        candidate = Path(raw)
        text = candidate.read_text() if candidate.is_file() else raw
        # JSON object keys are strings; item IDs are ints, so coerce the keys.
        structured_data = {int(k): str(v) for k, v in json.loads(text).items()}

    agent = OrchestratorAgent()
    # agent.draw(path="src/cipoc/agents/visualization/orchestrator.png")

    note_path = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "note_bundle.json"
    with open(note_path, "r") as f:
        raw_notes = json.load(f)

    run_result = agent.run(raw_notes, structured_data=structured_data)
    result_path = Path(__file__).resolve().parents[3] / "tests" / "test_outputs" / "orchestrator_test.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(run_result.model_dump(mode="json"), f, indent=2)
    # print(run_result.model_dump_json(indent=2))
