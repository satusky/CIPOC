"""Default codes for variables the notes don't settle.

A variable the notes never mention takes its item's no-value code (``00`` for no
chemotherapy), or its unknown code when it has none. One the notes discuss
without settling a code takes its unknown code. A variable whose group's corpus
gate wasn't met takes its no-value code only. Dates, items with neither code,
and everything excluded by site, year, SSF or a reportability stop stay blank,
as do ``ERROR`` and ``BLOCKED`` results.

The orchestrator applies these once, when the case is finalized, so case facts,
gates and stage release never see a default. Each code is checked against the
case's own scoped code list first, so a code the case's site or schema doesn't
offer is skipped for the next option.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from pathlib import Path

from cipoc.models.case import (
    CaseVariableResult,
    DefaultCodeBasis,
    DefaultCodeKind,
    VariableStatus,
)
from cipoc.models.variables import DefaultCodeTable, VariableInfo

from .extraction import VariableValueValidator, lookup_variable_info


def load_default_codes(path: str | Path) -> DefaultCodeTable:
    """Read the default code table (``config/variable_defaults.json``)."""
    with open(path, "r") as f:
        return DefaultCodeTable.model_validate(json.load(f))


def check_default_codes(
    table: DefaultCodeTable,
    data_dictionary: Mapping,
    validator: VariableValueValidator | None = None,
) -> None:
    """Fail when a default isn't one of its item's NAACCR codes.

    A typo would otherwise fail the per-case check every time and leave the
    variable blank without a word. Items whose codes come only from staging
    schemas, like CS Mets at DX (2850), are checked against the dictionary's
    declared range here and against the schema's list per case.
    """
    validator = validator or VariableValueValidator()
    problems = []
    for item_id, codes in sorted(table.items.items()):
        for kind, code in (("absent", codes.absent), ("unknown", codes.unknown)):
            if code is None:
                continue
            errors = validator.value_errors(lookup_variable_info(item_id, data_dictionary), code)
            if errors:
                problems.append(f"item {item_id} {kind} code {code!r}: {' '.join(errors)}")
    if problems:
        raise ValueError("Invalid default codes: " + "; ".join(problems))


def _default_options(
    result: CaseVariableResult,
) -> tuple[DefaultCodeBasis, tuple[DefaultCodeKind, ...]] | None:
    """Why a result could take a default, and which defaults to try in order."""
    if result.status == VariableStatus.NOT_FOUND and result.extraction is not None:
        if result.extraction.spans:
            return DefaultCodeBasis.UNSETTLED, (DefaultCodeKind.UNKNOWN,)
        return DefaultCodeBasis.NOT_MENTIONED, (DefaultCodeKind.ABSENT, DefaultCodeKind.UNKNOWN)
    if result.status == VariableStatus.NOT_APPLICABLE and result.gate_unmet:
        return DefaultCodeBasis.GATE_UNMET, (DefaultCodeKind.ABSENT,)
    return None


def default_code_candidates(
    results: Mapping[int, CaseVariableResult],
    table: DefaultCodeTable,
    *,
    ssf_item_ids: Collection[int] = (),
) -> list[int]:
    """The items that could take a default code, which the caller scopes for the case."""
    candidates = []
    for item_id, result in results.items():
        codes = table.codes_for(item_id, ssf_equivalent=item_id in ssf_item_ids)
        if codes is None or (codes.absent is None and codes.unknown is None):
            continue
        if _default_options(result) is not None:
            candidates.append(item_id)
    return candidates


def default_code_results(
    results: Mapping[int, CaseVariableResult],
    scoped: Mapping[int, VariableInfo],
    table: DefaultCodeTable,
    *,
    ssf_item_ids: Collection[int] = (),
    validator: VariableValueValidator | None = None,
) -> dict[int, CaseVariableResult]:
    """The results that take a default code, each replaced by a ``DEFAULT_CODE`` result.

    ``scoped`` holds each candidate's case-scoped metadata. A code it doesn't
    accept is skipped for the next option, and a result with no option left, or
    no scoped metadata, is left out, so it keeps its status and stays blank. A
    default keeps the extraction it replaces as evidence, and an unmet gate's
    default keeps the gate's reason.
    """
    validator = validator or VariableValueValidator()
    updates: dict[int, CaseVariableResult] = {}
    for item_id, result in results.items():
        options = _default_options(result)
        codes = table.codes_for(item_id, ssf_equivalent=item_id in ssf_item_ids)
        variable = scoped.get(item_id)
        if options is None or codes is None or variable is None:
            continue
        basis, kinds = options
        for kind in kinds:
            code = codes.absent if kind == DefaultCodeKind.ABSENT else codes.unknown
            if code is None or validator.value_errors(variable, code):
                continue
            updates[item_id] = CaseVariableResult(
                item_id=item_id,
                status=VariableStatus.DEFAULT_CODE,
                value=code,
                extraction=result.extraction,
                reason=result.reason,
                default_kind=kind,
                default_basis=basis,
            )
            break
    return updates
