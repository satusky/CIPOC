"""Default codes for variables the notes don't settle (planning/default-codes-plan.md)."""

import json
import unittest
from pathlib import Path

from pydantic import ValidationError

from cipoc.models import (
    CaseFacts,
    CaseVariableResult,
    ConfidenceLevel,
    DefaultCodeBasis,
    DefaultCodeKind,
    DefaultCodes,
    DefaultCodeTable,
    TextSpan,
    ValidatedVariableOutput,
    VariableInfo,
    VariableStatus,
)
from cipoc.tools import (
    build_variable_group,
    check_default_codes,
    default_code_candidates,
    default_code_results,
    load_data_dictionary,
    load_default_codes,
    load_scoping_dictionary,
    tissue_site_codes,
)

from tests.fake_orchestrator import (
    SCOPING_DICTIONARY,
    Outcome,
    Script,
    build_fake_orchestrator,
    load_notes,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
DEFAULT_CODES = CONFIG_DIR / "variable_defaults.json"
NAACCR_DICTIONARY = REPO_ROOT / "documents" / "naaccr_data_dictionary_v25.json"
DISCRIMINATORS = (3926, 3927, 2879)

TABLE = DefaultCodeTable(
    items={
        1390: DefaultCodes(absent="00", unknown="99"),
        1182: DefaultCodes(unknown="9"),
        674: DefaultCodes(absent="0"),
        1220: DefaultCodes(),
        3926: DefaultCodes(),
    },
    ssf_equivalents=DefaultCodes(unknown="999"),
)


def variable(item_id, *codes):
    return VariableInfo(item_id=item_id, valid_codes={code: "Code" for code in codes})


SCOPED = {
    1390: variable(1390, "00", "01", "99"),
    1182: variable(1182, "0", "1", "9"),
    674: variable(674, "0", "1", "9"),
    1220: VariableInfo(item_id=1220, data_type="date", length=8, format="CCYYMMDD"),
    3926: variable(3926, "000", "999"),
    2880: variable(2880, "000", "999"),
}


def extraction(item_id, *quotes):
    return ValidatedVariableOutput(
        item_id=item_id, value=None, explanation="Scripted.",
        most_important_note=1 if quotes else None,
        spans=[TextSpan(note_id=1, text=quote) for quote in quotes],
        presence_confidence=ConfidenceLevel.LOW, is_valid=True,
    )


def not_found(item_id, *quotes):
    return CaseVariableResult(item_id=item_id, status=VariableStatus.NOT_FOUND, extraction=extraction(item_id, *quotes))


def gate_unmet(item_id):
    return CaseVariableResult(
        item_id=item_id, status=VariableStatus.NOT_APPLICABLE,
        reason="Corpus gate not met: ['treatment_present'].", gate_unmet=True,
    )


class DefaultCodeRuleTests(unittest.TestCase):
    def apply(self, *results, scoped=SCOPED, table=TABLE, **kwargs):
        return default_code_results({result.item_id: result for result in results}, scoped, table, **kwargs)

    def assert_default(self, result, value, kind, basis):
        self.assertEqual(
            (result.status, result.value, result.default_kind, result.default_basis),
            (VariableStatus.DEFAULT_CODE, value, kind, basis),
        )

    def test_a_variable_never_mentioned_takes_its_no_value_code(self):
        original = not_found(1390)
        result = self.apply(original)[1390]
        self.assert_default(result, "00", DefaultCodeKind.ABSENT, DefaultCodeBasis.NOT_MENTIONED)
        self.assertEqual(result.extraction, original.extraction)

    def test_without_a_no_value_code_it_takes_the_unknown_code(self):
        self.assert_default(
            self.apply(not_found(1182))[1182], "9", DefaultCodeKind.UNKNOWN, DefaultCodeBasis.NOT_MENTIONED
        )

    def test_a_variable_the_notes_leave_unsettled_takes_its_unknown_code(self):
        result = self.apply(not_found(1390, "Chemotherapy was discussed."))[1390]
        self.assert_default(result, "99", DefaultCodeKind.UNKNOWN, DefaultCodeBasis.UNSETTLED)
        self.assertEqual([span.text for span in result.extraction.spans], ["Chemotherapy was discussed."])

    def test_an_unsettled_variable_never_takes_the_no_value_code(self):
        self.assertEqual(self.apply(not_found(674, "Resection was considered.")), {})

    def test_an_unmet_gate_takes_the_no_value_code_and_keeps_its_reason(self):
        result = self.apply(gate_unmet(1390))[1390]
        self.assert_default(result, "00", DefaultCodeKind.ABSENT, DefaultCodeBasis.GATE_UNMET)
        self.assertIsNone(result.extraction)
        self.assertEqual(result.reason, "Corpus gate not met: ['treatment_present'].")

    def test_an_unmet_gate_never_takes_the_unknown_code(self):
        self.assertEqual(self.apply(gate_unmet(1182), gate_unmet(1220)), {})

    def test_a_code_the_case_doesnt_offer_falls_through_to_the_next(self):
        scoped = {**SCOPED, 1390: variable(1390, "01", "99")}
        self.assert_default(
            self.apply(not_found(1390), scoped=scoped)[1390], "99", DefaultCodeKind.UNKNOWN, DefaultCodeBasis.NOT_MENTIONED
        )
        scoped = {**SCOPED, 1390: variable(1390, "01")}
        self.assertEqual(self.apply(not_found(1390), gate_unmet(1390), scoped=scoped), {})

    def test_dates_and_items_with_neither_code_stay_blank(self):
        self.assertEqual(self.apply(not_found(1220), not_found(3926), not_found(1220, "Chemo started.")), {})

    def test_other_outcomes_stay_as_they_are(self):
        results = (
            CaseVariableResult(item_id=1390, status=VariableStatus.NOT_APPLICABLE, reason="Group does not apply to the case's primary site/histology."),
            CaseVariableResult(item_id=1182, status=VariableStatus.NOT_APPLICABLE, reason="Not collected for 2008 diagnoses."),
            CaseVariableResult(item_id=674, status=VariableStatus.ERROR, reason="Extraction failed validation."),
            CaseVariableResult(item_id=1220, status=VariableStatus.BLOCKED, reason="Waiting.", blocking_item_ids=[390]),
        )
        self.assertEqual(self.apply(*results), {})
        coded = CaseVariableResult(item_id=1390, status=VariableStatus.STRUCTURED_DATA, value="01")
        self.assertEqual(self.apply(coded), {})

    def test_an_item_without_an_entry_or_scoped_metadata_stays_blank(self):
        self.assertEqual(self.apply(not_found(9999), scoped={**SCOPED, 9999: variable(9999, "0")}), {})
        self.assertEqual(self.apply(not_found(1390), scoped={}), {})

    def test_an_ssf_equivalent_takes_the_ssf_rule_unless_the_table_lists_it(self):
        self.assert_default(
            self.apply(not_found(2880), ssf_item_ids={2880})[2880], "999", DefaultCodeKind.UNKNOWN, DefaultCodeBasis.NOT_MENTIONED
        )
        self.assertEqual(self.apply(not_found(2880)), {})
        self.assertEqual(self.apply(not_found(3926), ssf_item_ids={3926}), {})

    def test_candidates_are_the_results_that_could_take_a_default(self):
        results = {
            result.item_id: result
            for result in (not_found(1390), gate_unmet(674), not_found(1220), not_found(2880), gate_unmet(1182))
        }
        self.assertEqual(sorted(default_code_candidates(results, TABLE, ssf_item_ids={2880})), [674, 1182, 1390, 2880])


class DefaultCodeTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = load_default_codes(DEFAULT_CODES)

    def test_every_configured_item_has_an_entry(self):
        # A pair of nulls records "no default"; a missing entry is a mistake.
        paths = sorted(CONFIG_DIR.glob("*.json")) + sorted((CONFIG_DIR / "old_variable_groups").glob("*.json"))
        for path in paths:
            data = json.loads(path.read_text())
            if "groups" not in data:
                continue
            item_ids = set()
            stack = list(data["groups"])
            while stack:
                group = stack.pop()
                item_ids.update(entry["item_id"] for entry in group.get("variables", []))
                stack.extend(group.get("subgroups", []))
            with self.subTest(path=path.name):
                self.assertEqual(sorted(item_ids - set(self.table.items)), [])

    def test_the_schema_discriminators_have_no_default(self):
        for item_id in DISCRIMINATORS:
            self.assertEqual(self.table.items[item_id], DefaultCodes(name=self.table.items[item_id].name))

    def test_ssf_equivalents_take_999_when_unknown(self):
        self.assertEqual((self.table.ssf_equivalents.absent, self.table.ssf_equivalents.unknown), (None, "999"))

    def test_codes_must_be_non_empty_without_whitespace(self):
        for code in ("", " 0", "0 0"):
            with self.subTest(code=code), self.assertRaises(ValidationError):
                DefaultCodes(absent=code)
        with self.assertRaises(ValidationError):
            DefaultCodeTable.model_validate({"items": {}, "comment": "unexpected"})

    def test_a_code_outside_the_items_naaccr_codes_fails_the_check(self):
        dictionary = {"1390": {"Data Item Name": "RX Summ--Chemo", "Length": 2, "Code Descriptions": {"00": "None", "99": "Unknown"}}}
        check_default_codes(DefaultCodeTable(items={1390: DefaultCodes(absent="00", unknown="99")}), dictionary)
        with self.assertRaisesRegex(ValueError, "item 1390 unknown code '09'"):
            check_default_codes(DefaultCodeTable(items={1390: DefaultCodes(absent="00", unknown="09")}), dictionary)


@unittest.skipUnless(NAACCR_DICTIONARY.exists(), f"{NAACCR_DICTIONARY} isn't present; it's gitignored reference data.")
class DefaultCodeDictionaryTests(unittest.TestCase):
    CASES = {
        "breast 2020": CaseFacts(primary_site="C504", histology="8500", behavior="3", date_of_diagnosis="20200615"),
        "lung 2020": CaseFacts(primary_site="C341", histology="8140", behavior="3", date_of_diagnosis="20200615"),
        "breast 2012": CaseFacts(primary_site="C504", histology="8500", behavior="3", date_of_diagnosis="20120615"),
        "lung 2012": CaseFacts(primary_site="C341", histology="8140", behavior="3", date_of_diagnosis="20120615"),
        "ovary 2012": CaseFacts(primary_site="C569", histology="8441", behavior="3", date_of_diagnosis="20120615"),
        "prostate 2012": CaseFacts(primary_site="C619", histology="8140", behavior="3", date_of_diagnosis="20120615"),
    }

    @classmethod
    def setUpClass(cls):
        cls.table = load_default_codes(DEFAULT_CODES)
        cls.dictionary = load_data_dictionary(NAACCR_DICTIONARY)

    def test_every_default_is_one_of_its_items_naaccr_codes(self):
        check_default_codes(self.table, self.dictionary)

    def test_every_default_is_in_the_scoped_codes_of_the_fixture_cases(self):
        scoping = load_scoping_dictionary(SCOPING_DICTIONARY)
        # Items with no default (dates, discriminators) are never scoped for one.
        item_ids = sorted(item_id for item_id, codes in self.table.items.items() if codes.absent or codes.unknown)
        for label, facts in self.CASES.items():
            scoped = {
                variable.item_id: variable
                for variable in build_variable_group(item_ids, self.dictionary, case_facts=facts, site_dictionary=scoping).variables
            }
            for item_id in item_ids:
                codes = self.table.items[item_id]
                for kind in ("absent", "unknown"):
                    code = getattr(codes, kind)
                    if code is None:
                        continue
                    result = not_found(item_id) if kind == "absent" else not_found(item_id, "Discussed.")
                    with self.subTest(case=label, item_id=item_id, kind=kind):
                        update = default_code_results({item_id: result}, scoped, self.table)
                        self.assertEqual(update[item_id].value, code)


LUNG_2020 = {
    390: Outcome(value="20200615"), 400: Outcome(value="C341"), 522: Outcome(value="8140"), 523: Outcome(value="3"),
}
NOTHING_FOUND = {
    "cancer": True, "metastasis": False, "surgery": False, "chemotherapy": False, "radiation": False,
    "hormonal_therapy": False, "immunotherapy": False, "lymph_nodes_removed": False,
}


class DefaultCodeOrchestrationTests(unittest.TestCase):
    """Defaults are applied once the case is finalized, and nowhere earlier."""

    @classmethod
    def setUpClass(cls):
        cls.table = load_default_codes(DEFAULT_CODES)

    def scope(self, group, case_facts):
        # The fake's scoping is a pass-through; offer each item its defaults.
        return group.model_copy(update={"variables": [
            variable.model_copy(update={"valid_codes": {
                code: "Code"
                for codes in [self.table.codes_for(variable.item_id)] if codes is not None
                for code in (codes.absent, codes.unknown) if code is not None
            } or {"1": "Code"}})
            for variable in group.variables
        ]})

    def run_case(self, outcomes, concepts=None):
        script = Script(outcomes={**LUNG_2020, **outcomes})
        if concepts is not None:
            script.concepts = concepts
        agent = build_fake_orchestrator(script)
        agent._site_dictionary = load_scoping_dictionary(SCOPING_DICTIONARY)
        agent._tissue_codes = tissue_site_codes(agent._site_dictionary)
        agent._default_codes = self.table
        agent._scope_group = self.scope
        result = agent.run([note.model_dump(mode="json") for note in load_notes()], progress=False)
        return result

    def test_unmet_gates_take_no_value_codes_and_leave_dates_blank(self):
        results = self.run_case({}, concepts=NOTHING_FOUND).case.variable_results

        expected = {
            1112: "0", 1113: "0", 1114: "0", 1115: "0", 1116: "0", 1117: "0",
            1350: "00", 1390: "00", 1400: "00", 1410: "00", 674: "0", 676: "00",
        }
        for item_id, code in expected.items():
            with self.subTest(item_id=item_id):
                self.assertEqual((results[item_id].status, results[item_id].value), (VariableStatus.DEFAULT_CODE, code))
                self.assertEqual(results[item_id].default_basis, DefaultCodeBasis.GATE_UNMET)
                self.assertIn("Corpus gate not met", results[item_id].reason)
        for item_id in (1200, 1210, 1220, 1230, 1240, 1270, 1280, 682):
            with self.subTest(item_id=item_id):
                self.assertEqual((results[item_id].status, results[item_id].value), (VariableStatus.NOT_APPLICABLE, None))
                self.assertTrue(results[item_id].gate_unmet)
        # CS Mets at DX closes for its years before the gate is looked at.
        self.assertEqual((results[2850].status, results[2850].gate_unmet), (VariableStatus.NOT_APPLICABLE, False))

    def test_null_extractions_take_their_defaults(self):
        results = self.run_case({
            820: Outcome(value=None),
            830: Outcome(value=None, quoted=True),
            1182: Outcome(value=None),
            3843: Outcome(value=None, quoted=True),
            756: Outcome(value=None, quoted=True),
        }).case.variable_results

        for item_id, code, kind, basis in (
            (820, "98", DefaultCodeKind.ABSENT, DefaultCodeBasis.NOT_MENTIONED),
            (830, "99", DefaultCodeKind.UNKNOWN, DefaultCodeBasis.UNSETTLED),
            (1182, "9", DefaultCodeKind.UNKNOWN, DefaultCodeBasis.NOT_MENTIONED),
            (3843, "9", DefaultCodeKind.UNKNOWN, DefaultCodeBasis.UNSETTLED),
            (756, "999", DefaultCodeKind.UNKNOWN, DefaultCodeBasis.UNSETTLED),
        ):
            with self.subTest(item_id=item_id):
                result = results[item_id]
                self.assertEqual(
                    (result.status, result.value, result.default_kind, result.default_basis),
                    (VariableStatus.DEFAULT_CODE, code, kind, basis),
                )
                self.assertIsNotNone(result.extraction)

    def test_site_exclusions_errors_and_dates_stay_blank(self):
        results = self.run_case({
            3280: Outcome(exhausted=True, repairs=3),
            1220: Outcome(value=None),
        }).case.variable_results

        # Lung: the breast/melanoma, gynecologic and prostate groups don't apply.
        for item_id in (832, 3836, 3838, 3842):
            with self.subTest(item_id=item_id):
                self.assertEqual((results[item_id].status, results[item_id].value), (VariableStatus.NOT_APPLICABLE, None))
        self.assertEqual((results[3280].status, results[3280].value), (VariableStatus.ERROR, None))
        self.assertEqual((results[1220].status, results[1220].value), (VariableStatus.NOT_FOUND, None))

    def test_case_facts_never_see_a_default(self):
        result = self.run_case({400: Outcome(value=None, quoted=True)})

        self.assertEqual(result.case.variable_results[400].value, "C809")
        self.assertIsNone(result.case.case_facts.primary_site)

    def test_defaults_are_off_without_a_table(self):
        agent = build_fake_orchestrator(Script(outcomes={**LUNG_2020, 820: Outcome(value=None)}))
        agent._site_dictionary = load_scoping_dictionary(SCOPING_DICTIONARY)
        results = agent.run([note.model_dump(mode="json") for note in load_notes()], progress=False).case.variable_results
        self.assertEqual(results[820].status, VariableStatus.NOT_FOUND)


class DefaultCodeDisplayTests(unittest.TestCase):
    def test_the_progress_view_has_a_glyph_for_every_terminal_status(self):
        from cipoc.models.case import TERMINAL_VARIABLE_STATUSES
        from cipoc.utils.progress.layout import STATUS_DISPLAY, TALLY_GLYPHS

        statuses = {status.value for status in TERMINAL_VARIABLE_STATUSES}
        self.assertLessEqual(statuses, set(STATUS_DISPLAY))
        self.assertEqual(statuses, {status for status, _, _ in TALLY_GLYPHS})

    def test_a_default_row_shows_its_code_without_the_nulls_confidence(self):
        from cipoc.utils.progress.model import VariableSnapshot, _apply_result

        row = _apply_result(VariableSnapshot(item_id=1390, name="RX Summ--Chemo", group_id="first_course_treatment"), CaseVariableResult(
            item_id=1390, status=VariableStatus.DEFAULT_CODE, value="00", extraction=extraction(1390),
            default_kind=DefaultCodeKind.ABSENT, default_basis=DefaultCodeBasis.NOT_MENTIONED,
        ))
        self.assertEqual((row.status, row.value, row.confidence, row.flag), ("default_code", "00", None, None))


if __name__ == "__main__":
    unittest.main()
