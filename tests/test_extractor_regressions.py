"""Real extractor graphs with deterministic replies and production validation."""

from collections import Counter
import json
from threading import Event, Lock
import unittest
from unittest.mock import patch

from cipoc.agents.extractor import (
    ExtractorAgent, ExtractorInput, ExtractorOutput, VariableBranchState, VariableExtractionTask,
)
from cipoc.models import (
    ClinicalNote, VariableGroupInfo, VariableGroupOutput, VariableInfo, VariableStatus,
)
from cipoc.tools import to_case_results
from cipoc.utils import CipocConfig


def candidate(item_id, value, note_id=1, **updates):
    return {
        "item_id": item_id, "value": value, "explanation": "Synthetic evidence.",
        "most_important_note": note_id if value is not None else None,
        "spans": [{"note_id": note_id, "text": "Evidence"}] if value is not None else [],
        "presence_confidence": "high", **updates,
    }


class FakeModel:
    def __init__(self, responses, group_response=None):
        self.responses = responses
        self.group_response = group_response
        self.calls = Counter()
        self.lock = Lock()

    def structured(self, schema, messages):
        if schema.__name__ == "VariableGroupOutput":
            with self.lock:
                self.calls["group"] += 1
            return schema(variables=self.group_response)
        for message in reversed(messages):
            text = message.content
            if "\nRepair context:\n" in text:
                item_id = json.loads(text.split("\nRepair context:\n", 1)[1])["variable"]["item_id"]
                break
            if text.startswith("Variable to extract:\n"):
                item_id = json.loads(text.split("\n", 1)[1])["item_id"]
                break
        else:
            raise AssertionError("No requested variable in model messages")
        with self.lock:
            index = self.calls[item_id]
            self.calls[item_id] += 1
            responses = self.responses[item_id]
            response = responses[min(index, len(responses) - 1)]
        return schema.model_validate(response)


class ExtractorRegressionTests(unittest.TestCase):
    def agent(self, model):
        return ExtractorAgent(llm=model, config=CipocConfig({"llm": {
            "model": "offline", "api_key": "synthetic", "base_url": "https://example.invalid/v1",
        }}))

    def input(self, variables, *, grouped=False, note_id=1):
        return ExtractorInput(
            requested_variables=VariableGroupInfo(variables=variables, extract_as_group=grouped),
            notes=[ClinicalNote(note_id=note_id, date="2025-01-01", note_type="pathology", content="Evidence in a synthetic note.")],
        )

    def test_source_domains_pass_in_one_call_and_placeholder_is_repaired(self):
        variables = [
            VariableInfo(item_id=820, length=2, valid_codes={"01-89": "Count", "99": "Unknown"}),
            VariableInfo(item_id=756, length=3, valid_codes={"002-988": "Size", "999": "Unknown"}),
            VariableInfo(item_id=671, length=4, data_type="mixed", format="Alphanumeric Blank",
                         allowable_values="A000, A200-A990, B000, B200-B990, Blank", valid_codes={}),
            VariableInfo(item_id=676, length=2, allowable_values="00-90, 95-99",
                         valid_codes={code: "Description" for code in ("00", "01", "02", "..", "90", "95", "96", "97", "98", "99")}),
        ]
        model = FakeModel({
            820: [candidate(820, "03")], 756: [candidate(756, "010")],
            671: [candidate(671, "ABC"), candidate(671, "A550")],
            676: [candidate(676, ".."), candidate(676, "03")],
        })
        result = self.agent(model).run(self.input(variables), progress=False)
        self.assertTrue(all(value.is_valid for value in result.extracted_values.variables))
        self.assertEqual(model.calls, {820: 1, 756: 1, 671: 2, 676: 2})

    def test_wrong_item_id_cannot_overwrite_sibling_in_either_completion_order(self):
        variables = [VariableInfo(item_id=400, valid_codes={"C509": "Breast"}),
                     VariableInfo(item_id=410, valid_codes={"1": "Right", "9": "Unknown"})]
        for first in (400, 410):
            with self.subTest(first=first):
                model = FakeModel({400: [candidate(400, "C509")], 410: [candidate(400, "C509")]})
                agent = self.agent(model)
                first_done = Event()
                completion_order = []
                complete = agent.complete_variable

                def ordered_complete(state):
                    item_id = state.task.variable.item_id
                    if item_id != first and not first_done.wait(5):
                        raise AssertionError("Sibling completion deadline exceeded")
                    output = complete(state)
                    completion_order.append(item_id)
                    if item_id == first:
                        first_done.set()
                    return output

                with patch.object(agent, "complete_variable", ordered_complete):
                    agent._graph = agent._build_graph()
                    result = agent.run(self.input(variables), progress=False)
                successful, invalid = result.extracted_values.variables
                self.assertEqual(completion_order[0], first)
                self.assertEqual((successful.item_id, successful.value, successful.is_valid), (400, "C509", True))
                self.assertEqual((invalid.item_id, invalid.value, invalid.is_valid), (410, "C509", False))
                self.assertIn("Expected item ID 410, received 400.", invalid.validation_errors)
                self.assertEqual(model.calls, {400: 1, 410: 3})

    def test_duplicate_and_unexpected_completed_branch_ids_fail_merging(self):
        variable = VariableInfo(item_id=410, valid_codes={"1": "Right"})
        for corruption in ("duplicate", "unexpected"):
            with self.subTest(corruption=corruption):
                model = FakeModel({410: [candidate(410, "1")]})
                agent = self.agent(model)
                complete = agent.complete_variable

                def corrupt_complete(state):
                    result = complete(state)
                    if corruption == "duplicate":
                        result["variable_results"] *= 2
                    else:
                        result["variable_results"][0].item_id = 400
                    return result

                with patch.object(agent, "complete_variable", corrupt_complete):
                    agent._graph = agent._build_graph()
                    with self.assertRaisesRegex(ValueError, "Invalid completed branch IDs"):
                        agent.run(self.input([variable]), progress=False)

    def test_clean_null_is_not_found_after_one_call(self):
        variable = VariableInfo(item_id=410, valid_codes={"1": "Right"})
        model = FakeModel({410: [candidate(410, None)]})
        result = self.agent(model).run(self.input([variable]), progress=False)
        extracted = result.extracted_values.variables[0]
        self.assertTrue(extracted.is_valid)
        self.assertEqual(extracted.extraction_attempts, 1)
        self.assertEqual(model.calls, {410: 1})
        self.assertEqual(to_case_results(VariableGroupInfo(variables=[variable]), result.extracted_values)[410].status,
                         VariableStatus.NOT_FOUND)

    def test_malformed_null_answers_enter_repair(self):
        variable = VariableInfo(item_id=410, valid_codes={"1": "Right"})
        for updates in (
            {"item_id": 400}, {"most_important_note": 1}, {"most_important_note": 0},
            {"spans": [{"note_id": 1, "text": "Invented evidence"}]},
            {"spans": [{"note_id": 999, "text": "Evidence"}]},
            {"most_important_note": 999, "spans": [{"note_id": 1, "text": "Evidence"}]},
        ):
            with self.subTest(updates=updates):
                model = FakeModel({410: [{**candidate(410, None), **updates}, candidate(410, None)]})
                result = self.agent(model).run(self.input([variable]), progress=False)
                self.assertTrue(result.extracted_values.variables[0].is_valid)
                self.assertEqual(model.calls, {410: 2})

    def test_a_null_may_quote_the_text_that_leaves_it_unsettled(self):
        # The quote is what gives the variable its unknown default code later.
        variable = VariableInfo(item_id=410, valid_codes={"1": "Right"})
        spans = [{"note_id": 1, "text": "Evidence"}]
        for citation in (1, None, ""):
            with self.subTest(citation=citation):
                model = FakeModel({410: [candidate(410, None, most_important_note=citation, spans=spans)]})
                result = self.agent(model).run(self.input([variable]), progress=False)
                extracted = result.extracted_values.variables[0]
                self.assertTrue(extracted.is_valid, extracted.validation_errors)
                self.assertEqual(model.calls, {410: 1})
                self.assertEqual([span.text for span in extracted.spans], ["Evidence"])
                case_result = to_case_results(VariableGroupInfo(variables=[variable]), result.extracted_values)[410]
                self.assertEqual((case_result.status, case_result.value), (VariableStatus.NOT_FOUND, None))

    def test_blank_primary_citation_is_not_found_without_repair(self):
        variable = VariableInfo(item_id=3843, valid_codes={"1": "Well differentiated"})
        for citation in ("", " \t\r\n"):
            with self.subTest(citation=citation):
                model = FakeModel({3843: [candidate(3843, None, most_important_note=citation)]})
                result = self.agent(model).run(self.input([variable]), progress=False)
                extracted = result.extracted_values.variables[0]
                self.assertTrue(extracted.is_valid, extracted.validation_errors)
                self.assertIsNone(extracted.most_important_note)
                self.assertEqual(extracted.validation_errors, [])
                self.assertEqual(extracted.extraction_attempts, 1)
                self.assertEqual(model.calls, {3843: 1})
                case_result = to_case_results(VariableGroupInfo(variables=[variable]), result.extracted_values)
                self.assertEqual(case_result[3843].status, VariableStatus.NOT_FOUND)

    def test_blank_citation_normalization_preserves_raw_candidate_and_group_context(self):
        variable = VariableInfo(item_id=3843, valid_codes={"1": "Well differentiated"})
        group = VariableGroupOutput(variables=[candidate(3843, None, most_important_note="")])
        original = group.variables[0]
        state = VariableBranchState(
            task=VariableExtractionTask(variable=variable, extraction_mode="group", candidate=original,
                                        extraction_attempts=1),
            notes=self.input([variable]).notes, messages=[], group_context=group,
        )
        task = self.agent(FakeModel({})).validate_extraction(state)["task"]
        self.assertTrue(task.is_valid)
        self.assertIsNone(task.candidate.most_important_note)
        self.assertIsNot(task.candidate, original)
        self.assertEqual(task.candidate.model_dump(), {**original.model_dump(), "most_important_note": None})
        self.assertEqual(state.task.candidate.most_important_note, "")
        self.assertEqual(group.variables[0].most_important_note, "")
        self.assertEqual(VariableGroupOutput.model_validate_json(group.model_dump_json()).variables[0].most_important_note, "")

    def test_blank_citations_normalize_for_group_and_repair_outputs(self):
        variables = [VariableInfo(item_id=item_id, valid_codes={"2": "Moderately differentiated"})
                     for item_id in (3843, 3844)]
        for missing in (False, True):
            with self.subTest(repaired=missing):
                blank = candidate(3843, None, most_important_note=" \t")
                group = [candidate(3844, "2")]
                if not missing:
                    group.append(blank)
                model = FakeModel({3843: [blank]}, group_response=group)
                result = self.agent(model).run(self.input(variables, grouped=True), progress=False)
                self.assertTrue(all(output.is_valid for output in result.extracted_values.variables))
                extracted = result.extracted_values.variables[0]
                self.assertIsNone(extracted.most_important_note)
                self.assertEqual(extracted.extraction_attempts, 2 if missing else 1)
                self.assertEqual(model.calls, {"group": 1, 3843: 1} if missing else {"group": 1})

    def test_blank_optional_citations_do_not_bypass_evidence_validation(self):
        variable = VariableInfo(item_id=410, valid_codes={"1": "Right"})
        for spans, valid in (
            ([{"note_id": 1, "text": "Evidence"}], True),
            ([], False),
            ([{"note_id": 1, "text": " \t"}], False),
            ([{"note_id": 1, "text": "Evidence\n"}], False),
            ([{"note_id": 1, "text": "Invented evidence"}], False),
            ([{"note_id": 999, "text": "Evidence"}], False),
        ):
            with self.subTest(spans=spans):
                model = FakeModel({410: [candidate(410, "1", most_important_note="", spans=spans)]})
                result = self.agent(model).run(self.input([variable]), progress=False)
                extracted = result.extracted_values.variables[0]
                self.assertIsNone(extracted.most_important_note)
                self.assertEqual(extracted.is_valid, valid, extracted.validation_errors)
                self.assertEqual(model.calls[410], 1 if valid else 3)

    def test_span_substituted_for_primary_citation_is_resolved_without_repair(self):
        variable = VariableInfo(item_id=832, data_type="date", length=8, format="YYYYMMDD")
        quote = "Procedure performed 2025-03-18: left breast lumpectomy with sentinel lymph node biopsy."
        for note_id in (53, "53", "note-A", "053", 0):
            with self.subTest(note_id=note_id):
                response = candidate(832, "20250318", most_important_note=quote,
                                     spans=[{"note_id": str(note_id), "text": quote}] * 2)
                model = FakeModel({832: [response]})
                inputs = self.input([variable], note_id=note_id)
                inputs.notes[0].content = quote
                result = self.agent(model).run(inputs, progress=False)
                extracted = result.extracted_values.variables[0]
                self.assertTrue(extracted.is_valid, extracted.validation_errors)
                self.assertEqual(extracted.value, "20250318")
                self.assertEqual(extracted.most_important_note, note_id)
                self.assertIs(type(extracted.most_important_note), type(note_id))
                self.assertEqual(extracted.extraction_attempts, 1)
                self.assertEqual(model.calls, {832: 1})
                self.assertEqual(response["most_important_note"], quote)
                self.assertEqual(to_case_results(inputs.requested_variables, result.extracted_values)[832].status,
                                 VariableStatus.EXTRACTED)

    def test_span_citation_recovery_requires_exact_unambiguous_valid_evidence(self):
        variable = VariableInfo(item_id=410, valid_codes={"1": "Right"})
        notes = self.input([variable]).notes
        span = {"note_id": 1, "text": "Evidence"}
        agent = self.agent(FakeModel({}))
        for label, updates, offered in (
            ("partial quote", {"most_important_note": "Evidence in"}, notes),
            ("different case", {"most_important_note": "evidence"}, notes),
            ("padded quote", {"most_important_note": " Evidence "}, notes),
            ("no spans", {"spans": []}, notes),
            ("unknown span note", {"spans": [{**span, "note_id": 999}]}, notes),
            ("non-verbatim span", {}, [notes[0].model_copy(update={"content": "Other text"})]),
            ("newline span", {"most_important_note": "Evidence\nin", "spans": [{**span, "text": "Evidence\nin"}]},
             [notes[0].model_copy(update={"content": "Evidence\nin a note"})]),
            ("additional invalid span", {"spans": [span, {**span, "text": "Invented"}]}, notes),
            ("invalid code", {"value": "9"}, notes),
            ("wrong item", {"item_id": 999}, notes),
            ("ambiguous source", {"spans": [span, {**span, "note_id": 2}]},
             notes + [notes[0].model_copy(update={"note_id": 2})]),
            ("colliding source IDs", {}, notes + [notes[0].model_copy(update={"note_id": "1"})]),
        ):
            with self.subTest(label=label):
                original = VariableGroupOutput(variables=[{
                    **candidate(410, "1", most_important_note="Evidence"), **updates,
                }]).variables[0]
                state = VariableBranchState(
                    task=VariableExtractionTask(variable=variable, extraction_mode="individual",
                                                candidate=original, extraction_attempts=1),
                    notes=offered, messages=[],
                )
                validated = state.model_copy(update=agent.validate_extraction(state))
                self.assertFalse(validated.task.is_valid)
                self.assertEqual(validated.task.candidate.most_important_note, original.most_important_note)
                self.assertTrue(any("Primary citation" in error for error in validated.task.validation_errors))
                self.assertEqual(agent.route_after_validation(validated), "repair_invalid_extraction")

    def test_valid_primary_id_takes_precedence_over_matching_span_text(self):
        variable = VariableInfo(item_id=410, valid_codes={"1": "Right"})
        model = FakeModel({410: [candidate(410, "1", most_important_note="Evidence")]})
        inputs = self.input([variable])
        inputs.notes.append(inputs.notes[0].model_copy(update={"note_id": "Evidence"}))
        result = self.agent(model).run(inputs, progress=False)
        extracted = result.extracted_values.variables[0]
        self.assertTrue(extracted.is_valid)
        self.assertEqual(extracted.most_important_note, "Evidence")
        self.assertEqual(model.calls, {410: 1})

    def test_span_citation_recovery_applies_to_group_and_repair_outputs(self):
        variables = [VariableInfo(item_id=item_id, valid_codes={"1": "Present"}) for item_id in (400, 410)]
        substituted = candidate(400, "1", most_important_note="Evidence")
        for repair in (False, True):
            with self.subTest(repair=repair):
                group = [candidate(410, "1")]
                if not repair:
                    group.append(substituted)
                model = FakeModel({400: [substituted]}, group_response=group)
                result = self.agent(model).run(self.input(variables, grouped=True), progress=False)
                self.assertTrue(all(output.is_valid for output in result.extracted_values.variables))
                extracted = result.extracted_values.variables[0]
                self.assertEqual(extracted.most_important_note, 1)
                self.assertEqual(extracted.extraction_attempts, 2 if repair else 1)
                self.assertEqual(model.calls, {"group": 1, 400: 1} if repair else {"group": 1})

    def test_span_citation_recovery_preserves_raw_group_and_validation_errors(self):
        variable = VariableInfo(item_id=410, valid_codes={"1": "Right"})
        group = VariableGroupOutput(variables=[candidate(410, "1", most_important_note="Evidence")])
        original = group.variables[0]
        state = VariableBranchState(
            task=VariableExtractionTask(variable=variable, extraction_mode="group", candidate=original,
                                        extraction_attempts=1),
            notes=self.input([variable]).notes, messages=[], group_context=group,
        )
        agent = self.agent(FakeModel({}))
        task = agent.validate_extraction(state)["task"]
        self.assertTrue(task.is_valid)
        self.assertIsNot(task.candidate, original)
        self.assertEqual(task.candidate.model_dump(), {**original.model_dump(), "most_important_note": 1})
        self.assertEqual(state.task.candidate.most_important_note, "Evidence")
        self.assertEqual(VariableGroupOutput.model_validate_json(group.model_dump_json()).variables[0].most_important_note,
                         "Evidence")
        state.task.validation_errors = ["Group extraction returned this variable more than once."]
        task = agent.validate_extraction(state)["task"]
        self.assertFalse(task.is_valid)
        self.assertIn(state.task.validation_errors[0], task.validation_errors)
        self.assertEqual(task.candidate.most_important_note, "Evidence")

    def test_punctuation_only_span_is_corrected_without_repair(self):
        variable = VariableInfo(item_id=1280, data_type="date", length=8, format="YYYYMMDD")
        source = "Ultrasound-guided core biopsy was recommended and completed on 2025-02-20."
        returned = source.replace("Ultrasound-", "Ultrasound\u2011")
        for note_id in (50, "050", 0):
            with self.subTest(note_id=note_id):
                response = candidate(1280, "20250220", note_id=note_id,
                                     spans=[{"note_id": str(note_id), "text": returned}])
                model = FakeModel({1280: [response]})
                inputs = self.input([variable], note_id=note_id)
                inputs.notes[0].content = source
                result = self.agent(model).run(inputs, progress=False)
                extracted = result.extracted_values.variables[0]
                self.assertTrue(extracted.is_valid, extracted.validation_errors)
                self.assertEqual(extracted.value, "20250220")
                self.assertEqual(extracted.most_important_note, note_id)
                self.assertEqual(extracted.spans[0].note_id, str(note_id))
                self.assertEqual(extracted.spans[0].text, source)
                self.assertEqual(extracted.extraction_attempts, 1)
                self.assertEqual(model.calls, {1280: 1})
                self.assertEqual(response["spans"][0]["text"], returned)

    def test_punctuation_correction_composes_with_primary_citation_without_mutation(self):
        variable = VariableInfo(item_id=410, valid_codes={"1": "Right"})
        source, returned = "Right-sided evidence", "Right\u2011sided evidence"
        notes = self.input([variable]).notes
        notes[0].content = source
        for citation in (1, returned, source):
            with self.subTest(citation=citation):
                group = VariableGroupOutput(variables=[candidate(410, "1", most_important_note=citation,
                    spans=[{"note_id": 1, "text": returned}])])
                before = group.model_dump_json()
                original = group.variables[0]
                state = VariableBranchState(
                    task=VariableExtractionTask(variable=variable, extraction_mode="group",
                                                candidate=original, extraction_attempts=1),
                    notes=notes, messages=[], group_context=group,
                )
                task = self.agent(FakeModel({})).validate_extraction(state)["task"]
                self.assertTrue(task.is_valid, task.validation_errors)
                self.assertEqual(task.candidate.most_important_note, 1)
                self.assertEqual(task.candidate.spans[0].text, source)
                self.assertIsNot(task.candidate.spans[0], original.spans[0])
                self.assertEqual(group.model_dump_json(), before)
                self.assertEqual(state.task.candidate.model_dump(), original.model_dump())
                self.assertEqual(notes[0].content, source)

    def test_punctuation_correction_is_local_and_does_not_bypass_other_validation(self):
        variable = VariableInfo(item_id=410, valid_codes={"1": "Right"})
        source, returned = "Right-sided evidence", "Right\u2011sided evidence"
        notes = self.input([variable]).notes
        notes[0].content = source
        agent = self.agent(FakeModel({}))
        for label, updates, offered in (
            ("unknown span ID", {"spans": [{"note_id": 999, "text": returned}]}, notes),
            ("punctuation in span ID", {"spans": [{"note_id": "note\u2011A", "text": returned}]},
             [notes[0].model_copy(update={"note_id": "note-A"})]),
            ("other source only", {}, [notes[0].model_copy(update={"content": "Other evidence"}),
                                      notes[0].model_copy(update={"note_id": 2})]),
            ("colliding source IDs", {}, notes + [notes[0].model_copy(update={"note_id": "1"})]),
            ("ambiguous source offsets", {}, [notes[0].model_copy(update={"content": source + " " + source})]),
            ("invalid value", {"value": "9"}, notes),
            ("wrong item", {"item_id": 999}, notes),
        ):
            with self.subTest(label=label):
                response = {**candidate(410, "1", spans=[{"note_id": 1, "text": returned}]), **updates}
                original = VariableGroupOutput(variables=[response]).variables[0]
                state = VariableBranchState(
                    task=VariableExtractionTask(variable=variable, extraction_mode="individual",
                                                candidate=original, extraction_attempts=1),
                    notes=offered, messages=[],
                )
                validated = state.model_copy(update=agent.validate_extraction(state))
                self.assertFalse(validated.task.is_valid)
                self.assertEqual(agent.route_after_validation(validated), "repair_invalid_extraction")
                self.assertEqual(original.spans[0].text, returned)
                if label not in {"invalid value", "wrong item"}:
                    self.assertEqual(validated.task.candidate.spans[0].text, returned)

    def test_punctuation_correction_applies_to_group_and_repair_outputs(self):
        variables = [VariableInfo(item_id=item_id, valid_codes={"1": "Present"}) for item_id in (400, 410)]
        source, returned = "Right-sided evidence", "Right\u2011sided evidence"
        for repair in (False, True):
            with self.subTest(repair=repair):
                response = candidate(400, "1", spans=[{"note_id": 1, "text": returned}])
                group = [candidate(410, None)]
                if not repair:
                    group.append(response)
                model = FakeModel({400: [response]}, group_response=group)
                inputs = self.input(variables, grouped=True)
                inputs.notes[0].content = source
                result = self.agent(model).run(inputs, progress=False)
                self.assertTrue(all(value.is_valid for value in result.extracted_values.variables))
                extracted = result.extracted_values.variables[0]
                self.assertEqual(extracted.spans[0].text, source)
                self.assertEqual(extracted.extraction_attempts, 2 if repair else 1)
                self.assertEqual(model.calls, {"group": 1, 400: 1} if repair else {"group": 1})

    def test_missing_duplicate_and_unexpected_group_candidates_require_repair(self):
        variables = [VariableInfo(item_id=item_id, valid_codes={"1": "Present"}) for item_id in (400, 410)]
        for group, expected in (
            ([candidate(400, None)], {"group": 1, 410: 1}),
            ([candidate(400, None), candidate(410, None), candidate(410, None)], {"group": 1, 410: 1}),
            ([candidate(400, None), candidate(410, None), candidate(999, None)], {"group": 1, 400: 1, 410: 1}),
        ):
            with self.subTest(group=group):
                model = FakeModel({400: [candidate(400, None)], 410: [candidate(410, None)]}, group_response=group)
                result = self.agent(model).run(self.input(variables, grouped=True), progress=False)
                self.assertTrue(all(output.is_valid for output in result.extracted_values.variables))
                self.assertEqual(model.calls, expected)

    def test_all_metadata_is_preflighted_before_any_model_calls(self):
        valid = VariableInfo(item_id=400, valid_codes={"C509": "Breast"})
        for fields in ({}, {"length": 3}, {"data_type": "text"}, {"allowable_values": "See manual"},
                       {"valid_codes": {"A200-B990": "Unsupported"}}):
            for grouped in (False, True):
                with self.subTest(fields=fields, grouped=grouped):
                    model = FakeModel({400: [candidate(400, None)], 410: [candidate(410, None)]})
                    with self.assertRaisesRegex(ValueError, "metadata for item 410"):
                        self.agent(model).run(self.input([valid, VariableInfo(item_id=410, **fields)], grouped=grouped), progress=False)
                    self.assertEqual(model.calls, {})

    def test_empty_and_duplicate_requests_fail_before_model_calls(self):
        variable = VariableInfo(item_id=400, valid_codes={"C509": "Breast"})
        for variables in ([], [variable, variable]):
            model = FakeModel({400: [candidate(400, "C509")]})
            with self.assertRaisesRegex(ValueError, "unique requested item IDs"):
                self.agent(model).run(self.input(variables), progress=False)
            self.assertEqual(model.calls, {})

    def test_string_primary_citations_round_trip_without_scalar_conversion(self):
        variable = VariableInfo(item_id=400, valid_codes={"C509": "Breast"})
        for note_id in (1, "note-A", "001", "1", 0, "0", "000"):
            with self.subTest(note_id=note_id):
                model = FakeModel({400: [candidate(400, "C509", note_id=note_id)]})
                result = self.agent(model).run(self.input([variable], note_id=note_id), progress=False)
                reloaded = ExtractorOutput.model_validate_json(result.model_dump_json())
                extracted = reloaded.extracted_values.variables[0]
                self.assertTrue(extracted.is_valid, extracted.validation_errors)
                self.assertEqual(extracted.most_important_note, note_id)
                self.assertIs(type(extracted.most_important_note), type(note_id))
                self.assertEqual(model.calls, {400: 1})

    def test_primary_citations_use_canonical_equality_without_normalizing_strings(self):
        variable = VariableInfo(item_id=400, valid_codes={"C509": "Breast"})
        for offered, citation, valid in ((1, "1", True), ("1", 1, True), ("001", 1, False),
                                         (0, "0", True), ("0", 0, True), ("000", 0, False),
                                         ("note-A", "note-a", False), ("note-A", " note-A", False), (1, 999, False)):
            with self.subTest(offered=offered, citation=citation):
                model = FakeModel({400: [candidate(400, "C509", note_id=offered, most_important_note=citation)]})
                result = self.agent(model).run(self.input([variable], note_id=offered), progress=False)
                extracted = result.extracted_values.variables[0]
                self.assertEqual(extracted.is_valid, valid, extracted.validation_errors)
                self.assertEqual(model.calls[400], 1 if valid else 3)
                if not valid:
                    self.assertTrue(any("Primary citation" in error for error in extracted.validation_errors))


if __name__ == "__main__":
    unittest.main()
