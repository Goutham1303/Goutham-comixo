"""Pure tests for the compact second-call contract and conversion."""

import json
import unittest

from pydantic import ValidationError

from rag.agent.assessment import unpack_bounded_assessment
from rag.agent.contracts import BoundedAssessedDraft
from rag.agent.errors import ChatError
from rag.agent.provider_support import provider_schema, structured_output_error


def output(**changes):
    return {
        "outcome": "answer",
        "missing_details": [],
        "facts": [{"text": "Delivery is included.", "sources": [
            {"evidence_id": "E1", "quote": "The service includes delivery."},
        ]}],
        "answer_order": [0],
        "clarification": "",
        **changes,
    }


class TestBoundedAssessmentContract(unittest.TestCase):
    def test_answer_expands_shared_fact_text_and_draft(self):
        response = BoundedAssessedDraft.model_validate(output(), strict=True)
        grade, draft = unpack_bounded_assessment(response)
        self.assertEqual(grade.outcome, "answer")
        self.assertEqual(grade.supported_facts[0].statement, "Delivery is included.")
        self.assertEqual(draft.claims[0].text, "Delivery is included.")
        self.assertEqual(draft.claims[0].sources[0].quote, "The service includes delivery.")
        self.assertEqual(grade.requested_details, [])

    def test_omitted_supported_fact_is_not_erased_by_conversion(self):
        values = output()
        values["facts"].append({"text": "Delivery occurs on Mondays.", "sources": [{"evidence_id": "E2", "quote": "Delivery occurs on Mondays."}]})
        grade, draft = unpack_bounded_assessment(BoundedAssessedDraft.model_validate(values, strict=True))
        self.assertEqual(len(grade.supported_facts), 2)
        self.assertEqual(len(draft.claims), 1)
        # Call 3 must still check the omitted fact; it is not inferred from the draft.
        self.assertEqual(grade.supported_facts[1].evidence_ids, ["E2"])

    def test_partial_answer_maps_only_missing_labels(self):
        response = BoundedAssessedDraft.model_validate(output(
            outcome="partial_answer", missing_details=["delivery fee", "delivery fee", "delivery hours"],
        ), strict=True)
        grade, draft = unpack_bounded_assessment(response)
        self.assertEqual(grade.outcome, "partial_answer")
        self.assertEqual(grade.missing_details, ["delivery fee", "delivery hours"])
        self.assertTrue(all(detail.status == "missing" for detail in grade.requested_details))
        self.assertIsNotNone(draft)

    def test_insufficient_evidence_has_no_draft(self):
        response = BoundedAssessedDraft.model_validate(output(
            outcome="insufficient_evidence", facts=[], answer_order=[],
            missing_details=["delivery fee"],
        ), strict=True)
        grade, draft = unpack_bounded_assessment(response)
        self.assertEqual(grade.missing_details, ["delivery fee"])
        self.assertIsNone(draft)

    def test_clarification_has_no_facts_or_draft(self):
        response = BoundedAssessedDraft.model_validate(output(
            outcome="clarification", facts=[], answer_order=[], clarification="Which service?",
        ), strict=True)
        grade, draft = unpack_bounded_assessment(response)
        self.assertEqual(grade.clarification, "Which service?")
        self.assertIsNone(draft)

    def test_rejects_inconsistent_outcomes(self):
        for changes in (
            {"answer_order": []}, {"facts": []}, {"missing_details": ["fee"]},
            {"outcome": "partial_answer"}, {"outcome": "insufficient_evidence"},
            {"outcome": "clarification", "clarification": "Which service?"},
            {"outcome": "clarification", "facts": [], "answer_order": [], "clarification": " "},
            {"outcome": "clarification", "facts": [], "answer_order": [],
             "clarification": "Which service?", "missing_details": ["fee"]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ChatError) as caught:
                unpack_bounded_assessment(BoundedAssessedDraft.model_validate(output(**changes), strict=True))
            self.assertEqual(caught.exception.code, "invalid_model_response")

    def test_schema_is_flat_strict_and_required(self):
        shape = provider_schema(BoundedAssessedDraft)
        self.assertEqual(set(shape["required"]), set(output()))
        self.assertFalse(shape["additionalProperties"])
        self.assertNotIn("assessment", shape["properties"])
        self.assertNotIn("draft", shape["properties"])

    def test_schema_rejects_unknown_fields_and_invalid_local_lengths(self):
        for changes in ({"PRIVATE_EXTRA": "secret"}, {"outcome": "maybe"},
                        {"missing_details": ["x" * 221]}, {"missing_details": [""]},
                        {"facts": [{"text": "claim", "sources": []}]}):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                BoundedAssessedDraft.model_validate(output(**changes), strict=True)

    def test_validation_diagnostics_do_not_echo_unknown_keys_or_values(self):
        metadata = {}
        with self.assertRaises(ValidationError) as caught:
            BoundedAssessedDraft.model_validate(output(
                missing_details=["PRIVATE_" * 40], PRIVATE_EXTRA="PRIVATE_VALUE",
            ), strict=True)
        error = structured_output_error(caught.exception, "assess_generate", BoundedAssessedDraft, metadata)
        self.assertEqual(error.code, "invalid_model_response")
        self.assertEqual(metadata["validation_field_paths"], ["missing_details"])
        self.assertIn("extra_forbidden", metadata["validation_error_types"])
        self.assertNotIn("PRIVATE", json.dumps(metadata) + str(error))

    def test_comparison_has_multiple_facts_without_repeating_claim_text(self):
        values = output(facts=[
            {"text": "Mini weighs 400 g and costs INR 249 (listed INR 300).", "sources": [
                {"evidence_id": "E1", "quote": "Mini, 400 g, shows INR 249 alongside INR 300."}]},
            {"text": "Elite weighs 1 kg and costs INR 919 (listed INR 1,019).", "sources": [
                {"evidence_id": "E2", "quote": "Elite, 1 kg, at INR 919 alongside INR 1,019."}]},
            {"text": "Both contain broken butter murukku and adhirasam.", "sources": [
                {"evidence_id": "E1", "quote": "broken butter murukku and adhirasam"},
                {"evidence_id": "E2", "quote": "broken butter murukku and adhirasam"}]},
        ], answer_order=[1, 0, 2])
        response = BoundedAssessedDraft.model_validate(values, strict=True)
        grade, draft = unpack_bounded_assessment(response)
        self.assertEqual(len(grade.supported_facts), 3)
        self.assertEqual([claim.text for claim in draft.claims],
                         [values["facts"][i]["text"] for i in [1, 0, 2]])
        self.assertEqual(grade.supported_facts[2].evidence_ids, ["E1", "E2"])
        old_wire = {
            "outcome": grade.outcome,
            "supported_facts": [fact.model_dump() for fact in grade.supported_facts],
            "missing_details": [], "claims": [claim.model_dump() for claim in draft.claims],
            "clarification": "",
        }
        compact = lambda value: json.dumps(value, separators=(",", ":"))
        self.assertLess(len(compact(values)), len(compact(old_wire)))

    def test_duplicate_and_out_of_range_indices_rejected(self):
        for order in ([0, 0], [1], [0, 9]):
            with self.subTest(order=order), self.assertRaises(ChatError):
                unpack_bounded_assessment(BoundedAssessedDraft.model_validate(
                    output(answer_order=order), strict=True))

    def test_wrong_index_types_and_negative_indices_rejected(self):
        for order in ([-1], [True], ["0"], [0.0]):
            with self.subTest(order=order), self.assertRaises(ValidationError):
                BoundedAssessedDraft.model_validate(output(answer_order=order), strict=True)
