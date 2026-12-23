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
        "supported_facts": [{"statement": "The service includes delivery.", "evidence_ids": ["E1"]}],
        "missing_details": [],
        "claims": [{"text": "Delivery is included.", "sources": [
            {"evidence_id": "E1", "quote": "The service includes delivery."},
        ]}],
        "clarification": "",
        **changes,
    }


class TestBoundedAssessmentContract(unittest.TestCase):
    def test_answer_preserves_independent_facts_and_draft(self):
        response = BoundedAssessedDraft.model_validate(output(), strict=True)
        grade, draft = unpack_bounded_assessment(response)
        self.assertEqual(grade.outcome, "answer")
        self.assertEqual(grade.supported_facts[0].statement, "The service includes delivery.")
        self.assertEqual(draft.claims[0].text, "Delivery is included.")
        self.assertEqual(draft.claims[0].sources[0].quote, "The service includes delivery.")
        self.assertEqual(grade.requested_details, [])

    def test_omitted_supported_fact_is_not_erased_by_conversion(self):
        values = output()
        values["supported_facts"].append({"statement": "Delivery occurs on Mondays.", "evidence_ids": ["E2"]})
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
            outcome="insufficient_evidence", supported_facts=[], claims=[],
            missing_details=["delivery fee"],
        ), strict=True)
        grade, draft = unpack_bounded_assessment(response)
        self.assertEqual(grade.missing_details, ["delivery fee"])
        self.assertIsNone(draft)

    def test_clarification_has_no_facts_or_draft(self):
        response = BoundedAssessedDraft.model_validate(output(
            outcome="clarification", supported_facts=[], claims=[], clarification="Which service?",
        ), strict=True)
        grade, draft = unpack_bounded_assessment(response)
        self.assertEqual(grade.clarification, "Which service?")
        self.assertIsNone(draft)

    def test_rejects_inconsistent_outcomes(self):
        for changes in (
            {"claims": []}, {"supported_facts": []}, {"missing_details": ["fee"]},
            {"outcome": "partial_answer"}, {"outcome": "insufficient_evidence"},
            {"outcome": "clarification", "clarification": "Which service?"},
            {"outcome": "clarification", "supported_facts": [], "claims": [], "clarification": " "},
            {"outcome": "clarification", "supported_facts": [], "claims": [],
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
                        {"claims": [{"text": "claim", "sources": []}]}):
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
