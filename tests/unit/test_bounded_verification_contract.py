"""Pure verification checks: no LangGraph or cloud dependencies."""

import json
import unittest
from types import SimpleNamespace

from pydantic import ValidationError

from rag.agent.contracts import Assessment, BoundedVerification, Draft
from rag.agent.errors import ChatError
from rag.agent.provider_support import provider_schema, structured_output_error
from rag.agent.verification import local_draft_failure, verdict_failure

KEY = "E1-1-nonce"
FACT = "Delivery is available on Mondays."


def fixture(*, quote=FACT, claim=FACT, fact=FACT, key=KEY, missing=()):
    assessment = Assessment(
        outcome="partial_answer" if missing else "answer", clarification="",
        supported_facts=[{"statement": fact, "evidence_ids": [key]}],
        requested_details=[{"detail": item, "status": "missing"} for item in missing],
    )
    draft = Draft(claims=[{"text": claim, "sources": [{"evidence_id": key, "quote": quote}]}])
    evidence = {KEY: SimpleNamespace(source_text="Delivery is available\n on Mondays.")}
    return assessment, draft, evidence


def verdict(**changes):
    return BoundedVerification.model_validate({
        "supported": [True], "covered": [True], "missing_parts_are_requests": True,
        "question_covered": True, "policy_compliant": True, **changes,
    }, strict=True)


class TestBoundedVerificationContract(unittest.TestCase):
    def test_whitespace_normalized_contiguous_quote(self):
        self.assertIsNone(local_draft_failure(*fixture(), "nonce", lambda _: False))

    def test_rejects_noncontiguous_and_altered_quotes(self):
        for quote in ("Delivery Mondays.", "Delivery is available on Sundays."):
            self.assertEqual(local_draft_failure(*fixture(quote=quote), "nonce", lambda _: False),
                             "invalid_quotation")

    def test_evidence_ids_must_exist_and_belong_to_turn(self):
        self.assertEqual(local_draft_failure(*fixture(key="E9-1-nonce"), "nonce", lambda _: False),
                         "invalid_evidence_id")
        self.assertEqual(local_draft_failure(*fixture(), "other-turn", lambda _: False),
                         "invalid_evidence_id")

    def test_policy_applies_to_facts_claims_and_missing_labels(self):
        for args in ({"claim": "PRIVATE_RESTRICTED"}, {"fact": "PRIVATE_RESTRICTED"},
                     {"missing": ["PRIVATE_RESTRICTED"]}):
            self.assertEqual(local_draft_failure(*fixture(**args), "nonce", lambda x: "PRIVATE" in x),
                             "restricted_content")

    def test_partial_without_missing_details_is_inconsistent(self):
        assessment, draft, evidence = fixture()
        assessment = assessment.model_copy(update={"outcome": "partial_answer"})
        self.assertEqual(local_draft_failure(assessment, draft, evidence, "nonce", lambda _: False),
                         "inconsistent_draft")

    def test_every_verdict_dimension_must_pass(self):
        self.assertIsNone(verdict_failure(verdict(), claims=1, facts=1, missing_details_count=1))
        for changes, expected in [
            ({"supported": [False]}, "unsupported_claim"),
            ({"covered": [False]}, "uncovered_fact"),
            ({"missing_parts_are_requests": False}, "invalid_missing_details"),
            ({"question_covered": False}, "incomplete_question_coverage"),
            ({"policy_compliant": False}, "policy_violation"),
        ]:
            self.assertEqual(verdict_failure(verdict(**changes), claims=1, facts=1, missing_details_count=1), expected)

    def test_empty_missing_details_flag_is_not_applicable(self):
        self.assertIsNone(verdict_failure(verdict(missing_parts_are_requests=False),
                                          claims=1, facts=1, missing_details_count=0))
        for changes, expected in [
            ({"supported": [False]}, "unsupported_claim"),
            ({"covered": [False]}, "uncovered_fact"),
            ({"question_covered": False}, "incomplete_question_coverage"),
            ({"policy_compliant": False}, "policy_violation"),
        ]:
            self.assertEqual(verdict_failure(
                verdict(missing_parts_are_requests=False, **changes),
                claims=1, facts=1, missing_details_count=0), expected)

    def test_wrong_verdict_counts_are_technical_errors(self):
        for changes in ({"supported": []}, {"covered": [True, True]}):
            with self.assertRaises(ChatError) as caught:
                verdict_failure(verdict(**changes), claims=1, facts=1, missing_details_count=1)
            self.assertEqual(caught.exception.code, "invalid_model_response")

    def test_strict_fields_required_and_diagnostics_are_redacted(self):
        shape = provider_schema(BoundedVerification)
        self.assertEqual(set(shape["required"]), {
            "supported", "covered", "missing_parts_are_requests", "question_covered", "policy_compliant",
        })
        with self.assertRaises(ValidationError) as caught:
            BoundedVerification.model_validate({
                "supported": ["PRIVATE_VERDICT"], "covered": [True],
                "missing_parts_are_requests": True, "question_covered": True,
                "PRIVATE_EXTRA": "PRIVATE_VALUE",
            }, strict=True)
        metadata = {}
        error = structured_output_error(caught.exception, "verify", BoundedVerification, metadata)
        self.assertEqual(metadata["validation_field_paths"], ["policy_compliant", "supported"])
        self.assertNotIn("PRIVATE", json.dumps(metadata) + str(error))
