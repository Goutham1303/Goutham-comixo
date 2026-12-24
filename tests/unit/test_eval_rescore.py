"""Offline regression tests: no provider credentials, PDF or LLM required."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from evals.outcome_metrics import outcome_metrics
from evals.rescore import (
    CORRECTED_ID, V2_PATH, compare, load_dataset, sha256, validate_revision,
)
from evals.validate import GOLDEN_PATH


class TestOutcomeRescore(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.original = load_dataset(GOLDEN_PATH.read_bytes())
        self.revised = load_dataset(V2_PATH.read_bytes())
        self.baseline = self.root / "baseline.json"
        self.optimized = self.root / "optimized.json"
        self.write_run(self.baseline)
        self.write_run(self.optimized)

    def write_run(self, path):
        rows = {}
        for key, case in self.original.items():
            if case["split"] != "dev":
                continue
            expected = case["expected_outcome"]
            actual = "insufficient_evidence" if key == CORRECTED_ID else expected
            rows[key] = {"case_id": key, "expected_outcome": expected,
                         "follow_up": bool(case.get("prior_turns")),
                         "response": {"outcome": actual},
                         "outcome_match": expected == actual}
        checkpoint = {
            "identity": {"split": "dev", "case_ids": list(rows),
                         "golden_sha256": sha256(GOLDEN_PATH.read_bytes()),
                         "candidate": {"git_revision": "fixture"}},
            "cases": rows, "pause": None,
            "summary": {"completed_cases": len(rows), **outcome_metrics(list(rows.values()), len(rows))},
        }
        path.write_text(json.dumps(checkpoint), encoding="utf-8")

    def run_compare(self):
        return compare(GOLDEN_PATH, V2_PATH, self.baseline, self.optimized)

    def edit_checkpoint(self, edit):
        state = json.loads(self.baseline.read_text(encoding="utf-8"))
        edit(state)
        self.baseline.write_text(json.dumps(state), encoding="utf-8")

    def test_v1_is_preserved_and_only_approved_case_changes(self):
        self.assertEqual(sha256(GOLDEN_PATH.read_bytes()),
                         "bf9415d90f0f010d8fc9b663d15da0b0b26108b4557784a193b44ba7aa6a28c0")
        validate_revision(self.original, self.revised)
        self.assertEqual(len(self.revised), 60)
        self.assertEqual(sum(c["split"] == "held_out" for c in self.revised.values()), 12)
        self.assertEqual(self.revised[CORRECTED_ID]["evidence"], [])
        self.assertNotIn("supported_facts", self.revised[CORRECTED_ID])
        self.assertNotIn("missing_parts", self.revised[CORRECTED_ID])

    def test_rescore_corrects_all_outcome_denominators_without_mutating_inputs(self):
        originals = (self.baseline.read_bytes(), self.optimized.read_bytes())
        report = self.run_compare()
        for run in report["runs"].values():
            old, new = run["original_outcomes"], run["rescored_outcomes"]
            self.assertEqual((old["outcome_accuracy_selected"]["count"],
                              new["outcome_accuracy_selected"]["count"]), (47, 48))
            self.assertEqual(new["outcome_errors"], [])
            self.assertEqual(new["false_answers_on_unsupported"]["denominator"],
                             old["false_answers_on_unsupported"]["denominator"] + 1)
            self.assertEqual(new["unnecessary_abstentions"]["count"], 0)
            self.assertEqual(new["unnecessary_abstentions"]["denominator"],
                             old["unnecessary_abstentions"]["denominator"] - 1)
        self.assertEqual(originals, (self.baseline.read_bytes(), self.optimized.read_bytes()))

    def test_rejects_unrelated_dataset_change(self):
        revised = copy.deepcopy(self.revised)
        revised["cookr-010"]["question"] += " Changed."
        with self.assertRaisesRegex(ValueError, "Only the approved"):
            validate_revision(self.original, revised)

    def test_rejects_change_to_corrected_question(self):
        revised = copy.deepcopy(self.revised)
        revised[CORRECTED_ID]["question"] += " Changed."
        with self.assertRaisesRegex(ValueError, "Revision is not"):
            validate_revision(self.original, revised)

    def test_rejects_wrong_golden_hash(self):
        self.edit_checkpoint(lambda state: state["identity"].update(golden_sha256="wrong"))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.run_compare()

    def test_rejects_missing_case(self):
        self.edit_checkpoint(lambda state: state["cases"].pop(CORRECTED_ID))
        with self.assertRaisesRegex(ValueError, "complete"):
            self.run_compare()

    def test_rejects_held_out_checkpoint(self):
        self.edit_checkpoint(lambda state: state["identity"].update(split="held_out"))
        with self.assertRaisesRegex(ValueError, "development checkpoint"):
            self.run_compare()

    def test_rejects_inconsistent_record(self):
        self.edit_checkpoint(lambda state: state["cases"][CORRECTED_ID].update(outcome_match=True))
        with self.assertRaisesRegex(ValueError, "Invalid or incomplete"):
            self.run_compare()

    def test_rejects_inconsistent_summary(self):
        self.edit_checkpoint(lambda state: state["summary"].update(completed_cases=47))
        with self.assertRaisesRegex(ValueError, "summary"):
            self.run_compare()

    def test_incomplete_records_keep_selected_and_attempted_denominators(self):
        records = [
            {"case_id": "a", "expected_outcome": "answer", "follow_up": True,
             "response": {"outcome": "answer"}},
            {"case_id": "b", "expected_outcome": "answer", "follow_up": False},
        ]
        result = outcome_metrics(records, 3)
        self.assertEqual(result["outcome_accuracy_selected"]["denominator"], 3)
        self.assertEqual(result["outcome_accuracy_all_attempted"]["denominator"], 2)
        self.assertEqual(result["outcome_accuracy_completed"]["denominator"], 1)
        self.assertEqual(result["follow_up_outcome_accuracy"]["rate"], 1.0)
