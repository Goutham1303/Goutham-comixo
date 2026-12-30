import unittest

from evals.serving_metrics import serving_metrics


def call(stage="resolve_scope", attempts=1, usage=None):
    return {"stage": stage, "attempts": attempts,
            "usage": {"input": 10, "output": 5, "total": 15} if usage is None else usage}


class ServingMetricsTests(unittest.TestCase):
    def test_judges_and_past_attempts_excluded(self):
        rows = [
            {"case_id": "a", "response": {}, "workflow": {"model_calls": [call()]},
             "judge_calls": [call("eval_judge")], "past_attempts": [{"workflow": {"model_calls": [call()]}}]},
            {"case_id": "b", "response": {}, "workflow": {"model_calls": [
                call(), call("assess_generate"), call("verify")]}},
        ]
        result = serving_metrics(rows)
        self.assertEqual(result["logical_calls_per_completed_case"]["median"], 2)
        self.assertEqual(result["tokens_per_completed_case"]["total"]["median"], 30)
        self.assertEqual(result["logical_call_histogram"], {"1": 1, "3": 1})

    def test_missing_and_retried_usage_excluded_from_token_medians(self):
        rows = [
            {"case_id": "a", "response": {}, "workflow": {"model_calls": [call(usage={})]}},
            {"case_id": "b", "response": {}, "workflow": {"model_calls": [call(attempts=2)]}},
            {"case_id": "c", "response": {}, "workflow": {"model_calls": []}},
            {"case_id": "d", "response": {}, "workflow": {}},
        ]
        result = serving_metrics(rows)
        self.assertEqual(result["missing_complete_usage_cases"], ["a", "b", "d"])
        self.assertEqual(result["tokens_per_completed_case"]["total"]["samples"], 1)
        self.assertEqual(result["tokens_per_completed_case"]["total"]["median"], 0)

    def test_bound_checks_include_failed_latest_attempt(self):
        result = serving_metrics([
            {"case_id": "a", "failure": {}, "workflow": {"chat_execution_mode": "bounded",
              "model_calls": [call(attempts=2)]}},
        ])
        self.assertEqual(result["bounded_budget_violation_cases"], ["a"])
        self.assertEqual(result["completed_cases"], 0)
