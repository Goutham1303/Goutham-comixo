"""Execution policy tests, independent of cloud credentials and SDKs."""

import unittest

from rag.agent.errors import ChatError
from rag.agent.execution import BOUNDED_STAGES, ExecutionBudget


class TestExecutionBudget(unittest.TestCase):
    def test_legacy_preserves_limits_and_retry_behavior(self):
        budget = ExecutionBudget()
        for stage in ("scope", "assess", "rewrite", "assess", "generate", "verify"):
            budget.start_call(stage)
            budget.start_attempt(stage)
        budget.start_attempt("verify")
        self.assertEqual(budget.logical_calls, 6)
        self.assertEqual(budget.http_attempts, 7)
        self.assertEqual(budget.output_limit("verify"), 2500)
        self.assertEqual(budget.transport_retries(2), 2)

    def test_bounded_path_has_three_calls_and_attempts(self):
        budget = ExecutionBudget(bounded=True)
        for stage, limit in zip(BOUNDED_STAGES, (300, 600, 300), strict=True):
            budget.start_call(stage)
            budget.start_attempt(stage)
            self.assertEqual(budget.output_limit(stage), limit)
        self.assertEqual(budget.transport_retries(3), 0)
        self.assertEqual(budget.logical_calls, 3)
        self.assertEqual(budget.http_attempts, 3)
        for stage in (*BOUNDED_STAGES, "rewrite", "generate"):
            with self.assertRaises(ChatError) as caught:
                budget.start_call(stage)
            self.assertEqual(caught.exception.code, "llm_budget_exhausted")
        self.assertEqual(budget.logical_calls, 3)
        with self.assertRaises(ChatError):
            budget.start_attempt("verify")
        self.assertEqual(budget.http_attempts, 3)

    def test_no_skipped_or_legacy_stage(self):
        budget = ExecutionBudget(bounded=True)
        for stage in ("assess_generate", "scope", "verify", "rewrite"):
            with self.assertRaises(ChatError):
                budget.start_call(stage)
        self.assertEqual(budget.logical_calls, 0)
        with self.assertRaises(ChatError):
            budget.output_limit("rewrite")

    def test_no_retry_even_if_unused_attempts_remain(self):
        budget = ExecutionBudget(bounded=True)
        budget.start_call("resolve_scope")
        budget.start_attempt("resolve_scope")
        with self.assertRaises(ChatError):
            budget.start_attempt("resolve_scope")
        with self.assertRaises(ChatError):
            budget.start_call("resolve_scope")
        self.assertEqual(budget.http_attempts, 1)
        self.assertEqual(budget.logical_calls, 1)

    def test_attempt_requires_admitted_stage_and_is_not_transferable(self):
        budget = ExecutionBudget(bounded=True)
        with self.assertRaises(ChatError):
            budget.start_attempt("resolve_scope")
        budget.start_call("resolve_scope")
        budget.start_call("assess_generate")
        with self.assertRaises(ChatError):
            budget.start_attempt("resolve_scope")
        budget.start_attempt("assess_generate")
        with self.assertRaises(ChatError):
            budget.start_attempt("assess_generate")
        self.assertEqual(budget.http_attempts, 1)

    def test_turns_have_independent_budget(self):
        first = ExecutionBudget(bounded=True)
        second = ExecutionBudget(bounded=True)
        first.start_call("resolve_scope")
        first.start_attempt("resolve_scope")
        self.assertEqual(second.logical_calls, 0)
        self.assertEqual(second.http_attempts, 0)
