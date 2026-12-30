"""Context preparation tests: no provider, database or network required."""

import json
import unittest

from rag.agent.context import MAX_HISTORY_BYTES, history_bytes, prepare_context
from rag.agent.contracts import HISTORY_LIMIT, Message


def user(content):
    return Message(role="user", content=content)


def assistant(content):
    return Message(role="assistant", content=content)


class TestContextPreparation(unittest.TestCase):
    def test_empty_history_and_original_question(self):
        question = "  Who is Cookr's founder?  "
        prepared = prepare_context(question, [])
        self.assertEqual(prepared.original_question, question)
        self.assertEqual(prepared.question, question.strip())
        self.assertEqual(prepared.history, ())
        self.assertFalse(prepared.history_omitted)
        self.assertEqual(prepared.metrics()["history_selected_bytes"], 2)

    def test_preserves_internal_formatting_negation_and_unicode(self):
        question = '  Do NOT use "A  B" — Café\n第二行?  '
        prepared = prepare_context(question, [])
        self.assertEqual(prepared.question, question.strip())
        self.assertEqual(prepared.original_question, question)
        self.assertTrue(prepared.metrics()["question_normalized"])

    def test_small_history_unchanged_and_in_order(self):
        messages = [user("Who founded Cookr?"), assistant("Earlier answer."),
                    user("When?"), assistant("Earlier date.")]
        prepared = prepare_context("Where?", messages)
        self.assertEqual(prepared.history, tuple(messages))
        self.assertFalse(prepared.history_omitted)

    def test_maximum_message_limit_selects_recent_complete_groups(self):
        messages = [message for i in range(6)
                    for message in (user(f"Question {i}"), assistant(f"Answer {i}"))]
        prepared = prepare_context("And then?", messages)
        self.assertEqual(prepared.history, tuple(messages[-HISTORY_LIMIT:]))
        self.assertTrue(prepared.history_omitted)

    def test_aggregate_byte_limit_drops_oldest_complete_groups(self):
        messages = [message for i in range(4)
                    for message in (user(str(i) * 1800), assistant("a" * 1800))]
        prepared = prepare_context("What about that?", messages)
        self.assertEqual(prepared.history, tuple(messages[-2:]))
        self.assertLessEqual(history_bytes(prepared.history), MAX_HISTORY_BYTES)
        self.assertTrue(prepared.history_omitted)

    def test_multibyte_and_json_escaping_count_toward_budget(self):
        messages = [user("Cookr"), assistant("🙂" * 1450), user('"' * 100),
                    assistant("\\" * 100)]
        prepared = prepare_context("What about it?", messages)
        self.assertEqual(prepared.history, tuple(messages[-2:]))
        actual = len(json.dumps([m.model_dump() for m in prepared.history],
                                ensure_ascii=False).encode("utf-8"))
        self.assertEqual(history_bytes(prepared.history), actual)
        self.assertLessEqual(actual, MAX_HISTORY_BYTES)

    def test_oversized_latest_group_is_not_split_or_replaced_by_older_history(self):
        messages = [user("Old question"), assistant("Old answer"),
                    user("🙂" * 1600), assistant("Recent answer")]
        prepared = prepare_context("And that?", messages)
        self.assertEqual(prepared.history, ())
        self.assertTrue(prepared.history_omitted)

    def test_orphan_assistant_is_not_sent_without_user_context(self):
        messages = [assistant("Detached answer"), user("Which service?"),
                    assistant("Home delivery")]
        prepared = prepare_context("What is its cost?", messages)
        self.assertEqual(prepared.history, tuple(messages[1:]))
        self.assertTrue(prepared.history_omitted)

    def test_unanswered_prior_user_is_preserved(self):
        messages = [user("What is the delivery policy?")]
        prepared = prepare_context("What about Chennai?", messages)
        self.assertEqual(prepared.history, tuple(messages))
        self.assertFalse(prepared.history_omitted)

    def test_metadata_contains_no_content_and_source_history_is_unchanged(self):
        messages = [user("PRIVATE_HISTORY"), assistant("PRIVATE_ANSWER")]
        original = [m.model_dump() for m in messages]
        prepared = prepare_context(" PRIVATE_QUESTION ", messages)
        self.assertEqual(original, [m.model_dump() for m in messages])
        self.assertEqual(prepared.metrics()["history_input_messages"], 2)
        self.assertEqual(prepared.metrics()["history_selected_messages"], 2)
        self.assertEqual(prepared.metrics()["history_input_bytes"],
                         prepared.metrics()["history_selected_bytes"])
        self.assertNotIn("PRIVATE", json.dumps(prepared.metrics()))
