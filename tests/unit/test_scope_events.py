from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from rag.agent.contracts import ChatRequest
from rag.agent.service import ChatService
from rag.storage import chat


@pytest.mark.parametrize(
    ("question", "allowed", "outside", "reasons", "reported", "expected"),
    [
        (
            "What is 4 times 3?", "", True, ("outside_scope",),
            [("outside_scope", "What is 4 times 3?")], [("outside_scope", "What is 4 times 3?")],
        ),
        (
            "Does this boost immunity?", "", False, ("restricted_health",),
            [], [],
        ),
        (
            "What is Cookr's annual revenue?", "What is Cookr's annual revenue?", False,
            ("restricted_financials",), [], [],
        ),
        (
            "Where is Cookr based, does this boost immunity, and what is 4 times 3?",
            "Where is Cookr based?", True, ("outside_scope", "restricted_health"),
            [
                ("outside_scope", "what is 4 times 3?"),
                ("restricted_health", "does this boost immunity"),
                ("outside_scope", "what is 4 times 3?"),
                ("outside_scope", "What is 3 times 4?"),
                ("restricted_financials", "Where is Cookr based"),
                ("outside_scope", "Where is Cookr based, does this boost immunity, and what is 4 times 3?"),
            ],
            [
                ("outside_scope", "what is 4 times 3?"),
                ("restricted_health", "does this boost immunity"),
            ],
        ),
        (
            "Who is the CEO of Cookr and what is the annual revenue of the company?",
            "Who is the CEO of Cookr?", False, ("restricted_financials",),
            [("restricted_financials", "what is the annual revenue of the company?")],
            [("restricted_financials", "what is the annual revenue of the company?")],
        ),
        ("Where is Cookr based?", "Where is Cookr based?", False, (), [], []),
    ],
)
def test_scope_event_records_valid_flagged_excerpts_once(
    monkeypatch, question, allowed, outside, reasons, reported, expected,
):
    thread_id, request_id = uuid4(), uuid4()
    receipts, events, retrieved = {}, [], []
    saver = InMemorySaver()

    class Connection:
        @contextmanager
        def transaction(self):
            yield

        def execute(self, sql, args=None):
            row = None
            if "FOR UPDATE" in sql:
                row = {"thread_id": thread_id}
            elif "SELECT question_hash" in sql:
                row = receipts.get(args)
            elif "INSERT INTO cookr_chat_receipts" in sql:
                tid, rid, digest, response = args
                receipts[tid, rid] = {"question_hash": digest, "response": response.obj}
            elif "INSERT INTO cookr_chat_scope_events" in sql:
                assert args[:2] in receipts
                assert "question" not in sql
                tid, rid, reasons_param, parts = args
                events.append((tid, rid, reasons_param, parts.obj))
            return SimpleNamespace(fetchone=lambda: row)

    class Pool:
        @contextmanager
        def connection(self, *, timeout):
            yield Connection()

    class Retriever:
        def hybrid(self, question, *, fusion):
            retrieved.append(question)
            return []

    class Model:
        def ask(self, stage, instruction, schema, data, turn):
            if stage == "scope":
                return schema(
                    in_scope_question=allowed,
                    outside_scope=outside,
                    restricted_financials="restricted_financials" in reasons and bool(reported),
                    restricted_health=False,
                    flagged_parts=[{"reason": reason, "text": text} for reason, text in reported],
                )
            assert stage == "rewrite"
            return schema(query=data["original_query"])

    monkeypatch.setattr(chat, "PostgresSaver", lambda conn: saver)
    service = ChatService(chat.PostgresThreads(Pool()), Model(), Retriever, enforce_scope=True)
    request = ChatRequest(question=question, thread_id=thread_id)
    result = service.run("owner", request, request_id)
    assert service.run("owner", request, request_id) == result
    expected_parts = [{"reason": reason, "text": text} for reason, text in expected]
    assert events == ([(thread_id, request_id, list(reasons), expected_parts)] if reasons else [])
    assert retrieved == ([allowed] if allowed and allowed != "What is Cookr's annual revenue?" else [])
