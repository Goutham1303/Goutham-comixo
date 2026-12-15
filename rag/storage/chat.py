"""Thread ownership and atomic committed-turn checkpoints."""

import hashlib
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Callable, TypedDict
from uuid import UUID, uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from psycopg import errors
from psycopg.types.json import Jsonb

from rag.agent.contracts import (
    HISTORY_LIMIT,
    FlaggedPart,
    ScopeReason,
    HISTORY_MESSAGE_LIMIT,
    ChatResponse,
    Message,
)
from rag.agent.errors import ChatError, deadline_error

SCHEMA = """
CREATE TABLE IF NOT EXISTS cookr_chat_threads (
    thread_id uuid PRIMARY KEY,
    owner text NOT NULL,
    creation_request uuid NOT NULL,
    UNIQUE (owner, creation_request)
);
CREATE TABLE IF NOT EXISTS cookr_chat_receipts (
    thread_id uuid NOT NULL REFERENCES cookr_chat_threads(thread_id),
    request_id uuid NOT NULL,
    question_hash text NOT NULL,
    response jsonb NOT NULL,
    PRIMARY KEY (thread_id, request_id)
);
CREATE TABLE IF NOT EXISTS cookr_chat_scope_events (
    thread_id uuid NOT NULL,
    request_id uuid NOT NULL,
    question text NOT NULL CHECK (char_length(question) BETWEEN 1 AND 2000),
    reasons text[] NOT NULL CHECK (
        cardinality(reasons) > 0
        AND reasons <@ ARRAY['outside_scope', 'restricted_health', 'restricted_financials']::text[]
    ),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (thread_id, request_id),
    FOREIGN KEY (thread_id, request_id)
        REFERENCES cookr_chat_receipts(thread_id, request_id) ON DELETE CASCADE
);
ALTER TABLE cookr_chat_scope_events
    ADD COLUMN IF NOT EXISTS flagged_parts jsonb NOT NULL DEFAULT '[]'::jsonb
        CHECK (jsonb_typeof(flagged_parts) = 'array'),
    ALTER COLUMN question DROP NOT NULL;
"""


class History(TypedDict):
    messages: list[dict]


def history_graph(saver):
    graph = StateGraph(History)
    graph.add_node("commit", lambda _: {})
    graph.add_edge(START, "commit")
    graph.add_edge("commit", END)
    return graph.compile(checkpointer=saver)


def forbidden_thread():
    return ChatError("thread_not_found", 404, "This chat thread is unavailable.")


def busy_thread():
    return ChatError("thread_busy", 409, "Another request is updating this chat thread.", retryable=True)


def question_digest(question):
    return hashlib.sha256(question.encode("utf-8")).hexdigest()


@contextmanager
def measure(timings, name):
    if timings is None:
        yield
        return
    started = monotonic()
    try:
        yield
    finally:
        timings[name] = (monotonic() - started) * 1000


@dataclass
class CommittedThread:
    id: object
    graph: object
    receipt_read: object
    receipt_write: object
    refresh_timeout: object = lambda: None
    timings: dict | None = None
    scope_event_write: Callable[
        [UUID, UUID, tuple[ScopeReason, ...], tuple[FlaggedPart, ...]], None
    ] | None = None

    @property
    def config(self):
        return {"configurable": {"thread_id": str(self.id)}}

    def history(self):
        self.refresh_timeout()
        with measure(self.timings, "neon_history_query"):
            state = self.graph.get_state(self.config).values
        return [Message.model_validate(row) for row in state.get("messages", [])][-HISTORY_LIMIT:]

    def replay(self, request_id, question):
        self.refresh_timeout()
        row = self.receipt_read(self.id, request_id)
        if row is None:
            return None
        if row["question_hash"] != question_digest(question):
            raise ChatError("idempotency_conflict", 409, "This request ID was already used for another question.")
        return ChatResponse.model_validate(row["response"])

    def commit(
        self, question, history, response, guard, *,
        scope_reasons: tuple[ScopeReason, ...] = (),
        flagged_parts: tuple[FlaggedPart, ...] = (),
    ):
        self.refresh_timeout()
        messages = [item.model_dump() for item in history]
        messages.extend((
            {"role": "user", "content": question},
            {"role": "assistant", "content": response.text[:HISTORY_MESSAGE_LIMIT]},
        ))
        guard()
        with tracing_context(enabled=False):
            self.graph.update_state(self.config, {"messages": messages[-HISTORY_LIMIT:]}, as_node="commit")
        self.receipt_write(self.id, response.request_id, question_digest(question), response.model_dump(mode="json"))
        if scope_reasons and self.scope_event_write is not None:
            self.scope_event_write(self.id, response.request_id, scope_reasons, flagged_parts)


class MemoryThreads:
    """Offline checkpointer and lock with the same turn boundary as Neon."""

    def __init__(self):
        self.graph = history_graph(InMemorySaver())
        self.catalog = Lock()
        self.threads, self.created, self.receipts = {}, {}, {}

    @contextmanager
    def thread(self, owner, thread_id, request_id, *, timeout):
        with self.catalog:
            if thread_id is None:
                thread_id = self.created.setdefault((owner, request_id), uuid4())
                if thread_id not in self.threads:
                    self.threads[thread_id] = owner, Lock()
            authorized = self.threads.get(thread_id)
            if authorized is None or authorized[0] != owner:
                raise forbidden_thread()
            lock = authorized[1]
        if not lock.acquire(blocking=False):
            raise busy_thread()
        try:
            yield CommittedThread(
                thread_id, self.graph, lambda tid, rid: self.receipts.get((tid, rid)),
                lambda tid, rid, digest, value: self.receipts.__setitem__(
                    (tid, rid), {"question_hash": digest, "response": value},
                ),
            )
        finally:
            lock.release()


class PostgresThreads:
    def __init__(self, pool):
        self.pool = pool

    def warm_connection(self):
        timings = {}
        status = "failed"
        try:
            with measure(timings, "neon_warmup"), self.pool.connection(timeout=5):
                pass
            status = "ready"
        finally:
            print(f"[Cookr timing] neon_warmup={timings['neon_warmup']:.0f}ms | status={status}", flush=True)

    @contextmanager
    def thread(self, owner, thread_id, request_id, *, timeout):
        timings = {}
        try:
            deadline = monotonic() + timeout
            with ExitStack() as stack:
                with measure(timings, "neon_pool_acquire"):
                    conn = stack.enter_context(self.pool.connection(timeout=min(timeout, 5)))
                stack.enter_context(conn.transaction())
                conn.execute("SELECT set_config('lock_timeout', '100ms', true)")
                def refresh():
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise deadline_error()
                    conn.execute("SELECT set_config('statement_timeout', %s, true)",
                                 (f"{max(1, int(remaining * 1000))}ms",))

                refresh()
                if thread_id is None:
                    made = conn.execute(
                        "INSERT INTO cookr_chat_threads(thread_id, owner, creation_request) VALUES (%s, %s, %s) "
                        "ON CONFLICT (owner, creation_request) DO NOTHING RETURNING thread_id",
                        (uuid4(), owner, request_id),
                    ).fetchone()
                    if made is None:
                        made = conn.execute(
                            "SELECT thread_id FROM cookr_chat_threads WHERE owner = %s AND creation_request = %s",
                            (owner, request_id),
                        ).fetchone()
                    thread_id = made["thread_id"]
                with measure(timings, "neon_lock_acquire"):
                    authorized = conn.execute(
                        "SELECT thread_id FROM cookr_chat_threads WHERE thread_id = %s AND owner = %s FOR UPDATE NOWAIT",
                        (thread_id, owner),
                    ).fetchone()
                if authorized is None:
                    raise forbidden_thread()

                def read(tid, rid):
                    return conn.execute(
                        "SELECT question_hash, response FROM cookr_chat_receipts WHERE thread_id = %s AND request_id = %s",
                        (tid, rid),
                    ).fetchone()

                def write(tid, rid, digest, value):
                    refresh()
                    conn.execute(
                        "INSERT INTO cookr_chat_receipts(thread_id, request_id, question_hash, response) VALUES (%s, %s, %s, %s)",
                        (tid, rid, digest, Jsonb(value)),
                    )

                def write_scope_event(tid, rid, reasons, parts):
                    refresh()
                    conn.execute(
                        "INSERT INTO cookr_chat_scope_events (thread_id, request_id, reasons, flagged_parts) "
                        "VALUES (%s, %s, %s, %s)",
                        (tid, rid, list(reasons), Jsonb([part.model_dump(mode="json") for part in parts])),
                    )

                yield CommittedThread(
                    thread_id, history_graph(PostgresSaver(conn)), read, write, refresh, timings,
                    scope_event_write=write_scope_event,
                )
                refresh()
        except errors.LockNotAvailable:
            raise busy_thread() from None
        finally:
            summary = " | ".join(f"{name}={ms:.0f}ms" for name, ms in timings.items())
            print(f"[Cookr timing] request={request_id} | {summary}", flush=True)
