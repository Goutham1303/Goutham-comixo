from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from psycopg.errors import LockNotAvailable

from cookr_studio import cloud_demo
from rag.agent.errors import ChatError
from rag.agent.gemini import Gemini
from rag.storage import chat


@pytest.mark.parametrize("mode", ["lazy", "warm", "failure"])
def test_studio_neon_warmup_lifespan(monkeypatch, capsys, mode):
    events = []
    monkeypatch.setenv("COOKR_STUDIO_WARM_NEON", "0" if mode == "lazy" else "1")
    monkeypatch.delenv("COOKR_STUDIO_SECONDARY_MODEL", raising=False)

    class Pool:
        conninfo = "host=fixture.neon.tech"

        @contextmanager
        def connection(self, *, timeout):
            assert timeout == 5
            events.append("pool_acquire")
            if mode == "failure":
                raise RuntimeError("PRIVATE_CONNECTION_DETAILS")
            yield object()
            events.append("pool_release")

    @contextmanager
    def factory(*, persistent):
        assert persistent
        events.append("service_open")
        try:
            yield SimpleNamespace(
                model=Gemini(None, "fixture", "fixture", 12, 0),
                threads=chat.PostgresThreads(Pool()),
                collection=cloud_demo.DEV_COLLECTION,
                tracer=object(),
            )
        finally:
            events.append("service_close")

    app = cloud_demo.create_app(factory)
    if mode == "failure":
        with pytest.raises(RuntimeError, match="Cookr Studio warm startup failed") as error, TestClient(
            app, base_url="http://localhost"
        ):
            pytest.fail("Studio became ready after its Neon warm-up failed.")
        assert "PRIVATE_CONNECTION_DETAILS" not in str(error.value)
        assert app.state.service is None
        assert events == ["service_open", "pool_acquire", "service_close"]
    else:
        with TestClient(app, base_url="http://localhost") as client:
            assert client.get("/").status_code == 200
            if mode == "warm":
                assert app.state.service is not None
                assert events == ["service_open", "pool_acquire", "pool_release"]
            else:
                assert app.state.service is None and not events
        if mode == "warm":
            assert events == ["service_open", "pool_acquire", "pool_release", "service_close"]
    output = capsys.readouterr().out
    if mode == "lazy":
        assert output == ""
    else:
        assert "[Cookr timing] neon_warmup=" in output and "[Cookr timing] studio_startup=" in output
        assert ("status=failed" if mode == "failure" else "status=ready") in output
        assert "PRIVATE_CONNECTION_DETAILS" not in output


@pytest.mark.parametrize("locked", [False, True])
def test_postgres_thread_times_pool_lock_and_history(monkeypatch, capsys, locked):
    clock = 0.0
    thread_id, request_id = uuid4(), uuid4()
    events = []

    class Connection:
        @contextmanager
        def transaction(self):
            events.append("transaction_enter")
            try:
                yield
            finally:
                events.append("transaction_exit")

        def execute(self, sql, args=None):
            nonlocal clock
            if "FOR UPDATE" in sql:
                clock += .021
                assert "NOWAIT" in sql and args == (thread_id, "owner")
                if locked:
                    raise LockNotAvailable()
            return SimpleNamespace(fetchone=lambda: {"thread_id": thread_id})

    class Pool:
        @contextmanager
        def connection(self, *, timeout):
            nonlocal clock
            clock += .034
            assert timeout == 5
            try:
                yield Connection()
            finally:
                events.append("pool_release")

    def get_state(config):
        nonlocal clock
        clock += .013
        return SimpleNamespace(values={"messages": [{"role": "user", "content": "fixture"}]})

    monkeypatch.setattr(chat, "monotonic", lambda: clock)
    monkeypatch.setattr(chat, "PostgresSaver", lambda conn: conn)
    monkeypatch.setattr(chat, "history_graph", lambda saver: SimpleNamespace(get_state=get_state))
    threads = chat.PostgresThreads(Pool())
    if locked:
        with pytest.raises(ChatError, match="Another request") as error, threads.thread(
            "owner", thread_id, request_id, timeout=6
        ):
            pytest.fail("Locked thread was opened.")
        assert error.value.code == "thread_busy"
    else:
        with threads.thread("owner", thread_id, request_id, timeout=6) as thread:
            assert thread.history()[0].role == "user"
    assert events == ["transaction_enter", "transaction_exit", "pool_release"]
    output = capsys.readouterr().out
    assert f"[Cookr timing] request={request_id} | neon_pool_acquire=34ms | neon_lock_acquire=21ms" in output
    assert ("neon_history_query=13ms" in output) is not locked
