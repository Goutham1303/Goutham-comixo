"""Staging ASGI entry point. The Phase 6 evaluation entry point stays independent."""

import hashlib
import os
from contextlib import asynccontextmanager, contextmanager
from time import monotonic

from fastapi import FastAPI

from evals.validate import MANIFEST_PATH
from rag.agent.service import live_service
from rag.api.main import create_app
from rag.indexing.inputs import (
    ENV_PATH,
    INPUT_ROOT,
    IndexingError,
    load_index_input,
    load_settings,
    read_artifact,
    read_environment,
)
from rag.indexing.providers import PROVIDER_GUARD
from rag.ingestion.chunk import fingerprint


def require_staging():
    values = read_environment(ENV_PATH)
    if (os.getenv("APP_ENV"), values.get("APP_ENV"), values.get("QDRANT_COLLECTION"),
        values.get("LANGFUSE_TRACING_ENVIRONMENT")) != ("dev", "dev", "dev_docs", "dev"):
        raise IndexingError("Staging requires explicit dev settings. Production identity is unavailable.")
    return values


def verify_artifacts(root=INPUT_ROOT, manifest=MANIFEST_PATH):
    contract = load_settings(ENV_PATH, live=False).contract
    plan = load_index_input(root, manifest, contract)
    run = root.resolve() / "runs" / plan.run_id
    coverage_digest = run / "coverage.sha256"
    coverage_sha = (coverage_digest.read_text(encoding="ascii").strip() if coverage_digest.exists()
                    else hashlib.sha256(read_artifact(run, "development_coverage.json")).hexdigest())
    if fingerprint({"chunks.jsonl": plan.chunks_sha256, "development_coverage.json": coverage_sha,
                    "ingestion_report.json": hashlib.sha256(read_artifact(run, "ingestion_report.json")).hexdigest()
                    }) != plan.run_id:
        raise IndexingError("Immutable ingestion run digest mismatch.")
    if (plan.run_id, plan.collection, plan.corpus["sha256"]) != (
        os.getenv("COOKR_RUN_ID"), os.getenv("COOKR_COLLECTION"), os.getenv("COOKR_CORPUS_SHA256")
    ):
        raise IndexingError("Mounted ingestion run, corpus or collection differs from the release configuration.")
    return plan


@contextmanager
def staging_service():
    with live_service() as service:
        try:
            with service.threads.pool.connection(timeout=5) as conn, conn.transaction():
                conn.execute("SET LOCAL statement_timeout = '5s'")
                for table in ("cookr_chat_threads", "cookr_chat_receipts", "checkpoints", "checkpoint_blobs",
                              "checkpoint_writes"):
                    if conn.execute("SELECT to_regclass(%s) IS NULL AS missing", (table,)).fetchone()["missing"]:
                        raise IndexingError("missing table")
        except Exception:  # noqa: BLE001 - never emit a database connection string
            raise IndexingError("Staging checkpoint schema is unavailable. Check the migration Job.") from None
        yield service


def deployment(service_factory=staging_service, verify=verify_artifacts):
    @asynccontextmanager
    async def lifespan(app):
        require_staging()
        bearer = os.environ.get("COOKR_DEV_AUTH_TOKEN", "")
        if not (bearer.isascii() and bearer.isalnum() and len(bearer) >= 32):
            raise IndexingError("Missing or invalid staging bearer.")
        plan = verify()
        deadline = monotonic() + 90

        def guard():
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise IndexingError("Staging index verification timed out.")
            return min(remaining, 12)

        token = PROVIDER_GUARD.set(guard)
        try:
            with service_factory() as service:
                if service.collection != plan.collection:
                    raise IndexingError("Service pinned an unexpected collection.")
                guard()
                app.mount("/", create_app(service))
                app.state.ready = True
                PROVIDER_GUARD.reset(token)
                token = None
                try:
                    yield
                finally:
                    app.state.ready = False
        finally:
            if token is not None:
                PROVIDER_GUARD.reset(token)

    app = FastAPI(lifespan=lifespan)
    app.state.ready = False

    @app.get("/health/ready")
    def readiness():
        from fastapi.responses import JSONResponse

        return JSONResponse({"ready": app.state.ready}, status_code=200 if app.state.ready else 503)

    return app


app = deployment()
