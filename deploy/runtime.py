"""Serve the pinned Cookr API in development staging."""

import hashlib
import os
from contextlib import ExitStack, asynccontextmanager, contextmanager
from time import monotonic

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from evals.validate import MANIFEST_PATH
from rag.agent.errors import ChatError
from rag.agent.service import live_service, suppress_provider_logs
from rag.api.logging_config import configure_app_logging
from rag.api.main import create_app
from rag.api.public_errors import PublicErrorMiddleware, public_error_response
from rag.indexing.inputs import (
    ALIAS,
    ENV_PATH,
    HASH,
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
    file_values = read_environment(ENV_PATH, process_overrides=False)
    values = read_environment(ENV_PATH)
    expected = {"APP_ENV": "dev", "QDRANT_COLLECTION": ALIAS, "LANGFUSE_TRACING_ENVIRONMENT": "dev"}
    if os.getenv("APP_ENV") != "dev" or any(
        file_values.get(name) != value or values.get(name) != value for name, value in expected.items()
    ):
        raise IndexingError("Staging requires explicit dev settings in the mounted file and process.")
    if (values.get("TRACE_CONTENT") or "").strip().lower() == "true":
        raise IndexingError("Staging requires metadata-only traces. Set TRACE_CONTENT=false.")
    return values


def verify_release_plan(plan, root):
    try:
        run = root.resolve(strict=True) / "runs" / plan.run_id
        coverage_sidecar = run / "coverage.sha256"
        source_coverage = run / "development_coverage.json"
        coverage_sha = (
            hashlib.sha256(read_artifact(run, source_coverage.name)).hexdigest()
            if source_coverage.exists()
            else read_artifact(run, coverage_sidecar.name).decode("ascii").strip()
        )
        report_sha = hashlib.sha256(read_artifact(run, "ingestion_report.json")).hexdigest()
    except (OSError, UnicodeError):
        raise IndexingError("Staging artifact metadata is missing or unreadable.") from None
    if not HASH.fullmatch(coverage_sha) or fingerprint({
        "chunks.jsonl": plan.chunks_sha256,
        "development_coverage.json": coverage_sha,
        "ingestion_report.json": report_sha,
    }) != plan.run_id:
        raise IndexingError("Immutable ingestion run digest mismatch.")
    expected = tuple(os.getenv(name) for name in ("COOKR_RUN_ID", "COOKR_COLLECTION", "COOKR_CORPUS_SHA256"))
    if (plan.run_id, plan.collection, plan.corpus["sha256"]) != expected:
        raise IndexingError("Mounted ingestion run, corpus or collection differs from the release configuration.")
    return plan


def verify_artifacts(root=INPUT_ROOT, manifest=MANIFEST_PATH):
    contract = load_settings(ENV_PATH, live=False).contract
    return verify_release_plan(load_index_input(root, manifest, contract), root)


def verify_checkpoint_schema(service, *, include_widget=False):
    try:
        with service.threads.pool.connection(timeout=5) as conn, conn.transaction():
            conn.execute("SET LOCAL statement_timeout = '5s'")
            for table in ("cookr_chat_threads", "cookr_chat_receipts", "cookr_chat_scope_events",
                          "checkpoints", "checkpoint_blobs", "checkpoint_writes"):
                if conn.execute("SELECT to_regclass(%s) IS NULL AS missing", (table,)).fetchone()["missing"]:
                    raise IndexingError("missing table")
            if include_widget:
                conn.execute("SELECT site_key, index_fingerprint, frame_origins FROM cookr_widget_sites LIMIT 0")
                conn.execute("SELECT flagged_parts FROM cookr_chat_scope_events LIMIT 0")
    except Exception:  # noqa: BLE001 - never emit database connection details
        raise IndexingError("Checkpoint or widget registry schema is unavailable. Run the database setup.") from None


@contextmanager
def staging_service():
    with live_service() as service:
        verify_checkpoint_schema(service)
        yield service


def deployment(service_factory=staging_service, verify=verify_artifacts):
    @asynccontextmanager
    async def lifespan(app):
        configure_app_logging()
        suppress_provider_logs()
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

        with service_factory_with_budget(service_factory, guard) as service:
            if service.collection != plan.collection:
                raise IndexingError("Service pinned an unexpected collection.")
            app.state.chat_app = create_app(service=service)
            try:
                yield
            finally:
                app.state.chat_app = None

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(PublicErrorMiddleware)
    app.state.chat_app = None

    @app.get("/health/live")
    def liveness():
        return {"status": "ok"}

    @app.get("/health/ready")
    def readiness():
        ready = app.state.chat_app is not None
        return JSONResponse({"ready": ready}, status_code=200 if ready else 503)

    async def chat_routes(scope, receive, send):
        chat_app = app.state.chat_app
        if chat_app is None:
            response = public_error_response(
                Request(scope, receive=receive), ChatError("staging_unavailable", 503, "")
            )
            await response(scope, receive, send)
        else:
            await chat_app(scope, receive, send)

    app.mount("/", chat_routes)
    return app


@contextmanager
def service_factory_with_budget(service_factory, guard):
    with ExitStack() as stack:
        token = PROVIDER_GUARD.set(guard)
        try:
            service = stack.enter_context(service_factory())
            guard()
        except IndexingError:
            raise
        except Exception:  # noqa: BLE001 - setup errors can contain provider credentials
            raise IndexingError("Staging service initialization failed. Check provider and checkpoint settings.") from None
        finally:
            PROVIDER_GUARD.reset(token)
        yield service


app = deployment()
