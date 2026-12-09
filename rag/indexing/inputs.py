"""Validate a single immutable ingestion run and build its index contract."""

import hashlib
import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field, replace
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid5

from dotenv import dotenv_values

from evals.metrics import evidence_id
from evals.validate import CORPUS_DIR, normalize_whitespace, read_cases, read_manifest
from rag.ingestion.chunk import fingerprint

INPUT_ROOT = CORPUS_DIR.parent / "processed" / "cookr"
ENV_PATH = CORPUS_DIR.parents[1] / ".env"
# Process settings can override a local file without copying unrelated host secrets.
APP_ENV_KEYS = """
    APP_ENV CHAT_PROVIDER CHAT_DEADLINE_SECONDS CHAT_PROVIDER_TIMEOUT_SECONDS
    GRAPH_RECURSION_LIMIT PROVIDER_MAX_RETRIES REQUEST_TIMEOUT_SECONDS
    GEMINI_API_KEY GEMINI_GENERATION_MODEL GEMINI_GRADING_MODEL GEMINI_EMBEDDING_MODEL EMBEDDING_DIMENSIONS
    OPENAI_API_KEY OPENAI_CHAT_MODEL ANTHROPIC_API_KEY ANTHROPIC_CHAT_MODEL
    OPENROUTER_API_KEY OPENROUTER_CHAT_MODEL
    QDRANT_URL QDRANT_API_KEY QDRANT_COLLECTION QDRANT_DENSE_VECTOR QDRANT_SPARSE_VECTOR QDRANT_BM25_MODEL
    DENSE_PREFETCH_K SPARSE_PREFETCH_K RERANK_CANDIDATES CONTEXT_TOP_K VOYAGE_API_KEY VOYAGE_RERANK_MODEL
    DATABASE_URL DATABASE_DIRECT_URL LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_BASE_URL
    LANGFUSE_TRACING_ENVIRONMENT TRACE_CONTENT
    COOKR_STUDIO_COMPANIES COOKR_STUDIO_COMBINED_ANSWER COOKR_STUDIO_SKIP_PARTIAL_REWRITE
    COOKR_STUDIO_WARM_NEON COOKR_STUDIO_SECONDARY_MODEL
""".split()
ALIAS = "dev_docs"
EMBEDDING_MODEL = "gemini-embedding-001"
SPARSE_MODEL = "qdrant/bm25"
DIMENSIONS = 768
DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"
TOP_K = 5
SMOKE_QUERIES = (
    ("dense", "cookr-010", "Can I choose what meals I get and change which days they come?"),
    ("sparse", "cookr-006", "Ambattur-01 Ambattur-02"),
)
HASH = re.compile(r"[0-9a-f]{64}")
VECTOR_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,62}")
PAYLOAD_FIELDS = (
    "chunk_id", "doc_id", "source_filename", "pdf_sha256", "pipeline_fingerprint",
    "page", "page_position", "source_start", "source_end", "heading_path", "source_text",
    "chunk_text", "token_count",
)


class IndexingError(Exception):
    """An indexing diagnostic safe to print."""


@dataclass(frozen=True)
class IndexContract:
    dense_vector: str = "dense"
    sparse_vector: str = "bm25"
    embedding_model: str = EMBEDDING_MODEL
    dimensions: int = DIMENSIONS
    document_task: str = DOCUMENT_TASK
    query_task: str = QUERY_TASK
    normalization: str = "l2"
    dense_distance: str = "Cosine"
    sparse_model: str = SPARSE_MODEL
    sparse_modifier: str = "idf"
    vector_input: str = "chunk_text"
    payload_schema_version: int = 1
    point_id_policy: str = "uuid5-cookr-chunk-v1"


@dataclass(frozen=True)
class Settings:
    contract: IndexContract
    timeout: int
    retries: int
    gemini_key: str | None = field(repr=False)
    qdrant_url: str | None = field(repr=False)
    qdrant_key: str | None = field(repr=False)


def read_environment(path, *, process_overrides=True):
    logging.getLogger("dotenv.main").disabled = True
    try:
        with path.open(encoding="utf-8-sig") as stream:
            values = dotenv_values(stream=stream, interpolate=False)
    except FileNotFoundError:
        values = {}
    except (OSError, UnicodeError, ValueError):
        raise IndexingError("could not read the local .env") from None
    if process_overrides:
        values.update({name: os.environ[name] for name in APP_ENV_KEYS if name in os.environ})
    return values


def load_settings(path, *, live):
    return settings_from_environment(read_environment(path), live=live)


def settings_from_environment(values, *, live):
    if values.get("APP_ENV", "dev") != "dev" or values.get("QDRANT_COLLECTION", ALIAS) != ALIAS:
        raise IndexingError("development indexing requires APP_ENV=dev and QDRANT_COLLECTION=dev_docs")
    if (
        values.get("GEMINI_EMBEDDING_MODEL", EMBEDDING_MODEL) != EMBEDDING_MODEL
        or values.get("EMBEDDING_DIMENSIONS", str(DIMENSIONS)) != str(DIMENSIONS)
        or values.get("QDRANT_BM25_MODEL", SPARSE_MODEL) != SPARSE_MODEL
    ):
        raise IndexingError("the development contract requires gemini-embedding-001, 768 dimensions and qdrant/bm25")
    dense = values.get("QDRANT_DENSE_VECTOR", "dense") or ""
    sparse = values.get("QDRANT_SPARSE_VECTOR", "bm25") or ""
    if dense == sparse or not all(VECTOR_NAME.fullmatch(name) for name in (dense, sparse)):
        raise IndexingError("configure two distinct Qdrant vector names containing letters, digits, '_' or '-'")
    try:
        timeout = int(values.get("REQUEST_TIMEOUT_SECONDS", "30") or "")
        retries = int(values.get("PROVIDER_MAX_RETRIES", "1") or "")
        if not (1 <= timeout <= 120 and 0 <= retries <= 3):
            raise ValueError
    except ValueError:
        raise IndexingError("REQUEST_TIMEOUT_SECONDS must be 1–120 and PROVIDER_MAX_RETRIES must be 0–3") from None

    secrets = [values.get(name) for name in ("GEMINI_API_KEY", "QDRANT_URL", "QDRANT_API_KEY")]
    if live:
        names = ("GEMINI_API_KEY", "QDRANT_URL", "QDRANT_API_KEY")
        missing = [name for name, value in zip(names, secrets, strict=True) if not value or not value.strip()]
        if missing:
            raise IndexingError("missing settings: " + ", ".join(missing))
        try:
            url = urlsplit(secrets[1])
            if (
                url.scheme != "https" or not (url.hostname or "").endswith(".cloud.qdrant.io")
                or url.username is not None or url.path not in ("", "/") or url.query or url.fragment
                or url.port not in (None, 443, 6333)
            ):
                raise ValueError
        except ValueError:
            raise IndexingError("QDRANT_URL must be a managed Qdrant Cloud HTTPS cluster URL") from None
    return Settings(IndexContract(dense, sparse), timeout, retries, *secrets)


@dataclass(frozen=True)
class SmokeCheck:
    kind: str
    case_id: str
    query: str
    expected: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class IndexPlan:
    run_id: str
    corpus: dict
    chunks_sha256: str
    contract: IndexContract
    index_fingerprint: str
    chunks: tuple[dict, ...]
    smoke_checks: tuple[SmokeCheck, ...]

    @property
    def collection(self):
        return f"{ALIAS}_v_{self.index_fingerprint}"

    def describe(self):
        return {
            "ingestion_run_id": self.run_id,
            "corpus_sha256": self.corpus["sha256"],
            "chunks_sha256": self.chunks_sha256,
            "index_fingerprint": self.index_fingerprint,
            "alias": ALIAS,
            "collection": self.collection,
            "chunk_count": len(self.chunks),
            "contract": asdict(self.contract),
        }


def point_id(chunk_id):
    return str(uuid5(NAMESPACE_URL, f"https://cookr.in/rag/chunks/{chunk_id}"))


def resolve_run(root):
    root = root.resolve(strict=True)
    pointer = json.loads((root / "current.json").read_bytes())
    relative = pointer.get("run") if isinstance(pointer, dict) else None
    if not isinstance(relative, str) or not re.fullmatch(r"runs/[0-9a-f]{64}", relative):
        raise IndexingError("current.json must identify one immutable run under runs/")
    run = (root / relative).resolve(strict=True)
    if run.parent != root / "runs" or run.name != relative.removeprefix("runs/") or not run.is_dir():
        raise IndexingError("current.json resolves outside the intended immutable run")
    return run


def read_artifact(run, name):
    artifact = (run / name).resolve(strict=True)
    if artifact.parent != run or artifact.name != name or not artifact.is_file():
        raise IndexingError(f"{name} must be a file inside the selected immutable run")
    return artifact.read_bytes()


def check_chunks(data, report, corpus):
    if not isinstance(report, dict) or report.get("source") != corpus:
        raise IndexingError("ingestion report corpus identity, checksum or page count differs from the manifest")
    pipeline = report.get("pipeline_fingerprint")
    if not isinstance(pipeline, str) or not HASH.fullmatch(pipeline):
        raise IndexingError("ingestion report has an invalid pipeline fingerprint")
    common = {
        "doc_id": corpus["doc_id"], "source_filename": corpus["filename"],
        "pdf_sha256": corpus["sha256"], "pipeline_fingerprint": pipeline,
    }
    chunks, seen = [], set()
    page, position, end = 0, 0, 0
    for line_number, line in enumerate(data.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        label = f"chunks.jsonl line {line_number}"
        if not isinstance(row, dict) or not all(name in row for name in PAYLOAD_FIELDS):
            raise IndexingError(f"{label}: missing required payload fields")
        if any(row[name] != expected for name, expected in common.items()):
            raise IndexingError(f"{label}: mixed corpus version or pipeline fingerprint")
        chunk_id = row["chunk_id"]
        if not isinstance(chunk_id, str) or not HASH.fullmatch(chunk_id) or chunk_id in seen:
            raise IndexingError(f"{label}: invalid or duplicate chunk ID")
        if any(type(row[name]) is not int for name in ("page", "page_position", "source_start", "source_end", "token_count")):
            raise IndexingError(f"{label}: invalid page, offset or token types")
        if row["page"] == page + 1:
            page, position, end = row["page"], 0, 0
        if not 1 <= page <= corpus["page_count"] or row["page"] != page or row["page_position"] != position + 1:
            raise IndexingError(f"{label}: invalid physical page or page position")
        if any(not isinstance(row[name], str) or not row[name].strip() for name in ("source_text", "chunk_text")):
            raise IndexingError(f"{label}: source and rendered chunk text are required")
        if (
            row["source_start"] != end or row["source_end"] != end + len(row["source_text"])
            or row["token_count"] < 1 or not isinstance(row["heading_path"], list)
            or not all(isinstance(title, str) and title.strip() for title in row["heading_path"])
        ):
            raise IndexingError(f"{label}: invalid source offsets, token count or heading path")
        position, end = row["page_position"], row["source_end"]
        seen.add(chunk_id)
        chunks.append({name: row[name] for name in PAYLOAD_FIELDS})
    if not chunks or type(report.get("chunk_count")) is not int or report["chunk_count"] != len(chunks):
        raise IndexingError("chunk count differs from the ingestion report")
    if page != corpus["page_count"] or report.get("pages_read") != list(range(1, page + 1)):
        raise IndexingError("physical page inventory differs from the ingestion report or manifest")
    return tuple(chunks)


def smoke_checks(dataset, chunks):
    rows, errors = read_cases(dataset)
    if errors:
        raise IndexingError("could not parse development smoke cases from golden.jsonl")
    dev = {case["id"]: case for _, case in rows if case["split"] == "dev"}
    cases = []
    for kind, case_id, query in SMOKE_QUERIES:
        expected = {}
        for span in dev.get(case_id, {}).get("evidence", []):
            quote = normalize_whitespace(span["excerpt"])
            for row in chunks:
                if (
                    quote and row["doc_id"] == span["doc_id"] and row["page"] == span["page"]
                    and quote in normalize_whitespace(row["source_text"])
                ):
                    expected.setdefault(point_id(row["chunk_id"]), []).append(evidence_id(span))
        if not expected:
            raise IndexingError(f"{kind} smoke case {case_id} needs a development evidence-bearing chunk")
        cases.append(SmokeCheck(kind, case_id, query, {key: tuple(ids) for key, ids in expected.items()}))
    return tuple(cases)


def load_index_input(root, manifest_path, contract):
    try:
        run = resolve_run(root)
        corpus = read_manifest(manifest_path)
        data = read_artifact(run, "chunks.jsonl")
        report = json.loads(read_artifact(run, "ingestion_report.json"))
        chunks = check_chunks(data, report, corpus)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise IndexingError(f"immutable ingestion input could not be read or parsed ({type(exc).__name__})") from None
    digest = hashlib.sha256(data).hexdigest()
    contract_id = fingerprint({"chunks_sha256": digest, "contract": asdict(contract)})
    return IndexPlan(run.name, corpus, digest, contract, contract_id, chunks, ())


def load_plan(root, manifest_path, dataset, contract):
    plan = load_index_input(root, manifest_path, contract)
    try:
        return replace(plan, smoke_checks=smoke_checks(dataset, plan.chunks))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise IndexingError(f"development smoke input could not be read or parsed ({type(exc).__name__})") from None
