import hashlib
import json
import math
from dataclasses import replace
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from qdrant_client import models

from rag.indexing.inputs import (
    ALIAS,
    APP_ENV_KEYS,
    IndexContract,
    IndexingError,
    load_plan,
    load_settings,
    point_id,
)
from rag.indexing.publish import publish_index


@pytest.fixture
def ingestion_run(tmp_path):
    root = tmp_path / "processed"
    run = root / "runs" / ("1" * 64)
    run.mkdir(parents=True)
    pointer = root / "current.json"
    pointer.write_text(json.dumps({"run": f"runs/{run.name}"}), encoding="utf-8")
    manifest = tmp_path / "corpus.json"
    corpus = {
        "schema_version": 1, "doc_id": "fixture", "filename": "fixture.pdf", "sha256": "2" * 64,
        "page_count": 2,
    }
    manifest.write_text(json.dumps(corpus), encoding="utf-8")
    report = {"source": corpus, "pages_read": [1, 2], "chunk_count": 2, "pipeline_fingerprint": "3" * 64}
    (run / "ingestion_report.json").write_text(json.dumps(report), encoding="utf-8")
    rows, cases = [], []
    for page, (case, excerpt) in enumerate((("cookr-010", "Synthetic meal policy"), ("cookr-006", "Synthetic place")), 1):
        rows.append({
            "chunk_id": f"{page + 3:x}" * 64, "doc_id": "fixture", "source_filename": "fixture.pdf",
            "pdf_sha256": corpus["sha256"], "pipeline_fingerprint": report["pipeline_fingerprint"],
            "page": page, "page_position": 1, "source_start": 0, "source_end": len(excerpt),
            "heading_path": ["Synthetic heading"], "source_text": excerpt,
            "chunk_text": f"Synthetic heading\n\n{excerpt}", "token_count": 7,
        })
        cases.append({
            "id": case, "split": "dev",
            "evidence": [{"doc_id": "fixture", "page": page, "excerpt": excerpt, "heading": "Synthetic heading"}],
        })
    chunks = run / "chunks.jsonl"
    chunks.write_bytes("".join(json.dumps(row) + "\n" for row in rows).encode())
    dataset = tmp_path / "golden.jsonl"
    dataset.write_bytes("".join(json.dumps(case) + "\n" for case in cases).encode())
    return root, manifest, dataset, run, rows


@pytest.fixture
def plan(ingestion_run):
    return load_plan(*ingestion_run[:3], IndexContract())


def report_for(plan):
    return {
        "gemini_embedding_calls": {plan.contract.document_task: 0, plan.contract.query_task: 0},
        "points_in_completed_upsert_batches": 0,
        "smoke_checks": {},
    }


class FakeGemini:
    def __init__(self, dimensions):
        self.dimensions = dimensions
        self.models = self
        self.calls = []
        self.bad_response = None

    def embed_content(self, *, model, contents, config):
        assert model == "gemini-embedding-001"
        assert config.output_dimensionality == self.dimensions
        self.calls.append((config.task_type, contents))
        vectors = [[float(index), 4.0] + [0.0] * (self.dimensions - 2) for index in range(1, len(contents) + 1)]
        if self.bad_response is not None:
            vectors = self.bad_response
        return SimpleNamespace(embeddings=[SimpleNamespace(values=values) for values in vectors])


class FakeQdrant:
    def __init__(self, plan):
        self.plan = plan
        self.aliases = {ALIAS: "previous-dev-version"}
        self.collections = {"previous-dev-version": SimpleNamespace(points={"previous": "preserved"})}
        self.upserts = 0
        self.alias_updates = []
        self.queries = []
        self.partial_failure = False
        self.sparse_failure = False
        self.concurrent_publication = False

    def get_aliases(self):
        return SimpleNamespace(aliases=[
            SimpleNamespace(alias_name=alias, collection_name=collection)
            for alias, collection in self.aliases.items()
        ])

    def get_collections(self):
        return SimpleNamespace(collections=[SimpleNamespace(name=name) for name in self.collections])

    def create_collection(self, name, *, vectors_config, sparse_vectors_config, metadata):
        assert name == self.plan.collection and name not in self.collections
        self.collections[name] = SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(vectors=vectors_config, sparse_vectors=sparse_vectors_config),
                metadata=metadata.copy(),
            ),
            points={},
        )
        return True

    def get_collection(self, name):
        return self.collections[name]

    def count(self, name, *, exact):
        assert exact
        return SimpleNamespace(count=len(self.collections[name].points))

    def scroll(self, name, *, offset, limit, with_payload, with_vectors, consistency):
        assert with_payload and with_vectors and consistency == models.ReadConsistencyType.ALL
        ordered = sorted(self.collections[name].points)
        index = ordered.index(offset) if offset else 0
        page = ordered[index:index + limit]
        next_key = ordered[index + limit] if index + limit < len(ordered) else None
        return [self.collections[name].points[key] for key in page], next_key

    def upsert(self, name, *, points, wait, update_mode):
        assert name == self.plan.collection
        assert wait and update_mode == models.UpdateMode.INSERT_ONLY
        self.upserts += 1
        for point in points:
            dense = point.vector[self.plan.contract.dense_vector]
            sparse = point.vector[self.plan.contract.sparse_vector]
            assert math.hypot(*dense) == pytest.approx(1)
            assert isinstance(sparse, models.Document) and sparse.model == "qdrant/bm25"
            assert sparse.text == point.payload["chunk_text"]
            stored = models.Record(id=point.id, payload=point.payload, vector={
                self.plan.contract.dense_vector: dense,
                self.plan.contract.sparse_vector: models.SparseVector(indices=[10], values=[1.0]),
            })
            self.collections[name].points.setdefault(point.id, stored)
            if self.partial_failure:
                raise httpx.ConnectError("synthetic private URL and authorization header")
        return SimpleNamespace(status=models.UpdateStatus.COMPLETED)

    def query_points(self, name, *, query, using, limit, with_payload, consistency):
        assert name == self.plan.collection and limit == 5 and consistency == models.ReadConsistencyType.ALL
        self.queries.append(using)
        dense = using == self.plan.contract.dense_vector
        if dense:
            assert isinstance(query, list) and math.hypot(*query) == pytest.approx(1)
        else:
            assert isinstance(query, models.Document) and query.model == "qdrant/bm25"
            if self.sparse_failure:
                return SimpleNamespace(points=[])
            if self.concurrent_publication:
                self.aliases[ALIAS] = "concurrently-published"
        index = 0 if dense else 1
        rows = self.collections[name].points
        hit = rows[point_id(self.plan.chunks[index]["chunk_id"])]
        wrong = rows[point_id(self.plan.chunks[1 - index]["chunk_id"])]
        assert set(with_payload).issubset(hit.payload)
        return SimpleNamespace(points=[wrong, hit] if dense else [hit])

    def update_collection(self, name, *, metadata):
        self.collections[name].config.metadata.update(metadata)
        return True

    def update_collection_aliases(self, operations):
        self.alias_updates.append(operations)
        for operation in operations:
            if isinstance(operation, models.DeleteAliasOperation):
                del self.aliases[operation.delete_alias.alias_name]
            else:
                alias = operation.create_alias
                self.aliases[alias.alias_name] = alias.collection_name
        return True


def test_plan_pins_exact_bytes_and_contract(ingestion_run, plan):
    root, manifest, dataset, run, _ = ingestion_run
    data = (run / "chunks.jsonl").read_bytes()
    assert plan.chunks_sha256 == hashlib.sha256(data).hexdigest()
    assert plan.run_id == run.name and len(plan.chunks) == 2
    changed = load_plan(root, manifest, dataset, replace(plan.contract, dense_vector="replacement"))
    assert plan.collection != changed.collection
    (run / "chunks.jsonl").write_bytes(data + b"\n")
    assert load_plan(root, manifest, dataset, plan.contract).collection != plan.collection


@pytest.mark.parametrize(("field", "value", "diagnostic"), [
    ("pdf_sha256", "9" * 64, "mixed corpus version"),
    ("pipeline_fingerprint", "9" * 64, "mixed corpus version"),
    ("source_end", 0, "invalid source offsets"),
    ("page", 0, "invalid physical page"),
    ("chunk_text", "", "source and rendered chunk text"),
    ("chunk_id", "4" * 64, "duplicate chunk ID"),
])
def test_invalid_ingestion_records_fail_before_cloud(ingestion_run, field, value, diagnostic):
    root, manifest, dataset, run, rows = ingestion_run
    rows[1][field] = value
    (run / "chunks.jsonl").write_bytes("".join(json.dumps(row) + "\n" for row in rows).encode())
    with pytest.raises(IndexingError, match=diagnostic):
        load_plan(root, manifest, dataset, IndexContract())


def test_invalid_pointer_and_stable_point_id(ingestion_run, plan):
    root, manifest, dataset, _, _ = ingestion_run
    (root / "current.json").write_text('{"run":"runs/../../private"}', encoding="utf-8")
    with pytest.raises(IndexingError, match="immutable run"):
        load_plan(root, manifest, dataset, plan.contract)
    ids = [point_id(row["chunk_id"]) for row in plan.chunks]
    assert ids == [point_id(row["chunk_id"]) for row in plan.chunks]
    assert len(set(ids)) == 2 and all(UUID(value).version == 5 for value in ids)


def test_settings_never_accept_production_targets(tmp_path, monkeypatch):
    for name in APP_ENV_KEYS:
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / "synthetic.env"
    env.write_text("APP_ENV=dev\nQDRANT_COLLECTION=prod_docs\n", encoding="utf-8")
    with pytest.raises(IndexingError, match="requires APP_ENV=dev"):
        load_settings(env, live=True)
    env.write_text(
        "GEMINI_API_KEY=synthetic-one\nQDRANT_API_KEY=synthetic-two\n"
        "QDRANT_URL=https://synthetic.cloud.qdrant.io/?secret=synthetic-three\n",
        encoding="utf-8",
    )
    with pytest.raises(IndexingError, match="must be a managed Qdrant Cloud HTTPS") as error:
        load_settings(env, live=True)
    assert "synthetic" not in str(error.value)


@pytest.mark.parametrize("invalid", [
    [],
    [[1.0]],
    [[0.0] * 768, [1.0] * 768],
    [[1.0] * 768, [math.inf] * 768],
    [[1.0] * 768, [1.0]],
])
def test_bad_embeddings_never_upsert_or_publish(plan, invalid):
    db, gemini = FakeQdrant(plan), FakeGemini(plan.contract.dimensions)
    gemini.bad_response = invalid
    with pytest.raises(IndexingError, match="Gemini document batch 1"):
        publish_index(plan, db, gemini, report_for(plan), 0)
    assert db.upserts == 0 and db.alias_updates == []
    assert db.aliases[ALIAS] == "previous-dev-version"


def test_partial_upsert_resumes_and_active_rerun_does_not_embed(plan):
    db, gemini = FakeQdrant(plan), FakeGemini(plan.contract.dimensions)
    db.partial_failure = True
    with pytest.raises(IndexingError, match="Qdrant BM25 upsert batch 1.*network connection failed") as err:
        publish_index(plan, db, gemini, report_for(plan), 0)
    assert "private URL" not in str(err.value) and "authorization" not in str(err.value)
    assert db.aliases[ALIAS] == "previous-dev-version" and db.alias_updates == []
    points = db.collections[plan.collection].points
    first = points[point_id(plan.chunks[0]["chunk_id"])]
    assert len(points) == 1

    db.partial_failure = False
    report = report_for(plan)
    publish_index(plan, db, gemini, report, 0)
    assert points[first.id] is first
    assert report["initial_candidate_point_count"] == 1
    assert report["points_in_completed_upsert_batches"] == 1
    assert report["status"] == "published" and report["verified_point_count"] == 2
    assert db.aliases[ALIAS] == plan.collection and len(db.alias_updates) == 1
    assert {kind: outcome["rank"] for kind, outcome in report["smoke_checks"].items()} == {"dense": 2, "sparse": 1}
    assert db.collections["previous-dev-version"].points == {"previous": "preserved"}
    assert gemini.calls[-2] == (plan.contract.document_task, [plan.chunks[1]["chunk_text"]])
    assert gemini.calls[-1][0] == plan.contract.query_task

    calls, writes, queries = len(gemini.calls), db.upserts, db.queries.copy()
    rerun = report_for(plan)
    publish_index(plan, db, gemini, rerun, 0)
    assert rerun["status"] == "already_active" and rerun["verified_point_count"] == 2
    assert rerun["gemini_embedding_calls"] == {plan.contract.document_task: 0, plan.contract.query_task: 0}
    assert len(gemini.calls) == calls and db.upserts == writes and db.queries == queries

    points[str(UUID(int=0))] = points.pop(first.id).model_copy(update={"id": str(UUID(int=0))})
    with pytest.raises(IndexingError, match="unexpected or duplicate point ID"):
        publish_index(plan, db, gemini, report_for(plan), 0)


def test_failed_smoke_and_concurrent_alias_change_leave_existing_alias(plan):
    db, gemini = FakeQdrant(plan), FakeGemini(plan.contract.dimensions)
    db.sparse_failure = True
    report = report_for(plan)
    with pytest.raises(IndexingError, match="candidate development smoke checks failed"):
        publish_index(plan, db, gemini, report, 0)
    assert report["smoke_checks"]["dense"]["status"] == "passed"
    assert report["smoke_checks"]["sparse"]["status"] == "failed"
    assert db.aliases[ALIAS] == "previous-dev-version" and db.alias_updates == []

    db.sparse_failure = False
    db.concurrent_publication = True
    with pytest.raises(IndexingError, match="state changed"):
        publish_index(plan, db, gemini, report_for(plan), 0)
    assert db.aliases[ALIAS] == "concurrently-published" and db.alias_updates == []


def test_physical_dev_docs_conflict_stops_before_writes(plan):
    db, gemini = FakeQdrant(plan), FakeGemini(plan.contract.dimensions)
    physical = SimpleNamespace(points={"existing": "preserved"})
    db.collections[ALIAS] = physical
    with pytest.raises(IndexingError, match="dev_docs is a physical collection"):
        publish_index(plan, db, gemini, report_for(plan), 0)
    assert db.collections[ALIAS] is physical
    assert plan.collection not in db.collections and db.alias_updates == [] and gemini.calls == []


def test_deployment_checks_environment_and_immutable_run(ingestion_run, monkeypatch):
    from deploy import export_artifact, runtime
    from deploy.fixture_smoke import smoke
    from rag.ingestion.__main__ import publish

    root, manifest, _, run, _ = ingestion_run
    settings = manifest.parent / "settings"
    settings.write_text("APP_ENV=dev\nQDRANT_COLLECTION=dev_docs\nLANGFUSE_TRACING_ENVIRONMENT=dev\n")
    monkeypatch.setattr(runtime, "ENV_PATH", settings)
    monkeypatch.setenv("APP_ENV", "prod")
    with pytest.raises(IndexingError, match="Staging requires"):
        runtime.require_staging()
    monkeypatch.setenv("APP_ENV", "dev")
    monkeypatch.delenv("TRACE_CONTENT", raising=False)
    runtime.require_staging()
    settings.write_text("APP_ENV=prod\nQDRANT_COLLECTION=dev_docs\nLANGFUSE_TRACING_ENVIRONMENT=dev\n")
    with pytest.raises(IndexingError, match="Staging requires"):
        runtime.require_staging()
    settings.write_text("APP_ENV=dev\nQDRANT_COLLECTION=dev_docs\nLANGFUSE_TRACING_ENVIRONMENT=dev\n")
    monkeypatch.setenv("TRACE_CONTENT", "true")
    with pytest.raises(IndexingError, match="metadata-only"):
        runtime.require_staging()
    monkeypatch.setenv("TRACE_CONTENT", "false")
    data = {p.name: p.read_bytes() for p in run.iterdir()}
    data["development_coverage.json"] = b"{}"
    published = publish(root, data)
    plan = load_plan(root, manifest, ingestion_run[2], IndexContract())
    monkeypatch.setenv("COOKR_RUN_ID", published.name)
    monkeypatch.setenv("COOKR_COLLECTION", plan.collection)
    monkeypatch.setenv("COOKR_CORPUS_SHA256", plan.corpus["sha256"])
    assert runtime.verify_artifacts(root, manifest).collection == plan.collection
    monkeypatch.setattr(export_artifact, "verify_artifacts", lambda path: runtime.verify_artifacts(path, manifest))
    bundle = export_artifact.export(root, manifest.parent / "release")
    assert export_artifact.export(root, manifest.parent / "release") == bundle
    assert len(smoke(bundle, manifest)) == 10
    (published / "ingestion_report.json").write_bytes(data["ingestion_report.json"] + b" ")
    with pytest.raises(IndexingError, match="digest mismatch"):
        runtime.verify_artifacts(root, manifest)
