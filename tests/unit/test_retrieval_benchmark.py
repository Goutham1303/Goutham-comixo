import json
import math
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from qdrant_client import models

from evals.benchmark import Benchmark, development_cases
from evals.metrics import evaluate, evidence_id
from evals.retrieval_scoring import EvidenceMapper, summarize
from rag.indexing.inputs import IndexContract, IndexingError, point_id
from rag.retrieval.search import (
    ReadOnlyQdrant,
    Retriever,
    SearchSettings,
    pin_development_index,
    rerank_indices,
)


def row(key, page, offset, text):
    return {
        "chunk_id": key, "doc_id": "fixture", "page": page, "source_filename": "fixture.pdf",
        "pdf_sha256": "a" * 64, "source_start": offset, "source_end": offset + len(text),
        "source_text": text, "chunk_text": f"Injected heading\n\n{text}", "heading_path": ["Fixture"],
    }


def answer_case(case_id, question, evidence):
    return {
        "id": case_id, "split": "dev", "intent_group": case_id, "tags": ["fixture"],
        "question": question, "expected_outcome": "answer", "expected_answer": "Answer fixture",
        "evidence": evidence,
    }


def test_cross_chunk_first_complete_rank_and_repeated_occurrence():
    left, right = "The library opens ", "early. "
    chunks = [
        row("left", 1, 0, left), row("right", 1, len(left), right),
        row("another", 1, len(left + right), "The library opens early."),
        row("wrong_page", 2, 0, "The library opens early."),
    ]
    span = {"doc_id": "fixture", "page": 1, "excerpt": "opens  early.", "heading": None}
    key = evidence_id(span)
    case = answer_case("case", "When does it open?", [span])
    mapper = EvidenceMapper(chunks)
    ranks, details = mapper.map_ranking([span], ["right", "wrong_page", "left", "another"])
    assert ranks == [[], [], [key], []]
    assert details[key] == {"page": 1, "rank": 3, "contributing_chunk_ids": ["left", "right"]}
    assert evaluate([case], {"case": ranks}, 2)["recall_at_k"] == 0
    stats = evaluate([case], {"case": ranks}, 3)
    assert stats["recall_at_k"] == 1 and stats["mrr_at_k"] == pytest.approx(1 / 3)
    assert mapper.map_ranking([span], ["another", "left"])[0] == [[key], []]
    injected = {**span, "excerpt": "Injected heading"}
    assert mapper.map_ranking([injected], ["left"])[0] == [[]]


@pytest.mark.parametrize("items", [
    [{"index": True, "relevance_score": 0.5}],
    [{"index": 4, "relevance_score": 0.5}],
    [{"index": 1, "relevance_score": math.nan}],
    [{"index": 1, "relevance_score": math.inf}],
    [{"index": 1, "relevance_score": 0.5}, {"index": 1, "relevance_score": 0.4}],
    [{"index": 0, "relevance_score": 0.4}, {"index": 1, "relevance_score": 0.5}],
])
def test_voyage_bad_indices_scores_and_order(items):
    with pytest.raises(IndexingError, match="Voyage rerank returned invalid"):
        rerank_indices(items, 3, len(items))


class FakeQdrant:
    def __init__(self, plan):
        self.plan = plan
        self.lookups = []

    def query_points(self, collection, **kwargs):
        assert collection == self.plan.collection
        self.lookups.append(kwargs)
        if isinstance(kwargs["query"], models.FusionQuery):
            assert [entry.limit for entry in kwargs["prefetch"]] == [50, 50]
            assert kwargs["limit"] == 20
            assert isinstance(kwargs["prefetch"][1].query, models.Document)
        return SimpleNamespace(points=[
            SimpleNamespace(
                id=point_id(row["chunk_id"]), score=1.0 / rank,
                payload={"chunk_id": row["chunk_id"], "index_fingerprint": self.plan.index_fingerprint},
            )
            for rank, row in enumerate(self.plan.chunks, 1)
        ])


@pytest.fixture
def retrieval_fixture():
    contract = IndexContract()
    plan = SimpleNamespace(
        contract=contract, collection="dev_docs_v_fixture", index_fingerprint="test-fingerprint",
        chunks=(row("one", 1, 0, "Synthetic clue one."), row("two", 2, 0, "Second clue.")),
    )
    qdrant = FakeQdrant(plan)
    sent = []

    def embedding(*, model, contents, config):
        assert model == contract.embedding_model
        assert config.task_type == contract.query_task and config.output_dimensionality == contract.dimensions
        sent.extend(contents)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[2.0] * contract.dimensions)])

    gemini = SimpleNamespace(models=SimpleNamespace(embed_content=embedding))
    settings = replace(SearchSettings(SimpleNamespace(retries=0)), voyage_key="fictional")
    return plan, qdrant, sent, gemini, settings


def test_retriever_reuses_embedding_and_maps_rerank_to_original_provenance(retrieval_fixture):
    plan, db, sent, gemini, settings = retrieval_fixture
    question = "Original question?"

    def voyage(request):
        data = json.loads(request.content)
        assert data["query"] == question
        assert data["documents"] == [row["chunk_text"] for row in plan.chunks]
        return httpx.Response(200, json={"data": [
            {"index": 1, "relevance_score": 0.8}, {"index": 0, "relevance_score": 0.2},
        ]})

    reader = ReadOnlyQdrant(db)
    with httpx.Client(transport=httpx.MockTransport(voyage)) as client:
        retriever = Retriever(reader, gemini, client, plan, plan.collection, settings)
        retriever.dense(question)
        sparse = retriever.sparse(question)
        rrf = retriever.hybrid(question)
        retriever.hybrid(question, "dbsf")
        hits = retriever.rerank(question, [rrf[0], rrf[1], rrf[0]])
    assert sent == [question]
    assert db.lookups[1]["query"].text == question and db.lookups[1]["query"].model == plan.contract.sparse_model
    assert sparse[1].page == 2
    assert [(hit.chunk_id, hit.rank, hit.score, hit.fusion_rank, hit.fusion_score) for hit in hits] == [
        ("two", 1, 0.8, 2, 0.5), ("one", 2, 0.2, 1, 1.0),
    ]
    assert hits[0].heading_path == ("Fixture",) and hits[0].source_text == "Second clue."
    assert not hasattr(reader, "upsert")


def test_benchmark_checkpoints_throttling_without_crediting_fusion(tmp_path, retrieval_fixture):
    plan, db, sent, gemini, settings = retrieval_fixture
    span = {"doc_id": "fixture", "page": 2, "excerpt": "Second clue.", "heading": None}
    cases = [answer_case("fixture", "Verbatim test question?", [span])]
    vault = tmp_path / "checkpoint.json"
    reader = ReadOnlyQdrant(db)

    def throttled(request):
        return httpx.Response(429, text="synthetic authorization and connection string")

    with httpx.Client(transport=httpx.MockTransport(throttled)) as client:
        retriever = Retriever(reader, gemini, client, plan, plan.collection, settings)
        bench = Benchmark(retriever, vault, ("rrf",))
        bench.run_case(cases[0]["id"], cases[0]["question"])
        bench.run_rerank(cases[0]["id"], cases[0]["question"], "rrf")
        assert bench.throttled == {"voyage"}
    partial, files = summarize(cases, bench.states, plan.chunks, ("rrf",))
    assert partial["methods"]["rrf"]["completed_cases"] == 1
    assert partial["methods"]["rrf_voyage"]["completed_cases"] == 0
    assert partial["methods"]["rrf_voyage"]["at_5"]["labelled_cases"] == 0 and not files["rrf_voyage"]
    assert "HTTP 429" in partial["cases"]["fixture"]["stage_failures"]["rrf_voyage"]
    assert "synthetic authorization" not in vault.read_text(encoding="utf-8")

    def recovered(request):
        return httpx.Response(200, json={"data": [
            {"index": 1, "relevance_score": 0.8}, {"index": 0, "relevance_score": 0.2},
        ]})

    before = len(db.lookups)
    with httpx.Client(transport=httpx.MockTransport(recovered)) as client:
        retriever = Retriever(reader, gemini, client, plan, plan.collection, settings)
        bench = Benchmark(retriever, vault, ("rrf",))
        bench.run_case(cases[0]["id"], cases[0]["question"])
        bench.run_rerank(cases[0]["id"], cases[0]["question"], "rrf")
    assert sent == ["Verbatim test question?"] and len(db.lookups) == before
    report, files = summarize(cases, bench.states, plan.chunks, ("rrf",))
    assert report["methods"]["rrf_voyage"]["at_5"]["mrr"] == 1
    assert files["rrf_voyage"]["fixture"][0] == [evidence_id(span)]
    assert report["stage_performance"]["rrf_voyage"]["calls"] == 2


def test_dev_selection_and_reject_wrong_alias_before_reading_inventory():
    span = {"doc_id": "fixture", "page": 1, "excerpt": "Source quote", "heading": None}
    case = answer_case("development", "Exact question?", [span])
    held_out = {"id": "private", "split": "held_out"}
    data = (json.dumps(held_out) + "\n" + json.dumps(case)).encode()
    assert development_cases(data, {"doc_id": "fixture", "page_count": 1}) == [case]

    class WrongAlias:
        def get_aliases(self):
            return SimpleNamespace(aliases=[SimpleNamespace(alias_name="dev_docs", collection_name="prod_docs_v_other")])

    reader = ReadOnlyQdrant(WrongAlias())
    with pytest.raises(IndexingError, match="does not resolve to the fingerprinted collection"):
        pin_development_index(reader, SimpleNamespace(collection="dev_docs_v_fixture"), 0)
    assert reader.attempts == {"get_aliases": 1}
