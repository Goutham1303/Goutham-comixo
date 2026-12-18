"""Read-only retrieval against one verified development collection."""

import math
from collections import Counter
from dataclasses import dataclass, field

from qdrant_client import models

from rag.indexing.inputs import (
    ALIAS,
    HASH,
    IndexingError,
    Settings,
    point_id,
    read_environment,
    settings_from_environment,
)
from rag.indexing.providers import embed, provider_call, remaining_budget
from rag.indexing.publish import SMOKE_RECEIPT, collection_metadata, inventory

VOYAGE_MODEL = "rerank-3-lite"
VOYAGE_ENDPOINT = "https://api.voyageai.com/v1/rerank"
FUSIONS = ("rrf", "dbsf")


@dataclass(frozen=True)
class SearchSettings:
    index: Settings
    dense_k: int = 50
    sparse_k: int = 50
    fused_k: int = 20
    final_k: int = 5
    voyage_model: str = VOYAGE_MODEL
    voyage_key: str | None = field(default=None, repr=False)

    def describe(self):
        return {
            "dense_prefetch": self.dense_k, "sparse_prefetch": self.sparse_k,
            "fused_candidates": self.fused_k, "rerank_results": self.final_k,
            "voyage_model": self.voyage_model, "timeout_seconds": self.index.timeout,
            "max_retries": self.index.retries,
        }


def load_search_settings(path, *, live, require_voyage):
    values = read_environment(path)
    index = settings_from_environment(values, live=live)
    keys = ("DENSE_PREFETCH_K", "SPARSE_PREFETCH_K", "RERANK_CANDIDATES", "CONTEXT_TOP_K")
    maximums = (50, 50, 20, 5)
    try:
        limits = tuple(int(values.get(key, str(cap))) for key, cap in zip(keys, maximums, strict=True))
        if not all(1 <= value <= cap for value, cap in zip(limits, maximums, strict=True)):
            raise ValueError
        if limits[2] > min(limits[:2]) or limits[3] > limits[2]:
            raise ValueError
    except (TypeError, ValueError):
        raise IndexingError("retrieval limits must be positive, within 50/50/20/5, and ordered by stage") from None
    model = values.get("VOYAGE_RERANK_MODEL", VOYAGE_MODEL)
    if model != VOYAGE_MODEL:
        raise IndexingError("Phase 4 requires VOYAGE_RERANK_MODEL=rerank-3-lite")
    key = values.get("VOYAGE_API_KEY")
    if live and require_voyage and (not key or not key.strip()):
        raise IndexingError("missing setting: VOYAGE_API_KEY")
    return SearchSettings(index, *limits, model, key)


class ReadOnlyQdrant:
    """Expose only the SDK methods needed to verify and query an index."""

    def __init__(self, client):
        self.client = client
        self.attempts = Counter()

    def __getattr__(self, name):
        if name not in {"get_aliases", "get_collection", "count", "scroll", "query_points"}:
            raise AttributeError(name)

        def read(*args, **kwargs):
            self.attempts[name] += 1
            return getattr(self.client, name)(*args, **kwargs)

        return read


def pin_development_index(reader, plan, retries):
    aliases = provider_call("Qdrant resolve dev_docs", reader.get_aliases, retries).aliases
    targets = [entry.collection_name for entry in aliases if entry.alias_name == ALIAS]
    if targets != [plan.collection]:
        raise IndexingError("dev_docs does not resolve to the fingerprinted collection from the selected ingestion run")
    metadata = collection_metadata(plan, reader, retries)
    expected = {point_id(row["chunk_id"]): {**row, "index_fingerprint": plan.index_fingerprint} for row in plan.chunks}
    seen = inventory(plan, reader, expected, retries, require_complete=True)
    receipt = metadata.get(SMOKE_RECEIPT)
    recipe = receipt.get("recipe") if isinstance(receipt, dict) else None
    hits = receipt.get("hits") if isinstance(receipt, dict) else None
    if (
        not isinstance(recipe, str) or not HASH.fullmatch(recipe)
        or not isinstance(hits, dict) or not all(
            isinstance(hits.get(kind), dict) and isinstance(hits[kind].get("point_id"), str)
            and hits[kind]["point_id"] in seen and type(hits[kind].get("rank")) is int
            and 1 <= hits[kind]["rank"] <= 5
            for kind in ("dense", "sparse")
        )
    ):
        raise IndexingError("dev_docs target is missing a valid Phase 3 smoke receipt")
    return targets[0]


@dataclass(frozen=True)
class RankedChunk:
    chunk_id: str
    doc_id: str
    source_filename: str
    pdf_sha256: str | None
    page: int | None
    heading_path: tuple[str, ...]
    source_text: str
    chunk_text: str
    rank: int
    score: float
    stage: str
    fusion_rank: int | None = None
    fusion_score: float | None = None
    source_url: str | None = None

    def reference(self):
        return {
            "chunk_id": self.chunk_id, "rank": self.rank, "score": self.score, "stage": self.stage,
            "fusion_rank": self.fusion_rank, "fusion_score": self.fusion_score,
        }


def rerank_indices(items, count, limit):
    size = min(count, limit)
    if not isinstance(items, list) or len(items) != size:
        raise IndexingError("Voyage rerank returned an unexpected result count")
    result, seen = [], set()
    for item in items:
        index = item.get("index") if isinstance(item, dict) else None
        score = item.get("relevance_score") if isinstance(item, dict) else None
        if (
            type(index) is not int or not 0 <= index < count or index in seen
            or type(score) not in (int, float) or not math.isfinite(score)
            or (result and result[-1][1] < score)
        ):
            raise IndexingError("Voyage rerank returned invalid indices, scores, or order")
        result.append((index, float(score)))
        seen.add(index)
    return result


def document_filter(doc_id):
    return models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])


class Retriever:
    def __init__(self, reader, gemini, voyage_http, plan, collection, settings, *, doc_id=None):
        if collection != plan.collection:
            raise IndexingError("retriever requires the fingerprinted development collection")
        self.reader, self.gemini, self.voyage_http = reader, gemini, voyage_http
        self.plan, self.collection, self.settings = plan, collection, settings
        self.chunks = {row["chunk_id"]: row for row in plan.chunks}
        self.doc_id = doc_id
        if doc_id is not None and any(row["doc_id"] != doc_id for row in plan.chunks):
            raise IndexingError("retriever received chunks from outside the selected document")
        self.scope = document_filter(doc_id) if doc_id is not None else None
        self.points = {point_id(key): key for key in self.chunks}
        self.gemini_attempts = Counter()
        self.voyage_attempts = 0
        self.last_embedding = None

    def embedding(self, question):
        if self.last_embedding is not None and self.last_embedding[0] == question:
            return self.last_embedding[1]
        vector = embed(
            self.gemini, [question], self.plan.contract,
            task=self.plan.contract.query_task, operation="Gemini retrieval query",
            counters=self.gemini_attempts, retries=self.settings.index.retries,
        )[0]
        self.last_embedding = question, vector
        return vector

    def restore(self, ref):
        chunk = self.chunks[ref["chunk_id"]]
        return RankedChunk(
            chunk["chunk_id"], chunk["doc_id"], chunk["source_filename"], chunk["pdf_sha256"],
            chunk["page"], tuple(chunk["heading_path"]), chunk["source_text"], chunk["chunk_text"],
            ref["rank"], ref["score"], ref["stage"], ref.get("fusion_rank"), ref.get("fusion_score"), chunk.get("source_url"),
        )

    def _search(self, stage, limit, **kwargs):
        def query():
            budget = remaining_budget()
            options = {"timeout": max(1, math.ceil(budget))} if budget is not None else {}
            fields = ["chunk_id", "index_fingerprint"]
            if self.scope is not None:
                options["query_filter"] = self.scope
                fields.append("doc_id")
            return self.reader.query_points(
                self.collection, limit=limit, with_payload=fields,
                consistency=models.ReadConsistencyType.ALL, **options, **kwargs,
            )

        response = provider_call(f"Qdrant {stage} search", query, self.settings.index.retries)
        points = getattr(response, "points", None)
        if not isinstance(points, list):
            raise IndexingError(f"Qdrant {stage} search returned an invalid result list")
        hits, seen = [], set()
        for point in points[:limit]:
            chunk = self.points.get(str(point.id))
            payload = point.payload
            if (
                chunk is None or not isinstance(payload, dict) or payload.get("chunk_id") != chunk
                or payload.get("index_fingerprint") != self.plan.index_fingerprint
                or (self.doc_id is not None and payload.get("doc_id") != self.doc_id)
                or type(point.score) not in (int, float) or not math.isfinite(point.score)
            ):
                raise IndexingError(f"Qdrant {stage} search returned invalid score or provenance")
            if chunk in seen:
                continue
            seen.add(chunk)
            hits.append(self.restore({
                "chunk_id": chunk, "rank": len(hits) + 1, "score": point.score, "stage": stage,
            }))
        return hits

    def dense(self, question, *, vector=None):
        return self._search(
            "dense", self.settings.dense_k, query=self.embedding(question) if vector is None else vector,
            using=self.plan.contract.dense_vector,
        )

    def _bm25_document(self, question):
        return models.Document(text=question, model=self.plan.contract.sparse_model)

    def sparse(self, question):
        return self._search(
            "bm25", self.settings.sparse_k, query=self._bm25_document(question),
            using=self.plan.contract.sparse_vector,
        )

    def hybrid(self, question, fusion="rrf", *, vector=None):
        if fusion not in FUSIONS:
            raise IndexingError("unsupported hybrid fusion")
        try:
            mode = models.Fusion(fusion)
        except ValueError:
            raise IndexingError(f"unsupported {fusion} fusion in the installed Qdrant client") from None
        contract = self.plan.contract
        return self._search(
            fusion, self.settings.fused_k, query=models.FusionQuery(fusion=mode),
            prefetch=[
                models.Prefetch(
                    query=self.embedding(question) if vector is None else vector,
                    using=contract.dense_vector, limit=self.settings.dense_k, filter=self.scope,
                ),
                models.Prefetch(
                    query=self._bm25_document(question), using=contract.sparse_vector, limit=self.settings.sparse_k,
                    filter=self.scope,
                ),
            ],
        )

    def rerank(self, question, fused):
        unique = {}
        for hit in fused:
            unique.setdefault(hit.chunk_id, hit)
        candidates = list(unique.values())[:self.settings.fused_k]
        if not candidates:
            return []

        def request():
            self.voyage_attempts += 1
            response = self.voyage_http.post(
                VOYAGE_ENDPOINT, headers={"Authorization": f"Bearer {self.settings.voyage_key}"},
                json={
                    "query": question, "documents": [hit.chunk_text for hit in candidates],
                    "model": self.settings.voyage_model, "top_k": min(len(candidates), self.settings.final_k),
                    "truncation": False, "return_documents": False,
                },
            )
            return response.raise_for_status().json()["data"]

        items = provider_call("Voyage rerank", request, self.settings.index.retries)
        return [
            self.restore({
                "chunk_id": candidates[index].chunk_id, "rank": rank, "score": score, "stage": "voyage",
                "fusion_rank": candidates[index].rank, "fusion_score": candidates[index].score,
            })
            for rank, (index, score) in enumerate(rerank_indices(items, len(candidates), self.settings.final_k), 1)
        ]
