"""Verify, stage and publish one development collection."""

import math
from itertools import batched

from qdrant_client import models

from rag.indexing.inputs import ALIAS, TOP_K, IndexingError, point_id
from rag.indexing.providers import embed, normalized_vector, provider_call
from rag.ingestion.chunk import fingerprint

BATCH_SIZE = 16
SCROLL_SIZE = 64
OWNERSHIP = "cookr_index"
SMOKE_RECEIPT = "cookr_smoke"
BM25_HINT = "verify qdrant/bm25 inference is enabled for the development cluster and sparse field"
CITATION_FIELDS = ("chunk_id", "doc_id", "source_filename", "pdf_sha256", "page", "page_position", "heading_path")


def cluster_state(qdrant, retries):
    collections = provider_call("Qdrant list collections", qdrant.get_collections, retries)
    aliases = provider_call("Qdrant list aliases", qdrant.get_aliases, retries)
    return {item.name for item in collections.collections}, {
        alias.alias_name: alias.collection_name for alias in aliases.aliases
    }


def ownership(plan):
    return {"index_fingerprint": plan.index_fingerprint, "chunks_sha256": plan.chunks_sha256}


def collection_metadata(plan, qdrant, retries):
    config = provider_call(
        "Qdrant read candidate schema", lambda: qdrant.get_collection(plan.collection), retries,
    ).config
    check_vector_schema(config, plan.contract)
    if not isinstance(config.metadata, dict) or config.metadata.get(OWNERSHIP) != ownership(plan):
        raise IndexingError("candidate collection ownership metadata differs from this index version")
    return config.metadata


def check_vector_schema(config, contract):
    dense, sparse = config.params.vectors, config.params.sparse_vectors
    if (
        not isinstance(dense, dict) or set(dense) != {contract.dense_vector}
        or dense[contract.dense_vector].size != contract.dimensions
        or dense[contract.dense_vector].distance != models.Distance.COSINE
        or dense[contract.dense_vector].multivector_config is not None
        or not isinstance(sparse, dict) or set(sparse) != {contract.sparse_vector}
        or sparse[contract.sparse_vector].modifier != models.Modifier.IDF
    ):
        raise IndexingError("candidate vector schema differs from the index contract")


def verify_vectors(point, contract):
    vectors = point.vector
    if not isinstance(vectors, dict) or set(vectors) != {contract.dense_vector, contract.sparse_vector}:
        raise IndexingError("candidate point is missing a named dense or sparse vector")
    normalized_vector(vectors[contract.dense_vector], contract.dimensions)
    sparse = vectors[contract.sparse_vector]
    if (
        not isinstance(sparse, models.SparseVector) or not sparse.indices
        or len(sparse.indices) != len(sparse.values) or not all(map(math.isfinite, sparse.values))
    ):
        raise IndexingError("candidate point has an invalid sparse vector")


def inventory(plan, qdrant, expected, retries, *, require_complete, scope=None):
    count_options = {"count_filter": scope} if scope is not None else {}
    scroll_options = {"scroll_filter": scope} if scope is not None else {}
    total = provider_call(
        "Qdrant count candidate points", lambda: qdrant.count(plan.collection, exact=True, **count_options), retries,
    ).count
    if total > len(expected):
        raise IndexingError("candidate collection has more points than the expected inventory")
    seen, cursors = set(), set()
    cursor = None
    while True:
        rows, cursor = provider_call(
            "Qdrant scroll candidate inventory",
            lambda cursor=cursor: qdrant.scroll(
                plan.collection, offset=cursor, limit=SCROLL_SIZE, with_payload=True, with_vectors=True,
                consistency=models.ReadConsistencyType.ALL, **scroll_options,
            ),
            retries,
        )
        for point in rows:
            key = str(point.id)
            if key not in expected or key in seen:
                raise IndexingError("candidate inventory contains an unexpected or duplicate point ID")
            if not isinstance(point.payload, dict) or any(
                name not in point.payload or point.payload[name] != value or type(point.payload[name]) is not type(value)
                for name, value in expected[key].items()
            ):
                raise IndexingError("candidate point payload differs from the immutable ingestion input")
            verify_vectors(point, plan.contract)
            seen.add(key)
        if cursor is None:
            break
        if cursor in cursors:
            raise IndexingError("candidate inventory pagination repeated a cursor")
        cursors.add(cursor)
    if len(seen) != total or (require_complete and seen != expected.keys()):
        raise IndexingError("candidate point count or IDs differ from the expected inventory")
    return seen


def make_candidate(plan, qdrant, retries):
    contract = plan.contract
    created = provider_call(
        "Qdrant create versioned development collection",
        lambda: qdrant.create_collection(
            plan.collection,
            vectors_config={
                contract.dense_vector: models.VectorParams(size=contract.dimensions, distance=models.Distance.COSINE),
            },
            sparse_vectors_config={contract.sparse_vector: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            metadata={OWNERSHIP: ownership(plan)},
        ),
        retries,
        hint="verify the dev key can create collections and the cluster supports collection metadata",
    )
    if not created:
        raise IndexingError("Qdrant did not confirm creation of the versioned development collection")


def insert_missing(plan, qdrant, gemini, expected, seen, report, retries):
    contract = plan.contract
    missing = (key for key in expected if key not in seen)
    for number, keys in enumerate(batched(missing, BATCH_SIZE), 1):
        texts = [expected[key]["chunk_text"] for key in keys]
        vectors = embed(
            gemini, texts, contract, task=contract.document_task, operation=f"Gemini document batch {number}",
            counters=report["gemini_embedding_calls"], retries=retries,
        )
        points = [
            models.PointStruct(
                id=key,
                vector={
                    contract.dense_vector: vector,
                    contract.sparse_vector: models.Document(text=text, model=contract.sparse_model),
                },
                payload=expected[key],
            )
            for key, vector, text in zip(keys, vectors, texts, strict=True)
        ]
        result = provider_call(
            f"Qdrant BM25 upsert batch {number}",
            lambda points=points: qdrant.upsert(
                plan.collection, points=points, wait=True, update_mode=models.UpdateMode.INSERT_ONLY,
            ),
            retries, hint=BM25_HINT,
        )
        if result.status != models.UpdateStatus.COMPLETED:
            raise IndexingError(f"Qdrant BM25 upsert batch {number} did not confirm completion; rerun to verify its inventory")
        report["points_in_completed_upsert_batches"] += len(keys)


def smoke_recipe(plan):
    return fingerprint({
        "top_k": TOP_K,
        "checks": [
            {"kind": check.kind, "case": check.case_id, "query": check.query, "expected": check.expected}
            for check in plan.smoke_checks
        ],
    })


def smoke_record(check, hit, expected):
    key, rank = hit.get("point_id"), hit.get("rank")
    if not isinstance(key, str) or key not in check.expected or type(rank) is not int or not 1 <= rank <= TOP_K:
        raise IndexingError(f"{check.kind} smoke receipt has an invalid rank or evidence-bearing point ID")
    return {
        "status": "passed", "case_id": check.case_id, "rank": rank, "top_k": TOP_K, "point_id": key,
        "evidence_ids": list(check.expected[key]),
        **{field: expected[key][field] for field in CITATION_FIELDS},
    }


def run_smoke(plan, qdrant, gemini, check, expected, counters, retries):
    contract = plan.contract
    if check.kind == "dense":
        query = embed(
            gemini, [check.query], contract, task=contract.query_task, operation="Gemini dense smoke query",
            counters=counters, retries=retries,
        )[0]
        field = contract.dense_vector
    else:
        query = models.Document(text=check.query, model=contract.sparse_model)
        field = contract.sparse_vector
    response = provider_call(
        f"Qdrant {check.kind} smoke query",
        lambda: qdrant.query_points(
            plan.collection, query=query, using=field, limit=TOP_K, with_payload=list(CITATION_FIELDS),
            consistency=models.ReadConsistencyType.ALL,
        ),
        retries, hint=BM25_HINT if check.kind == "sparse" else None,
    )
    for rank, hit in enumerate(response.points[:TOP_K], 1):
        key = str(hit.id)
        if key in check.expected:
            if not isinstance(hit.payload, dict) or any(
                hit.payload.get(name) != expected[key][name] for name in CITATION_FIELDS
            ):
                raise IndexingError(f"{check.kind} smoke hit returned inconsistent citation metadata")
            return smoke_record(check, {"point_id": key, "rank": rank}, expected)
    raise IndexingError(f"{check.kind} smoke case {check.case_id} did not find its evidence in the top {TOP_K}")


def verify_smoke_receipt(plan, metadata, expected):
    receipt = metadata.get(SMOKE_RECEIPT)
    if not isinstance(receipt, dict) or receipt.get("recipe") != smoke_recipe(plan):
        raise IndexingError("active candidate lacks a verified receipt for these development smoke checks")
    hits = receipt.get("hits")
    if not isinstance(hits, dict) or any(not isinstance(hits.get(check.kind), dict) for check in plan.smoke_checks):
        raise IndexingError("active candidate smoke receipt is incomplete")
    return {check.kind: smoke_record(check, hits[check.kind], expected) for check in plan.smoke_checks}


def check_publication_state(qdrant, collection, previous, retries):
    physical, aliases = cluster_state(qdrant, retries)
    if ALIAS in physical or aliases.get(ALIAS) != previous or collection not in physical:
        raise IndexingError("development alias or candidate state changed during staging; publication stopped")
    if any(target == collection and name != ALIAS for name, target in aliases.items()):
        raise IndexingError("candidate is serving another alias; publication stopped")


def switch_alias(plan, qdrant, previous, retries):
    actions = []
    if previous is not None:
        actions.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=ALIAS)))
    actions.append(models.CreateAliasOperation(create_alias=models.CreateAlias(
        collection_name=plan.collection, alias_name=ALIAS,
    )))
    confirmed = False
    try:
        confirmed = provider_call(
            "Qdrant atomic dev_docs alias update", lambda: qdrant.update_collection_aliases(actions), 0,
        )
    except IndexingError as exc:
        failure = exc
    else:
        failure = IndexingError("Qdrant did not confirm the alias update")
    _, aliases = cluster_state(qdrant, retries)
    if aliases.get(ALIAS) != plan.collection:
        if not confirmed:
            raise failure
        raise IndexingError("Qdrant confirmed the update but dev_docs did not resolve to the expected candidate")


def publish_index(plan, qdrant, gemini, report, retries):
    counters = report["gemini_embedding_calls"]
    expected = {
        point_id(row["chunk_id"]): {**row, "index_fingerprint": plan.index_fingerprint}
        for row in plan.chunks
    }
    physical, aliases = cluster_state(qdrant, retries)
    previous = aliases.get(ALIAS)
    report["initial_development_state"] = {
        "kind": "physical_collection" if ALIAS in physical else "alias" if previous is not None else "absent",
        "target": ALIAS if ALIAS in physical else previous,
    }
    if ALIAS in physical:
        raise IndexingError("dev_docs is a physical collection; migrate its readers/data before reserving that name for an alias")
    if plan.collection in aliases:
        raise IndexingError("the versioned collection name is already an alias")
    active = previous == plan.collection
    if not active and plan.collection in aliases.values():
        raise IndexingError("the staged version is serving another alias")
    if plan.collection not in physical:
        if active:
            raise IndexingError("dev_docs points to a missing physical collection")
        make_candidate(plan, qdrant, retries)
    metadata = collection_metadata(plan, qdrant, retries)
    seen = inventory(plan, qdrant, expected, retries, require_complete=active)
    report["initial_candidate_point_count"] = len(seen)
    report["verified_point_count"] = len(seen)
    if active:
        report["smoke_checks"] = verify_smoke_receipt(plan, metadata, expected)
        check_publication_state(qdrant, plan.collection, previous, retries)
        report.update(status="already_active", smoke_source="verified_build_receipt", final_alias_target=plan.collection)
        return

    if len(seen) < len(expected):
        check_publication_state(qdrant, plan.collection, previous, retries)
        insert_missing(plan, qdrant, gemini, expected, seen, report, retries)
        collection_metadata(plan, qdrant, retries)
        seen = inventory(plan, qdrant, expected, retries, require_complete=True)
        report["verified_point_count"] = len(seen)
    report["smoke_source"] = "candidate_queries"
    for check in plan.smoke_checks:
        try:
            outcome = run_smoke(plan, qdrant, gemini, check, expected, counters, retries)
        except IndexingError as exc:
            outcome = {"status": "failed", "case_id": check.case_id, "error": str(exc), "top_k": TOP_K}
        report["smoke_checks"][check.kind] = outcome
    if any(outcome["status"] != "passed" for outcome in report["smoke_checks"].values()):
        raise IndexingError("candidate development smoke checks failed; see the separate dense and sparse results")

    check_publication_state(qdrant, plan.collection, previous, retries)
    receipt = {
        "recipe": smoke_recipe(plan),
        "hits": {
            kind: {field: result[field] for field in ("point_id", "rank")}
            for kind, result in report["smoke_checks"].items()
        },
    }
    written = provider_call(
        "Qdrant store candidate smoke receipt",
        lambda: qdrant.update_collection(plan.collection, metadata={SMOKE_RECEIPT: receipt}),
        retries,
    )
    if not written or collection_metadata(plan, qdrant, retries).get(SMOKE_RECEIPT) != receipt:
        raise IndexingError("Qdrant did not confirm the candidate smoke receipt")
    check_publication_state(qdrant, plan.collection, previous, retries)
    switch_alias(plan, qdrant, previous, retries)
    report.update(status="published", final_alias_target=plan.collection)
