"""Build and query document-scoped indexes in Studio's uploads collection."""

from collections import Counter
from dataclasses import asdict, dataclass
from functools import cached_property
from threading import Lock

from qdrant_client import models

from rag.indexing.inputs import IndexContract, IndexingError, point_id
from rag.indexing.providers import provider_call
from rag.indexing.publish import check_vector_schema, insert_missing, inventory
from rag.ingestion.chunk import fingerprint
from rag.retrieval.search import ReadOnlyQdrant, Retriever, document_filter

UPLOADS_COLLECTION = "cookr_studio_uploads_v1"
OWNERSHIP = "cookr_studio_uploads"


@dataclass(frozen=True)
class UploadPlan:
    doc_id: str
    chunks: tuple[dict, ...]
    contract: IndexContract
    collection: str = UPLOADS_COLLECTION

    @cached_property
    def index_fingerprint(self):
        return fingerprint([asdict(self.contract), [row["chunk_id"] for row in self.chunks]])


class UploadIndex:
    def __init__(self, qdrant, gemini, settings):
        self.qdrant = qdrant
        self.gemini = gemini
        self.settings = settings
        self.contract = settings.index.contract
        self.retries = settings.index.retries
        self.setup_lock = Lock()

    def ensure_collection(self):
        contract = self.contract
        marker = fingerprint(asdict(contract))
        with self.setup_lock:
            exists = provider_call("Qdrant check Studio uploads collection", lambda: self.qdrant.collection_exists(
                UPLOADS_COLLECTION,
            ), self.retries)
            if not exists:
                provider_call("Qdrant create Studio uploads collection", lambda: self.qdrant.create_collection(
                    UPLOADS_COLLECTION,
                    vectors_config={contract.dense_vector: models.VectorParams(
                        size=contract.dimensions, distance=models.Distance.COSINE,
                    )},
                    sparse_vectors_config={contract.sparse_vector: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )},
                    metadata={OWNERSHIP: marker},
                ), self.retries)
            info = provider_call("Qdrant verify Studio uploads collection", lambda: self.qdrant.get_collection(
                UPLOADS_COLLECTION,
            ), self.retries)
            check_vector_schema(info.config, contract)
            if (info.config.metadata or {}).get(OWNERSHIP) != marker:
                raise IndexingError("Studio uploads collection has unexpected ownership metadata")
            payload_index = info.payload_schema.get("doc_id")
            if payload_index is None:
                result = provider_call("Qdrant index Studio document IDs", lambda: self.qdrant.create_payload_index(
                    UPLOADS_COLLECTION, "doc_id", field_schema=models.PayloadSchemaType.KEYWORD, wait=True,
                ), self.retries)
                if result.status != models.UpdateStatus.COMPLETED:
                    raise IndexingError("Qdrant did not confirm the Studio document ID index")
            elif payload_index.data_type != models.PayloadSchemaType.KEYWORD:
                raise IndexingError("Studio document ID must use a keyword payload index")

    def index(self, doc_id, rows):
        plan = UploadPlan(doc_id, rows, self.contract)
        if not rows or any(row["doc_id"] != doc_id for row in rows):
            raise IndexingError("Studio upload chunks do not belong to the selected document")
        self.ensure_collection()
        scope = document_filter(doc_id)
        version = plan.index_fingerprint
        expected = {point_id(row["chunk_id"]): {**row, "index_fingerprint": version} for row in rows}
        seen = inventory(plan, self.qdrant, expected, self.retries, require_complete=False, scope=scope)
        if len(seen) < len(expected):
            report = {"gemini_embedding_calls": Counter(), "points_in_completed_upsert_batches": 0}
            insert_missing(plan, self.qdrant, self.gemini, expected, seen, report, self.retries)
            inventory(plan, self.qdrant, expected, self.retries, require_complete=True, scope=scope)

    def retriever(self, doc_id, rows):
        plan = UploadPlan(doc_id, rows, self.contract)
        return Retriever(ReadOnlyQdrant(self.qdrant), self.gemini, None, plan, plan.collection,
                         self.settings, doc_id=doc_id)
