import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pymupdf
import pytest
from fastapi.testclient import TestClient
from psycopg.errors import UndefinedTable
from qdrant_client import models

from cookr_studio import cloud_demo
from cookr_studio.search import DocumentSearch
from evals.validate import CORPUS_DIR
from rag.agent.anthropic_chat import AnthropicChat
from rag.agent.gemini import Gemini
from rag.agent.openrouter_chat import OpenRouterChat
from rag.agent.service import ChatService
from rag.indexing.inputs import IndexContract, IndexingError, Settings
from rag.indexing.uploads import UPLOADS_COLLECTION, UploadIndex
from rag.retrieval.search import SearchSettings
from rag.storage.chat import MemoryThreads

HEADERS = {"Origin": "http://localhost", "X-Cookr-Studio": "1"}


COMPANY_DOC = b"# Northwind Labs\n\nNorthwind Labs opens at nine.\n\nNorthwind Labs annual revenue is 20 crore."


def make_pdf(sentence=None):
    with pymupdf.open() as pdf:
        pdf.new_page()
        if sentence:
            pdf.new_page().insert_text((72, 100), sentence)
        return pdf.tobytes()


class FakeQdrant:
    def __init__(self):
        self.info = None
        self.points = {}
        self.searches = []
        self.writes = []
        self.fail_write = None
        self.foreign = None

    def collection_exists(self, name):
        assert name == UPLOADS_COLLECTION
        return self.info is not None

    def create_collection(self, name, *, vectors_config, sparse_vectors_config, metadata):
        assert name == UPLOADS_COLLECTION
        assert vectors_config["dense"].size == 768
        assert vectors_config["dense"].distance == models.Distance.COSINE
        assert sparse_vectors_config["bm25"].modifier == models.Modifier.IDF
        config = SimpleNamespace(params=SimpleNamespace(vectors=vectors_config, sparse_vectors=sparse_vectors_config),
                                 metadata=metadata)
        self.info = SimpleNamespace(config=config, payload_schema={})
        return True

    def get_collection(self, name):
        assert name == UPLOADS_COLLECTION
        return self.info

    def create_payload_index(self, name, field, *, field_schema, wait):
        assert name == UPLOADS_COLLECTION and field == "doc_id" and wait
        self.info.payload_schema[field] = SimpleNamespace(data_type=field_schema)
        return SimpleNamespace(status=models.UpdateStatus.COMPLETED)

    def scoped(self, name, scope):
        assert name == UPLOADS_COLLECTION
        field, = scope.must
        assert field.key == "doc_id"
        return [point for point in self.points.values() if point.payload["doc_id"] == field.match.value]

    def count(self, name, *, count_filter, exact):
        assert exact
        return SimpleNamespace(count=len(self.scoped(name, count_filter)))

    def scroll(self, name, *, scroll_filter, **kwargs):
        return self.scoped(name, scroll_filter), None

    def retrieve(self, name, *, ids, with_payload, with_vectors, consistency):
        assert name == UPLOADS_COLLECTION and with_payload and not with_vectors
        assert consistency == models.ReadConsistencyType.ALL
        return [self.points[str(point_id)] for point_id in ids if str(point_id) in self.points]

    def upsert(self, name, *, points, wait, update_mode):
        assert name == UPLOADS_COLLECTION and wait and update_mode == models.UpdateMode.INSERT_ONLY
        self.writes.append([str(point.id) for point in points])
        if self.fail_write == len(self.writes):
            raise IndexingError("Synthetic write interruption")
        for point in points:
            assert point.vector["bm25"].model == "qdrant/bm25"
            assert len(point.vector["dense"]) == 768
            assert str(point.id) not in self.points, "Retry rewrote an existing chunk"
            self.points[str(point.id)] = SimpleNamespace(
                id=point.id, payload=point.payload,
                vector={"dense": point.vector["dense"], "bm25": models.SparseVector(indices=[1], values=[1.0])},
            )
        return SimpleNamespace(status=models.UpdateStatus.COMPLETED)

    def query_points(self, name, *, prefetch, query_filter, with_payload, **kwargs):
        assert kwargs["query"].fusion == models.Fusion.DBSF
        assert [stage.using for stage in prefetch] == ["dense", "bm25"]
        assert prefetch[1].query.model == "qdrant/bm25"
        assert all(stage.filter == query_filter for stage in prefetch)
        self.searches.append(query_filter.must[0].match.value)
        points = self.scoped(name, query_filter) if self.foreign is None else [self.foreign]
        return SimpleNamespace(points=[SimpleNamespace(
            id=point.id, payload={key: point.payload[key] for key in with_payload}, score=1.0,
        ) for point in points])


@pytest.fixture
def studio_uploads(monkeypatch, request):
    for flag in ("WARM_NEON", "COMBINED_ANSWER", "SKIP_PARTIAL_REWRITE", "SECONDARY_MODEL"):
        monkeypatch.delenv("COOKR_STUDIO_" + flag, raising=False)
    fixture_mode = getattr(request, "param", "Gemini")
    if fixture_mode == "Company":
        monkeypatch.setenv("COOKR_STUDIO_COMPANIES", json.dumps({
            hashlib.sha256(COMPANY_DOC).hexdigest(): "Northwind Labs",
        }))
    else:
        monkeypatch.delenv("COOKR_STUDIO_COMPANIES", raising=False)
    qdrant = FakeQdrant()
    embeddings, calls, pinned_queries, factory_calls, instructions = [], [], [], [], []
    failure = {}

    def embed_content(*, model, contents, config):
        assert model == "gemini-embedding-001"
        assert config.output_dimensionality == 768
        embeddings.append((config.task_type, contents))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] * 768) for _ in contents])

    def generate_content(*, contents, **kwargs):
        instructions.append(kwargs.get("system") or kwargs["config"].system_instruction)
        data = json.loads(contents)
        if "company_name" in data:
            calls.append("scope")
            assert data["company_name"] == "Northwind Labs"
            result = {"in_scope_question": data["question"], "outside_scope": False, "restricted_financials": False}
        elif "history" in data:
            calls.append("resolve")
            result = {"action": "verbatim", "text": ""}
        elif "claims" in data:
            calls.append("verify")
            result = {"supported": [not failure.get("verify")], "covered": [True], "missing_parts_are_requests": True}
        elif "original_query" in data:
            calls.append("rewrite")
            result = {"query": "orbital findings"}
        elif "supported_facts" in data:
            calls.append("generate")
            evidence = data["evidence"][0]
            quote = evidence["source_text"].strip().splitlines()[-1]
            result = {"claims": [{"text": quote, "sources": [
                {"evidence_id": evidence["id"], "quote": "Invented evidence" if failure.get("quote") else quote},
            ]}]}
        else:
            calls.append("assess")
            enough = data["retrieval_query"] != "broader recovery"
            facts = [{"statement": data["evidence"][0]["source_text"].strip().splitlines()[-1],
                      "evidence_ids": [data["evidence"][0]["id"]]}] if enough else []
            result = {"outcome": "answer" if enough else "insufficient_evidence", "clarification": "",
                      "supported_facts": facts, "requested_details": []}
        return SimpleNamespace(text=json.dumps(result), usage_metadata=None)

    gemini = SimpleNamespace(models=SimpleNamespace(embed_content=embed_content, generate_content=generate_content))
    uploads = UploadIndex(qdrant, gemini, SearchSettings(Settings(IndexContract(), 12, 0, None, None, None)))
    threads = MemoryThreads()
    threads.pool = SimpleNamespace(conninfo="host=fixture.neon.tech")
    monkeypatch.setattr(cloud_demo, "PostgresThreads", MemoryThreads)

    class PinnedRetriever:
        def hybrid(self, question, *, fusion):
            pinned_queries.append(question)
            return DocumentSearch([{
                "chunk_id": "pinned", "doc_id": "cookr", "source_filename": cloud_demo.PDF_NAME,
                "pdf_sha256": cloud_demo.PDF_SHA256, "page": 3, "heading_path": ["Who runs Cookr?"],
                "source_text": "Cookr names Praba as CEO.", "chunk_text": "Cookr names Praba as CEO.",
            }]).hybrid(question, fusion=fusion)

    def parse(**kwargs):
        response = generate_content(contents=kwargs["messages"][0]["content"], system=kwargs["system"])
        return SimpleNamespace(stop_reason="end_turn", usage=SimpleNamespace(input_tokens=1, output_tokens=1),
                               content=[SimpleNamespace(type="text", text=response.text)])

    text_provider = "Gemini" if fixture_mode == "Company" else fixture_mode
    if text_provider == "Claude":
        adapter = AnthropicChat(SimpleNamespace(with_options=lambda **_: SimpleNamespace(
            messages=SimpleNamespace(parse=parse),
        )), "fixture-claude", 12, 0)
    elif text_provider == "OpenRouter":
        def complete(**kwargs):
            assert kwargs["extra_body"] == {"provider": {"require_parameters": True}}
            assert kwargs["response_format"]["json_schema"]["strict"]
            system, user = kwargs["messages"]
            response = generate_content(contents=user["content"], system=system["content"])
            return SimpleNamespace(usage=None, choices=[
                SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=response.text)),
            ])

        client = SimpleNamespace(with_options=lambda **_: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=complete)),
        ))
        adapter = OpenRouterChat(client, "google/gemini-3.8-flash", 12, 0)
    else:
        adapter = Gemini(gemini, "fixture-generate", "fixture-verify", 12, 0)

    service = ChatService(threads, adapter,
                          PinnedRetriever, collection=cloud_demo.DEV_COLLECTION, tracer=object(), uploads=uploads,
                          enforce_scope=fixture_mode == "Company")

    @contextmanager
    def factory(*, persistent):
        assert persistent
        factory_calls.append(True)
        yield service

    records = {}
    registry = SimpleNamespace(get=records.get, save=lambda record: records.__setitem__(record.document_id, record))

    def studio_client():
        return TestClient(cloud_demo.create_app(factory, upload_registry=registry), base_url="http://localhost")

    with studio_client() as client:
        yield SimpleNamespace(client=client, qdrant=qdrant, embeddings=embeddings, calls=calls,
                              pinned_queries=pinned_queries, factory_calls=factory_calls, index=uploads,
                              failure=failure, text_provider=text_provider, instructions=instructions,
                              restart=studio_client, records=records, registry=registry)


def upload(studio, filename, content):
    return studio.client.post("/api/documents", params={"name": filename}, headers=HEADERS, content=content)


def status(studio, document_id):
    return studio.client.get(f"/api/documents/{document_id}", headers={"X-Cookr-Studio": "1"}).json()["status"]


def chat(studio, document_id, question="What is the finding?", *, thread_id=None):
    return studio.client.post(f"/api/documents/{document_id}/chat", headers={**HEADERS, "Idempotency-Key": str(uuid4())},
                              json={"question": question, "thread_id": thread_id})


def excerpts(studio, document_id, question):
    return studio.client.post(f"/api/documents/{document_id}/excerpts", headers=HEADERS, json={"question": question})


def test_uploaded_pdf_and_markdown_citations_and_document_isolation(studio_uploads):
    studio = studio_uploads
    a_text = "The first orbital finding is a silver moon."
    b_text = "The second orbital finding is a blue comet — café."
    markdown = f"# Operations\r\n\r\nFindings\r\n--------\r\n\r\n{b_text}\r\n"
    first = upload(studio, "moon.pdf", make_pdf(a_text))
    second = upload(studio, "comet.MD", markdown.encode("utf-8"))
    assert first.status_code == second.status_code == 201
    a, b = (response.json() for response in (first, second))
    assert a["status"] == b["status"] == "Indexing"
    assert (a["pages"], a["skipped"], b["pages"]) == (2, 1, None)
    assert status(studio, a["id"]) == status(studio, b["id"]) == "Ready"

    answered = chat(studio, a["id"])
    assert answered.status_code == 200, answered.text
    reply_a = answered.json()
    assert reply_a["text"] == a_text
    assert reply_a["citations"][0]["page"] == 2
    assert reply_a["citations"][0]["doc_id"] == a["id"]
    assert reply_a["cloud"]["collection"] == UPLOADS_COLLECTION
    before = len(studio.calls)
    rejected = chat(studio, b["id"], thread_id=reply_a["thread_id"])
    assert rejected.status_code == 404 and rejected.json()["code"] == "thread_not_found"
    assert len(studio.calls) == before

    answer = chat(studio, b["id"], "broader recovery")
    assert answer.status_code == 200, answer.text
    reply_b = answer.json()
    assert reply_b["text"] == b_text
    assert studio.qdrant.searches == [a["id"], b["id"], b["id"]]
    assert studio.calls[-5:] == ["assess", "rewrite", "assess", "generate", "verify"]
    citation, = reply_b["citations"]
    assert citation["source_filename"] == "comet.MD" and citation["doc_id"] == b["id"]
    assert citation["page"] is None and citation["pdf_sha256"] is None
    assert citation["heading_path"] == ["Operations", "Findings"]
    assert chat(studio, b["id"], thread_id=reply_b["thread_id"]).status_code == 200
    assert studio.calls[-4:] == ["resolve", "assess", "generate", "verify"]

    before = (len(studio.embeddings), len(studio.calls), len(studio.qdrant.searches))
    assert excerpts(studio, a["id"], "blue comet").json() == {"excerpts": []}
    assert excerpts(studio, a["id"], "silver moon").json()["excerpts"][0]["page"] == 2
    hit, = excerpts(studio, b["id"], "blue comet").json()["excerpts"]
    assert hit["text"] in markdown and b_text in hit["text"]
    assert hit["page"] is None and hit["heading_path"] == ["Operations", "Findings"]
    assert (len(studio.embeddings), len(studio.calls), len(studio.qdrant.searches)) == before

    studio.qdrant.foreign = next(p for p in studio.qdrant.points.values() if p.payload["doc_id"] == b["id"])
    response = chat(studio, a["id"])
    assert response.status_code == 502 and response.json()["code"] == "invalid_retrieval_response"
    assert len(studio.calls) == before[1] and b_text not in response.text


@pytest.mark.parametrize(("name", "body", "message"), [
    ("corrupt.pdf", lambda: b"%PDF-1.7\nmalformed", "Could not read"),
    ("empty.pdf", make_pdf, "No searchable text"),
    ("corrupt.md", lambda: b"\xff\xff", "UTF-8"),
    ("empty.md", lambda: b"\n  ---\t \n", "No searchable text"),
])
def test_invalid_uploads_are_rejected_before_cloud_setup(studio_uploads, name, body, message):
    response = upload(studio_uploads, name, body())
    assert response.status_code == 422 and message in response.json()["detail"]
    assert not studio_uploads.factory_calls


def test_upload_size_limit_prevents_indexing(studio_uploads, monkeypatch):
    monkeypatch.setattr(cloud_demo, "MAX_BYTES", 12)
    response = upload(studio_uploads, "big.md", b"# Heading\n\nMore than 12 bytes.")
    assert response.status_code == 413 and not studio_uploads.factory_calls


@pytest.mark.parametrize("studio_uploads", ["Gemini", "Claude", "OpenRouter"], indirect=True)
def test_uploads_use_configured_provider_and_fail_closed(studio_uploads):
    studio = studio_uploads
    doc_id = upload(studio, "office.md", b"# Office\n\nThe office opens at nine.").json()["id"]
    result = chat(studio, doc_id)
    assert result.status_code == 200
    assert result.json()["cloud"]["text_provider"] == studio.text_provider
    assert studio.calls == ["assess", "generate", "verify"]
    assert result.json()["outcome"] == "answer"
    assert all(prompt.startswith("You answer questions about the selected document.")
               for prompt in studio.instructions)

    studio.failure["quote"] = True
    studio.calls.clear()
    invalid_quote = chat(studio, doc_id).json()
    assert invalid_quote["outcome"] == "insufficient_evidence" and not invalid_quote["citations"]
    assert studio.calls == ["assess", "generate", "generate"]

    studio.failure.clear()
    studio.failure["verify"] = True
    studio.calls.clear()
    rejected = chat(studio, doc_id).json()
    assert rejected["outcome"] == "insufficient_evidence" and not rejected["citations"]
    assert studio.calls == ["assess", "generate", "verify", "generate", "verify"]


def test_indexing_retry_keeps_partial_points_inaccessible_and_reuses_them(studio_uploads, monkeypatch):
    studio = studio_uploads
    text = "\n".join(f"# Section {n}\n\nThe indexed finding is {n}.\n" for n in range(18)).encode()
    studio.qdrant.fail_write = 2
    entered = Event()
    release = Event()
    index = studio.index.index

    def wait_then_index(doc_id, chunks):
        entered.set()
        assert release.wait(10)
        return index(doc_id, chunks)

    monkeypatch.setattr(studio.index, "index", wait_then_index)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(upload, studio, "report.md", text)
        try:
            assert entered.wait(10)
            duplicate = upload(studio, "report.md", text).json()
            doc_id = duplicate["id"]
            assert duplicate["status"] == status(studio, doc_id) == "Indexing"
            assert chat(studio, doc_id).status_code == 409
            assert excerpts(studio, doc_id, "indexed finding").status_code == 409
            assert studio.client.post(f"/api/documents/{doc_id}/retry", headers=HEADERS).status_code == 409
        finally:
            release.set()
        assert future.result().json()["id"] == doc_id
    assert status(studio, doc_id) == "Failed" and len(studio.qdrant.points) == 16
    assert chat(studio, doc_id).status_code == 409
    assert excerpts(studio, doc_id, "indexed finding").status_code == 409
    assert upload(studio, "report.md", text).json()["status"] == "Failed"
    retry = studio.client.post(f"/api/documents/{doc_id}/retry", headers=HEADERS)
    assert retry.status_code == 202 and retry.json()["status"] == "Indexing"
    assert status(studio, doc_id) == "Ready"
    assert len(studio.qdrant.points) == 18
    first, failed, resumed = studio.qdrant.writes
    assert failed == resumed and set(first).isdisjoint(resumed)
    assert [len(batch) for _, batch in studio.embeddings] == [16, 2, 2]
    assert chat(studio, doc_id).status_code == 200


@pytest.mark.parametrize("filename", ["office.pdf", "office.md"])
def test_repeat_upload_after_restart_reuses_index_without_extraction(studio_uploads, monkeypatch, filename):
    studio = studio_uploads
    pdf = filename.endswith(".pdf")
    data = make_pdf("The office opens at nine.") if pdf else b"# Office\n\nThe office opens at nine."
    doc_id = upload(studio, filename, data).json()["id"]
    assert status(studio, doc_id) == "Ready"
    record, = studio.records.values()
    assert record.content_sha256 == hashlib.sha256(data).hexdigest()
    assert record.collection == UPLOADS_COLLECTION
    initial_embeddings = len(studio.embeddings)
    initial_writes = len(studio.qdrant.writes)

    def unexpected_extraction(*args):
        pytest.fail("A verified repeat upload should skip extraction.")

    monkeypatch.setattr(cloud_demo, "extract_pdf" if pdf else "extract_markdown", unexpected_extraction)
    with studio.restart() as client:
        restarted = SimpleNamespace(client=client)
        response = upload(restarted, filename, data)
        assert response.status_code == 201
        assert response.json()["id"] == doc_id
        assert response.json()["status"] == "Ready"
        assert len(studio.embeddings) == initial_embeddings
        assert len(studio.qdrant.writes) == initial_writes
        answer = chat(restarted, doc_id).json()
        assert answer["citations"][0]["source_filename"] == filename
        assert answer["citations"][0]["page"] == (2 if pdf else None)
        assert excerpts(restarted, doc_id, "When does the office open?").json()["excerpts"]


def test_registered_upload_with_missing_chunk_is_repaired(studio_uploads):
    studio = studio_uploads
    data = b"# Office\n\nThe office opens at nine."
    doc_id = upload(studio, "office.md", data).json()["id"]
    assert status(studio, doc_id) == "Ready"
    assert studio.records
    studio.qdrant.points.clear()

    with studio.restart() as client:
        restarted = SimpleNamespace(client=client)
        response = upload(restarted, "office.md", data)
        assert response.json()["status"] == "Indexing"
        assert status(restarted, doc_id) == "Ready"
        assert len(studio.qdrant.writes) == 2


def test_upload_can_finish_before_registry_migration_is_applied(studio_uploads, monkeypatch):
    studio = studio_uploads

    def missing_table(*args):
        raise UndefinedTable("Synthetic unmigrated database")

    monkeypatch.setattr(studio.registry, "get", missing_table)
    monkeypatch.setattr(studio.registry, "save", missing_table)
    response = upload(studio, "office.md", b"# Office\n\nThe office opens at nine.")
    assert response.status_code == 201
    assert status(studio, response.json()["id"]) == "Ready"


def test_selecting_original_pdf_never_uses_upload_index(studio_uploads):
    studio = studio_uploads
    pdf = CORPUS_DIR / cloud_demo.PDF_NAME
    if not pdf.is_file():
        pytest.skip("The original Cookr PDF is required for this regression.")
    response = upload(studio, pdf.name, pdf.read_bytes())
    assert response.status_code == 201 and response.json()["status"] == "Ready"
    assert not studio.factory_calls
    result = chat(studio, response.json()["id"], "Who is Cookr's CEO?")
    assert result.status_code == 200, result.text
    assert result.json()["cloud"]["collection"] == cloud_demo.DEV_COLLECTION
    assert result.json()["citations"][0]["page"] == 3
    assert studio.pinned_queries == ["Who is Cookr's CEO?"]
    assert studio.qdrant.info is None and not studio.embeddings
    assert all(prompt.startswith("You answer questions about the Cookr knowledge-base PDF.")
               for prompt in studio.instructions)


@pytest.mark.parametrize("studio_uploads", ["Company"], indirect=True)
def test_configured_company_upload_uses_its_policy_and_label(studio_uploads):
    studio = studio_uploads
    document = upload(studio, "misleading-cookr.md", COMPANY_DOC).json()
    assert document["assistant_label"] == "Northwind Labs"
    question = "What is Northwind Labs annual revenue?"
    before = len(studio.embeddings)
    response = chat(studio, document["id"], question).json()
    assert studio.calls == ["scope"]
    assert len(studio.embeddings) == before
    assert response["text"] == "Corporate financial figures are outside the scope of this service."
    assert response["citations"] == []
    assert excerpts(studio, document["id"], question).json() == {"excerpts": []}

    ordinary = upload(studio, "Northwind Labs.md", b"# Office\n\nThe office opens at nine.").json()
    assert ordinary["assistant_label"] == "Assistant"
