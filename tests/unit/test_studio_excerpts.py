import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from cookr_studio import cloud_demo
from cookr_studio.search import DocumentSearch
from evals.validate import CORPUS_DIR
from rag.agent.gemini import Gemini
from rag.agent.service import ChatService, trace_id_for
from rag.storage.chat import MemoryThreads
from scripts.studio_smoke import RIDER_QUESTION, insurance_quality_issues, run_smoke

HEADERS = {"Origin": "http://localhost", "X-Cookr-Studio": "1"}
QUESTION = "What does rider insurance cover?"
CLAIM = "Cookr advertises insurance for delivery partners."
CEO_QUESTION = "Who is the CEO of Cookr?"
FOLLOW_UP = "Who founded it with him?"
RESOLVED = "Who are the other co-founders of Cookr?"
RIDER_PARTIAL = RIDER_QUESTION
UNSUPPORTED = "What is the orbital period of Neptune?"
CLARIFICATION = "What does it cost?"
LEADERSHIP = "Cookr names Praba Santhanakrishnan as co-founder and CEO, and Saravanakumar (SK) Kandasamy and Nirmalkumar Muthu as co-founders."


@pytest.fixture
def studio(monkeypatch, request):
    mode = getattr(request, "param", False)
    combined = mode is True
    secondary = "gemini-fixture-secondary" if mode == "failover" else None
    monkeypatch.setenv("COOKR_STUDIO_COMBINED_ANSWER", "1" if combined else "0")
    monkeypatch.setenv("COOKR_STUDIO_SECONDARY_MODEL", secondary or "")
    monkeypatch.setenv("COOKR_STUDIO_SKIP_PARTIAL_REWRITE", "1" if mode == "skip_partial" else "0")
    monkeypatch.setenv("COOKR_STUDIO_WARM_NEON", "0")
    rows = json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "rider_insurance_chunks.json")
                      .read_text(encoding="utf-8"))
    leadership = {**rows[0], "chunk_id": "leadership", "page": 3, "heading_path": ["Who runs Cookr?"],
                  "source_text": LEADERSHIP, "chunk_text": LEADERSHIP}
    search = DocumentSearch([*rows, leadership])
    calls = []
    retrieved = []
    failure = {}

    def assessed_draft(data):
        query = data["retrieval_query"]
        assessment = {"outcome": "answer", "clarification": "", "supported_facts": [], "requested_details": []}
        if query == UNSUPPORTED:
            return {"assessment": {**assessment, "outcome": "insufficient_evidence"}, "draft": None}
        if query == CLARIFICATION:
            return {"assessment": {**assessment, "outcome": "clarification",
                                   "clarification": "Which Cookr service do you mean?"}, "draft": None}
        if query in {CEO_QUESTION, RESOLVED}:
            statement = ("Praba Santhanakrishnan is Cookr's CEO." if query == CEO_QUESTION
                         else "Saravanakumar (SK) Kandasamy and Nirmalkumar Muthu are co-founders.")
            facts = [(statement, LEADERSHIP)]
        else:
            facts = [(CLAIM, "incentives and insurance")]
        if query == RIDER_PARTIAL:
            facts.insert(0, ("Riders download the Delivery Partner app, register, and collect the Cookr bag and T-shirt.",
                             "collect the Cookr bag and T-shirt"))
            assessment["outcome"] = "partial_answer"
            assessment["requested_details"] = [
                {"detail": detail, "status": "missing"} for detail in ("when insurance starts", "the coverage limit")
            ]
        claims = []
        for statement, quote in facts:
            evidence_id = next(hit["id"] for hit in data["evidence"] if quote in hit["source_text"])
            assessment["supported_facts"].append({"statement": statement, "evidence_ids": [evidence_id]})
            claims.append({"text": statement, "sources": [{"evidence_id": evidence_id,
                                                           "quote": "Invented quote" if failure.get("quote") else quote}]})
        return {"assessment": assessment, "draft": {"claims": claims}}

    def model(contents, **kwargs):
        data = json.loads(contents)
        if "history" in data:
            stage = "resolve"
            response = {"action": "verbatim", "text": ""}
            if data["question"] == FOLLOW_UP:
                assert data["history"][0]["content"] == CEO_QUESTION
                response = {"action": "resolved", "text": RESOLVED}
        elif "claims" in data:
            stage = "verify"
            response = {"supported": [not failure.get("reject")] * len(data["claims"]),
                        "covered": [True] * len(data["supported_parts"]), "missing_parts_are_requests": True}
            if failure.get("shape") and "prior_length_mismatches" not in data:
                response["covered"] = []
        elif "original_query" in data:
            stage = "rewrite"
            response = {"query": ""}
        elif "supported_facts" in data:
            stage = "generate"
            response = assessed_draft(data)["draft"]
            if not combined and failure.get("stage"):
                response["claims"][0]["text"] = "Private unverified draft."
        elif "draft" in kwargs["config"].response_json_schema["properties"]:
            stage = "assess_generate"
            assert kwargs["model"] == "fixture-generation"
            response = assessed_draft(data)
        else:
            stage = "assess"
            response = assessed_draft(data)["assessment"]
        calls.append(stage)
        if hook := failure.get("stage_hook"):
            hook(stage)
        status = failure.get("models", {}).get((stage, kwargs["model"]))
        if status and failure.get("once"):
            del failure["models"][(stage, kwargs["model"])]
        if failure.get("stage") == stage or status:
            httpx.Response(status or 400, request=httpx.Request("POST", "https://example.invalid"),
                           text="Private provider body.").raise_for_status()
        return SimpleNamespace(text=json.dumps(response), usage_metadata=None)

    class Retrieval:
        def hybrid(self, question, *, fusion):
            retrieved.append(question)
            if failure.get("no_hits"):
                return []
            if combined or secondary or mode == "skip_partial":
                if question in {CEO_QUESTION, RESOLVED}:
                    return search.hybrid("leadership co-founders CEO", fusion=fusion)
                return search.hybrid("Cookr delivery", fusion=fusion)
            return search.hybrid(question, fusion=fusion)

    fake = Gemini(SimpleNamespace(models=SimpleNamespace(generate_content=model)), "fixture-generation", "fixture", 12,
                  int(bool(secondary)), secondary_model=secondary)
    threads = MemoryThreads()
    threads.pool = SimpleNamespace(conninfo="host=fixture.neon.tech")
    observations = []
    threads.observations = observations

    def observe(**kwargs):
        observations.append(kwargs)
        return SimpleNamespace(id="fixture", end=lambda: None)

    tracer = SimpleNamespace(start_observation=observe)
    service = ChatService(threads, fake, Retrieval, deadline=55 if mode == "skip_partial" else 30,
                          collection=cloud_demo.DEV_COLLECTION, tracer=tracer)

    @contextmanager
    def factory(*, persistent, secondary_model=None):
        assert persistent
        assert secondary_model == secondary
        yield service

    blob = b"selected PDF fixture"
    monkeypatch.setattr(cloud_demo, "PDF_SHA256", hashlib.sha256(blob).hexdigest())
    monkeypatch.setattr(cloud_demo, "PostgresThreads", MemoryThreads)
    local_search = DocumentSearch(rows, tokenize=cloud_demo.excerpt_tokens)
    monkeypatch.setattr(cloud_demo, "pinned_excerpt_search", lambda: local_search)
    with TestClient(cloud_demo.create_app(factory), base_url="http://localhost") as client:
        selected = client.post("/api/documents", content=blob, headers=HEADERS)
        assert selected.status_code == 201
        yield client, selected.json()["id"], calls, retrieved, failure, threads, rows


def ask(client, document, thread=None, question=QUESTION):
    return client.post(f"/api/documents/{document}/chat",
                       json={"question": question, "thread_id": thread},
                       headers={**HEADERS, "Idempotency-Key": str(uuid4())})


def test_studio_stream_sends_progress_before_verification_and_replays_saved_answer(studio):
    client, document, calls, _, failure, threads, _ = studio
    path = f"/api/documents/{document}/chat/stream"
    headers = {**HEADERS, "Idempotency-Key": str(uuid4()), "Content-Type": "application/json"}
    request_body = json.dumps({"question": QUESTION}).encode()
    saw_progress = Event()
    events = []

    def stage_hook(stage):
        if stage == "verify":
            assert saw_progress.wait(timeout=5), "No progress reached the response while the turn was running."

    failure["stage_hook"] = stage_hook

    async def send(message):
        if message["type"] == "http.response.start":
            assert message["status"] == 200
        elif message.get("body"):
            event = json.loads(message["body"])
            events.append(event)
            if event.get("message") == "Checking the answer against the sources…":
                saw_progress.set()
            if event["type"] == "answer":
                assert len(threads.receipts) == 1

    async def receive():
        return {"type": "http.request", "body": request_body}

    client.portal.call(client.app, {
        "type": "http", "http_version": "1.1", "asgi": {"version": "3.0", "spec_version": "2.4"},
        "method": "POST", "scheme": "http", "path": path, "query_string": b"",
        "headers": [(name.lower().encode(), value.encode()) for name, value in
                    {**headers, "Host": "localhost"}.items()],
        "client": ("127.0.0.1", 12345), "server": ("localhost", 80),
    }, receive, send)

    assert all(event["type"] == "progress" for event in events[:-1])
    assert events[-1]["type"] == "answer"
    answer = events[-1]["data"]
    assert answer["text"] == CLAIM and answer["citations"][0]["page"] == 12
    assert answer["presentation"]["claims"] == [{"text": CLAIM, "citation_indices": [0]}]
    assert {"cloud", "seconds", "elapsed_seconds"}.isdisjoint(answer)
    assert calls == ["assess", "generate", "verify"]

    replay = client.post(path, headers=headers, json={"question": QUESTION})
    assert replay.headers["content-type"].startswith("application/x-ndjson")
    replay_events = [json.loads(line) for line in replay.text.splitlines()]
    assert [event["type"] for event in replay_events] == ["progress", "answer"]
    assert replay_events[-1]["data"] == answer
    assert calls == ["assess", "generate", "verify"]


def test_studio_stream_ends_with_safe_error_and_preserves_excerpt_fallback(studio):
    client, document, _, _, failure, threads, _ = studio
    failure["stage"] = "verify"
    path = f"/api/documents/{document}/chat/stream"
    response = client.post(path, headers={**HEADERS, "Idempotency-Key": str(uuid4())}, json={"question": QUESTION})
    events = [json.loads(line) for line in response.text.splitlines()]
    assert all(event["type"] == "progress" for event in events[:-1])
    assert events[-1]["type"] == "error"
    assert events[-1]["data"]["can_show_excerpts"] is True
    assert {"elapsed_seconds", "node_ms"}.isdisjoint(events[-1]["data"])
    assert "Private" not in response.text
    assert not threads.receipts


@pytest.mark.parametrize("stage", ["resolve", "verify"])
def test_studio_excerpts_after_gemini_failure(studio, stage):
    client, document, calls, retrieved, failure, threads, rows = studio
    thread = ask(client, document).json()["thread_id"] if stage == "resolve" else None
    count = len(retrieved)
    failure["stage"] = stage
    failed = ask(client, document, thread)
    assert failed.status_code == 502
    error = failed.json()
    assert error["code"] == "provider_invalid_request" and error["can_show_excerpts"] is True
    assert error["failed_stage"] == ("validate" if stage == "verify" else stage)
    assert error["provider"]["attempts"][0]["http_status"] == 400
    assert error["trace_id"] and "Private" not in failed.text
    assert len(retrieved) == count + (stage == "verify")
    before = list(calls), list(retrieved), dict(threads.receipts)

    found = client.post(f"/api/documents/{document}/excerpts", json={"question": QUESTION}, headers=HEADERS)
    assert found.status_code == 200
    assert found.json()["excerpts"][0] == {"page": 12, "heading_path": rows[1]["heading_path"],
                                          "source_filename": rows[1]["source_filename"], "text": rows[1]["source_text"]}
    assert "Private" not in found.text
    assert (calls, retrieved, threads.receipts) == before
    if thread:
        with threads.thread(f"cookr-studio:{document}", UUID(thread), uuid4(), timeout=1) as saved:
            assert [turn.content for turn in saved.history()] == [QUESTION, CLAIM]


def test_unrelated_excerpt_is_empty_and_unknown_document_is_rejected(studio):
    client, document, calls, retrieved, _, threads, _ = studio
    path = f"/api/documents/{document}/excerpts"
    response = client.post(path, json={"question": "What is the orbital period of Neptune?"}, headers=HEADERS)
    assert response.json() == {"excerpts": []}
    assert not calls and not retrieved and not threads.receipts
    assert client.post(path, json={"question": QUESTION}).status_code == 403
    assert client.post(f"/api/documents/{uuid4()}/excerpts", json={"question": QUESTION}, headers=HEADERS).status_code == 404


def test_pinned_excerpts_qualify_each_topic_and_merge_unique_chunks(monkeypatch):
    monkeypatch.setenv("COOKR_STUDIO_WARM_NEON", "0")
    pdf = CORPUS_DIR / cloud_demo.PDF_NAME
    if not pdf.is_file() or not (cloud_demo.INPUT_ROOT / "current.json").is_file():
        pytest.skip("Pinned PDF and local ingestion artifacts are required for the corpus regression.")
    search = cloud_demo.pinned_excerpt_search()
    heading = "How do I become a Cookr delivery partner?"
    recruitment, = [row for row in search.rows if row["page"] == 12 and row["heading_path"][-1] == heading]
    leadership, = [row for row in search.rows if row["page"] == 3 and row["heading_path"][-1] == "Who runs Cookr?"]
    cases = [
        ("do drivers get insurance?", [recruitment]),
        ("do delivery partners get insurance", [recruitment]),
        ("do riders get insurance?", [recruitment]),
        ("who is the cofounder and will the cofounder provide insurance for drivers", [leadership, recruitment]),
        ("Who is the CEO of Cookr?", [leadership]),
        ("who is the co-founder and who is the cofounder", [leadership]),
        ("What is the orbital period of Neptune?", []),
    ]
    assert cloud_demo.excerpt_tokens("cofounder co-founder co-founders") == ["cofounder"] * 3

    def no_cloud(**kwargs):
        pytest.fail("The excerpt action must not initialize the cloud service.")

    with TestClient(cloud_demo.create_app(no_cloud), base_url="http://localhost") as client:
        selected = client.post("/api/documents", content=pdf.read_bytes(), headers=HEADERS)
        assert selected.status_code == 201
        path = f"/api/documents/{selected.json()['id']}/excerpts"
        for query, expected in cases:
            response = client.post(path, json={"question": query}, headers=HEADERS)
            assert response.status_code == 200
            assert response.json() == {"excerpts": [
                {"page": row["page"], "heading_path": list(row["heading_path"]),
                 "source_filename": row["source_filename"], "text": row["source_text"]}
                for row in expected
            ]}


def test_studio_success_keeps_verified_response_and_physical_page(studio):
    client, document, calls, _, _, threads, rows = studio
    response = ask(client, document)
    assert response.status_code == 200
    body = response.json()
    assert body["outcome"] == "answer" and body["text"] == CLAIM
    assert body["citations"][0]["page"] == 12 and body["citations"][0]["heading_path"] == rows[1]["heading_path"]
    assert "can_show_excerpts" not in body and calls == ["assess", "generate", "verify"]
    assert len(threads.receipts) == 1


@pytest.mark.parametrize("studio", [True], indirect=True)
def test_combined_studio_ceo_and_contextual_cofounder_followup(studio):
    client, document, calls, retrieved, _, _, _ = studio
    first = ask(client, document, question=CEO_QUESTION)
    assert first.status_code == 200
    body = first.json()
    assert body["outcome"] == "answer" and "Praba Santhanakrishnan" in body["text"]
    assert [citation["page"] for citation in body["citations"]] == [3]
    assert calls == ["assess_generate", "verify"] and retrieved == [CEO_QUESTION]
    calls.clear()
    follow = ask(client, document, body["thread_id"], FOLLOW_UP)
    assert follow.status_code == 200
    assert follow.json()["outcome"] == "answer" and "Nirmalkumar Muthu" in follow.json()["text"]
    assert calls == ["resolve", "assess_generate", "verify"] and retrieved[-1] == RESOLVED


@pytest.mark.parametrize("studio", [True], indirect=True)
def test_combined_studio_cross_page_partial_has_no_rewrite(studio):
    client, document, calls, retrieved, _, _, _ = studio
    response = ask(client, document, question=RIDER_PARTIAL)
    assert response.status_code == 200
    body = response.json()
    assert body["outcome"] == "partial_answer" and CLAIM in body["text"]
    assert "The reference does not specify when insurance starts." in body["text"]
    assert [citation["page"] for citation in body["citations"]] == [11, 12]
    assert calls == ["assess_generate", "verify"] and retrieved == [RIDER_PARTIAL]


@pytest.mark.parametrize("studio", ["skip_partial"], indirect=True)
def test_baseline_skip_partial_rewrite_keeps_rider_verification(studio, capsys):
    client, document, calls, retrieved, _, _, _ = studio
    response = ask(client, document, question=RIDER_PARTIAL)
    assert response.status_code == 200
    result = response.json()
    assert result["outcome"] == "partial_answer" and CLAIM in result["text"]
    assert "The reference does not specify when insurance starts.\nThe reference does not specify the coverage limit." in result["text"]
    assert [citation["page"] for citation in result["citations"]] == [11, 12]
    assert calls == ["assess", "generate", "verify"] and retrieved == [RIDER_PARTIAL]
    output = capsys.readouterr().out
    assert "[Cookr timing]" in output and "[Gemini timing]" in output
    calls.clear()
    denied = ask(client, document, question=UNSUPPORTED)
    assert denied.json()["outcome"] == "insufficient_evidence" and calls == ["assess", "rewrite"]
    first = ask(client, document, question=CEO_QUESTION)
    calls.clear()
    followed = ask(client, document, first.json()["thread_id"], FOLLOW_UP)
    assert followed.status_code == 200 and calls == ["resolve", "assess", "generate", "verify"]
    assert retrieved[-1] == RESOLVED


@pytest.mark.parametrize("studio", [True], indirect=True)
@pytest.mark.parametrize(("question", "outcome", "no_hits", "expected"), [
    (UNSUPPORTED, "insufficient_evidence", False, ["assess_generate"]),
    (UNSUPPORTED, "insufficient_evidence", True, []),
    (CLARIFICATION, "clarification", False, ["assess_generate"]),
])
def test_combined_studio_nonfactual_outcomes(studio, question, outcome, no_hits, expected):
    client, document, calls, retrieved, failure, _, _ = studio
    failure["no_hits"] = no_hits
    response = ask(client, document, question=question)
    assert response.status_code == 200
    assert response.json()["outcome"] == outcome and response.json()["citations"] == []
    assert calls == expected and retrieved == [question]


@pytest.mark.parametrize("studio", [True], indirect=True)
@pytest.mark.parametrize(("case", "expected", "outcome"), [
    ("quote", ["assess_generate", "generate"], "insufficient_evidence"),
    ("reject", ["assess_generate", "verify", "generate", "verify"], "insufficient_evidence"),
    ("shape", ["assess_generate", "verify", "verify"], "answer"),
])
def test_combined_studio_enforces_quote_and_verifier_gates(studio, case, expected, outcome):
    client, document, calls, retrieved, failure, _, _ = studio
    failure[case] = True
    response = ask(client, document, question=CEO_QUESTION)
    assert response.status_code == 200
    body = response.json()
    assert body["outcome"] == outcome and bool(body["citations"]) == (outcome == "answer")
    assert ("Praba Santhanakrishnan" in body["text"]) == (outcome == "answer")
    assert calls == expected and retrieved == [CEO_QUESTION]


@pytest.mark.parametrize("studio", [True], indirect=True)
@pytest.mark.parametrize(("stage", "expected"), [
    ("assess_generate", ["assess_generate"]),
    ("verify", ["assess_generate", "verify"]),
])
def test_combined_studio_provider_failure_keeps_excerpt_action(studio, stage, expected):
    client, document, calls, _, failure, threads, _ = studio
    failure["stage"] = stage
    response = ask(client, document)
    assert response.status_code == 502 and response.json()["can_show_excerpts"] is True
    assert response.json()["provider"]["attempts"][0]["http_status"] == 400
    assert CLAIM not in response.text and "Private provider body" not in response.text and not threads.receipts
    excerpts = client.post(f"/api/documents/{document}/excerpts", json={"question": QUESTION}, headers=HEADERS)
    assert excerpts.status_code == 200 and excerpts.json()["excerpts"][0]["page"] == 12
    assert calls == expected


@pytest.mark.parametrize("studio", ["failover"], indirect=True)
@pytest.mark.parametrize(("stage", "primary", "status", "expected"), [
    ("generate", "fixture-generation", 503, ["assess", "generate", "generate", "verify"]),
    ("verify", "fixture", 504, ["assess", "generate", "verify", "verify"]),
])
def test_studio_stage_failover_reuses_work_and_verifies(studio, stage, primary, status, expected):
    client, document, calls, retrieved, failure, threads, _ = studio
    failure["models"] = {(stage, primary): status}
    response = ask(client, document)
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == CLAIM and body["citations"][0]["page"] == 12
    assert calls == expected and retrieved == [QUESTION]
    primary_span, secondary_span = [span for span in threads.observations if span["name"] == stage]
    assert (primary_span["model"], secondary_span["model"]) == (primary, "gemini-fixture-secondary")
    for span, outcome in ((primary_span, "switched"), (secondary_span, "structured_response_valid")):
        metadata = span["metadata"]
        assert metadata["failover_outcome"] == outcome and metadata["failover_primary_http_status"] == status
        assert "failover_secondary_http_status" not in metadata
        assert metadata["failover_model"] == "gemini-fixture-secondary"
        assert metadata["attempts"] == 1 and metadata["retries"] == 0
    verdict_span = [span for span in threads.observations if span["name"] == "verify"][-1]
    assert verdict_span["metadata"]["covers_supported_parts"] is True
    assert CLAIM not in json.dumps(threads.observations)


@pytest.mark.parametrize("studio", ["failover"], indirect=True)
@pytest.mark.parametrize(("primary_status", "secondary_status", "verify_attempts"), [
    (503, 503, 2), (503, 504, 2), (400, None, 1),
])
def test_studio_verify_failure_with_secondary_stays_fail_closed(studio, primary_status, secondary_status, verify_attempts):
    client, document, calls, retrieved, failure, threads, _ = studio
    failure["models"] = {("verify", "fixture"): primary_status, ("verify", "gemini-fixture-secondary"): secondary_status}
    response = ask(client, document)
    assert response.status_code == (secondary_status or 502)
    body = response.json()
    assert body["can_show_excerpts"] is True and CLAIM not in response.text and not threads.receipts
    if secondary_status:
        assert [attempt["http_status"] for attempt in body["provider"]["attempts"]] == [503, secondary_status]
        expected = "provider_timeout" if secondary_status == 504 else "provider_failure"
        assert body["code"] == body["model_call"]["failover_outcome"] == expected
        assert body["model_call"]["failover_primary_http_status"] == 503
        assert body["model_call"]["failover_secondary_http_status"] == secondary_status
        primary, secondary = [span["metadata"] for span in threads.observations if span["name"] == "verify"]
        assert primary["failover_primary_http_status"] == secondary["failover_primary_http_status"] == 503
        assert "failover_secondary_http_status" not in primary
        assert secondary["failover_secondary_http_status"] == secondary_status
    else:
        assert body["code"] == "provider_invalid_request" and "failover_outcome" not in body["model_call"]
    excerpts = client.post(f"/api/documents/{document}/excerpts", json={"question": QUESTION}, headers=HEADERS)
    assert excerpts.status_code == 200 and excerpts.json()["excerpts"][0]["page"] == 12
    assert calls == ["assess", "generate", *(["verify"] * verify_attempts)] and retrieved == [QUESTION]


@pytest.mark.parametrize("studio", ["failover"], indirect=True)
def test_four_question_studio_smoke_with_fake_providers(studio, capsys):
    client, document, _, retrieved, _, _, _ = studio
    assert run_smoke(client, document, HEADERS) == 0
    assert retrieved == [CEO_QUESTION, RESOLVED, RIDER_PARTIAL, UNSUPPORTED]
    assert capsys.readouterr().out.count("PASS ") == 4


@pytest.mark.parametrize("studio", ["failover"], indirect=True)
def test_studio_smoke_ceo_provider_failure_blocks_only_followup(studio, capsys):
    client, document, _, retrieved, failure, _, _ = studio
    failure.update(models={("assess", "fixture"): 503, ("assess", "gemini-fixture-secondary"): 504}, once=True)
    assert run_smoke(client, document, HEADERS) == 1
    assert retrieved == [CEO_QUESTION, RIDER_PARTIAL, UNSUPPORTED]
    output = capsys.readouterr().out
    assert "PROVIDER FAILURE CEO | HTTP 504" in output
    assert "BLOCKED Co-founder follow-up" in output
    assert "PASS VERIFIED ANSWER Rider insurance" in output
    assert "PASS CORRECT ABSTENTION Unsupported" in output
    assert "verified answers: 1 | correct abstentions: 1 | provider failures: 1 | answer-quality failures: 0 | blocked: 1" in output


@pytest.mark.parametrize("studio", ["failover"], indirect=True)
@pytest.mark.parametrize(("regression", "expected"), [
    ("ceo_quality", "BLOCKED Co-founder follow-up"),
    ("changed_thread", "thread changed"),
    ("wrong_followup", "expected answer content missing"),
])
def test_studio_smoke_requires_passing_ceo_and_contextual_answer(studio, capsys, monkeypatch, regression, expected):
    client, document, _, retrieved, _, _, _ = studio
    post = client.post
    trace_ids = []

    def alter(path, **kwargs):
        response = post(path, **kwargs)
        question = kwargs["json"]["question"]
        body = response.json()
        if question == CEO_QUESTION and regression == "ceo_quality":
            body["text"] = "Incorrect CEO"
        if question == FOLLOW_UP:
            if regression == "changed_thread":
                body["thread_id"] = str(uuid4())
            if regression == "wrong_followup":
                body["text"] = "Incorrect co-founders"
        trace_ids.append(trace_id_for(body["request_id"], body["thread_id"]))
        monkeypatch.setattr(response, "json", lambda: body)
        return response

    monkeypatch.setattr(client, "post", alter)
    assert run_smoke(client, document, HEADERS) == 1
    output = capsys.readouterr().out
    assert expected in output and "answer-quality failures: 1" in output
    assert all(trace_id in output for trace_id in trace_ids)
    assert retrieved == [CEO_QUESTION, *([] if regression == "ceo_quality" else [RESOLVED]), RIDER_PARTIAL, UNSUPPORTED]


@pytest.mark.parametrize(("text", "issues"), [
    ("Insurance is an advertised benefit for riders. Neither the start date nor the coverage limit is stated.", []),
    ("Cookr offers riders insurance. The policy cap is unknown. The PDF doesn't say when coverage takes effect.", []),
    ("The recruitment page lists insurance. The PDF doesn't tell us when it kicks in or the maximum payout.", []),
    ("Cookr offers insurance. The coverage limit is unknown. Coverage starts after registration.",
     ["activation timing not marked uncertain"]),
    ("Cookr advertises insurance. The activation date is unspecified, but the plan has a coverage cap of INR 1,000.",
     ["coverage limit not marked uncertain"]),
    ("The PDF does not establish when insurance starts or how much it covers.", ["advertised insurance omitted"]),
])
def test_studio_smoke_requires_rider_benefit_and_both_unresolved_details(text, issues):
    assert insurance_quality_issues(text) == issues


@pytest.mark.parametrize("studio", ["failover"], indirect=True)
def test_secondary_verifier_rejection_is_not_an_accepted_answer(studio):
    client, document, calls, retrieved, failure, threads, _ = studio
    failure.update(models={("verify", "fixture"): 503}, once=True, reject=True)
    response = ask(client, document)
    assert response.status_code == 200 and response.json()["outcome"] == "insufficient_evidence"
    assert response.json()["citations"] == [] and CLAIM not in response.json()["text"]
    assert calls == ["assess", "generate", "verify", "verify", "generate", "verify"]
    assert retrieved == [QUESTION]
    secondary, = [span for span in threads.observations if span.get("model") == "gemini-fixture-secondary"]
    assert secondary["metadata"]["unsupported_claim_count"] == 1
