import json

import httpx
import pytest

from evals.answers import load_checkpoint, run_batch
from rag.indexing.inputs import IndexingError
from rag.indexing.providers import PAUSE_ON_THROTTLE, ProviderError, provider_call
from scripts.defer_answer_case import recover
from scripts.import_answer_checkpoint import import_case


@pytest.mark.parametrize("mismatch", [None, "expected_stage", "pause_case", "pause_http", "failure_http", "failure_stage",
                                     "row_case"])
def test_defer_saved_validate_failure_keeps_verify_records(tmp_path, mismatch):
    path = tmp_path / "checkpoint.json"
    case_id = "cookr-027"
    identity = {"split": "dev", "judge_enabled": False, "case_ids": [case_id, "other"]}
    calls = [
        {"stage": "verify", "attempts": 1, "usage": {}, "diagnostic": {
            "stage": "verify", "attempts": [{"http_status": status}],
        }} for status in (None, 400)
    ]
    failure = {"stage": "validate", "http": 400}
    pause = {**failure, "case_id": case_id}
    row = {"case_id": case_id, "workflow_status": "failed", "judge_status": "pending", "failure": failure,
           "workflow": {"model_calls": calls}}
    stage = "validate"
    if mismatch == "expected_stage":
        stage = "verify"
    elif mismatch == "pause_case":
        pause["case_id"] = "other"
    elif mismatch == "pause_http":
        pause["http"] = 503
    elif mismatch == "failure_http":
        failure["http"] = 503
    elif mismatch == "failure_stage":
        failure["stage"] = "verify"
    elif mismatch == "row_case":
        row["case_id"] = "other"
    path.write_text(json.dumps({"identity": identity, "pause": pause, "cases": {case_id: row}}))
    original = path.read_bytes()
    if mismatch:
        with pytest.raises(IndexingError, match="expected checkpoint stage"):
            recover(path, case_id, expected_stage=stage)
        assert path.read_bytes() == original
        assert list(tmp_path.iterdir()) == [path]
        return

    backup, summary = recover(path, case_id, expected_stage=stage)
    result = load_checkpoint(path, identity)
    assert backup.read_bytes() == original and result["pause"] is None
    assert result["cases"][case_id] == {**row, "workflow_status": "deferred", "judge_status": "disabled"}
    assert summary["provider_attempts"]["verify"] == 2

    def fake(other):
        assert other["id"] == "other"
        return {"failure": {"http": 503}}

    run_batch([{"id": case_id}, {"id": "other"}], result, lambda: None, fake, None, 2)
    assert result["cases"]["other"]["workflow_status"] == "failed"


def test_defer_preserves_both_failures_and_resume_skips_case_until_retry(tmp_path):
    case = "cookr-023"
    checkpoint = tmp_path / "checkpoint.json"
    probe = tmp_path / "probe.json"
    ids = [case, "cookr-018", "cookr-022"]
    identity = {"candidate": {"source_sha256": "unchanged"}, "golden_sha256": "golden",
                "judge_enabled": False, "split": "dev", "case_ids": ids}

    def failure(case_id, *statuses):
        return {"case_id": case_id, "workflow_status": "failed", "judge_status": "pending", "seconds": 1,
                "failure": {"http": statuses[-1], "stage": "assess"}, "workflow": {"model_calls": [
                    {"stage": "assess", "usage": {}, "attempts": len(statuses), "diagnostic": {
                        "attempts": [{"http_status": status} for status in statuses],
                    }},
                ]}}

    rows = {case: failure(case, 503, 400), ids[1]: failure(ids[1], 429), ids[2]: failure(ids[2], 500)}
    pause = {"case_id": case, "stage": "assess", "http": 400}
    main = {"identity": identity, "cases": rows, "pause": pause}
    checkpoint.write_text(json.dumps(main))
    original = checkpoint.read_bytes()
    latest = failure(case, 503, 503)
    probe.write_text(json.dumps({"identity": {**identity, "case_ids": [case]}, "cases": {case: latest}}))
    probe_original = probe.read_bytes()
    checkpoint.write_text(json.dumps({**main, "pause": {**pause, "case_id": ids[1]}}))
    with pytest.raises(IndexingError, match="must own"):
        recover(checkpoint, case, probe=probe)
    checkpoint.write_bytes(original)

    backup, summary = recover(checkpoint, case, probe=probe)
    assert backup.read_bytes() == original and probe.read_bytes() == probe_original
    result = load_checkpoint(checkpoint, identity)
    assert result["pause"] is None and summary["completed_cases"] == 0
    assert result["cases"][case] == {
        **latest, "workflow_status": "deferred", "judge_status": "disabled", "past_attempts": [rows[case]],
    }
    assert summary["provider_attempts"]["assess"] == 6
    assert all(result["cases"][case_id] == rows[case_id] for case_id in ids[1:])

    called = []

    def fake_provider(row):
        called.append(row["id"])
        return failure(row["id"], 503)

    cases = [{"id": case_id} for case_id in ids]
    run_batch(cases, result, lambda: None, fake_provider, None, 3)
    assert called == ids[1:]
    recover(checkpoint, case)
    run_batch(cases, load_checkpoint(checkpoint, identity), lambda: None, fake_provider, None, 1)
    assert called[-1] == case


@pytest.mark.parametrize("paused_case", ["fixture", "other"])
def test_checkpoint_import_preserves_history_and_originals(tmp_path, paused_case):
    case_id = "fixture"
    source = tmp_path / "probe.json"
    destination = tmp_path / "checkpoint.json"
    identity = {"candidate": {"source_sha256": "unchanged"}, "golden_sha256": "golden",
                "judge_enabled": False, "split": "dev", "case_ids": [case_id, "other"]}
    common = {"case_id": case_id, "seconds": 1, "workflow": {}, "follow_up": False,
              "expected_outcome": "insufficient_evidence"}
    failed = {**common, "workflow_status": "failed", "failure": {"http": 400}}
    success = {**common, "workflow_status": "complete", "judge_status": "inapplicable",
               "outcome_match": True, "citation_checks": [], "citation_contract_valid": True,
               "response": {"outcome": "insufficient_evidence", "text": "Unavailable.", "citations": [],
                            "request_id": "00000000-0000-0000-0000-000000000001",
                            "thread_id": "00000000-0000-0000-0000-000000000002"}}
    pause = {"case_id": paused_case, "http": 400}
    destination.write_text(json.dumps({"identity": identity, "cases": {case_id: failed}, "pause": pause}))
    original = destination.read_bytes()
    probe = {"identity": {**identity, "case_ids": [case_id]}, "cases": {case_id: success}}
    source.write_text(json.dumps(probe))
    for key, value in {"candidate": {}, "golden_sha256": "other", "split": "held_out", "judge_enabled": True}.items():
        source.write_text(json.dumps({**probe, "identity": {**probe["identity"], key: value}}))
        with pytest.raises(IndexingError, match="identities differ"):
            import_case(source, destination, case_id)
        assert destination.read_bytes() == original
    source.write_text(json.dumps(probe))
    probe_original = source.read_bytes()

    backup, summary = import_case(source, destination, case_id)
    result = load_checkpoint(destination, identity)
    assert summary["completion"] == {"count": 1, "denominator": 2, "rate": 0.5}
    assert result["cases"][case_id] == {**success, "past_attempts": [failed]}
    assert result["pause"] == (None if paused_case == case_id else pause)
    assert backup.read_bytes() == original
    assert source.read_bytes() == probe_original


def test_resume_retries_only_judge_and_validates_identity(tmp_path):
    path = tmp_path / "checkpoint.json"
    config = {"model": "a", "case_ids": ["a", "b"]}
    state = load_checkpoint(path, config)
    cases = [{"id": "a"}, {"id": "b"}]
    calls = []

    def save():
        path.write_text(json.dumps(state))

    def answer(case):
        calls.append(case["id"])
        return {"response": {"outcome": "answer"}}

    def throttled(case, row):
        row["judge_failure"] = {"http": 429, "stage": "eval_judge"}

    run_batch(cases, state, save, answer, throttled, 2)
    assert state["pause"]["case_id"] == "a" and calls == ["a"]
    state = load_checkpoint(path, config)
    run_batch(cases, state, save, answer, lambda c, r: r.update(judgment={}), 1)
    assert calls == ["a"] and state["cases"]["a"]["judge_status"] == "complete"
    run_batch(cases, state, save, answer, None, 1)
    assert calls == ["a", "b"]
    for incompatible in [{"model": "other"}, {"case_ids": ["a"]}]:
        with pytest.raises(IndexingError, match="mismatch"):
            load_checkpoint(path, {**config, **incompatible})


@pytest.mark.parametrize("status", [400, 429])
def test_provider_pause_and_retry_hint(status):
    calls = []

    def fail():
        calls.append(1)
        httpx.Response(status, headers={"retry-after": "7"}, request=httpx.Request("POST", "https://example.invalid")
                       ).raise_for_status()

    token = PAUSE_ON_THROTTLE.set(True)
    try:
        with pytest.raises(ProviderError) as error:
            provider_call("test", fail, 3)
    finally:
        PAUSE_ON_THROTTLE.reset(token)
    assert calls == [1] and error.value.retry_after == 7 and error.value.reason == f"HTTP {status}"



def test_invalid_request_stays_paused_and_does_not_attempt_next_case():
    cases = [{"id": "one"}, {"id": "two"}]
    state = {"cases": {}, "pause": None}
    calls = []

    def invalid(case):
        calls.append(case["id"])
        return {"failure": {"code": "provider_invalid_request", "http": 400, "stage": "generate"}}

    for _ in range(2):
        run_batch(cases, state, lambda: None, invalid, None, 2)
    assert calls == ["one"] and "two" not in state["cases"]
    assert state["pause"]["stage"] == "generate"


def test_embedding_timeout_uses_remaining_turn_budget():
    from collections import Counter
    from types import SimpleNamespace

    from rag.indexing.providers import PROVIDER_GUARD, embed

    def embedding(**kwargs):
        assert kwargs["config"].http_options.timeout == 125
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1, 0])])

    token = PROVIDER_GUARD.set(lambda: 0.125)
    try:
        result = embed(SimpleNamespace(models=SimpleNamespace(embed_content=embedding)), ["fiction"],
                       SimpleNamespace(embedding_model="synthetic", dimensions=2),
                       task="RETRIEVAL_QUERY", operation="test", counters=Counter(), retries=0)
    finally:
        PROVIDER_GUARD.reset(token)
    assert result == [[1, 0]]



def test_qdrant_quota_exception_is_sanitized_and_honors_hint():
    from qdrant_client.common.client_exceptions import ResourceExhaustedResponse

    def exhausted():
        raise ResourceExhaustedResponse("sensitive SDK response", 12)

    with pytest.raises(ProviderError) as error:
        provider_call("Qdrant search", exhausted, 1)
    assert error.value.reason == "HTTP 429" and error.value.retry_after == 12
    assert "sensitive" not in str(error.value)



def test_qdrant_http_timeout_includes_index_pin_and_subsecond_budget():
    from rag.indexing.providers import PROVIDER_GUARD, bound_qdrant_request

    seen = []

    def respond(request):
        seen.append(request.extensions["timeout"])
        return httpx.Response(200)

    token = PROVIDER_GUARD.set(lambda: 0.25)
    try:
        with httpx.Client(transport=httpx.MockTransport(respond), timeout=httpx.Timeout(12, connect=0.1),
                          event_hooks={"request": [bound_qdrant_request]}) as client:
            client.get("https://example.invalid/aliases")
    finally:
        PROVIDER_GUARD.reset(token)
    assert seen == [{"connect": 0.1, "read": 0.25, "write": 0.25, "pool": 0.25}]

