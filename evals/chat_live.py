"""Check the development API, Neon restart behavior and Langfuse export."""

import argparse
import json
import os
import subprocess
import sys
from secrets import token_hex
from time import sleep
from uuid import uuid4

from fastapi.testclient import TestClient
from langfuse import Langfuse

from evals.answers import GOLDEN_PATH, OUTPUT, PHASE6, candidate, selection
from evals.benchmark import write_json
from rag.agent.service import suppress_provider_logs, trace_id_for
from rag.agent.settings import langfuse_settings, settings_values
from rag.api.main import create_app
from rag.indexing.providers import PAUSE_ON_THROTTLE


def worker():
    requests = json.load(sys.stdin)
    headers = {"Authorization": "Bearer " + os.environ["COOKR_DEV_AUTH_TOKEN"]}
    results = {}
    with TestClient(create_app(), raise_server_exceptions=False) as client:
        for item in requests:
            body = {"question": item["question"]}
            if "thread_id" in item:
                body["thread_id"] = item["thread_id"]
            response = client.post("/v1/chat", json=body, headers={**headers, "Idempotency-Key": item["id"]})
            results[item["name"]] = {"status": response.status_code, "body": response.json()}
    print(json.dumps(results, ensure_ascii=True))


def new_process(requests, environment):
    run = subprocess.run(
        [sys.executable, "-m", "evals.chat_live", "--worker"],
        input=json.dumps(requests), capture_output=True, text=True, env=environment, timeout=105, check=False,
    )
    if run.returncode:
        raise RuntimeError("development API worker failed")
    return json.loads(run.stdout)


def observe(request_id, thread_id):
    config = langfuse_settings(settings_values())
    if config is None:
        return {"status": "unconfigured"}
    public, secret, url = config
    try:
        client = Langfuse(public_key=public, secret_key=secret, base_url=url, environment="dev",
                          timeout=5, tracing_enabled=False)
        trace_id = trace_id_for(request_id, thread_id)
        for _ in range(6):
            observations = client.api.observations.get_many(
                trace_id=trace_id, fields="core,basic,io,metadata,model,usage",
            ).data
            root = next((entry for entry in observations if entry.name == "cookr-chat"), None)
            if root is not None:
                metadata = root.metadata if isinstance(root.metadata, dict) else {}
                return {
                    "status": "observed", "trace_id": trace_id, "observation_count": len(observations),
                    "metadata_only": all(entry.input is None and entry.output is None for entry in observations),
                    "resolution": metadata.get("resolution"),
                }
            sleep(2)
        return {"status": "trace_not_visible", "trace_id": trace_id}
    except Exception:  # noqa: BLE001 - SDK trace lookup can contain sensitive details
        return {"status": "trace_lookup_failed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--partial", action="store_true", help="only the development rider insurance question")
    args = parser.parse_args()
    suppress_provider_logs()
    if args.worker:
        PAUSE_ON_THROTTLE.set(True)
        worker()
        return 0
    environment = {**os.environ, "COOKR_DEV_AUTH_TOKEN": token_hex(24)}
    if args.partial:
        config = candidate()
        case, = selection(GOLDEN_PATH.read_bytes(), "dev", "cookr-027", False)
        assert case["expected_outcome"] == "partial_answer" and not case.get("prior_turns")
        key = str(uuid4())
        report = {"case_id": case["id"], "candidate": config, "request_id": key}
        try:
            api = new_process([{"name": "partial", "id": key, "question": case["question"]}], environment)["partial"]
            body = api["body"]
            report.update(api=api, trace_id=trace_id_for(key, body["thread_id"])
                          if api["status"] == 200 else body.get("trace_id"))
            report["partial_with_citations"] = (api["status"] == 200 and body.get("outcome") == "partial_answer"
                                                and bool(body.get("citations")))
        except Exception:  # noqa: BLE001 - protect worker and provider diagnostics
            report["error"] = "API worker or transport failed"
        PHASE6.mkdir(parents=True, exist_ok=True)
        path = PHASE6 / f"partial-{key}.json"
        write_json(path, report)
        print(path, report.get("api", {}).get("status"), report.get("partial_with_citations"))
        return 0 if report.get("partial_with_citations") else 2
    initial = {
        "name": "unsupported", "id": str(uuid4()),
        "question": "What fixed commission percentage does Cookr deduct from every home-chef order?",
    }
    supported = {"name": "supported", "id": str(uuid4()),
                 "question": "Can a subscriber choose which meals to receive and adjust delivery days?"}
    report = {}
    try:
        first = new_process([supported, initial], environment)
        report["initial_api"] = first
        if first["unsupported"]["status"] == 200:
            thread_id = first["unsupported"]["body"]["thread_id"]
            follow = {
                "name": "follow_up", "id": str(uuid4()), "thread_id": thread_id,
                "question": "Does that fixed percentage apply across all cities?",
            }
            second = new_process([{**initial, "name": "replay"}, follow], environment)
            report["restarted_api"] = second
            report["receipt_recovered"] = second["replay"] == first["unsupported"]
            report["follow_up_trace"] = observe(follow["id"], thread_id)
            report["history_resolution_verified"] = (
                second["follow_up"]["status"] == 200
                and second["follow_up"]["body"].get("thread_id") == thread_id
                and report["follow_up_trace"].get("resolution") == "resolved"
            )
        report["cited_api_answer_verified"] = (
            first["supported"]["status"] == 200 and first["supported"]["body"].get("outcome") == "answer"
            and any(citation["page"] == 7 for citation in first["supported"]["body"]["citations"])
        )
    except Exception:  # noqa: BLE001 - keep subprocess output and transport credentials private
        report["error"] = "Development API verification failed during local or provider IO."
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"api-live-{uuid4().hex}.json"
    write_json(path, report)
    compact = {key: value for key, value in report.items() if key not in {"initial_api", "restarted_api"}}
    for name in ("initial_api", "restarted_api"):
        if name in report:
            compact[name] = {key: {"status": item["status"],
                                   "outcome_or_error": item["body"].get("outcome") or item["body"].get("error")}
                             for key, item in report[name].items()}
    print(json.dumps(compact, indent=2, ensure_ascii=True))
    print(f"Development API report: {path}")
    return 0 if report.get("cited_api_answer_verified") and report.get("history_resolution_verified") else 2


if __name__ == "__main__":
    raise SystemExit(main())
