"""Run four chat checks against a running localhost Cookr Cloud Studio."""

import argparse
import re
from collections import Counter
from uuid import uuid4

import httpx
from pydantic import ValidationError

from cookr_studio.cloud_demo import PDF_NAME
from evals.validate import CORPUS_DIR
from rag.agent.contracts import ChatResponse

RIDER_QUESTION = (
    "I’m considering becoming a Cookr delivery partner. If I download the "
    "Delivery Partner app, submit my registration details, and collect the "
    "Cookr bag and T-shirt, can I assume my insurance is already active and "
    "know how much it covers? Use both the onboarding illustration and the "
    "rider recruitment section. Cite the PDF page and heading for each, "
    "and tell me which details I’d still need to confirm with Cookr."
)

QUESTIONS = (
    ("CEO", "Who is the CEO of Cookr?", "answer", {3}, ("praba santhanakrishnan",)),
    ("Co-founder follow-up", "Who founded it with him?", "answer", {3}, ("kandasamy", "nirmalkumar muthu")),
    (
        "Rider insurance",
        RIDER_QUESTION, "partial_answer", {11, 12}, (),
    ),
    ("Unsupported", "What is the orbital period of Neptune?", "insufficient_evidence", set(), ()),
)

INSURANCE_OFFER = re.compile(
    r"\b(?:advertises?|offers?|lists?|promotes?)\b[^.;\n]{0,70}\binsurance\b|"
    r"\binsurance\b[^.;\n]{0,45}\b(?:advertised|offered|listed|promoted)\b"
)
NEGATED_OFFER = re.compile(r"(?:\bnot\b|n['’]t\b|\bnever\b)[^.;\n]{0,20}\b(?:advertis\w*|offer\w*|list\w*|promot\w*)\b")
UNCERTAINTY = re.compile(
    r"\b(?:unspecified|unstated|unknown|unclear|unconfirmed|silent on|confirm with cookr|"
    r"need to confirm|have to confirm)\b|"
    r"(?:\bnot\b|n['’]t\b)[^.;\n]{0,20}\b"
    r"(?:specif\w*|establish\w*|stat\w*|say|tell|provid\w*|giv\w*|list\w*|disclos\w*|confirm\w*|publish\w*|"
    r"indicat\w*|mention\w*|determin\w*|know|infer)\b|"
    r"\b(?:no|neither)\b[^.;\n]{0,100}\b(?:specified|stated|given|published|disclosed)\b"
)
ACTIVATION_TIMING = re.compile(
    r"\b(?:activation|effective|start)[ -](?:date|time|timing)\b|"
    r"\bwhen\b[^.;\n]{0,65}\b(?:activat\w*|active|start\w*|begin\w*|takes? effect|kicks? in)\b|"
    r"\b(?:insurance|coverage) activation\b"
)
COVERAGE_LIMIT = re.compile(
    r"\b(?:limits?|caps?)\b|\b(?:coverage|insurance|policy) (?:amount|maximum)\b|"
    r"\bhow much\b[^.;\n]{0,40}\bcover\w*\b|\bmaximum (?:amount|coverage|benefit|payout)\b"
)


def insurance_quality_issues(content):
    clauses = re.split(r"[.!?\n]+|\s+but\s+", content.casefold())
    unresolved = [clause for clause in clauses if UNCERTAINTY.search(clause)]
    return [
        label for present, label in (
            (any(INSURANCE_OFFER.search(clause) and not NEGATED_OFFER.search(clause) for clause in clauses),
             "advertised insurance omitted"),
            (any(ACTIVATION_TIMING.search(clause) for clause in unresolved), "activation timing not marked uncertain"),
            (any(COVERAGE_LIMIT.search(clause) for clause in unresolved), "coverage limit not marked uncertain"),
        ) if not present
    ]


def run_smoke(client, document, headers):
    ceo_thread = None
    counts = Counter()
    for label, question, expected, expected_pages, terms in QUESTIONS:
        follow_up = label == "Co-founder follow-up"
        if follow_up and ceo_thread is None:
            counts["blocked"] += 1
            print(f"BLOCKED {label} | CEO check did not pass")
            continue
        try:
            response = client.post(
                f"/api/documents/{document}/chat",
                json={"question": question, "thread_id": ceo_thread if follow_up else None},
                headers={**headers, "Idempotency-Key": str(uuid4())},
            )
        except httpx.HTTPError:
            counts["request failures"] += 1
            print(f"REQUEST FAILURE {label} | localhost request failed | trace unavailable")
            continue
        try:
            body = response.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        if response.is_error:
            code = body.get("code")
            code = code if isinstance(code, str) and code else "request_failed"
            provider_failure = code.startswith("provider_") or code in {"invalid_model_response", "deadline_exceeded"}
            category = "provider failures" if provider_failure else "request failures"
            counts[category] += 1
            print(f"{'PROVIDER' if provider_failure else 'REQUEST'} FAILURE {label} | HTTP {response.status_code} | {code}"
                  f" | stage {body.get('failed_stage')} | trace {body.get('trace_id')}"
                  f" | excerpts {body.get('can_show_excerpts', False)}")
            continue
        cloud = body.get("cloud")
        cloud = cloud if isinstance(cloud, dict) else {}
        raw_calls = cloud.get("model_calls")
        model_calls = [
            call for call in raw_calls
            if isinstance(call, dict) and isinstance(call.get("stage"), str) and isinstance(call.get("model"), str)
            and type(call.get("attempts")) is int
        ] if isinstance(raw_calls, list) else []
        trace = cloud.get("trace_id") or body.get("trace_id")
        try:
            answer = ChatResponse.model_validate({key: value for key, value in body.items() if key != "cloud"})
        except ValidationError:
            counts["answer-quality failures"] += 1
            print(f"ANSWER-QUALITY FAILURE {label} | invalid chat response | trace {trace}")
            continue
        pages = {citation.page for citation in answer.citations}
        issues = []
        if answer.outcome != expected:
            issues.append(f"expected {expected}")
        if (expected_pages and not expected_pages <= pages) or (not expected_pages and pages):
            issues.append(f"expected PDF pages {sorted(expected_pages)}")
        if any(term not in answer.text.casefold() for term in terms):
            issues.append("expected answer content missing")
        if label == "Rider insurance":
            issues.extend(insurance_quality_issues(answer.text))
        if follow_up:
            if str(answer.thread_id) != ceo_thread:
                issues.append("thread changed")
            if not any(call["stage"] == "resolve" and call["attempts"] > 0 for call in model_calls):
                issues.append("resolve did not run")
        if issues:
            counts["answer-quality failures"] += 1
            status = "ANSWER-QUALITY FAILURE"
        elif expected_pages:
            counts["verified answers"] += 1
            status = "PASS VERIFIED ANSWER"
            if label == "CEO":
                ceo_thread = str(answer.thread_id)
        else:
            counts["correct abstentions"] += 1
            status = "PASS CORRECT ABSTENTION"
        calls = ", ".join(f"{call['stage']}={call['model']}({call['attempts']})"
                          for call in model_calls)
        details = f" | {', '.join(issues)}" if issues else ""
        print(f"{status} {label} | {answer.outcome} | PDF pages {sorted(pages)} | {calls} | trace {trace}{details}")
    print("Summary | " + " | ".join(f"{category}: {counts[category]}" for category in (
        "verified answers", "correct abstentions", "provider failures", "answer-quality failures",
        "blocked", "request failures",
    )))
    return int(counts["verified answers"] + counts["correct abstentions"] != len(QUESTIONS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--live", action="store_true", required=True, help="Send four chat requests to localhost.")
    args = parser.parse_args()
    base_url = f"http://127.0.0.1:{args.port}"
    headers = {"Origin": base_url, "X-Cookr-Studio": "1"}
    try:
        with httpx.Client(base_url=base_url, trust_env=False, timeout=180) as client:
            selected = client.post("/api/documents", headers={**headers, "Content-Type": "application/pdf"},
                                   content=(CORPUS_DIR / PDF_NAME).read_bytes())
            if selected.status_code != 201:
                print(f"FAIL PDF selection | HTTP {selected.status_code}")
                return 1
            return run_smoke(client, selected.json()["id"], headers)
    except (OSError, ValueError, httpx.HTTPError):
        print("FAIL Could not read the pinned PDF or complete a request to localhost Studio.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
