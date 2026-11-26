
# from time import perf_counter
# from uuid import uuid4

# from rag.agent.contracts import ChatRequest
# from rag.agent.errors import ChatError
# from rag.agent.service import live_service
# from rag.storage.chat import MemoryThreads



# def main():
#     owner = "terminal-test-user"
#     thread_id = None

#     print("\n=== Cookr RAG Interactive Chat ===")
#     print("Ask questions about Cookr.")
#     print("Type 'exit' to stop.\n")

#     with live_service(
#         persistent=False,
#         threads=MemoryThreads()
#     ) as service:

#         while True:
#             question = input("\nYou: ").strip()

#             if question.lower() in ("exit", "quit"):
#                 print("\nSession ended.")
#                 break

#             if not question:
#                 continue

#             request = ChatRequest(
#                 question=question,
#                 thread_id=thread_id
#             )

#             telemetry = {}
#             started_at = perf_counter()

#             try:
#                 response = service.run(
#                     owner,
#                     request,
#                     uuid4(),
#                     telemetry=telemetry
#                 )

#                 thread_id = response.thread_id

#                 print("\nCookr:")
#                 print(response.text)

#                 print("\nOutcome:", response.outcome)

#                 if response.citations:
#                     print("\nCitations:")
#                     for citation in response.citations:
#                         print(citation.model_dump())

#             except ChatError as exc:
#                 print("\nAgent error:", str(exc))
#                 print("Trace ID:", getattr(exc, "trace_id", None))

#             except Exception as exc:
#                 print(
#                     "\nUnexpected error:",
#                     type(exc).__name__,
#                     str(exc)
#                 )

#             finally:
#                 total_ms = (perf_counter() - started_at) * 1000

#                 print(f"\n{'=' * 45}")
#                 print(f"TOTAL LATENCY: {total_ms:.2f} ms")
#                 print(f"{'=' * 45}")

#                 # Individual LangGraph node timings
#                 node_timings = telemetry.get("node_ms", {})

#                 if node_timings:
#                     print("\nSTAGE BREAKDOWN:")

#                     for stage, durations in node_timings.items():
#                         for attempt, duration in enumerate(durations, 1):
#                             print(
#                                 f"{stage} #{attempt}: "
#                                 f"{duration:.2f} ms"
#                             )

#                     graph_total = sum(
#                         sum(durations)
#                         for durations in node_timings.values()
#                     )

#                     print(f"Graph node time: {graph_total:.2f} ms")

#                 # Gemini API call information
#                 model_calls = telemetry.get("model_calls", [])

#                 if model_calls:
#                     print("\nMODEL CALLS:")

#                     for call in model_calls:
#                         print(
#                             f"Stage: {call['stage']} | "
#                             f"Model: {call['model']} | "
#                             f"Attempts: {call['attempts']} | "
#                             f"Tokens: {call.get('usage', {})}"
#                         )

#                 failed_stage = telemetry.get("failed_stage")

#                 if failed_stage:
#                     print(f"\nFailed stage: {failed_stage}")

#                 print(f"{'=' * 45}")


# if __name__ == "__main__":
#     main()



import argparse
from time import perf_counter
from uuid import uuid4
import json

from rag.agent.contracts import ChatRequest
from rag.agent.errors import ChatError
from rag.agent.service import live_service
from rag.storage.chat import MemoryThreads
from rag.agent.service import live_service, trace_id_for


def print_call_diagnostics(call):
    diagnostic = call.get("diagnostic", {})

    if not diagnostic:
        print("  No diagnostic metadata available.")
        return

    print("\n  REQUEST DIAGNOSTICS:")
    print(f"  Schema: {diagnostic.get('schema_name')}")
    print(f"  Schema SHA256: {diagnostic.get('schema_sha256')}")
    print(
        f"  Contents size: "
        f"{diagnostic.get('contents_utf8_bytes')} bytes"
    )
    print(
        f"  Instruction size: "
        f"{diagnostic.get('instruction_utf8_bytes')} bytes"
    )

    attempts = diagnostic.get("attempts", [])

    for attempt in attempts:
        print(f"\n  Attempt #{attempt.get('attempt')}")
        print(f"    Timeout: {attempt.get('timeout_ms')} ms")
        print(f"    MIME type: {attempt.get('response_mime_type')}")
        print(
            f"    Max output tokens: "
            f"{attempt.get('max_output_tokens')}"
        )
        print(f"    Thinking level: {attempt.get('thinking_level')}")

        print(f"    HTTP status: {attempt.get('http_status')}")
        print(f"    Provider code: {attempt.get('provider_code')}")
        print(f"    Provider reason: {attempt.get('provider_reason')}")
        print(
            f"    Field violations: "
            f"{attempt.get('field_violations', [])}"
        )


def diagnose_rider_insurance(service):
    diagnostic = {}
    telemetry = {}
    request = ChatRequest(
        question=(
            "I’m considering becoming a Cookr delivery partner. If I download the "
            "Delivery Partner app, submit my registration details, and collect the "
            "Cookr bag and T-shirt, can I assume my insurance is already active and "
            "know how much it covers? Use both the onboarding illustration and the "
            "rider recruitment section. Cite the PDF page and heading for each, "
            "and tell me which details I’d still need to confirm with Cookr."
        )
    )
    try:
        response = service.run("terminal-test-user", request, uuid4(), telemetry=telemetry, local_diagnostic=diagnostic)
    except ChatError as exc:
        for path, max_length in getattr(exc, "assessment_length_limits", ()):
            print(f"Assessment field {path} (maximum {max_length} characters)")
        raise
    finally:
        pages = diagnostic.get("assessment_pages")
        for call in telemetry.get("model_calls", []):
                if call["stage"] == "assess":
                    info = call.get("diagnostic", {})
                    print(f"Assessment schema SHA-256: {info.get('schema_sha256')}")
                    for attempt in info.get("attempts", []):
                        print(
                            f"  Attempt {attempt['attempt']}: "
                            f"timeout_ms={attempt.get('timeout_ms')}, "
                            f"http_status={attempt.get('http_status')}"
                        )
                    if call.get("assessment_fallback_reason"):
                        print(f"  Fallback: {call['assessment_fallback_reason']}")
        print("Final assessment input evidence")
        for page in (11, 12):
            status = "not reached" if pages is None else "present" if page in pages else "absent"
            print(f"  PDF page {page}: {status}")
        print("Supported parts used for verification (in order)")
        for index, part in enumerate(diagnostic.get("supported_parts", []), 1):
            citations = ", ".join(f"{key} (PDF page {page})" for key, page in part["evidence"])
            print(f"  {index}. {part['text']} [{citations}]")
        print("Missing parts")
        for index, part in enumerate(diagnostic.get("missing_parts", []), 1):
            print(f"  {index}. {part}")
        for draft in diagnostic.get("drafts", []):
            print(f"{draft['label']} draft")
            for claim in draft["claims"]:
                print(f"  {claim['text']} [cited PDF pages: {claim['pages']}]")
            print(f"  covered: {draft.get('covered', 'unavailable')}")
    print("Final answer")
    print(response.text)
    print(f"Trace ID: {trace_id_for(response.request_id, response.thread_id)}")
    # for call in telemetry.get("model_calls", []):
    #     if call["stage"] == "assess":
    #         info = call.get("diagnostic", {})
    #         print(f"Assessment schema SHA-256: {info.get('schema_sha256')}")
    #         for attempt in info.get("attempts", []):
    #             print(
    #                 f"  Attempt {attempt['attempt']}: "
    #                 f"timeout_ms={attempt.get('timeout_ms')}, "
    #                 f"http_status={attempt.get('http_status')}"
    #             )
    #         if call.get("assessment_fallback_reason"):
    #             print(f"  Fallback: {call['assessment_fallback_reason']}")
    return response


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnose-rider-insurance", action="store_true",
                        help="Run one live rider-insurance turn and print its local verification diagnostic.")
    args = parser.parse_args()
    if args.diagnose_rider_insurance:
        try:
            with live_service(persistent=False, threads=MemoryThreads()) as service:
                response = diagnose_rider_insurance(service)
                print(f"Outcome: {response.outcome}")
        except ChatError as exc:
            print(f"Agent error: {exc.code} — {exc}")
            diagnostic = getattr(exc, "provider_diagnostic", None)
            if diagnostic:
                print(json.dumps(diagnostic, indent=2))
            return 1
        return 0
    owner = "terminal-test-user"
    thread_id = None

    print("\n=== Cookr RAG Interactive Chat ===")
    print("Ask questions about Cookr.")
    print("Type 'exit' to stop.\n")

    with live_service(
        persistent=False,
        threads=MemoryThreads()
    ) as service:

        while True:
            question = input("\nYou: ").strip()

            if question.lower() in ("exit", "quit"):
                print("\nSession ended.")
                break

            if not question:
                continue

            request = ChatRequest(
                question=question,
                thread_id=thread_id
            )

            telemetry = {}
            started_at = perf_counter()

            try:
                response = service.run(
                    owner,
                    request,
                    uuid4(),
                    telemetry=telemetry
                )

                thread_id = response.thread_id

                print("\nCookr:")
                print(response.text)

                print("\nOutcome:", response.outcome)

                if response.citations:
                    print("\nCitations:")
                    for citation in response.citations:
                        print(citation.model_dump())

            except ChatError as exc:
                print("\nAgent error:", str(exc))
                print("Trace ID:", getattr(exc, "trace_id", None))

            except Exception as exc:
                print(
                    "\nUnexpected error:",
                    type(exc).__name__,
                    str(exc)
                )

            finally:
                total_ms = (perf_counter() - started_at) * 1000

                print(f"\n{'=' * 45}")
                print(f"TOTAL LATENCY: {total_ms:.2f} ms")
                print(f"{'=' * 45}")

                # Individual LangGraph node timings
                node_timings = telemetry.get("node_ms", {})

                if node_timings:
                    print("\nSTAGE BREAKDOWN:")

                    for stage, durations in node_timings.items():
                        for attempt, duration in enumerate(durations, 1):
                            print(
                                f"{stage} #{attempt}: "
                                f"{duration:.2f} ms"
                            )

                    graph_total = sum(
                        sum(durations)
                        for durations in node_timings.values()
                    )

                    print(f"Graph node time: {graph_total:.2f} ms")

                # Gemini API call information and failed-stage diagnostics
                model_calls = telemetry.get("model_calls", [])
                failed_stage = telemetry.get("failed_stage")

                if model_calls:
                    print("\nMODEL CALLS:")

                    for call in model_calls:
                        print(
                            f"\nStage: {call['stage']} | "
                            f"Model: {call['model']} | "
                            f"Attempts: {call['attempts']} | "
                            f"Tokens: {call.get('usage', {})}"
                        )

                        # if call["stage"] == failed_stage:
                        #     print_call_diagnostics(call)
                        if call["attempts"] > 1 or call["stage"] == failed_stage:
                            print_call_diagnostics(call)

                if failed_stage:
                    print(f"\nFailed stage: {failed_stage}")

                print(f"{'=' * 45}")


if __name__ == "__main__":
    raise SystemExit(main())
