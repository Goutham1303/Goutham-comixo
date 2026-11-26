"""Gemini structured output and metadata-only usage collection."""

import hashlib
import json
from functools import cache
from time import monotonic, sleep

from google.genai import types
from pydantic import ValidationError

from rag.agent.contracts import AssessedDraft, Assessment, Verification
from rag.agent.errors import ChatError, deadline_error, invalid_model
from rag.indexing.providers import (
    ProviderError,
    gemini_failure_details,
    provider_call,
)

FAILOVER_STATUSES = {503, 504}
FAILOVER_REASONS = {f"HTTP {status}" for status in FAILOVER_STATUSES}


def service_provider_error(failure):
    for reason, code, status in [("HTTP 429", "provider_throttled", 429), ("HTTP 400", "provider_invalid_request", 502)]:
        if failure.reason == reason:
            error = ChatError(code, status, str(failure), retryable=status == 429)
            error.retry_after = getattr(failure, "retry_after", None)
            return error
    if failure.reason == "request timed out" or failure.reason == "HTTP 504":
        return ChatError("provider_timeout", 504, str(failure), retryable=True)
    return ChatError("provider_failure", 503 if failure.retryable else 502, str(failure), retryable=failure.retryable)


@cache
def provider_schema(model):
    # Keep semantic shape and required fields. The local validator enforces
    # bounds without burdening the provider's structured-decoding grammar.
    local_constraints = {"title", "minLength", "maxLength", "minItems", "maxItems", "pattern"}

    def compact(value):
        if isinstance(value, dict):
            return {key: compact(item) for key, item in value.items() if key not in local_constraints}
        if isinstance(value, list):
            return [compact(item) for item in value]
        return value

    return compact(model.model_json_schema())


def assessment_length_limits(errors):
    for error in errors:
        if error["type"] != "string_too_long":
            continue
        match error["loc"]:
            case ("supported_facts", int(index), "statement"):
                path = f"supported_facts[{index}].statement"
            case ("requested_details", int(index), "detail"):
                path = f"requested_details[{index}].detail"
            case ("clarification",):
                path = "clarification"
            case _:
                continue
        yield path, error["ctx"]["max_length"]


def verifier_field_paths(errors):
    for error in errors:
        match error["loc"]:
            case ("supported" | "covered" | "missing_parts_are_requests",) as path:
                yield path[0]
            case ("supported" | "covered" as field, int(index)):
                yield f"{field}[{index}]"


def assessment_field_paths(errors):
    for error in errors:
        match error["loc"]:
            case ("outcome" | "clarification" | "supported_facts" | "requested_details",) as path:
                yield path[0]
            case ("supported_facts" | "requested_details" as field, int(index)):
                yield f"{field}[{index}]"
            case ("supported_facts", int(index), "statement" | "evidence_ids" as field):
                yield f"supported_facts[{index}].{field}"
            case ("supported_facts", int(index), "evidence_ids", int(evidence_index)):
                yield f"supported_facts[{index}].evidence_ids[{evidence_index}]"
            case ("requested_details", int(index), "detail" | "status" as field):
                yield f"requested_details[{index}].{field}"


class Gemini:
    minimum_timeout_seconds = 10

    def __init__(self, client, generation, grading, timeout, retries, *, secondary_model=None):
        self.client = client
        self.generation = generation
        self.grading = grading
        self.timeout, self.retries = timeout, retries
        self.secondary_model = secondary_model

    def ask(self, stage, instruction, schema, data, turn):
        model = self.generation if stage in {"generate", "assess_generate"} else self.grading
        secondary = self.secondary_model if self.retries and self.secondary_model != model else None
        if secondary and any(call["stage"] == stage and call.get("failover_outcome") == "switched" for call in turn.calls):
            secondary = None
        call_index = len(turn.calls)
        stop_on = FAILOVER_REASONS if secondary else ()
        try:
            return self._ask_model(model, stage, instruction, schema, data, turn, self.retries, stop_on)
        except ChatError:
            primary = turn.calls[call_index]
            attempts = primary["diagnostic"]["attempts"]
            status = attempts[-1].get("http_status") if attempts else None
            if not secondary or status not in FAILOVER_STATUSES or primary["attempts"] > self.retries:
                raise
            primary["failover_primary_http_status"] = status
            primary["failover_model"] = secondary
            primary["failover_outcome"] = "skipped_deadline"
            failover_delay = 0.5
            if self.timeout < self.minimum_timeout_seconds or turn.deadline - monotonic() < (
                self.minimum_timeout_seconds + failover_delay
            ):
                raise
            sleep(failover_delay)
            primary["failover_outcome"] = "switched"
            secondary_index = len(turn.calls)
            failover_outcome = "internal_error"
            try:
                result = self._ask_model(secondary, stage, instruction, schema, data, turn, 0)
            except ChatError as secondary_error:
                failover_outcome = secondary_error.code
                if hasattr(secondary_error, "provider_diagnostic"):
                    secondary_error.provider_diagnostic = {
                        **secondary_error.provider_diagnostic,
                        "attempts": [
                            {**attempt, "model": call["model"]}
                            for call in turn.calls[call_index:] for attempt in call["diagnostic"]["attempts"]
                        ],
                    }
                raise
            else:
                failover_outcome = "structured_response_valid"
                return result
            finally:
                if len(turn.calls) > secondary_index:
                    secondary_call = turn.calls[secondary_index]
                    secondary_call.update(
                        failover_primary_http_status=status, failover_model=secondary, failover_outcome=failover_outcome,
                    )
                    secondary_attempts = secondary_call["diagnostic"]["attempts"]
                    if secondary_attempts and secondary_attempts[-1].get("http_status") is not None:
                        secondary_call["failover_secondary_http_status"] = secondary_attempts[-1]["http_status"]

    def _ask_model(self, model, stage, instruction, schema, data, turn, retries, stop_on=()):
        metadata = {"stage": stage, "model": model, "attempts": 0, "usage": {}}
        turn.calls.append(metadata)

        contents = json.dumps(data, ensure_ascii=False)
        response_schema = provider_schema(schema)
        encoded_schema = json.dumps(response_schema, sort_keys=True, separators=(",", ":")).encode()
        attempts = []
        diagnostic = {"stage": stage, "schema_name": schema.__name__, "schema_sha256": hashlib.sha256(encoded_schema).hexdigest(),
                      "contents_utf8_bytes": len(contents.encode()), "instruction_utf8_bytes": len(instruction.encode()),
                      "attempts": attempts}
        metadata["diagnostic"] = diagnostic
        base_config = types.GenerateContentConfig(
            system_instruction=instruction, response_mime_type="application/json",
            response_json_schema=response_schema, max_output_tokens=2500,
            thinking_config=types.ThinkingConfig(thinking_level="LOW"),
        )

        def request():
            timeout_ms = int(min(self.timeout, turn.deadline - monotonic()) * 1000)
            if timeout_ms < self.minimum_timeout_seconds * 1000:
                raise deadline_error()
            config = base_config.model_copy(update={"http_options": types.HttpOptions(timeout=timeout_ms)})
            metadata["attempts"] += 1
            attempt = {"attempt": len(attempts) + 1, "timeout_ms": timeout_ms,
                       "response_mime_type": config.response_mime_type, "max_output_tokens": config.max_output_tokens,
                       "thinking_level": config.thinking_config.thinking_level.value}
            attempts.append(attempt)
            sdk_started = monotonic()
            try:
                return self.client.models.generate_content(model=model, contents=contents, config=config)
            except Exception as exc:
                attempt.update(gemini_failure_details(exc))
                if model == "gemini-3.5-flash-lite" and attempt.get("http_status") == 503:
                    message = getattr(exc, "message", "")
                    message = " ".join(message.split())[:400] if isinstance(message, str) else ""
                    print(
                        f"[Gemini HTTP 503] {stage} / {model} / "
                        f"attempt {attempt['attempt']} / timeout {timeout_ms} ms: "
                        f"{message or 'no SDK message'}",
                        flush=True,
                    )
                raise
            finally:
                sdk_ms = (monotonic() - sdk_started) * 1000
                print(
                    f"[Gemini timing] {stage} / {model} / "
                    f"attempt {attempt['attempt']} / {sdk_ms:.0f} ms",
                    flush=True,
                )
        try:
            response = provider_call(f"Gemini {stage} ({model})", request, retries, stop_on=stop_on)
        except ProviderError as exc:
            error = service_provider_error(exc)
            error.provider_diagnostic = diagnostic
            raise error from None
        usage = response.usage_metadata
        if usage:
            metadata["usage"] = {
                name: value for name, value in (
                    ("input", usage.prompt_token_count), ("output", usage.candidates_token_count),
                    ("total", usage.total_token_count), ("thoughts", usage.thoughts_token_count),
                ) if type(value) is int and value >= 0
            }
        try:
            return schema.model_validate_json(response.text or "", strict=True)
        except ValidationError as exc:
            errors = exc.errors(include_input=False, include_url=False)
            codes = sorted({detail["type"] for detail in errors})
            error = invalid_model(stage, ", ".join(codes))
            if stage == "assess" and schema is Assessment:
                error.assessment_length_limits = tuple(assessment_length_limits(errors))
                metadata["validation_error_types"] = codes
                metadata["validation_field_paths"] = sorted(set(assessment_field_paths(errors)))
            if stage == "verify" and schema is Verification:
                metadata["validation_error_types"] = codes
                metadata["validation_field_paths"] = sorted(set(verifier_field_paths(errors)))
            if stage == "assess_generate" and schema is AssessedDraft:
                metadata["validation_error_types"] = codes
                assessment_errors = [
                    {**detail, "loc": detail["loc"][1:]}
                    for detail in errors if detail["loc"][:1] == ("assessment",)
                ]
                metadata["validation_field_paths"] = sorted({
                    f"assessment.{path}" for path in assessment_field_paths(assessment_errors)
                } | {detail["loc"][0] for detail in errors if detail["loc"] in {("assessment",), ("draft",)}})
            raise error from None
        except (TypeError, ValueError) as exc:
            if (stage, schema) in (("verify", Verification), ("assess", Assessment), ("assess_generate", AssessedDraft)):
                metadata["validation_error_types"] = [type(exc).__name__]
                metadata["validation_field_paths"] = []
            raise invalid_model(stage) from None
