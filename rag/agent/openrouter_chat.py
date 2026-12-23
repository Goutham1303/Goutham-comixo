"""OpenRouter chat completions for the existing structured RAG stages."""

import hashlib
import json
from contextlib import contextmanager
from time import monotonic

import httpx
from pydantic import ValidationError

from rag.agent.errors import ChatError, invalid_model
from rag.agent.provider_support import provider_schema, service_provider_error, structured_output_error
from rag.indexing.providers import ProviderError, provider_call, provider_failure

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/"


class OpenRouterChat:
    def __init__(self, client, model, timeout, retries):
        self.client = client
        self.model = model
        self.timeout = timeout
        self.retries = retries

    def ask(self, stage, instruction, schema, data, turn):
        model = self.model
        output_limit = turn.execution.output_limit(stage)
        contents = json.dumps(data, ensure_ascii=False)
        shape = provider_schema(schema)
        fingerprint = hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()
        attempts = []
        diagnostic = {
            "stage": stage,
            "schema_name": schema.__name__,
            "schema_sha256": fingerprint,
            "attempts": attempts,
        }
        metadata = {
            "stage": stage, "model": model, "attempts": 0, "usage": {}, "diagnostic": diagnostic,
            "max_output_tokens": output_limit,
        }
        call_index = len(turn.calls)
        turn.record_call(metadata)

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": contents},
            ],
            "max_tokens": output_limit,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": shape, "strict": True},
            },
            # Mandatory for every attempt; never relax privacy on fallback or retry.
            "provider": {
                "require_parameters": True,
                "data_collection": "deny",
                "zdr": True,
            },
        }

        def request():
            timeout = min(self.timeout, turn.guard())
            # Reserve immediately before dispatch, including failed HTTP attempts.
            turn.execution.start_attempt(stage)
            number = len(attempts) + 1
            attempt = {"attempt": number, "timeout_ms": int(timeout * 1000)}
            attempts.append(attempt)
            metadata["attempts"] = number
            started = monotonic()
            status = "ok"
            try:
                response = self.client.post("chat/completions", json=payload, timeout=timeout)
                response.raise_for_status()
                try:
                    body = response.json()
                    choice = body["choices"][0]
                    finish_reason = choice["finish_reason"]
                    content = choice["message"].get("content")
                except (AttributeError, ValueError, IndexError, KeyError, TypeError):
                    metadata["structured_failure_kind"] = "invalid_envelope"
                    raise invalid_model(stage, "OpenRouter returned no complete response") from None

                # Whitelist known finish reasons; never export provider-supplied arbitrary text.
                safe_reason = finish_reason if isinstance(finish_reason, str) and finish_reason in {
                    "stop", "length", "content_filter", "tool_calls", "function_call", "error",
                } else "unknown"
                attempt["finish_reason"] = metadata["finish_reason"] = safe_reason
                usage = body.get("usage")
                if isinstance(usage, dict):
                    metadata["usage"] = {
                        key: count for key, field in (
                            ("input", "prompt_tokens"), ("output", "completion_tokens"), ("total", "total_tokens"),
                        ) if type(count := usage.get(field)) is int and count >= 0
                    }
                if turn.debug_calls is not None:
                    turn.debug_calls.setdefault(call_index, {}).setdefault("responses", []).append({
                        "attempt": number, "model": body.get("model"),
                        "finish_reason": finish_reason, "text": content,
                    })
                if finish_reason != "stop" or not isinstance(content, str) or not content:
                    metadata["structured_failure_kind"] = (
                        "output_limit" if safe_reason == "length" else
                        "incomplete_response" if safe_reason != "stop" else "empty_content"
                    )
                    raise invalid_model(stage, "OpenRouter returned no complete response")
                return schema.model_validate_json(content, strict=True)
            except ValidationError as exc:
                status = "invalid structured response"
                metadata["structured_failure_kind"] = (
                    "invalid_json" if any(e["type"] == "json_invalid" for e in exc.errors(include_input=False))
                    else "schema_validation"
                )
                raise structured_output_error(exc, stage, schema, metadata) from None
            except ChatError:
                status = "invalid structured response"
                raise
            except Exception as exc:
                status, _ = provider_failure(exc)
                if status.startswith("HTTP "):
                    attempt["http_status"] = int(status[5:])
                raise
            finally:
                elapsed = (monotonic() - started) * 1000
                attempt["elapsed_ms"] = round(elapsed, 3)
                attempt["status"] = status
                print(
                    f"[OpenRouter timing] {stage} / {model} / attempt {number} / {elapsed:.0f} ms / {status}",
                    flush=True,
                )

        try:
            return provider_call(
                f"OpenRouter {stage} ({model})", request, turn.execution.transport_retries(self.retries),
            )
        except ProviderError as exc:
            error = service_provider_error(exc)
            error.provider_diagnostic = diagnostic
            raise error from None


@contextmanager
def openrouter_chat(settings):
    with httpx.Client(
        base_url=OPENROUTER_BASE_URL,
        headers={"Authorization": f"Bearer {settings.api_key}"},
        follow_redirects=False,
    ) as client:
        yield OpenRouterChat(client, settings.model, settings.provider_timeout, settings.retries)
