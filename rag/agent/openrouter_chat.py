"""OpenRouter chat completions for the existing structured RAG stages."""

import hashlib
import json
from time import monotonic

from pydantic import ValidationError

from rag.agent.errors import ChatError, invalid_model
from rag.agent.gemini import provider_schema, service_provider_error
from rag.indexing.providers import ProviderError, provider_call, provider_failure


class OpenRouterChat:
    def __init__(self, client, model, timeout, retries):
        self.client = client
        self.generation = self.grading = model
        self.timeout = timeout
        self.retries = retries

    def ask(self, stage, instruction, schema, data, turn):
        model = self.generation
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
        }
        call_index = len(turn.calls)
        turn.calls.append(metadata)

        def request():
            timeout = min(self.timeout, turn.guard())
            number = len(attempts) + 1
            attempt = {"attempt": number, "timeout_ms": int(timeout * 1000)}
            attempts.append(attempt)
            metadata["attempts"] = number
            started = monotonic()
            status = "ok"
            try:
                response = self.client.with_options(timeout=timeout).chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": instruction},
                        {"role": "user", "content": contents},
                    ],
                    max_tokens=2500,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"name": schema.__name__, "schema": shape, "strict": True},
                    },
                    extra_body={"provider": {"require_parameters": True}},
                )
                if response.usage is not None:
                    metadata["usage"] = {
                        "input": response.usage.prompt_tokens,
                        "output": response.usage.completion_tokens,
                        "total": response.usage.total_tokens,
                    }
                if turn.debug_calls is not None:
                    choice = response.choices[0] if response.choices else None
                    turn.debug_calls.setdefault(call_index, {}).setdefault("responses", []).append({
                        "attempt": number,
                        "model": response.model,
                        "finish_reason": choice.finish_reason if choice else None,
                        "text": choice.message.content if choice else None,
                    })
                if not response.choices or response.choices[0].finish_reason != "stop":
                    raise invalid_model(stage, "OpenRouter returned no complete response")
                return schema.model_validate_json(response.choices[0].message.content or "", strict=True)
            except ValidationError:
                status = "invalid structured response"
                raise invalid_model(stage, "OpenRouter output failed Cookr schema validation") from None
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
                print(
                    f"[OpenRouter timing] {stage} / {model} / attempt {number} / {elapsed:.0f} ms / {status}",
                    flush=True,
                )

        try:
            return provider_call(f"OpenRouter {stage} ({model})", request, self.retries)
        except ProviderError as exc:
            error = service_provider_error(exc)
            error.provider_diagnostic = diagnostic
            raise error from None
