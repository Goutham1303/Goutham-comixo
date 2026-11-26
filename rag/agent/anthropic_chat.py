"""Claude text adapter for the Cookr chat graph."""

import hashlib
import json

from anthropic import APIStatusError
from pydantic import ValidationError

from rag.agent.errors import invalid_model
from rag.agent.gemini import service_provider_error
from rag.indexing.providers import ProviderError, provider_call


class AnthropicChat:
    def __init__(self, client, model, timeout, retries):
        self.client = client
        self.model = model
        self.timeout = timeout
        self.retries = retries

    def ask(self, stage, instruction, schema, data, turn):
        contents = json.dumps(data, ensure_ascii=False)
        encoded_schema = json.dumps(
            schema.model_json_schema(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        attempts = []
        diagnostic = {
            "stage": stage,
            "schema_name": schema.__name__,
            "schema_sha256": hashlib.sha256(encoded_schema).hexdigest(),
            "attempts": attempts,
        }
        metadata = {
            "stage": stage,
            "model": self.model,
            "attempts": 0,
            "usage": {},
            "diagnostic": diagnostic,
        }
        turn.calls.append(metadata)

        def request():
            timeout = min(self.timeout, turn.guard())
            attempt = {
                "attempt": len(attempts) + 1,
                "timeout_ms": int(timeout * 1000),
            }
            attempts.append(attempt)
            metadata["attempts"] = len(attempts)

            try:
                return self.client.with_options(timeout=timeout).messages.parse(
                    model=self.model,
                    max_tokens=2500,
                    system=instruction,
                    messages=[{"role": "user", "content": contents}],
                    output_format=schema,
                )
            except APIStatusError as exc:
                attempt["http_status"] = exc.status_code
                raise
            except (ValidationError, json.JSONDecodeError):
                raise invalid_model(stage, "Claude returned invalid structured output") from None

        try:
            response = provider_call(
                f"Claude {stage} ({self.model})", request, self.retries
            )
        except ProviderError as exc:
            error = service_provider_error(exc)
            error.provider_diagnostic = diagnostic
            raise error from None

        if response.stop_reason in {"refusal", "max_tokens", "model_context_window_exceeded"}:
            raise invalid_model(stage, f"Claude stopped with {response.stop_reason}")

        usage = response.usage
        metadata["usage"] = {
            "input": usage.input_tokens,
            "output": usage.output_tokens,
            "total": usage.input_tokens + usage.output_tokens,
        }

        blocks = [block.text for block in response.content if block.type == "text"]
        if len(blocks) != 1:
            raise invalid_model(stage, "Claude did not return one JSON text block")

        try:
            return schema.model_validate_json(blocks[0], strict=True)
        except ValidationError:
            raise invalid_model(stage, "Claude output failed Cookr schema validation") from None