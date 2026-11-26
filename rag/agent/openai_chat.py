import json
from time import monotonic, sleep

from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError
from pydantic import ValidationError

from rag.agent.errors import ChatError, deadline_error, invalid_model


class OpenAIChat:
    def __init__(self, client, model, timeout, retries):
        self.client = client
        self.generation = model
        self.grading = model
        self.timeout = timeout
        self.retries = retries

    def ask(self, stage, instruction, schema, data, turn):
        model = self.generation
        metadata = {"stage": stage, "model": model, "attempts": 0, "usage": {}}
        turn.calls.append(metadata)

        for attempt in range(self.retries + 1):
            turn.guard()
            remaining = min(self.timeout, turn.deadline - monotonic())
            if remaining <= 0:
                raise deadline_error()

            metadata["attempts"] += 1
            try:
                response = self.client.with_options(timeout=remaining).responses.parse(
                    model=model,
                    instructions=instruction,
                    input=json.dumps(data, ensure_ascii=False),
                    text_format=schema,
                    store=False,
                )
            except APITimeoutError:
                status, reason, retryable = 504, "request timed out", True
            except APIConnectionError:
                status, reason, retryable = 503, "connection failed", True
            except APIStatusError as exc:
                code = exc.status_code
                retryable = code in {408, 429, 500, 502, 503, 504}
                status = 504 if code in {408, 504} else (503 if retryable else 502)
                reason = f"HTTP {code}"
            except ValidationError:
                raise invalid_model(stage, "structured output failed validation") from None
            except APIError:
                raise ChatError(
                    "provider_failure", 502, f"OpenAI {stage} failed."
                ) from None
            else:
                turn.guard()
                if response.usage is not None:
                    metadata["usage"] = {
                        "input": response.usage.input_tokens,
                        "output": response.usage.output_tokens,
                        "total": response.usage.total_tokens,
                    }

                if response.status != "completed" or response.output_parsed is None:
                    raise invalid_model(stage, "OpenAI returned no complete parsed response")

                return response.output_parsed

            turn.guard()
            if not retryable or attempt == self.retries:
                raise ChatError(
                    "provider_timeout" if status == 504 else "provider_failure",
                    status,
                    f"OpenAI {stage} ({model}) failed ({reason}, {attempt + 1} attempt(s)).",
                    retryable=retryable,
                ) from None

            delay = min(0.5 * 2**attempt, 2.0)
            if monotonic() + delay >= turn.deadline:
                raise deadline_error()
            sleep(delay)