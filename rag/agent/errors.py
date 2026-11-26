"""Safe errors shared by the chat service and its adapters."""


class ChatError(Exception):
    def __init__(self, code, status, detail, *, retryable=False):
        super().__init__(detail)
        self.code, self.status, self.retryable = code, status, retryable


def deadline_error():
    return ChatError("deadline_exceeded", 504, "The chat request exceeded its deadline.", retryable=True)


def invalid_model(stage=None, problem="schema or invariants"):
    context = f" ({stage}: {problem})" if stage else ""
    return ChatError("invalid_model_response", 502, f"The model returned an invalid structured response{context}.")
