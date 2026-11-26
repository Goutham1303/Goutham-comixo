"""Open bounded provider clients and verify the pinned development index."""

from contextlib import ExitStack, contextmanager
from time import perf_counter

import httpx

from rag.indexing.providers import gemini_client, provider_call, qdrant_client
from rag.retrieval.search import ReadOnlyQdrant, Retriever, pin_development_index


@contextmanager
def search_session(plan, settings):
    with ExitStack() as stack:
        qdrant = provider_call("Qdrant client setup", lambda: qdrant_client(settings.index), 0)
        stack.callback(provider_call, "Qdrant client close", qdrant.close, 0)
        reader = ReadOnlyQdrant(qdrant)
        started = perf_counter()
        collection = pin_development_index(reader, plan, settings.index.retries)
        pin = {"qdrant_calls": dict(reader.attempts), "seconds": perf_counter() - started}
        gemini = provider_call("Gemini client setup", lambda: gemini_client(settings.index), 0)
        stack.callback(provider_call, "Gemini client close", gemini.close, 0)
        voyage = stack.enter_context(httpx.Client(
            timeout=settings.index.timeout, follow_redirects=False, trust_env=False,
        ))
        yield Retriever(reader, gemini, voyage, plan, collection, settings), pin
