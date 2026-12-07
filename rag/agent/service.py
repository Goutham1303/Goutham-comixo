"""Answer execution, successful-turn commits and private metadata tracing."""

import hashlib
import logging
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from time import monotonic, time_ns

from anthropic import Anthropic
from langfuse import Langfuse
from langgraph.errors import GraphRecursionError
from openai import OpenAI
from psycopg import Error
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

from evals.validate import MANIFEST_PATH
from rag.agent.anthropic_chat import AnthropicChat
from rag.agent.errors import ChatError, deadline_error
from rag.agent.gemini import Gemini, service_provider_error
from rag.agent.graph import Turn, answer
from rag.agent.openai_chat import OpenAIChat
from rag.agent.openrouter_chat import OpenRouterChat
from rag.agent.settings import (
    chat_provider_settings,
    chat_settings,
    langfuse_settings,
    settings_values,
)
from rag.indexing.inputs import ENV_PATH, INPUT_ROOT, IndexingError, load_index_input
from rag.indexing.providers import (
    ProviderError,
    gemini_client,
    provider_call,
    qdrant_client,
)
from rag.indexing.uploads import UploadIndex
from rag.retrieval.search import (
    ReadOnlyQdrant,
    Retriever,
    load_search_settings,
    pin_development_index,
)
from rag.storage.chat import PostgresThreads


def suppress_provider_logs():
    for name in ("dotenv", "google_genai", "google.genai", "qdrant_client", "httpx", "httpx2",
                 "httpcore", "openai", "langfuse", "opentelemetry", "psycopg.pool", "psycopg"):
        logging.getLogger(name).setLevel(logging.CRITICAL + 1)


def trace_id_for(request_id, thread_id):
    return hashlib.sha256(f"{thread_id}/{request_id}".encode()).hexdigest()[:32]


class TimedObservations:
    """Start Langfuse spans in execution order and attach final metadata later."""

    def __init__(self, tracer, trace_id):
        self.tracer = tracer
        self.context = {"trace_id": trace_id}
        self.root = self.start("cookr-chat")
        self.calls = {}
        self.ends = {}
        self.active_call = None
        self.sequence = 0
        if self.root is not None:
            self.context["parent_span_id"] = self.root.id

    def start(self, name, **kwargs):
        try:
            return self.tracer.start_observation(name=name, trace_context=dict(self.context), **kwargs)
        except Exception:  # noqa: BLE001 - telemetry must not interrupt chat
            return None

    @staticmethod
    def finish(observation, *, end_time=None, **kwargs):
        try:
            observation.update(**kwargs)
        except Exception:  # noqa: BLE001 - always attempt to close the span
            pass
        try:
            observation.end(end_time=end_time)
        except Exception:  # noqa: BLE001 - telemetry must not interrupt chat
            pass

    def start_child(self, name, **kwargs):
        self.sequence += 1
        if self.root is not None:
            return self.start(name, metadata={"execution_order": self.sequence}, **kwargs)
        return None

    def start_call(self, index, metadata):
        self.finish_call(time_ns())
        observation = self.start_child(metadata["stage"], as_type="generation", model=metadata["model"])
        if observation is not None:
            self.calls[index] = (observation, self.sequence)
            self.active_call = index

    def finish_call(self, ended):
        if self.active_call is not None:
            self.ends[self.active_call] = ended
            self.active_call = None

    def start_retrieval(self):
        observation = self.start_child("retrieve", as_type="retriever")
        return (observation, self.sequence) if observation is not None else None

    def finish_retrieval(self, retrieval, content):
        observation, sequence = retrieval
        payload = {"input": {"query": content[0]}, "output": content[1]} if content is not None else {}
        self.finish(observation, metadata={"execution_order": sequence}, **payload)


class ChatService:
    def __init__(self, threads, model, retriever_factory, *, deadline=30, recursion_limit=16,
                 collection=None, tracer=None, embedding_model=None, uploads=None, trace_content=False, enforce_scope=False, timed_traces=False):
        self.threads, self.model, self.retriever_factory = threads, model, retriever_factory
        self.deadline, self.recursion_limit = deadline, recursion_limit
        self.collection, self.tracer, self.embedding_model = collection, tracer, embedding_model
        self.uploads = uploads
        self.trace_content = trace_content
        self.enforce_scope = enforce_scope
        self.timed_traces = timed_traces

    def record(self, turn, result, error, telemetry):
        embedding_attempts = sum(getattr(turn.retriever, "gemini_attempts", {}).values())
        qdrant_attempts = getattr(getattr(turn.retriever, "reader", None), "attempts", {}).get("query_points", 0)
        metadata = {
            "request_id": str(turn.request_id), "collection": getattr(turn.retriever, "collection", self.collection),
            "outcome": result.outcome if result else error,
            "resolution": turn.resolution,
            "failed_stage": turn.failed_stage,
            "node_ms": turn.timings,
            "embedding_model": self.embedding_model,
            "embedding_attempts": embedding_attempts, "qdrant_search_attempts": qdrant_attempts,
            "transport_retries": (
                sum(max(0, call["attempts"] - 1) for call in turn.calls)
                + max(0, embedding_attempts - len(turn.timings.get("retrieve", [])))
                + max(0, qdrant_attempts - len(turn.timings.get("retrieve", [])))
            ),
            "cited_chunk_ids": [citation.chunk_id for citation in result.citations] if result else [],
            "model_calls": turn.calls,
        }
        if telemetry is not None:
            telemetry.update(metadata)
        if self.tracer is None:
            return
        finished_at = time_ns()
        try:
            # Keep individual metadata values below the SDK's size limit.
            trace_meta = {key: value for key, value in metadata.items()
                          if key not in {"model_calls", "cited_chunk_ids", "node_ms"}}
            trace_meta.update({f"{name}_ms": times for name, times in turn.timings.items()})
            trace_meta.update({
                f"cited_chunk_{n}": value for n, value in enumerate(metadata["cited_chunk_ids"], 1)
            })
            trace_id = trace_id_for(turn.request_id, turn.thread_id)
            root_content = {}
            if turn.debug_calls is not None:
                trace_meta["trace_content"] = True
                root_content["output"] = result.model_dump(mode="json") if result else {"error_code": error}
            trace = turn.trace_observations
            if trace is not None:
                root = trace.root
                if root is None:
                    return
            else:
                root = self.tracer.start_observation(
                    name="cookr-chat", trace_context={"trace_id": trace_id}, metadata=trace_meta, **root_content,
                )
            try:
                if trace is None:
                    for query, chunks in turn.debug_retrievals:
                        self.tracer.start_observation(
                            name="retrieve", as_type="retriever",
                            trace_context={"trace_id": trace_id, "parent_span_id": root.id},
                            input={"query": query}, output=chunks,
                        ).end()
                for index, call in enumerate(turn.calls):
                    call_meta = {"attempts": call["attempts"], "retries": max(0, call["attempts"] - 1)}
                    for key in ("failover_primary_http_status", "failover_secondary_http_status",
                                "failover_model", "failover_outcome"):
                        if key in call:
                            call_meta[key] = call[key]
                    if call["stage"] in {"assess", "assess_generate", "verify"}:
                        for key in ("validation_error_types", "validation_field_paths"):
                            if key in call:
                                call_meta[key] = call[key]
                    if call["stage"] == "assess" and "assessment_fallback_reason" in call:
                        call_meta["assessment_fallback_reason"] = call["assessment_fallback_reason"]
                    if call["stage"] == "verify":
                        for key in ("unsupported_claim_count", "covers_supported_parts", "missing_parts_are_requests",
                                    "uncovered_part_count", "coverage_exact_match_corrections",
                                    "verification_length_field", "verification_expected_length",
                                    "verification_actual_length", "verification_shape_retry"):
                            if key in call:
                                call_meta[key] = call[key]
                    content = {}
                    if turn.debug_calls is not None:
                        debug = turn.debug_calls.get(index, {})
                        content = {key: debug[key] for key in ("input", "output") if key in debug}
                        if "responses" in debug:
                            content["output"] = {
                                "parsed": content.get("output"),
                                "provider_responses": debug["responses"],
                            }
                    if trace is not None:
                        started = trace.calls.get(index)
                        if started is not None:
                            observation, sequence = started
                            call_meta["execution_order"] = sequence
                            trace.finish(observation, end_time=trace.ends.get(index),
                                         metadata=call_meta, usage_details=call["usage"], **content)
                    else:
                        observation = self.tracer.start_observation(
                            name=call["stage"], as_type="generation",
                            trace_context={"trace_id": trace_id, "parent_span_id": root.id},
                            model=call["model"], usage_details=call["usage"],
                            metadata=call_meta, **content,
                        )
                        observation.end()
            finally:
                if trace is not None:
                    trace.finish(root, end_time=finished_at, metadata=trace_meta, **root_content)
                else:
                    root.end()
        except Exception:  # noqa: BLE001 - an exporter failure cannot replace the answer
            return

    def run(self, owner, request, request_id, *, deadline=None, prior_turns=None, telemetry=None, local_diagnostic=None,
            combined_answer=False, skip_partial_rewrite=False, retriever_factory=None, company_name=None):
        deadline = deadline if deadline is not None else monotonic() + self.deadline
        if deadline <= monotonic():
            raise deadline_error()
        # turn, result, error = None, None, "internal_error"
        # try:
        #     with self.threads.thread(owner, request.thread_id, request_id, timeout=deadline - monotonic()) as thread:
        #         replay = thread.replay(request_id, request.question)
        #         if replay is not None:
        #             return replay
        #         history = thread.history()
        #         if prior_turns is not None:
        #             history = prior_turns
        #         turn = Turn(self.model, self.retriever_factory(), request_id, thread.id, deadline,
        #                     local_diagnostic=local_diagnostic)
        #         result = answer(request.question, history, turn, self.recursion_limit, combined_answer=combined_answer)
        #         thread.commit(request.question, history, result, turn.guard)
        #         # For Postgres, failure here rolls the receipt and checkpoint back together.
        #         turn.guard()
        #     return result
        turn, result, error = None, None, "internal_error"
        run_started = last_mark = monotonic()
        timings_ms = {}

        def mark(name):
            nonlocal last_mark
            now = monotonic()
            timings_ms[name] = (now - last_mark) * 1000
            last_mark = now

        try:
            with self.threads.thread(owner, request.thread_id, request_id, timeout=deadline - monotonic()) as thread:
                mark("thread_enter")
                replay = thread.replay(request_id, request.question)
                mark("replay_lookup")
                if replay is not None:
                    return replay

                history = thread.history()
                mark("history_load")
                if prior_turns is not None:
                    history = prior_turns

                factory = retriever_factory if retriever_factory is not None else self.retriever_factory
                turn = Turn(self.model, factory(), request_id, thread.id, deadline,
                            local_diagnostic=local_diagnostic, enforce_scope=self.enforce_scope,
                            company_name=company_name,
                            debug_calls={} if self.trace_content and self.tracer is not None else None)
                if self.timed_traces and self.tracer is not None:
                    turn.trace_observations = TimedObservations(
                        self.tracer, trace_id_for(request_id, thread.id),
                    )
                mark("turn_setup")
                result = answer(request.question, history, turn, self.recursion_limit, combined_answer=combined_answer,
                                skip_partial_rewrite=skip_partial_rewrite)
                mark("graph")
                thread.commit(request.question, history, result, turn.guard)
                mark("checkpoint_write")
                # For Postgres, failure here rolls the receipt and checkpoint back together.
                turn.guard()
            mark("thread_exit")
            return result
        except ChatError as exc:
            if turn:
                exc.trace_id = trace_id_for(request_id, turn.thread_id)
            result, error = None, exc.code
            raise
        except ProviderError as exc:
            result = None
            failure = service_provider_error(exc)
            error = failure.code
            raise failure from None
        except IndexingError:
            result, error = None, "invalid_retrieval_response"
            raise ChatError(error, 502, "The retrieval provider returned an invalid response.") from None
        except GraphRecursionError:
            result, error = None, "graph_limit"
            raise ChatError(error, 502, "The answer workflow exceeded its graph step limit.") from None
        except (Error, PoolTimeout):
            result, error = None, "checkpoint_unavailable"
            if monotonic() >= deadline:
                raise deadline_error() from None
            raise ChatError(error, 503, "The chat checkpoint store is unavailable.", retryable=True) from None
        finally:
            if turn is not None:
                record_started = monotonic()
                self.record(turn, result, error, telemetry)
                timings_ms["trace_record"] = (monotonic() - record_started) * 1000

            timings_ms["total"] = (monotonic() - run_started) * 1000
            summary = " | ".join(f"{name}={ms:.0f}ms" for name, ms in timings_ms.items())
            print(f"[Cookr timing] request={request_id} | {summary}", flush=True)


@contextmanager
def live_service(*, persistent=True, threads=None, secondary_model=None):
    suppress_provider_logs()
    values = settings_values()
    chat = chat_settings(values, persistent=persistent)
    search = load_search_settings(ENV_PATH, live=True, require_voyage=False)
    index = replace(search.index, timeout=chat.provider_timeout, retries=chat.retries)
    search = replace(search, index=index)
    plan = load_index_input(INPUT_ROOT, MANIFEST_PATH, search.index.contract)
    with ExitStack() as stack:
        try:
            qdrant = provider_call("Qdrant client setup", lambda: qdrant_client(index), 0)
            stack.callback(qdrant.close)
            collection = pin_development_index(ReadOnlyQdrant(qdrant), plan, index.retries)
            gemini = provider_call("Gemini client setup", lambda: gemini_client(index), 0)
            stack.callback(gemini.close)
        except ProviderError as exc:
            raise service_provider_error(exc) from None
        if persistent:
            pool = stack.enter_context(ConnectionPool(
                conninfo=chat.dsn, min_size=0, max_size=4, timeout=5,
                kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row,
                        "connect_timeout": 5},
                open=False,
            ))
            threads = PostgresThreads(pool)
        tracer = None
        config = langfuse_settings(values)
        if config:
            public, secret, url = config
            try:
                tracer = Langfuse(public_key=public, secret_key=secret, base_url=url, environment="dev", timeout=5)
                stack.callback(tracer.shutdown)
            except Exception:  # noqa: BLE001 - tracing is optional to answer delivery
                tracer = None
        # yield ChatService(
        #     threads, Gemini(gemini, chat.generate, chat.grade, chat.provider_timeout, chat.retries),
        #     lambda: Retriever(ReadOnlyQdrant(qdrant), gemini, None, plan, collection, search),
        #     deadline=chat.deadline, recursion_limit=chat.recursion_limit, collection=collection, tracer=tracer,
        #     embedding_model=index.contract.embedding_model,
        # )
        provider, provider_key, provider_model = chat_provider_settings(values)

        if provider == "anthropic":
            client = stack.enter_context(
                Anthropic(api_key=provider_key, max_retries=0)
            )
            model = AnthropicChat(
                client, provider_model, chat.provider_timeout, chat.retries
            )
        elif provider == "openrouter":
            client = stack.enter_context(OpenAI(
                api_key=provider_key,
                base_url="https://openrouter.ai/api/v1",
                max_retries=0,
            ))
            model = OpenRouterChat(client, provider_model, chat.provider_timeout, chat.retries)
        elif provider == "openai":
            client = stack.enter_context(
                OpenAI(api_key=provider_key, max_retries=0)
            )
            model = OpenAIChat(
                client, provider_model, chat.provider_timeout, chat.retries
            )
        else:
            model = Gemini(
                gemini,
                chat.generate,
                chat.grade,
                chat.provider_timeout,
                chat.retries,
                secondary_model=secondary_model,
            )

        yield ChatService(
            threads,
            model,
            lambda: Retriever(ReadOnlyQdrant(qdrant), gemini, None, plan, collection, search),
            deadline=chat.deadline,
            recursion_limit=chat.recursion_limit,
            collection=collection,
            tracer=tracer,
            embedding_model=index.contract.embedding_model,
            uploads=UploadIndex(qdrant, gemini, search),
            enforce_scope=True,
            timed_traces=True,
            trace_content=(values.get("TRACE_CONTENT") or "").strip().lower() == "true",
        )
