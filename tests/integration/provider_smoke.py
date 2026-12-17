"""Run the development provider smoke checks explicitly, outside pytest collection."""

import logging
import math
import warnings
from time import monotonic
from urllib.parse import quote
from uuid import uuid4

import httpx

from rag.agent.contracts import Rewrite
from rag.agent.errors import ChatError
from rag.agent.graph import Turn
from rag.agent.openrouter_chat import openrouter_chat
from rag.agent.settings import chat_settings
from rag.indexing.inputs import ENV_PATH, IndexingError, read_environment


GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
PASSAGE = "In the fictional town of Alder Bay, the library opens at 9 a.m."
DIMENSIONS = 768


class CheckFailed(Exception):
    """A diagnostic written by the runner and safe to display."""


def gemini_request(http, key, model, method, payload):
    model_id = quote(model.removeprefix("models/"), safe="")
    response = http.post(
        f"{GEMINI_MODELS_URL}/{model_id}:{method}",
        headers={"x-goog-api-key": key},
        json=payload,
    )
    return response.raise_for_status().json()


def check_openrouter(timeout, key, model):
    try:
        settings = chat_settings({
            "OPENROUTER_API_KEY": key,
            "OPENROUTER_CHAT_MODEL": model,
            "REQUEST_TIMEOUT_SECONDS": str(timeout),
            "CHAT_PROVIDER_TIMEOUT_SECONDS": str(min(timeout, 60)),
            "PROVIDER_MAX_RETRIES": "0",
        }, persistent=False)
        with openrouter_chat(settings) as adapter:
            turn = Turn(adapter, None, uuid4(), uuid4(), monotonic() + settings.deadline)
            result = turn.ask("smoke", "Return the library opening time in the query field.",
                              Rewrite, {"evidence": PASSAGE})
    except ChatError as error:
        raise CheckFailed(error.code) from None
    if "9" not in result.query:
        raise CheckFailed("expected the 9 a.m. opening time")


def check_embedding(http, key, model, dimensions):
    if dimensions != str(DIMENSIONS):
        raise CheckFailed("EMBEDDING_DIMENSIONS must be 768")
    result = gemini_request(
        http, key, model, "embedContent",
        {
            "content": {"parts": [{"text": PASSAGE}]},
            "taskType": "RETRIEVAL_DOCUMENT",
            "outputDimensionality": DIMENSIONS,
        },
    )
    values = result["embedding"]["values"]
    if not isinstance(values, list) or len(values) != DIMENSIONS or not all(
        type(value) in (int, float) and math.isfinite(value) for value in values
    ):
        raise CheckFailed("expected 768 finite numeric embedding values")


def check_qdrant(http, url, key):
    response = http.get(f"{url.rstrip('/')}/collections", headers={"api-key": key})
    result = response.raise_for_status().json()
    if result["status"] != "ok" or not isinstance(result["result"]["collections"], list):
        raise CheckFailed("expected a successful collections response")


def check_voyage(http, key, model):
    response = http.post(
        "https://api.voyageai.com/v1/rerank",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": model,
            "query": "What time does the Alder Bay library open?",
            "documents": ["The fictional town council repainted the benches.", PASSAGE],
            "top_k": 1,
        },
    )
    rankings = response.raise_for_status().json()["data"]
    if len(rankings) != 1 or rankings[0]["index"] != 1:
        raise CheckFailed("expected the relevant passage to rank first")
    score = rankings[0]["relevance_score"]
    if type(score) not in (int, float) or not math.isfinite(score):
        raise CheckFailed("expected a finite reranking score")


def check_neon(timeout, dsn):
    import psycopg

    try:
        with psycopg.connect(dsn, connect_timeout=timeout, autocommit=True) as connection:
            with connection.execute("SELECT 1") as cursor:
                if cursor.fetchone() != (1,):
                    raise CheckFailed("SELECT 1 did not return 1")
    except psycopg.Error:
        raise CheckFailed("database connection or SELECT 1 failed") from None


def check_langfuse(http, url, public_key, secret_key):
    response = http.get(f"{url.rstrip('/')}/api/public/projects", auth=(public_key, secret_key))
    projects = response.raise_for_status().json()["data"]
    if not isinstance(projects, list) or not projects:
        raise CheckFailed("expected an authenticated project response")


def run_check(name, check, client, env, keys):
    missing = [key for key in keys if not env.get(key)]
    if missing:
        print(f"FAIL {name} - missing {', '.join(missing)}")
        return False

    # Only display local diagnostics or a numeric HTTP status. SDK and server
    # errors can include credentials, DSNs, headers and request or response bodies.
    try:
        check(client, *(env[key] for key in keys))
    except CheckFailed as error:
        reason = str(error)
    except httpx.HTTPStatusError as error:
        reason = f"HTTP {error.response.status_code}"
    except httpx.TimeoutException:
        reason = "request timed out"
    except httpx.TransportError:
        reason = "could not complete the connection"
    except ImportError:
        reason = "required Python dependency is unavailable"
    except (KeyError, IndexError, TypeError, ValueError):
        reason = "invalid configuration or unexpected response"
    except Exception:
        reason = "provider call failed"
    else:
        print(f"PASS {name}")
        return True

    print(f"FAIL {name} - {reason}")
    return False


def main():
    # Dependency logs and warnings can carry raw URLs and exception messages.
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    try:
        env = read_environment(ENV_PATH)
    except IndexingError:
        print("FAIL configuration - could not read the project .env")
        return 1

    if env.get("APP_ENV", "dev") != "dev":
        print("FAIL configuration - APP_ENV must be dev")
        return 1

    try:
        timeout = int(env.get("REQUEST_TIMEOUT_SECONDS") or "30")
        if not 1 <= timeout <= 120:
            raise ValueError
    except ValueError:
        print("FAIL configuration - REQUEST_TIMEOUT_SECONDS must be between 1 and 120")
        return 1

    env.setdefault("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    env.setdefault("EMBEDDING_DIMENSIONS", str(DIMENSIONS))
    env.setdefault("VOYAGE_RERANK_MODEL", "rerank-3-lite")
    optional_settings = {
        "Voyage reranking": ("VOYAGE_API_KEY",),
        "Neon pooled SELECT 1": ("DATABASE_URL",),
        "Langfuse authentication": ("LANGFUSE_BASE_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"),
    }
    with httpx.Client(timeout=timeout, follow_redirects=False, trust_env=False) as http:
        checks = [
            ("OpenRouter structured chat", check_openrouter, timeout, ("OPENROUTER_API_KEY", "OPENROUTER_CHAT_MODEL")),
            ("Gemini embeddings (768 dimensions)", check_embedding, http,
             ("GEMINI_API_KEY", "GEMINI_EMBEDDING_MODEL", "EMBEDDING_DIMENSIONS")),
            ("Qdrant connectivity", check_qdrant, http, ("QDRANT_URL", "QDRANT_API_KEY")),
            ("Voyage reranking", check_voyage, http, ("VOYAGE_API_KEY", "VOYAGE_RERANK_MODEL")),
            ("Neon pooled SELECT 1", check_neon, timeout, ("DATABASE_URL",)),
            ("Neon direct SELECT 1", check_neon, timeout, ("DATABASE_DIRECT_URL",)),
            ("Langfuse authentication", check_langfuse, http,
             ("LANGFUSE_BASE_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")),
        ]
        results = []
        for name, check, client, keys in checks:
            if name in optional_settings and not any(env.get(key) for key in optional_settings[name]):
                print(f"SKIP {name} - optional settings are absent")
                continue
            results.append(run_check(name, check, client, env, keys))

    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
