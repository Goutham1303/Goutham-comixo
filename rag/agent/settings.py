"""Development chat configuration, with secrets kept out of diagnostics."""

import os
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from psycopg.conninfo import conninfo_to_dict

from rag.agent.errors import ChatError
from rag.indexing.inputs import ENV_PATH, read_environment

GEMINI_MODEL_ID = re.compile(r"gemini-[A-Za-z0-9.-]{1,80}")


def config_error(detail):
    return ChatError("chat_configuration", 503, detail)


def settings_values():
    values = read_environment(ENV_PATH)
    if values.get("APP_ENV", "dev") != "dev":
        raise config_error("Phase 5 chat requires APP_ENV=dev.")
    return values


def direct_database(values):
    dsn = values.get("DATABASE_DIRECT_URL")
    if not dsn:
        raise config_error("DATABASE_DIRECT_URL is required for development checkpoints.")
    try:
        spec = conninfo_to_dict(dsn)
        host = spec.get("host", "")
        if (
            not host.endswith(".neon.tech") or "-pooler." in host or "hostaddr" in spec
            or spec.get("sslmode") not in ("require", "verify-ca", "verify-full")
        ):
            raise ValueError
    except Exception:  # noqa: BLE001 - malformed DSNs can include passwords
        raise config_error("Use a direct Neon development DSN with TLS required.") from None
    return dsn


@dataclass(frozen=True)
class ChatSettings:
    generate: str
    grade: str
    provider_timeout: int
    deadline: int
    recursion_limit: int
    retries: int
    dsn: str | None = field(repr=False)


def chat_settings(values, *, persistent):
    generate = values.get("GEMINI_GENERATION_MODEL")
    grade = values.get("GEMINI_GRADING_MODEL")
    if any(not model or not GEMINI_MODEL_ID.fullmatch(model) for model in (generate, grade)):
        raise config_error("Set GEMINI_GENERATION_MODEL and GEMINI_GRADING_MODEL in the local .env.")
    try:
        deadline = int(os.getenv("CHAT_DEADLINE_SECONDS") or values.get("REQUEST_TIMEOUT_SECONDS", "30"))
        timeout = int(os.getenv("CHAT_PROVIDER_TIMEOUT_SECONDS") or values.get("CHAT_PROVIDER_TIMEOUT_SECONDS", "12"))
        recursion = int(values.get("GRAPH_RECURSION_LIMIT", "16"))
        retries = int(values.get("PROVIDER_MAX_RETRIES", "1"))
        if not (1 <= deadline <= 120 and 1 <= timeout <= 60 and 12 <= recursion <= 32 and 0 <= retries <= 3):
            raise ValueError
    except (ValueError, TypeError):
        raise config_error("Chat deadline, provider timeout, recursion limit or retry settings are out of range.") from None
    return ChatSettings(generate, grade, min(timeout, deadline), deadline, recursion, retries,
                        direct_database(values) if persistent else None)

OPENROUTER_MODEL_ID = re.compile(r"(?:google/gemini-[a-z0-9.-]*flash[a-z0-9.-]*|anthropic/claude-haiku-[a-z0-9.-]+)")


def chat_provider_settings(values):
    provider = (values.get("CHAT_PROVIDER") or "gemini").strip().lower()

    if provider == "gemini":
        return provider, None, None

    if provider == "anthropic":
        key = (values.get("ANTHROPIC_API_KEY") or "").strip()
        model = (values.get("ANTHROPIC_CHAT_MODEL") or "").strip()

        if not key or not model:
            raise ChatError(
                "chat_provider_unconfigured",
                503,
                "Configure ANTHROPIC_API_KEY and ANTHROPIC_CHAT_MODEL.",
            )

        return provider, key, model

    if provider == "openrouter":
        key = (values.get("OPENROUTER_API_KEY") or "").strip()
        model = (values.get("OPENROUTER_CHAT_MODEL") or "").strip()
        if not key or not OPENROUTER_MODEL_ID.fullmatch(model):
            raise config_error(
                "Set OPENROUTER_API_KEY and OPENROUTER_CHAT_MODEL to an OpenRouter Gemini Flash or Claude Haiku model."
            )
        return provider, key, model

    if provider != "openai":
        raise ChatError(
            "chat_provider_unconfigured",
            503,
            "CHAT_PROVIDER must be gemini, openai, anthropic or openrouter.",
        )

    key = (values.get("OPENAI_API_KEY") or "").strip()
    model = (values.get("OPENAI_CHAT_MODEL") or "").strip()

    if not key or not model:
        raise ChatError(
            "chat_provider_unconfigured",
            503,
            "Configure OPENAI_API_KEY and OPENAI_CHAT_MODEL.",
        )

    return provider, key, model


def langfuse_settings(values):
    public, secret, url = (values.get(name) for name in (
        "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL",
    ))
    if not (public and secret and url) or values.get("LANGFUSE_TRACING_ENVIRONMENT", "dev") != "dev":
        return None
    try:
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.query or parsed.fragment:
            return None
    except ValueError:
        return None
    return public, secret, url
