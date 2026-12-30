"""Development chat configuration, with secrets kept out of diagnostics."""

import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from psycopg.conninfo import conninfo_to_dict

from rag.agent.errors import ChatError
from rag.indexing.inputs import ENV_PATH, read_environment

OPENROUTER_MODEL_ID = re.compile(r"(?:google/gemini-[a-z0-9.-]*flash[a-z0-9.-]*|anthropic/claude-haiku-[a-z0-9.-]+)")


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
    model: str
    api_key: str = field(repr=False)
    provider_timeout: int
    deadline: int
    recursion_limit: int
    retries: int
    dsn: str | None = field(repr=False)
    workflow_mode: str = "bounded"


def workflow_mode(value):
    """Only trusted startup configuration may select the workflow."""
    if value not in ("legacy", "bounded"):
        raise config_error("CHAT_WORKFLOW_MODE must be bounded or legacy.")
    return value


def chat_settings(values, *, persistent, mode=None):
    provider = (values.get("CHAT_PROVIDER") or "openrouter").strip().lower()
    if provider != "openrouter":
        raise config_error("Chat now uses OpenRouter. Remove CHAT_PROVIDER or set it to openrouter.")
    api_key = (values.get("OPENROUTER_API_KEY") or "").strip()
    model = (values.get("OPENROUTER_CHAT_MODEL") or "").strip()
    if not api_key or not OPENROUTER_MODEL_ID.fullmatch(model):
        raise config_error(
            "Set OPENROUTER_API_KEY and OPENROUTER_CHAT_MODEL to an OpenRouter Gemini Flash or Claude Haiku model."
        )
    try:
        deadline = int(values.get("CHAT_DEADLINE_SECONDS") or values.get("REQUEST_TIMEOUT_SECONDS", "30"))
        timeout = int(values.get("CHAT_PROVIDER_TIMEOUT_SECONDS") or "12")
        recursion = int(values.get("GRAPH_RECURSION_LIMIT", "16"))
        retries = int(values.get("PROVIDER_MAX_RETRIES", "1"))
        if not (1 <= deadline <= 120 and 1 <= timeout <= 60 and 12 <= recursion <= 32 and 0 <= retries <= 3):
            raise ValueError
    except (ValueError, TypeError):
        raise config_error("Chat deadline, provider timeout, recursion limit or retry settings are out of range.") from None
    selected = workflow_mode(mode if mode is not None else values.get("CHAT_WORKFLOW_MODE", "bounded"))
    return ChatSettings(model, api_key, min(timeout, deadline), deadline, recursion, retries,
                        direct_database(values) if persistent else None, selected)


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
