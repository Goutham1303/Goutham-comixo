"""Active public corpus releases. Only the publishing command writes this registry."""

import re
from dataclasses import dataclass
from ipaddress import IPv6Address
from urllib.parse import urlsplit
from uuid import UUID

from rag.indexing.inputs import HASH, IndexingError
from rag.ingestion.chunk import fingerprint

SITE_KEY = re.compile(r"[a-z][a-z0-9-]{0,47}")
MAX_CHUNKS = 800
SCHEMA = """
CREATE TABLE IF NOT EXISTS cookr_widget_sites (
    site_key text PRIMARY KEY CHECK (site_key ~ '^[a-z][a-z0-9-]{0,47}$'),
    display_name text NOT NULL CHECK (char_length(display_name) BETWEEN 1 AND 80),
    doc_id uuid NOT NULL,
    index_fingerprint text NOT NULL CHECK (index_fingerprint ~ '^[0-9a-f]{64}$'),
    chunk_ids text[] NOT NULL CHECK (cardinality(chunk_ids) BETWEEN 1 AND 800),
    frame_origins text[] NOT NULL CHECK (cardinality(frame_origins) BETWEEN 1 AND 10),
    pdf_url text
);
"""
FIELDS = "site_key, display_name, doc_id, index_fingerprint, chunk_ids, frame_origins, pdf_url"


def source_url(value, hosts=None):
    """Accept public HTTPS links with a named host and no embedded credentials."""
    if not isinstance(value, str) or len(value) > 2048 or any(
        char.isspace() or ord(char) < 32 or char in "\\<>\"'" for char in value
    ):
        return False
    try:
        url = urlsplit(value)
        host = url.hostname or ""
        return (
            url.scheme == "https"
            and bool(re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z][a-z0-9-]*", host))
            and url.netloc == host
            and (hosts is None or host in hosts)
        )
    except ValueError:
        return False


def valid_origin(value):
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        if not host or parsed.username is not None or parsed.query or parsed.fragment:
            return False
        if parsed.scheme != "https" and not (parsed.scheme == "http" and host in {"localhost", "127.0.0.1", "::1"}):
            return False
        # Emit only canonical origins in the iframe allowlist.
        if ":" in host:
            host = f"[{IPv6Address(host).compressed}]"
        elif not re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?", host):
            return False
        port = parsed.port
        if port == (443 if parsed.scheme == "https" else 80):
            return False
        authority = host if port is None else f"{host}:{port}"
        if parsed.netloc != authority:
            return False
        return not parsed.path and value == f"{parsed.scheme}://{authority}"
    except ValueError:
        return False


@dataclass(frozen=True)
class SiteRelease:
    site_key: str
    display_name: str
    doc_id: UUID
    index_fingerprint: str
    chunk_ids: tuple[str, ...]
    frame_origins: tuple[str, ...]
    pdf_url: str | None = None

    @property
    def version(self):
        return self.index_fingerprint

    @property
    def revision(self):
        return fingerprint([self.version, self.display_name, self.frame_origins, self.pdf_url])

    @classmethod
    def from_row(cls, row):
        release = cls(row["site_key"], row["display_name"], row["doc_id"], row["index_fingerprint"],
                      tuple(row["chunk_ids"]), tuple(row["frame_origins"]), row["pdf_url"])
        if (
            not SITE_KEY.fullmatch(release.site_key)
            or not isinstance(release.doc_id, UUID)
            or not HASH.fullmatch(release.index_fingerprint)
            or not 1 <= len(release.chunk_ids) <= MAX_CHUNKS
            or len(set(release.chunk_ids)) != len(release.chunk_ids)
            or not all(isinstance(key, str) and HASH.fullmatch(key) for key in release.chunk_ids)
            or not 1 <= len(release.frame_origins) <= 10
            or not all(valid_origin(origin) for origin in release.frame_origins)
            or (release.pdf_url is not None and not source_url(release.pdf_url))
        ):
            raise IndexingError("The widget site registry contains an invalid release.")
        return release


class SiteRegistry:
    def __init__(self, pool):
        self.pool = pool

    def get(self, key):
        with self.pool.connection(timeout=3) as conn, conn.transaction():
            conn.execute("SET LOCAL statement_timeout = '3s'")
            row = conn.execute(
                f"SELECT {FIELDS} FROM cookr_widget_sites WHERE site_key = %s", (key,),
            ).fetchone()
        return SiteRelease.from_row(row) if row else None


def activate(conn, release, *, replace_revision=None):
    """Publish with a compare-and-swap, including first registration."""
    with conn.transaction():
        conn.execute("SET LOCAL statement_timeout = '10s'")
        # Serializes the absent-row case and the existing-row case across publishers.
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", ("widget-site:" + release.site_key,))
        previous = conn.execute(
            f"SELECT {FIELDS} FROM cookr_widget_sites WHERE site_key = %s FOR UPDATE", (release.site_key,),
        ).fetchone()
        current = SiteRelease.from_row(previous) if previous else None
        if current == release:
            return
        if (current.revision if current else None) != replace_revision:
            raise IndexingError("The active site version differs. Check it before publishing or replacing the release.")
        conn.execute(
            f"INSERT INTO cookr_widget_sites ({FIELDS}) VALUES (%s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT(site_key) DO UPDATE SET display_name=EXCLUDED.display_name, doc_id=EXCLUDED.doc_id, "
            "index_fingerprint=EXCLUDED.index_fingerprint, chunk_ids=EXCLUDED.chunk_ids, "
            "frame_origins=EXCLUDED.frame_origins, pdf_url=EXCLUDED.pdf_url",
            (release.site_key, release.display_name, release.doc_id, release.version,
             list(release.chunk_ids), list(release.frame_origins), release.pdf_url),
        )
