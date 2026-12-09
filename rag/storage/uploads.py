"""Registry of verified Studio upload indexes."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from rag.agent.settings import config_error, direct_database

UPLOAD_SCHEMA = """
CREATE TABLE IF NOT EXISTS cookr_studio_uploads (
    document_id uuid PRIMARY KEY,
    content_sha256 text NOT NULL,
    filename text NOT NULL,
    pipeline_fingerprint text NOT NULL,
    collection text NOT NULL,
    index_fingerprint text NOT NULL,
    chunk_ids text[] NOT NULL CHECK (cardinality(chunk_ids) > 0),
    pages integer,
    skipped integer NOT NULL
);
"""

UPLOAD_FIELDS = (
    "document_id, content_sha256, filename, pipeline_fingerprint, collection, "
    "index_fingerprint, chunk_ids, pages, skipped"
)


@dataclass(frozen=True)
class ReadyUpload:
    document_id: UUID
    content_sha256: str
    filename: str
    pipeline_fingerprint: str
    collection: str
    index_fingerprint: str
    chunk_ids: list[str]
    pages: int | None
    skipped: int


class PostgresUploadRegistry:
    def __init__(self, settings):
        self.settings = settings

    @contextmanager
    def connect(self):
        if self.settings.get("APP_ENV", "dev") != "dev":
            raise config_error("The Studio upload registry requires APP_ENV=dev.")
        with psycopg.connect(direct_database(self.settings), connect_timeout=5, row_factory=dict_row) as conn:
            conn.execute("SET LOCAL statement_timeout = '5s'")
            yield conn

    def get(self, document_id):
        with self.connect() as conn:
            row = conn.execute(
                f"SELECT {UPLOAD_FIELDS} FROM cookr_studio_uploads WHERE document_id = %s",
                (document_id,),
            ).fetchone()
        return ReadyUpload(**row) if row else None

    def save(self, upload):
        with self.connect() as conn:
            conn.execute(
                f"INSERT INTO cookr_studio_uploads ({UPLOAD_FIELDS}) VALUES "
                "(%(document_id)s, %(content_sha256)s, %(filename)s, %(pipeline_fingerprint)s, "
                "%(collection)s, %(index_fingerprint)s, %(chunk_ids)s, %(pages)s, %(skipped)s) "
                "ON CONFLICT (document_id) DO UPDATE SET "
                "content_sha256 = EXCLUDED.content_sha256, filename = EXCLUDED.filename, "
                "pipeline_fingerprint = EXCLUDED.pipeline_fingerprint, collection = EXCLUDED.collection, "
                "index_fingerprint = EXCLUDED.index_fingerprint, chunk_ids = EXCLUDED.chunk_ids, "
                "pages = EXCLUDED.pages, skipped = EXCLUDED.skipped",
                asdict(upload),
            )
