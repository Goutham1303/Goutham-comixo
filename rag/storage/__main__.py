"""Initialize development checkpoint tables through the direct Neon connection."""

import argparse
import sys

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row

from rag.agent.errors import ChatError
from rag.agent.service import suppress_provider_logs
from rag.agent.settings import direct_database, settings_values
from rag.storage.chat import SCHEMA
from rag.storage.sites import SCHEMA as SITE_SCHEMA
from rag.storage.uploads import UPLOAD_SCHEMA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["setup"])
    parser.parse_args()
    suppress_provider_logs()
    try:
        dsn = direct_database(settings_values())
        with psycopg.connect(
            dsn, autocommit=True, prepare_threshold=None, row_factory=dict_row, connect_timeout=5,
        ) as conn:
            conn.execute("SET statement_timeout = '15s'")
            PostgresSaver(conn).setup()
            conn.execute(SCHEMA)
            conn.execute(UPLOAD_SCHEMA)
            conn.execute(SITE_SCHEMA)
    except ChatError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception:  # noqa: BLE001 - connection diagnostics may contain secrets
        print("Development Neon checkpoint setup failed.", file=sys.stderr)
        return 1
    print("Development Neon checkpoint, chat ownership, scope event, Studio upload and widget site tables are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
