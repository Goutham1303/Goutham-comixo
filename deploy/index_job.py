"""Ingest and publish one staging release under the workspace publisher lock."""

import subprocess
import sys

from deploy.runtime import require_staging, verify_release_plan
from rag.indexing.__main__ import main as publish_index_cli
from rag.indexing.__main__ import publisher_lock
from rag.indexing.inputs import INPUT_ROOT, IndexingError


def main():
    try:
        require_staging()
        with publisher_lock(INPUT_ROOT):
            subprocess.run([sys.executable, "-m", "rag.ingestion"], check=True)
            return publish_index_cli(["--publish"], validate_plan=verify_release_plan)
    except IndexingError as exc:
        print(str(exc), file=sys.stderr)
    except subprocess.CalledProcessError as exc:
        print(f"Ingestion exited with status {exc.returncode}. Index publication did not run.", file=sys.stderr)
    except OSError:
        print("Could not run staging ingestion or manage the publisher lock.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
