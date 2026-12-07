"""Process one pinned PDF under a shared publisher lock."""
import subprocess
import sys

from deploy.runtime import require_staging, verify_artifacts
from rag.indexing.__main__ import publisher_lock
from rag.indexing.inputs import INPUT_ROOT


def main():
    require_staging()
    with publisher_lock(INPUT_ROOT):
        subprocess.run([sys.executable, "-m", "rag.ingestion"], check=True)
        verify_artifacts()
        subprocess.run([sys.executable, "-m", "rag.indexing", "--publish"], check=True)


if __name__ == "__main__":
    main()
