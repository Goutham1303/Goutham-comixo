"""Export the files required by the staging API from one verified ingestion run."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from deploy.runtime import verify_artifacts
from rag.indexing.inputs import INPUT_ROOT, read_artifact


def export(root, destination):
    plan = verify_artifacts(root)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / plan.run_id
    if target.exists():
        verify_artifacts(target)
        return target

    relative_run = Path("runs") / plan.run_id
    source_run = root.resolve(strict=True) / relative_run
    with TemporaryDirectory(dir=destination) as temp:
        staged_bundle = Path(temp) / "mount"
        staged_run = staged_bundle / relative_run
        staged_run.mkdir(parents=True)
        for name in ("chunks.jsonl", "ingestion_report.json"):
            shutil.copyfile(source_run / name, staged_run / name)
        coverage = read_artifact(source_run, "development_coverage.json")
        (staged_run / "coverage.sha256").write_text(hashlib.sha256(coverage).hexdigest(), encoding="ascii")
        (staged_bundle / "current.json").write_text(json.dumps({"run": relative_run.as_posix()}), encoding="utf-8")
        verify_artifacts(staged_bundle)
        try:
            staged_bundle.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            verify_artifacts(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=INPUT_ROOT)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.source, args.destination))
