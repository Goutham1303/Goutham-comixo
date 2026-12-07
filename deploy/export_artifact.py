"""Create a minimal versioned API mount from a verified local ingestion run."""
import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from deploy.runtime import verify_artifacts
from rag.indexing.inputs import INPUT_ROOT


def export(root, destination):
    plan = verify_artifacts(root)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / plan.run_id
    if target.exists():
        verify_artifacts(target)
        return target
    with TemporaryDirectory(dir=destination) as temp:
        staged = Path(temp) / "mount"
        relative = Path("runs") / plan.run_id
        (staged / relative).mkdir(parents=True)
        for name in ("chunks.jsonl", "ingestion_report.json"):
            shutil.copyfile(root / relative / name, staged / relative / name)
        coverage = (root / relative / "development_coverage.json").read_bytes()
        (staged / relative / "coverage.sha256").write_text(hashlib.sha256(coverage).hexdigest(), encoding="ascii")
        (staged / "current.json").write_text('{"run":"runs/' + plan.run_id + '"}', encoding="utf8")
        verify_artifacts(staged)
        staged.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=INPUT_ROOT)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.source, args.destination))
