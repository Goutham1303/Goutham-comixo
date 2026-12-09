"""Validate or publish the Cookr development search index."""

import argparse
import json
import logging
import os
import sys
import warnings
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from evals.validate import GOLDEN_PATH, MANIFEST_PATH
from rag.indexing.inputs import (
    ENV_PATH,
    INPUT_ROOT,
    IndexingError,
    load_plan,
    load_settings,
)
from rag.indexing.providers import gemini_client, provider_call, qdrant_client
from rag.indexing.publish import publish_index

REPORT_DIR = INPUT_ROOT / "indexing"


@contextmanager
def publisher_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / "publisher.lock"
    try:
        with lock.open("x", encoding="utf-8") as handle:
            handle.write(str(os.getpid()) + "\n")
    except FileExistsError:
        raise IndexingError("development publisher lock already exists; check for an active publisher") from None
    try:
        yield
    finally:
        lock.unlink()


def write_report(report, directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"index-report-{uuid4().hex}.json"
    with NamedTemporaryFile(dir=directory, delete=False, mode="w", encoding="utf-8", newline="\n") as temp:
        pending = Path(temp.name)
        try:
            json.dump(report, temp, ensure_ascii=False, indent=2)
            temp.write("\n")
            temp.close()
            pending.replace(path)
        finally:
            temp.close()
            pending.unlink(missing_ok=True)
    return path


def main(argv=None, *, validate_plan=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="validate the local input only (default)")
    mode.add_argument("--publish", action="store_true", help="verify and publish the development index")
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--dataset", type=Path, default=GOLDEN_PATH)
    args = parser.parse_args(argv)

    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    report = {"status": "failed", "mode": "live" if args.publish else "dry_run"}
    try:
        settings = load_settings(ENV_PATH, live=False)
        plan = load_plan(args.input_root, args.manifest, args.dataset, settings.contract)
        if validate_plan is not None:
            validate_plan(plan, args.input_root)
        report.update(plan.describe())
        report.update(
            gemini_embedding_calls={plan.contract.document_task: 0, plan.contract.query_task: 0},
            points_in_completed_upsert_batches=0,
            smoke_checks={},
        )
        if args.publish:
            settings = load_settings(ENV_PATH, live=True)
            if settings.contract != plan.contract:
                raise IndexingError("the index configuration changed while validating the local input")
            with publisher_lock(REPORT_DIR), ExitStack() as stack:
                qdrant = provider_call("Qdrant client setup", lambda: qdrant_client(settings), 0)
                stack.callback(lambda: provider_call("Qdrant client close", qdrant.close, 0))
                gemini = provider_call("Gemini client setup", lambda: gemini_client(settings), 0)
                stack.callback(lambda: provider_call("Gemini client close", gemini.close, 0))
                publish_index(plan, qdrant, gemini, report, settings.retries)
        else:
            report.update(status="validated", smoke_case_ids={check.kind: check.case_id for check in plan.smoke_checks})
    except IndexingError as exc:
        report.update(status="failed", error=str(exc))
    except Exception:  # noqa: BLE001 - never emit a traceback with provider details
        report.update(status="failed", error="indexing failed during local IO or response validation")
    try:
        report_path = write_report(report, REPORT_DIR)
    except OSError:
        report.update(status="failed", error="could not write the local indexing report")
    else:
        print(f"Indexing report: {report_path}", file=sys.stderr)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
