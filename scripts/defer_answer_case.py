"""Defer a paused development case or make it eligible for retry, offline."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from evals.answers import summarize
from evals.benchmark import benchmark_lock, write_json
from rag.indexing.inputs import IndexingError


def recover(checkpoint, case_id, *, probe=None, expected_stage=None):
    checkpoint = checkpoint.resolve()
    probe = probe.resolve() if probe is not None else None
    if probe == checkpoint:
        raise IndexingError("Probe and main checkpoint must be distinct.")
    directories = {checkpoint.parent}
    if probe is not None:
        directories.add(probe.parent)
    with ExitStack() as locks:
        for directory in sorted(directories):
            locks.enter_context(benchmark_lock(directory))
        original = checkpoint.read_bytes()
        state = json.loads(original)
        identity = state["identity"]
        if identity["split"] != "dev" or identity["judge_enabled"] is not False or case_id not in identity["case_ids"]:
            raise IndexingError("Recovery requires a selected development case in a judge-disabled checkpoint.")
        row = state["cases"][case_id]
        if probe is None and expected_stage is None:
            if row.get("workflow_status") != "deferred" or row.get("judge_status") != "disabled" or "response" in row:
                raise IndexingError("The case is not deferred.")
            row.update(workflow_status="failed", judge_status="pending")
            action = "retry"
        else:
            stage = expected_stage if expected_stage is not None else "assess"
            pause = state["pause"] or {}
            failure = row.get("failure", {})
            if (
                pause.get("case_id") != case_id or pause.get("http") != 400 or pause.get("stage") != stage
                or failure.get("http") != 400 or failure.get("stage") != stage
                or row.get("case_id") != case_id or failure.get("case_id", case_id) != case_id
                or row.get("workflow_status") != "failed" or "response" in row
            ):
                raise IndexingError("The case must own a matching HTTP 400 pause at the expected checkpoint stage.")
            if probe is not None:
                saved_probe = json.loads(probe.read_bytes())
                if saved_probe["identity"] != {**identity, "case_ids": [case_id]}:
                    raise IndexingError("Checkpoint identities must match except for the single-case probe selection.")
                latest = saved_probe["cases"][case_id]
                if latest.get("workflow_status") != "failed" or "response" in latest or latest.get("case_id") != case_id:
                    raise IndexingError("Deferral requires an unsuccessful probe for the same case.")
                state["cases"][case_id] = row = {
                    **latest, "past_attempts": [
                        *row.get("past_attempts", []),
                        {key: value for key, value in row.items() if key != "past_attempts"},
                        *latest.get("past_attempts", []),
                    ],
                }
            row.update(workflow_status="deferred", judge_status="disabled")
            state["pause"] = None
            action = "defer"
        state["summary"] = summarize(list(state["cases"].values()), len(identity["case_ids"]))
        backup = checkpoint.with_name(f"{checkpoint.stem}.before-{action}-{case_id}{checkpoint.suffix}")
        with backup.open("xb") as stream:
            stream.write(original)
        write_json(checkpoint, state)
    return backup, state["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--defer-with-probe", type=Path)
    action.add_argument("--defer-saved", metavar="EXPECTED_STAGE",
                        help="defer the saved HTTP 400 using the checkpoint stage")
    action.add_argument("--retry", action="store_true", help="make the deferred case eligible for normal resume")
    args = parser.parse_args()
    try:
        backup, summary = recover(args.checkpoint, args.case_id, probe=args.defer_with_probe,
                                  expected_stage=args.defer_saved)
    except IndexingError as exc:
        parser.exit(1, f"{exc}\n")
    except (OSError, ValueError, KeyError, TypeError):
        parser.exit(1, "Checkpoint recovery failed during local IO or validation.\n")
    print(f"Completed {summary['completed_cases']}/{summary['selected_cases']}")
    print(f"Original checkpoint {backup}")


if __name__ == "__main__":
    main()
