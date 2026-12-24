"""Offline, label-only comparison of the original Cookr v1 runs against v2.

This produces a new report, never a resumable checkpoint. No provider or
runtime imports. Historical judgments and operational measurements are not
recomputed or represented as evaluations under the new dataset.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from evals.outcome_metrics import outcome_metrics
from evals.validate import GOLDEN_PATH, OUTCOMES, case_errors

V2_PATH = GOLDEN_PATH.with_name("golden-v2.jsonl")
CORRECTED_ID = "cookr-051"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_dataset(data):
    cases = {}
    for line in data.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or list(case_errors(row, None, None)):
            raise ValueError("Invalid golden case")
        if row["id"] in cases:
            raise ValueError("Duplicate golden case ID")
        cases[row["id"]] = row
    return cases


def validate_revision(original, revised):
    if list(original) != list(revised):
        raise ValueError("Golden case IDs or order changed")
    changed = [key for key in original if original[key] != revised[key]]
    if changed != [CORRECTED_ID]:
        raise ValueError("Only the approved case 051 correction is supported")
    old, new = original[CORRECTED_ID], revised[CORRECTED_ID]
    allowed = {"expected_outcome", "expected_answer", "supported_facts",
               "missing_parts", "review_note", "evidence", "tags"}
    if (old["split"] != "dev" or old["expected_outcome"] != "partial_answer"
            or new["expected_outcome"] != "insufficient_evidence"
            or any(old.get(key) != new.get(key)
                   for key in (old.keys() | new.keys()) - allowed)):
        raise ValueError("Revision is not the approved policy label correction")


def rescore_run(path, original, revised, original_hash):
    data = path.read_bytes()
    checkpoint = json.loads(data)
    identity = checkpoint["identity"]
    if identity.get("golden_sha256") != original_hash:
        raise ValueError("Checkpoint golden SHA-256 does not match v1")
    dev_ids = [key for key, case in original.items() if case["split"] == "dev"]
    if (identity.get("split") != "dev" or identity.get("case_ids") != dev_ids
            or set(checkpoint["cases"]) != set(dev_ids) or checkpoint.get("pause")):
        raise ValueError("Expected a complete, unpaused full development checkpoint")

    old_records, new_records = [], []
    # Preserve checkpoint iteration order: it is part of the historical report.
    for key, row in checkpoint["cases"].items():
        expected = original[key]["expected_outcome"]
        actual = row.get("response", {}).get("outcome")
        if (row.get("case_id") != key or row.get("expected_outcome") != expected
                or row.get("follow_up") != bool(original[key].get("prior_turns"))
                or actual not in OUTCOMES or row.get("failure")
                or row.get("outcome_match") is not (actual == expected)):
            raise ValueError(f"Invalid or incomplete checkpoint case: {key}")
        old_records.append(row)
        new_expected = revised[key]["expected_outcome"]
        new_records.append({**row, "expected_outcome": new_expected,
                            "outcome_match": actual == new_expected})

    before = outcome_metrics(old_records, len(dev_ids))
    after = outcome_metrics(new_records, len(dev_ids))
    if (checkpoint["summary"].get("completed_cases") != len(dev_ids)
            or any(checkpoint["summary"].get(key) != value for key, value in before.items())):
        raise ValueError("Checkpoint summary does not match original outcome records")

    row = checkpoint["cases"][CORRECTED_ID]
    return {
        "checkpoint": str(path),
        "checkpoint_sha256": sha256(data),
        "candidate_git_revision": identity["candidate"]["git_revision"],
        "case_count": len(dev_ids),
        "corrected_case": {
            "id": CORRECTED_ID,
            "original_expected": original[CORRECTED_ID]["expected_outcome"],
            "revised_expected": revised[CORRECTED_ID]["expected_outcome"],
            "actual": row["response"]["outcome"],
        },
        "original_outcomes": before,
        "rescored_outcomes": after,
    }


def compare(original_path, revised_path, baseline_path, optimized_path):
    original_data, revised_data = original_path.read_bytes(), revised_path.read_bytes()
    original, revised = load_dataset(original_data), load_dataset(revised_data)
    validate_revision(original, revised)
    original_hash = sha256(original_data)
    return {
        "report_type": "offline_outcome_rescore",
        "schema_version": 1,
        "original_golden_sha256": original_hash,
        "revised_golden_sha256": sha256(revised_data),
        "changed_case_ids": [CORRECTED_ID],
        "scope": "Only expected-outcome-dependent metrics; no model calls, new judgments or retrieval scoring.",
        "runs": {
            "baseline": rescore_run(baseline_path, original, revised, original_hash),
            "optimized": rescore_run(optimized_path, original, revised, original_hash),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-dataset", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--revised-dataset", type=Path, default=V2_PATH)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--optimized", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = compare(args.original_dataset, args.revised_dataset, args.baseline, args.optimized)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation protects source files and earlier reports.
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"Rescore failed: {exc}", file=sys.stderr)
        return 1
    print("Run          Original     Rescored")
    for name, run in report["runs"].items():
        old = run["original_outcomes"]["outcome_accuracy_selected"]
        new = run["rescored_outcomes"]["outcome_accuracy_selected"]
        print(f"{name:<12} {old['count']}/{old['denominator']}       {new['count']}/{new['denominator']}")
    print(f"Saved {args.output} (offline; no provider requests)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
