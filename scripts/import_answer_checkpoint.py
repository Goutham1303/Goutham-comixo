"""Import one completed probe into a compatible answer evaluation checkpoint offline."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from evals.answers import FACTUAL, summarize
from evals.benchmark import benchmark_lock, write_json
from rag.agent.contracts import ChatResponse
from rag.indexing.inputs import IndexingError


def import_case(source, destination, case_id):
    source, destination = source.resolve(), destination.resolve()
    if source == destination:
        raise IndexingError("Source and destination must be distinct.")
    with ExitStack() as locks:
        for directory in sorted({source.parent, destination.parent}):
            locks.enter_context(benchmark_lock(directory))
        probe = json.loads(source.read_bytes())
        original = destination.read_bytes()
        target = json.loads(original)
        probe_identity, target_identity = probe["identity"], target["identity"]
        if {k: v for k, v in probe_identity.items() if k != "case_ids"} != {
            k: v for k, v in target_identity.items() if k != "case_ids"
        }:
            raise IndexingError("Checkpoint identities differ beyond case selection.")
        if probe_identity["case_ids"] != [case_id] or case_id not in target_identity["case_ids"]:
            raise IndexingError("The case must be the sole probe selection and belong to the destination.")

        row = probe["cases"][case_id]
        old = target["cases"][case_id]
        if old.get("workflow_status") != "failed" or not old.get("failure") or "response" in old:
            raise IndexingError("The destination must contain a failed attempt for this case.")
        if row.get("workflow_status") != "complete" or "failure" in row or row.get("case_id") != case_id:
            raise IndexingError("The probe must contain a completed response for this case.")
        response = ChatResponse.model_validate(row["response"])
        if response.outcome in FACTUAL and (
            not row.get("citation_contract_valid")
            or not response.citations
            or not any(call["stage"] == "verify" and call["attempts"] > 0 for call in row["workflow"]["model_calls"])
        ):
            raise IndexingError("A factual probe response requires valid citations and recorded graph verification.")

        imported = {k: v for k, v in row.items() if k != "past_attempts"}
        imported["past_attempts"] = [
            *old.get("past_attempts", []), {k: v for k, v in old.items() if k != "past_attempts"},
        ]
        target["cases"][case_id] = imported
        if (target["pause"] or {}).get("case_id") == case_id:
            target["pause"] = None
        target["summary"] = summarize(list(target["cases"].values()), len(target_identity["case_ids"]))

        backup = destination.with_name(f"{destination.stem}.before-import-{case_id}{destination.suffix}")
        with backup.open("xb") as stream:
            stream.write(original)
        write_json(destination, target)
    return backup, target["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    args = parser.parse_args()
    try:
        backup, summary = import_case(args.source, args.destination, args.case_id)
    except IndexingError as exc:
        parser.exit(1, f"{exc}\n")
    except (OSError, ValueError, KeyError, TypeError):
        parser.exit(1, "Checkpoint import failed during local IO or validation.\n")
    print(f"Completed {summary['completed_cases']}/{summary['selected_cases']}")
    print(f"Original destination {backup}")


if __name__ == "__main__":
    main()
