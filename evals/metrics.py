"""Score rankings already mapped to annotated evidence spans."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

from evals.validate import GOLDEN_PATH, SPLITS, evidence_key, read_cases


def evidence_id(span):
    """Identify the same document, physical page and whitespace-normalized excerpt."""
    key = json.dumps(evidence_key(span), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def evaluate(cases, rankings, k, *, split="dev"):
    """Evaluate one split. Each ranked result can cover zero or more evidence IDs."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}")
    if not isinstance(rankings, dict):
        raise ValueError("rankings must be an object keyed by case ID")

    per_case = {}
    without_gold, missing_rankings = [], []
    for case in cases:
        if case["split"] != split:
            continue
        case_id = case["id"]
        gold = {evidence_id(span) for span in case["evidence"]}
        if not gold:
            without_gold.append(case_id)
            continue

        ranking = rankings.get(case_id, [])
        if case_id not in rankings:
            missing_rankings.append(case_id)
        if not isinstance(ranking, list) or any(
            not isinstance(result, list) or any(not isinstance(item, str) for item in result)
            for result in ranking
        ):
            raise ValueError(f"{case_id}: ranking must be a list of evidence ID lists")

        hits = set()
        reciprocal_rank = 0.0
        for rank, result in enumerate(ranking[:k], 1):
            matches = gold.intersection(result)
            if matches and not hits:
                reciprocal_rank = 1 / rank
            hits.update(matches)
        per_case[case_id] = {
            "recall_at_k": len(hits) / len(gold),
            "reciprocal_rank_at_k": reciprocal_rank,
        }

    return {
        "split": split,
        "k": k,
        "scored_cases": len(per_case),
        "recall_at_k": mean(item["recall_at_k"] for item in per_case.values()) if per_case else None,
        "mrr_at_k": mean(item["reciprocal_rank_at_k"] for item in per_case.values()) if per_case else None,
        "without_gold_case_ids": without_gold,
        "missing_ranking_case_ids": missing_rankings,
        "per_case": per_case,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--split", choices=SPLITS, default="dev")
    args = parser.parse_args()
    try:
        rows, errors = read_cases(args.dataset)
        if errors:
            raise ValueError("\n".join(errors))
        rankings = json.loads(args.rankings.read_text(encoding="utf-8-sig"))
        report = evaluate((case for _, case in rows), rankings, args.k, split=args.split)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Cannot score rankings: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
