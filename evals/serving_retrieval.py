"""Evaluation-only, ordered retrieval capture and gold-span metrics.

Never infer retrieval from citations. The bounded graph supplies actual IDs
before generation, with no additional search or model calls.
"""

from collections import Counter

from evals.metrics import evaluate


class RetrievalCapture:
    def __init__(self):
        self.rankings = None
        self.duplicate = False

    def observe(self, fused, selected):
        if self.rankings is not None:
            self.duplicate = True
            return
        self.rankings = {"fused": list(fused), "selected": list(selected)}

    def report(self, case, stats, mapper, *, completed):
        if stats.get("chat_execution_mode") != "bounded":
            return {"status": "unavailable"}
        if self.duplicate:
            return {"status": "invalid_capture"}
        if self.rankings is None:
            # Only a completed turn with explicit graph telemetry can establish
            # an intentional skip. A failed or missing trace is not a zero hit.
            nodes = stats.get("node_ms")
            if completed and isinstance(nodes, dict) and nodes and "retrieve" not in nodes:
                return {"status": "skipped", "rankings": {"fused": [], "selected": []}}
            return {"status": "missing"}
        if any(key not in mapper.chunks for ids in self.rankings.values() for key in ids):
            return {"status": "unknown_chunk", "chunk_ids": self.rankings}
        try:
            mapped = {stage: mapper.map_ranking(case["evidence"], ids)[0]
                      for stage, ids in self.rankings.items()}
        except KeyError:
            return {"status": "unknown_chunk", "chunk_ids": self.rankings}
        return {"status": "captured", "chunk_ids": self.rankings, "rankings": mapped}


def retrieval_summary(cases, records):
    """Score only known rankings, separately accounting for skipped/unknown cases."""
    by_id = {r["case_id"]: r for r in records}
    gold = [c for c in cases if c["evidence"]]
    captures = {c["id"]: by_id.get(c["id"], {}).get("retrieval", {}) for c in cases}
    statuses = {key: value.get("status", "missing") for key, value in captures.items()}
    known = [c for c in gold if statuses[c["id"]] in {"captured", "skipped"}]
    result = {
        "status_counts": dict(Counter(statuses.values())),
        "gold_eligible_cases": len(gold),
        "unlabelled_case_ids": [c["id"] for c in cases if not c["evidence"]],
        "gold_missing_ranking_case_ids": [c["id"] for c in gold if c not in known],
        "gold_skipped_case_ids": [c["id"] for c in gold if statuses[c["id"]] == "skipped"],
        "complete_gold_coverage": len(known) == len(gold),
        "stages": {},
        "outcomes_by_expected": {},
    }
    for stage in ("fused", "selected"):
        rankings = {c["id"]: captures[c["id"]]["rankings"][stage] for c in known}
        # CLI selects one split; preserve the scorer's split contract.
        split = cases[0]["split"] if cases else "dev"
        stats = evaluate(known, rankings, 5, split=split)
        result["stages"][stage] = {
            "scored_cases": stats["scored_cases"],
            "recall_at_5": stats["recall_at_k"],
            "mrr_at_5": stats["mrr_at_k"],
            "per_case": stats["per_case"],
        }
    for outcome in sorted({c["expected_outcome"] for c in cases}):
        group = [c for c in cases if c["expected_outcome"] == outcome]
        done = [by_id[c["id"]] for c in group if "response" in by_id.get(c["id"], {})]
        result["outcomes_by_expected"][outcome] = {
            "selected": len(group), "completed": len(done),
            "matched": sum(r["response"]["outcome"] == outcome for r in done),
        }
    return result
