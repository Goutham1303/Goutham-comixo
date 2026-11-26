"""Score completed stage rankings against Phase 1 evidence and Phase 2 offsets."""

import math
from collections import Counter, defaultdict
from statistics import median

from evals.metrics import evaluate, evidence_id
from evals.validate import normalize_whitespace
from rag.ingestion.coverage import excerpt_ranges, matching_chunks


class EvidenceMapper:
    def __init__(self, chunks):
        self.chunks = {chunk["chunk_id"]: chunk for chunk in chunks}
        pages = defaultdict(list)
        for chunk in chunks:
            pages[chunk["doc_id"], chunk["page"]].append(chunk)
        self.pages = {
            key: "".join(chunk["source_text"] for chunk in sorted(rows, key=lambda row: row["source_start"]))
            for key, rows in pages.items()
        }

    def map_ranking(self, evidence, ranking):
        labels = [[] for _ in ranking]
        details = {}
        for span in evidence:
            key = evidence_id(span)
            page = span["doc_id"], span["page"]
            quote = normalize_whitespace(span["excerpt"])
            ranges = list(excerpt_ranges(self.pages.get(page, ""), quote)) if quote else []
            selected, chosen, rank = [], [], None
            for position, chunk_id in enumerate(ranking, 1):
                row = self.chunks[chunk_id]
                if (row["doc_id"], row["page"]) != page:
                    continue
                selected.append(row)
                ordered = sorted(selected, key=lambda chunk: chunk["source_start"])
                matches = [matching_chunks(start, end, ordered) for start, end in ranges]
                chosen = min((ids for ids in matches if ids), key=len, default=[])
                if chosen:
                    labels[position - 1].append(key)
                    rank = position
                    break
            details[key] = {"page": span["page"], "rank": rank, "contributing_chunk_ids": chosen}
        return labels, details


def latency(samples):
    ordered = sorted(samples)
    return {
        "samples": len(ordered),
        "p50_ms": round(median(ordered) * 1000, 1) if ordered else None,
        "p95_ms": round(ordered[math.ceil(0.95 * len(ordered)) - 1] * 1000, 1) if ordered else None,
    }


def method_paths(fusions):
    paths = {"dense": ("embedding", "dense"), "bm25": ("bm25",)}
    for fusion in fusions:
        paths[fusion] = ("embedding", fusion)
        paths[f"{fusion}_voyage"] = ("embedding", fusion, f"{fusion}_voyage")
    return paths


def stage_results(state, name):
    stage = state["stages"].get(name, {})
    return stage["result"] if stage.get("status") == "ok" else None


def misses_at_stages(evidence, mapper, rankings, details, fusions):
    misses = {}
    if not evidence:
        return misses
    union = None
    if "dense" in rankings and "bm25" in rankings:
        merged = list(dict.fromkeys(rankings["dense"] + rankings["bm25"]))
        _, union = mapper.map_ranking(evidence, merged)
    for leg in ("dense", "bm25"):
        if leg in details:
            misses[leg] = {
                key: "candidate_retrieval" if hit["rank"] is None else (
                    "leg_top5_cutoff" if hit["rank"] > 5 else "found_in_top5"
                )
                for key, hit in details[leg].items()
            }
    for fusion in fusions:
        stage = details.get(fusion)
        rerank = details.get(f"{fusion}_voyage")
        outcomes, rerank_outcomes = {}, {}
        for span in evidence:
            key = evidence_id(span)
            if stage is None:
                outcome = "fusion_unavailable"
            elif stage[key]["rank"] is None:
                if union is None:
                    outcome = "candidate_legs_unavailable"
                else:
                    outcome = "fusion_candidate_cutoff" if union[key]["rank"] else "candidate_retrieval"
            else:
                outcome = "fusion_top5_cutoff" if stage[key]["rank"] > 5 else "found_in_top5"
            outcomes[key] = outcome
            rerank_outcomes[key] = outcome
            if stage is not None and stage[key]["rank"] is not None:
                if rerank is None:
                    rerank_outcomes[key] = "rerank_unavailable"
                else:
                    rerank_outcomes[key] = "reranking" if rerank[key]["rank"] is None else "found_in_top5"
        misses[fusion] = outcomes
        misses[f"{fusion}_voyage"] = rerank_outcomes
    return misses


def scores_at(cases, rankings, k):
    stats = evaluate(cases, rankings, k)
    return {
        "labelled_cases": stats["scored_cases"], "recall": stats["recall_at_k"], "mrr": stats["mrr_at_k"],
        "gold_spans": sum(len({evidence_id(span) for span in case["evidence"]}) for case in cases),
        "recovered_spans": sum(len({key for group in ranks[:k] for key in group}) for ranks in rankings.values()),
        "cases_with_hit": sum(bool(result["reciprocal_rank_at_k"]) for result in stats["per_case"].values()),
    }


def summarize(cases, states, chunks, fusions):
    mapper = EvidenceMapper(chunks)
    paths = method_paths(fusions)
    rankings = {method: {} for method in paths}
    stage_calls, stage_retries = Counter(), Counter()
    provider_calls, provider_retries = Counter(), Counter()
    stage_samples = defaultdict(list)
    method_samples = defaultdict(list)
    case_reports = {}
    for case in cases:
        state = states[case["id"]]
        local_rankings, details = {}, {}
        for attempt in state["attempts"]:
            name = attempt["stage"]
            stage_calls[name] += attempt["calls"]
            stage_retries[name] += max(attempt["calls"] - 1, 0)
            provider_calls[attempt["provider"]] += attempt["calls"]
            provider_retries[attempt["provider"]] += max(attempt["calls"] - 1, 0)
        for name, stage in state["stages"].items():
            if stage["status"] == "ok":
                stage_samples[name].append(stage["seconds"])
        for method, path in paths.items():
            refs = stage_results(state, path[-1])
            if refs is None:
                continue
            ids = [ref["chunk_id"] for ref in refs]
            mapped, details[method] = mapper.map_ranking(case["evidence"], ids)
            rankings[method][case["id"]] = mapped
            local_rankings[method] = ids
            method_samples[method].append(sum(state["stages"][name]["seconds"] for name in path))
        case_reports[case["id"]] = {
            "expected_outcome": case["expected_outcome"], "follow_up": "follow_up" in case["tags"],
            "results": {method: stage_results(state, method) for method in paths},
            "evidence": details,
            "failure_attribution": misses_at_stages(case["evidence"], mapper, local_rankings, details, fusions),
            "stage_attempts": state["attempts"],
            "stage_failures": {
                name: item["error"] for name, item in state["stages"].items() if item["status"] != "ok"
            },
        }

    methods = {}
    for name, ranking in rankings.items():
        done = [case for case in cases if case["id"] in ranking]
        methods[name] = {
            "status": "complete" if len(done) == len(cases) else "incomplete",
            "completed_cases": len(done),
            "incomplete_case_ids": [case["id"] for case in cases if case["id"] not in ranking],
            "empty_case_ids": [case_id for case_id, ranks in ranking.items() if not ranks],
            "at_5": scores_at(done, ranking, 5),
            "latency": latency(method_samples[name]),
        }
        if name in fusions:
            methods[name]["at_20"] = scores_at(done, ranking, 20)
    # Only group methods that scored the very same case IDs.
    comparable = defaultdict(list)
    for name, ranking in rankings.items():
        comparable[tuple(ranking)].append(name)
    return {
        "methods": methods,
        "matched_coverage_groups": [
            {"methods": names, "case_ids": list(case_ids)} for case_ids, names in comparable.items()
        ],
        "non_retrieval_outcomes": {
            outcome: [case["id"] for case in cases if case["expected_outcome"] == outcome]
            for outcome in ("clarification", "insufficient_evidence")
        },
        "stage_performance": {
            name: {"calls": stage_calls[name], "retries": stage_retries[name], "latency": latency(stage_samples[name])}
            for name in sorted(stage_calls.keys() | stage_samples.keys())
        },
        "provider_totals": {
            provider: {"calls": provider_calls[provider], "retries": provider_retries[provider]}
            for provider in ("gemini", "qdrant", "voyage")
        },
        "cases": case_reports,
    }, rankings
