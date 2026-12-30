"""Serving-only evaluation metrics; evaluation-judge calls are excluded."""

from collections import Counter
from statistics import median


def distribution(values):
    return {
        "samples": len(values),
        "mean": round(sum(values) / len(values), 3) if values else None,
        "median": median(values) if values else None,
        "max": max(values) if values else None,
    }


def serving_metrics(records):
    """Latest attempt per case; medians use completed, fully measured cases.

    Missing usage and retried calls are not treated as zero-cost. The current
    adapter stores usage of the final response, not the sum across retries.
    """
    logical, attempts = [], []
    stage_counts, histogram = Counter(), Counter()
    tokens = {key: [] for key in ("input", "output", "total")}
    violations, missing = [], []
    completed = [row for row in records if "response" in row]
    for row in records:
        workflow = row.get("workflow", {})
        calls = workflow.get("model_calls")
        if calls is None:
            if "response" in row:
                missing.append(row["case_id"])
            continue
        count = workflow.get("chat_logical_calls", len(calls))
        http = workflow.get("chat_http_attempts", sum(c["attempts"] for c in calls))
        if workflow.get("chat_execution_mode") == "bounded":
            stages = [c["stage"] for c in calls]
            if (count > 3 or http > 3 or stages != ["resolve_scope", "assess_generate", "verify"][:len(stages)]
                    or any(c["attempts"] > 1 for c in calls)):
                violations.append(row["case_id"])
        if "response" not in row:
            continue
        logical.append(count)
        attempts.append(http)
        histogram[str(count)] += 1
        stage_counts.update(c["stage"] for c in calls)
        if count != len(calls) or any(
            c["attempts"] != 1 or any(type(c.get("usage", {}).get(key)) is not int for key in tokens)
            for c in calls
        ):
            missing.append(row["case_id"])
            continue
        for key in tokens:
            tokens[key].append(sum(c["usage"][key] for c in calls))
    return {
        "completed_cases": len(completed),
        "logical_calls_per_completed_case": distribution(logical),
        "http_attempts_per_completed_case": distribution(attempts),
        "logical_call_histogram": dict(histogram),
        "serving_stage_counts": dict(stage_counts),
        "tokens_per_completed_case": {key: distribution(values) for key, values in tokens.items()},
        "missing_complete_usage_cases": missing,
        "bounded_budget_violation_cases": violations,
    }
