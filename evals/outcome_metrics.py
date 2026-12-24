"""Shared deterministic outcome metrics for live evaluation and offline rescoring."""

FACTUAL = {"answer", "partial_answer"}


def fraction(numerator, denominator):
    return {"count": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


def outcome_metrics(records, selected):
    completed = [row for row in records if "response" in row]
    matches = [row for row in completed
               if row["response"]["outcome"] == row["expected_outcome"]]
    followups = [row for row in completed if row["follow_up"]]
    unsupported = [row for row in completed if row["expected_outcome"] == "insufficient_evidence"]
    answerable = [row for row in completed if row["expected_outcome"] in FACTUAL]
    return {
        "outcome_accuracy_selected": fraction(len(matches), selected),
        "follow_up_outcome_accuracy": fraction(sum(row["follow_up"] for row in matches), len(followups)),
        "outcome_accuracy_completed": fraction(len(matches), len(completed)),
        "outcome_accuracy_all_attempted": fraction(len(matches), len(records)),
        "outcome_errors": [row["case_id"] for row in completed
                           if row["response"]["outcome"] != row["expected_outcome"]],
        "false_answers_on_unsupported": fraction(
            sum(row["response"]["outcome"] in FACTUAL for row in unsupported), len(unsupported)),
        "unnecessary_abstentions": fraction(
            sum(row["response"]["outcome"] == "insufficient_evidence" for row in answerable), len(answerable)),
    }
