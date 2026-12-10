"""Kedro nodes for the answer-agreement robustness rule."""
from .h22_rule import score_problem


def score_records(records):
    """Score records containing original_answers and perturbation_answers."""
    results = []
    for record in records:
        result = score_problem(
            record.get("original_answers", []),
            record.get("perturbation_answers", {}),
        )
        results.append({"problem_id": record.get("problem_id"), **result})
    return results


def summarize_scores(results):
    """Summarize only scored records and preserve fallback counts."""
    results = list(results)
    scored = [row for row in results if row.get("spurious_score") is not None]
    return {
        "n_total": len(results),
        "n_scored": len(scored),
        "n_fallback": len(results) - len(scored),
        "robust_predictions": sum(bool(row["robust"]) for row in scored),
        "spurious_predictions": sum(not bool(row["robust"]) for row in scored),
        "results": results,
        "warning": "Predictions use original-answer self-consistency as pseudo-gold; they are not ground-truth accuracy.",
    }
