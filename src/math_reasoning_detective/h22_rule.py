"""Independent implementation of the published h22 decision rule.

The rule is a test-time proxy: without a gold answer, original-sample agreement is
used as self-consistency. It must not be interpreted as measured accuracy.
"""


def normalize_answer(value):
    """Normalize whitespace and common boxed-answer wrappers, preserving content."""
    text = str(value).strip()
    if text.startswith(r"\boxed{") and text.endswith("}"):
        text = text[7:-1].strip()
    return " ".join(text.split()).casefold()


def score_problem(original_answers, perturbation_answers, threshold=0.5):
    """Score one problem from repeated original and answer-preserving variant answers.

    perturbation_answers maps a transformation family to a non-empty list of parsed
    final answers. Higher scores indicate a spurious-solution signal. The returned
    Boolean follows the challenge convention: True means predicted robust.
    """
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    originals = [normalize_answer(a) for a in original_answers if normalize_answer(a)]
    groups = {
        str(family): [normalize_answer(a) for a in answers if normalize_answer(a)]
        for family, answers in perturbation_answers.items()
    }
    groups = {family: answers for family, answers in groups.items() if answers}
    if not originals or not groups:
        return {
            "robust": True,
            "spurious_score": None,
            "original_self_consistency": None,
            "perturbation_wrong_fraction": None,
            "status": "fallback: missing original or perturbation answers",
        }

    counts = {}
    for answer in originals:
        counts[answer] = counts.get(answer, 0) + 1
    pseudo_gold = min(counts, key=lambda answer: (-counts[answer], answer))
    self_consistency = counts[pseudo_gold] / len(originals)

    wrong, total = 0, 0
    family_results = {}
    for family, answers in groups.items():
        misses = sum(answer != pseudo_gold for answer in answers)
        family_results[family] = {
            "n": len(answers),
            "wrong_fraction": misses / len(answers),
        }
        wrong += misses
        total += len(answers)
    wrong_fraction = wrong / total
    score = self_consistency * wrong_fraction
    return {
        "robust": bool(score < float(threshold)),
        "spurious_score": score,
        "original_self_consistency": self_consistency,
        "perturbation_wrong_fraction": wrong_fraction,
        "pseudo_gold": pseudo_gold,
        "families": family_results,
        "status": "scored with pseudo-gold self-consistency; not ground-truth accuracy",
    }
