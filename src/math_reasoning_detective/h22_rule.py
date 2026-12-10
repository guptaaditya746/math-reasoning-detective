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


def _majority(answers):
    counts = {}
    for answer in answers:
        counts[answer] = counts.get(answer, 0) + 1
    return min(counts, key=lambda answer: (-counts[answer], answer))


def score_problem(original_answers, perturbation_answers, threshold=0.5):
    """Score one problem from repeated originals and answer-preserving variants.

    perturbation_answers maps each transformation family to variants. Each variant
    should contain its repeated parsed final answers, for example:
    {"rephrase": [["7", "7"], ["7", "8"]]}.
    Higher scores indicate a spurious-solution signal. True means predicted robust.
    """
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    originals = [normalize_answer(a) for a in original_answers if normalize_answer(a)]
    families = {}
    for family, variants in perturbation_answers.items():
        parsed_variants = []
        for variant in variants:
            # A flat string list remains a supported shorthand for one sample per variant.
            samples = [variant] if isinstance(variant, str) else list(variant)
            answers = [normalize_answer(a) for a in samples if normalize_answer(a)]
            if answers:
                parsed_variants.append(answers)
        if parsed_variants:
            families[str(family)] = parsed_variants
    if not originals or not families:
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
    for family, variants in families.items():
        misses = sum(_majority(samples) != pseudo_gold for samples in variants)
        family_results[family] = {
            "n_variants": len(variants),
            "wrong_fraction": misses / len(variants),
        }
        wrong += misses
        total += len(variants)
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
