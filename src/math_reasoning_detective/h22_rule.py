"""Independent implementation of the published h22 decision rule.

The rule is a test-time proxy: without a gold answer, original-sample agreement is
used as self-consistency. It must not be interpreted as measured accuracy.
"""


def normalize_answer(value):
    """Normalize whitespace and common boxed-answer wrappers, preserving content."""
    if value is None:
        return ""
    text = str(value).strip()
    if text.startswith(r"\boxed{") and text.endswith("}"):
        text = text[7:-1].strip()
    return " ".join(text.split()).casefold()


def _majority(answers):
    counts = {}
    for answer in answers:
        counts[answer] = counts.get(answer, 0) + 1
    return min(counts, key=lambda answer: (-counts[answer], answer))


# Minimum usable evidence, matching the values the public experiment log reports using.
MIN_ORIGINAL_ANSWERS = 2
MIN_USABLE_PERTURBATIONS = 3


def score_problem(
    original_answers,
    perturbation_answers,
    threshold=0.5,
    min_original_answers=MIN_ORIGINAL_ANSWERS,
    min_usable_perturbations=MIN_USABLE_PERTURBATIONS,
):
    """Score one problem from repeated originals and answer-preserving variants.

    perturbation_answers maps each transformation family to variants. Each variant
    should contain its repeated parsed final answers, for example:
    {"rephrase": [["7", "7"], ["7", "8"]]}.
    Higher scores indicate a spurious-solution signal. True means predicted robust.

    Unfinished or unparseable samples must be passed as None or an empty string. They
    are excluded, not counted as wrong answers: a token cap that cuts a run short is a
    budget artifact, not evidence that the answer changed. When fewer than
    `min_original_answers` original answers or `min_usable_perturbations` perturbed
    variants remain, no score is produced (`spurious_score` is None) and `robust` is
    the neutral default True; the caller should use another signal for that problem.
    Ties between equally common answers resolve alphabetically, so results do not depend
    on sample order.
    """
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    originals = [normalize_answer(a) for a in original_answers if normalize_answer(a)]
    families = {}
    for family, variants in perturbation_answers.items():
        parsed_variants = []
        for variant in variants:
            # A flat string list remains a supported shorthand for one sample per variant.
            samples = [variant] if variant is None or isinstance(variant, str) else list(variant)
            answers = [normalize_answer(a) for a in samples if normalize_answer(a)]
            if answers:
                parsed_variants.append(answers)
        if parsed_variants:
            families[str(family)] = parsed_variants
    usable = sum(len(v) for v in families.values())
    if len(originals) < int(min_original_answers) or usable < int(min_usable_perturbations):
        return {
            "robust": True,
            "spurious_score": None,
            "original_self_consistency": None,
            "perturbation_wrong_fraction": None,
            "status": "no score: too few usable original or perturbed answers (neutral default)",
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
