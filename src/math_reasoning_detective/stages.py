"""Examine agreement between recorded answers to related math questions."""

def normalize_answer(value):
    return str(value).strip().lower()

def score_agreement(data):
    original = normalize_answer(data["original_answer"])
    variants = [normalize_answer(a) for a in data["variant_answers"]]
    if not variants:
        raise ValueError("Provide at least one recorded variant answer")
    return {"original": original, "variant_count": len(variants),
            "agreement_rate": sum(a == original for a in variants) / len(variants)}

def make_report(scores):
    return {**scores, "caution": "Agreement is an exploratory signal, not the official robustness label."}
