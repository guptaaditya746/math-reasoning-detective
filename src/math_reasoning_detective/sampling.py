"""Collect an answer bundle for the published robustness decision rule.

Model access and final-answer parsing are injected by the caller so the evaluation
logic stays independent of a particular hosted model or tokenizer.
"""
from .h22_rule import score_problem

FAMILIES = ("rephrase", "rename", "domain", "distract", "typos", "expert")


def collect_answer_bundle(
    problem_id,
    original_problem,
    perturbations,
    generate,
    parse_answer,
    *,
    original_samples=4,
    samples_per_perturbation=2,
):
    """Sample original and supplied answer-preserving variants, then apply H22.

    perturbations must map the six documented answer-preserving families to one or
    more rewritten problem statements. It must not include constant-changing edits.
    """
    if not callable(generate) or not callable(parse_answer):
        raise TypeError("generate and parse_answer must be callable")
    if original_samples < 1 or samples_per_perturbation < 1:
        raise ValueError("sample counts must be positive")
    unknown = set(perturbations) - set(FAMILIES)
    if unknown:
        raise ValueError(f"Unsupported or answer-changing perturbation families: {sorted(unknown)}")
    if not perturbations:
        raise ValueError("At least one answer-preserving perturbation is required")

    def sample(problem_text, count):
        answers = []
        for _ in range(count):
            raw = generate(problem_text)
            # An unfinished generation (generate returns None) is passed on as None so the
            # rule excludes it instead of counting it as a wrong answer.
            answers.append(None if raw is None else parse_answer(raw))
        return answers

    original_answers = sample(str(original_problem), int(original_samples))
    variant_answers = {}
    for family, variants in perturbations.items():
        variants = list(variants)
        if not variants:
            continue
        family_samples = []
        for variant in variants:
            family_samples.append(sample(str(variant), int(samples_per_perturbation)))
        variant_answers[str(family)] = family_samples

    result = score_problem(original_answers, variant_answers)
    return {
        "problem_id": problem_id,
        "original_answers": original_answers,
        "perturbation_answers": variant_answers,
        **result,
    }


def predict_batch(problems, generate, parse_answer, **sampling_options):
    """Collect and score each problem independently, preserving input order."""
    rows = []
    seen = set()
    for problem in problems:
        problem_id = str(problem.get("problem_id", ""))
        if not problem_id or problem_id in seen:
            raise ValueError("Every problem needs a unique non-empty problem_id")
        seen.add(problem_id)
        rows.append(collect_answer_bundle(
            problem_id=problem_id,
            original_problem=problem["problem"],
            perturbations=problem["perturbations"],
            generate=generate,
            parse_answer=parse_answer,
            **sampling_options,
        ))
    return rows
