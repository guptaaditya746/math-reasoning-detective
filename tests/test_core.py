"""Pure-Python checks, written without being run."""
from math_reasoning_detective.answers import extract_answer
from math_reasoning_detective.h22_rule import score_problem
from math_reasoning_detective.perturbations import numbers_preserved, rename_symbols, rule_perturbations


def test_extract_answer():
    assert extract_answer(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert extract_answer("ANSWER: 42.") == "42"
    assert extract_answer("") is None


def test_unfinished_samples_are_excluded_not_wrong():
    result = score_problem(["7", "7", None], {"rename": [["7"], ["7"], [None], ["7"]]})
    assert result["perturbation_wrong_fraction"] == 0.0
    assert result["robust"] is True


def test_spurious_when_variants_disagree():
    result = score_problem(["7", "7"], {"rename": [["8"], ["8"], ["8"]]})
    assert result["spurious_score"] == 1.0 and result["robust"] is False


def test_too_little_evidence_gives_no_score():
    assert score_problem(["7"], {"rename": [["8"]]})["spurious_score"] is None


def test_rename_keeps_commands_and_swaps_symbols():
    assert rename_symbols(r"Find $x+\frac{y}{2}$.") == r"Find $u+\frac{v}{2}$."
    assert rename_symbols("No math here.") is None


def test_numbers_preserved():
    assert numbers_preserved("add 3 and 4", "sum of 4 and 3")
    assert not numbers_preserved("add 3 and 4", "add 3 and 5")


def test_rule_perturbations_differ_from_original():
    text = "Compute $x+2$ for the given problem statement."
    assert all(v != text for vs in rule_perturbations(text).values() for v in vs)


def test_deadline_marks_remaining_samples_unfinished():
    from math_reasoning_detective.sampling import collect_answer_bundle
    ticks = iter([0, 0, 5, 5, 5, 5, 5, 5, 5, 5])  # clock: first call ok, then past the deadline
    calls = []

    def generate(text):
        calls.append(text)
        return "\\boxed{3}"

    result = collect_answer_bundle(
        "p", "Compute 1+2.", {"rephrase": ["Add 1 and 2."]}, generate, lambda raw: "3",
        original_samples=2, samples_per_perturbation=1,
        deadline=1, clock=lambda: next(ticks),
    )
    assert len(calls) == 1  # only the first sample ran before the deadline
    assert result["original_answers"] == ["3", None]


def test_generate_many_is_used_for_batches():
    from math_reasoning_detective.sampling import collect_answer_bundle
    seen = []

    def many(text, count):
        seen.append((text, count))
        return ["\\boxed{3}"] * count

    collect_answer_bundle(
        "p", "Compute 1+2.", {"rephrase": ["Add 1 and 2."]}, None, lambda raw: "3",
        original_samples=3, samples_per_perturbation=2, generate_many=many,
    )
    assert seen == [("Compute 1+2.", 3), ("Add 1 and 2.", 2)]
