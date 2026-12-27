"""Follow ONE maths problem through the answer-agreement rule, from input to verdict.

Usage: python scripts/example_rule.py [--out results/example_rule.json] [--figure docs/figures/example_rule.png]

The problem was written for this repository; it is not from any dataset. The answers are
ILLUSTRATIVE: we typed them in, no model produced them. The rewrites (except the first) and
all scores are the real output of `rule_perturbations` and `score_problem`.
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from math_reasoning_detective.h22_rule import score_problem  # noqa: E402
from math_reasoning_detective.perturbations import numbers_preserved, rule_perturbations  # noqa: E402

PROBLEM = ("A gardener plants $n$ tulips. In rows of 7, there are 3 left over. "
           "In rows of 5, there are 2 left over. Find the smallest positive $n$.")
REPHRASED = ("Find the smallest positive $n$ such that $n$ tulips leave 3 over when planted "
             "in rows of 7, and 2 over when planted in rows of 5.")
TRUE_ANSWER = "17"  # 17 = 2*7 + 3 = 3*5 + 2. The rule never sees this.

# Typed in by hand. 52 = 17 + 35 also fits both conditions but is not the smallest.
ANSWERS = {
    "fragile": (["17", "17", "17", "52"],
                {"rephrase": [["17", "17"]], "rename": [["52", "52"]],
                 "typos": [["52", "52"], ["52", None]], "distract": [["52", "52"], ["52", "52"]]}),
    "stable": (["17", "17", "17", "52"],
               {"rephrase": [["17", "17"]], "rename": [["17", "17"]],
                "typos": [["17", "17"], ["52", "52"]], "distract": [["17", "17"], ["17", None]]}),
    "always wrong": (["52", "52", "52", "52"],
                     {"rephrase": [["52", "52"]], "rename": [["52", "52"]],
                      "typos": [["52", "52"], ["52", "52"]], "distract": [["52", "52"], ["52", "52"]]}),
    "unfinished": (["17", None, None, None],
                   {"rephrase": [["17", None]], "rename": [[None, None]],
                    "typos": [[None, None], [None, None]], "distract": [["52", None], [None, None]]}),
}


def build():
    rewrites = {"rephrase": [REPHRASED], **rule_perturbations(PROBLEM)}
    assert all(numbers_preserved(PROBLEM, text) for texts in rewrites.values() for text in texts)
    cases = {}
    for name, (original, variants) in ANSWERS.items():
        assert {k: len(v) for k, v in variants.items()} == {k: len(v) for k, v in rewrites.items()}
        cases[name] = {"original_answers": original, "perturbation_answers": variants,
                       "output": score_problem(original, variants)}
    return {"note": "Own problem, ILLUSTRATIVE answers typed by hand (no model was run). "
                    "Rewrites and outputs are real output of this repo's code.",
            "problem": PROBLEM, "true_answer": TRUE_ANSWER, "rewrites": rewrites, "cases": cases}


def draw(report, path, case="fragile"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    blue, orange, ink, soft = "#257de0", "#f47230", "#191919", "#666666"
    data = report["cases"][case]
    output = data["output"]
    gold = output["pseudo_gold"]
    rows = [("original", data["original_answers"])]
    for family, variants in data["perturbation_answers"].items():
        for number, samples in enumerate(variants, 1):
            rows.append((family if len(variants) == 1 else f"{family} {number}", samples))

    fig, axis = plt.subplots(figsize=(11, 5.4))
    axis.set(xlim=(0, 11), ylim=(-len(rows) - 0.3, 1.5))
    axis.axis("off")
    axis.text(0, 1.2, "One problem, seven versions: does the answer stay the same?", fontsize=15,
              fontweight="bold", color=ink)
    axis.text(0, 0.72, "Illustrative answers typed by hand, not model output. The score is real output of score_problem.",
              fontsize=10, color=soft)
    for index, (name, samples) in enumerate(rows):
        y = -index - (0.25 if index else 0)
        axis.text(0, y, name, va="center", fontsize=12, color=ink, fontweight="bold" if index == 0 else "normal")
        for column, answer in enumerate(samples):
            colour = "#d9d8d4" if answer is None else blue if answer == gold else orange
            axis.add_patch(FancyBboxPatch((1.6 + column * 0.85, y - 0.3), 0.7, 0.6, facecolor=colour,
                                          edgecolor="white", boxstyle="round,pad=0,rounding_size=0.08"))
            axis.text(1.95 + column * 0.85, y, "cut off" if answer is None else answer, ha="center", va="center",
                      fontsize=9 if answer is None else 12, color=ink if answer is None else "white", fontweight="bold")
        if index:
            usable = [a for a in samples if a]
            changed = max(sorted(set(usable)), key=usable.count) != gold
            axis.text(3.5, y, "changed" if changed else "same", va="center", fontsize=11, color=ink)
    consistency, wrong = output["original_self_consistency"], output["perturbation_wrong_fraction"]
    total = sum(f["n_variants"] for f in output["families"].values())
    agree = sum(a == gold for a in data["original_answers"])
    lines = [(0, "1. Most common original answer", f"{gold}, in {agree} of {len(data['original_answers'])} tries = {consistency:.2f}"),
             (-1.7, "2. Versions whose answer changed", f"{round(wrong * total)} of {total} = {wrong:.3f}"),
             (-3.4, "3. Score = 1. x 2.", f"{consistency:.2f} x {wrong:.3f} = {output['spurious_score']:.3f}"),
             (-5.1, "4. Verdict (limit 0.5)", "robust" if output["robust"] else "NOT robust: the answer depends on wording")]
    for y, title, value in lines:
        axis.text(5.6, y, title, va="center", fontsize=11, color=soft)
        axis.text(5.6, y - 0.55, value, va="center", fontsize=13, color=ink, fontweight="bold")
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ROOT / "results" / "example_rule.json"))
    parser.add_argument("--figure", default=str(ROOT / "docs" / "figures" / "example_rule.png"))
    args = parser.parse_args()
    report = build()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    draw(report, args.figure)
    for name, case in report["cases"].items():
        output = case["output"]
        score = "none " if output["spurious_score"] is None else f"{output['spurious_score']:.3f}"
        print(f"{name:13s} score {score}  robust = {output['robust']}  ({output['status']})")


if __name__ == "__main__":
    main()
