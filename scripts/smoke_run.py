"""Smoke-run the official-style `are_robust` entry point with a real model.

Usage: python scripts/smoke_run.py --model Qwen/Qwen3.5-4B --out runs/smoke
Set H22_* environment variables first (see submission/solution.py). The problems below
have easy known answers; they are NOT labelled for robustness, so the output only
shows that the code runs, how long it takes, and how many problems got a real score
instead of the neutral default. Needs a GPU and a cached model (run offline).
"""
import argparse
import json
import pathlib
import sys
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "submission"))

PROBLEMS = [
    "What is 17 multiplied by 23?",
    "Find the sum of all positive divisors of 28.",
    "If 3x + 5 = 29, find x.",
    "How many ways can 4 distinct books be arranged on a shelf?",
    "Find the remainder when 2^10 is divided by 7.",
    "What is the area of a right triangle with legs of length 6 and 8?",
    "Compute the greatest common divisor of 84 and 126.",
    "How many positive integers less than 50 are divisible by 3 or 5?",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--effort", default="default")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import solution

    records = []
    original = solution.collect_answer_bundle

    def recording(problem_id, problem, *a, **kw):
        result = original(problem_id, problem, *a, **kw)
        finished = [x for x in result["original_answers"] if x is not None]
        records.append({"problem": problem, "original_answers": result["original_answers"],
                        "finished_originals": len(finished), "robust": result["robust"],
                        "spurious_score": result.get("spurious_score")})
        return result

    solution.collect_answer_bundle = recording
    started = time.time()
    try:
        predictions = solution.are_robust(args.model, args.effort, PROBLEMS)
    except Exception:
        (out / "error.txt").write_text(traceback.format_exc())
        print(traceback.format_exc())
        sys.exit(1)
    seconds = time.time() - started
    scored = sum(1 for r in records if r["spurious_score"] is not None)
    summary = {
        "model": args.model, "effort": args.effort, "seconds": round(seconds, 1),
        "settings": {"originals": solution.ORIGINAL_SAMPLES, "variants": solution.VARIANT_SAMPLES,
                     "max_new_tokens": solution.MAX_NEW_TOKENS, "time_budget": solution.TIME_BUDGET},
        "problems": len(PROBLEMS), "predictions": predictions,
        "all_bool": all(type(p) is bool for p in predictions),
        "problems_with_real_score": scored,
        "problems_on_neutral_default": len(PROBLEMS) - scored,
        "records": records,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=1))


if __name__ == "__main__":
    main()
