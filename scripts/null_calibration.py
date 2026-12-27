"""How often does each shuffle raise a false alarm? MADE-UP noise data only (CPU, a few minutes).

Usage: python scripts/null_calibration.py [--studies 300] [--workers 4]

Every study has 36 problems, 80 rows and random features, so every "p <= 0.05" is a false
alarm. A correct test raises one in about 5% of the studies.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from demo import ROOT, WIDTH, made_up_world  # first: it limits the threads before numpy loads

import numpy as np

from math_reasoning_detective.probe import evaluate, permute_labels, permute_problem_columns


def one_study(seed, permutations):
    groups, labels, X = made_up_world(seed, layers=1)
    nulls = {"shuffle_rows": permute_labels, "shuffle_problems": permute_problem_columns(groups, np.arange(WIDTH))}
    row = {}
    for name, permute in nulls.items():
        result, _ = evaluate(name, X[:, 0], labels, groups, permutations=permutations, permute=permute,
                             repeats=1, seed=seed)
        row[name] = result["permutation_p"]
        row["auc"] = result["auc"]
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--studies", type=int, default=300)
    parser.add_argument("--permutations", type=int, default=99)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default=str(ROOT / "results" / "null_calibration.json"))
    args = parser.parse_args()
    seeds = range(1000, 1000 + args.studies)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(partial(one_study, permutations=args.permutations), seeds))
    report = {"note": "MADE-UP noise data. Every alarm is false; a correct test gives about 0.05.",
              "studies": args.studies, "permutations": args.permutations,
              "mean_auc_on_noise": float(np.mean([r["auc"] for r in rows]))}
    for name in ("shuffle_rows", "shuffle_problems"):
        rate = float(np.mean([r[name] <= 0.05 for r in rows]))
        error = 1.96 * float(np.sqrt(rate * (1 - rate) / args.studies))
        report[name] = {"false_alarm_rate": rate, "ci95": [max(0.0, rate - error), rate + error]}
    with open(args.out, "w") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
