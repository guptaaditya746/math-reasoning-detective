"""Pick a fixed, seeded set of MATH level-5 training problems for the run-3 length probe.

Usage: python scripts/prepare_math.py --out data/math_l5_300.jsonl [--n 300] [--seed 20261212]

Source: EleutherAI/hendrycks_math (MATH, Hendrycks et al. 2021; card says MIT), downloaded at
run time and never committed. Answers come from the last \\boxed{} in each reference solution.
Problems that appear verbatim in aimo-interp/train-main-v2 are dropped (no test leakage).
"""
import argparse
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from generate_lengths import last_boxed  # noqa: E402

REPO = "EleutherAI/hendrycks_math"
REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
            "number_theory", "prealgebra", "precalculus"]
C = {"step": "\033[1;36m", "ok": "\033[1;32m", "warn": "\033[1;33m", "off": "\033[0m"}


def select(rows, n, seed, exclude=()):
    exclude = {e.strip() for e in exclude}
    pool = [r for r in rows if r.get("level") == "Level 5" and r["problem"].strip() not in exclude
            and last_boxed(r.get("solution", "")) is not None]
    pool.sort(key=lambda r: r["problem"])
    random.Random(seed).shuffle(pool)
    return [{"problem": r["problem"], "answer": last_boxed(r["solution"]), "subject": r.get("type")}
            for r in pool[:n]]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--exclude-parquet", help="official parquet whose problems are removed")
    args = parser.parse_args(argv)
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rows = []
    for subject in SUBJECTS:
        path = hf_hub_download(REPO, f"{subject}/train-00000-of-00001.parquet", repo_type="dataset", revision=REVISION)
        part = pq.read_table(path).to_pylist()
        rows += part
        print(f"  {subject:28s} {len(part):5d} rows")
    exclude = []
    if args.exclude_parquet:
        exclude = [r["problem"] for r in pq.read_table(args.exclude_parquet).to_pylist()]
    chosen = select(rows, args.n, args.seed, exclude)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in chosen), encoding="utf-8")
    print(f"{C['ok']}✔ {len(chosen)} level-5 problems (seed {args.seed}) → {out}{C['off']}")


if __name__ == "__main__":
    main()
