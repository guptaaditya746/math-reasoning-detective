"""Run-3 math test: a reasoning-length probe trained WITHOUT robustness labels, tested once.

Usage:
  python scripts/length_probe.py --data train-main-v2.parquet --features features/ \
      --math-gens gens/math --official-gens gens/official --out report/ [--permutations 10000]

Idea (BakeNekos, arXiv 2611.38628; not reproduced here): problems on which a model reasons
long are the ones it is fragile on. Labels for the probe are free: one capped generation per
MATH problem gives log(reasoning tokens). The probe never sees a robustness label.

PRE-REGISTERED (fixed before the run, 2026-12-12):
  * features: the model's OWN final-prompt-token hidden state at the middle layer
    (index (L+1)//2 of embeddings + L layers), standardised; ridge, lambda by 5-fold CV on MATH;
  * score for "non-robust" = predicted log length, z-scored within each model;
  * test rows: every official labelled row whose model_id has MATH features (default effort);
  * statistic: pooled AUC for non-robust; one-sided permutation p, problems shuffled WITHIN
    each model (the mapping problem -> score is permuted, labels stay);
  * success: Bonferroni p < 0.05 (10 slots) AND AUC above every control below. AUC < 0.5 is a sign flip = failure.
Controls, same test, no fitting: problem character length; generated length on the official
problem (one capped sample); not finishing under the cap.
"""
import argparse
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from math_reasoning_detective.probe import auc, label_from_max_drop  # noqa: E402

C = {"step": "\033[1;36m", "ok": "\033[1;32m", "warn": "\033[1;33m", "err": "\033[1;31m", "dim": "\033[2m", "off": "\033[0m"}
LAMBDAS = [0.1, 1, 10, 100, 1000, 10000]


def safe_name(model_id, effort="default"):
    return f"{model_id.replace('/', '__')}__{effort}"


def load_npz(path):
    data = np.load(path, allow_pickle=False)
    problems = [str(p) for p in data["problems"]]
    return {"problems": problems, "index": {p: i for i, p in enumerate(problems)},
            "hidden": data["hidden"].astype(np.float32)}


def load_gens(path):
    if not pathlib.Path(path).exists():
        return {}
    out = {}
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["problem"]] = row
    return out


def ridge_fit_predict(X, y, X_new, lam):
    mean, std = X.mean(0), X.std(0) + 1e-6
    Xs, Xn = (X - mean) / std, (X_new - mean) / std
    y_mean = y.mean()
    # dual form: n is small (hundreds), d is large (thousands)
    K = Xs @ Xs.T
    alpha = np.linalg.solve(K + lam * np.eye(len(K)), y - y_mean)
    return Xn @ (Xs.T @ alpha) + y_mean


def choose_lambda(X, y, k=5, seed=0):
    order = np.random.default_rng(seed).permutation(len(y))
    folds = [order[i::k] for i in range(k)]
    best = (-np.inf, LAMBDAS[0], None)
    for lam in LAMBDAS:
        pred = np.empty(len(y))
        for fold in folds:
            train = np.setdiff1d(order, fold)
            pred[fold] = ridge_fit_predict(X[train], y[train], X[fold], lam)
        r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
        if r2 > best[0]:
            best = (r2, lam, pred)
    return best


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def within_model_permutation_p(scores, labels, models, problems, permutations, seed=0):
    """One-sided p for AUC(non-robust) >= observed, permuting problem -> score inside each model."""
    observed = auc(scores, labels)
    rng = np.random.default_rng(seed)
    blocks = []
    for model in sorted(set(models)):
        rows = [i for i, m in enumerate(models) if m == model]
        uniq = sorted({problems[i] for i in rows})
        score_of = {}
        for i in rows:
            score_of[problems[i]] = scores[i]
        blocks.append((rows, uniq, score_of))
    hits = 0
    for _ in range(permutations):
        permuted = np.array(scores, dtype=float)
        for rows, uniq, score_of in blocks:
            shuffled = rng.permutation(uniq)
            mapping = {p: score_of[q] for p, q in zip(uniq, shuffled)}
            for i in rows:
                permuted[i] = mapping[problems[i]]
        value = auc(permuted, labels)
        hits += value is not None and value >= observed - 1e-12
    return observed, (hits + 1) / (permutations + 1)


def zscore_by(values, groups):
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    for g in set(groups):
        idx = [i for i, x in enumerate(groups) if x == g]
        v = values[idx]
        out[idx] = (v - v.mean()) / (v.std() + 1e-9)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--math-gens", required=True)
    parser.add_argument("--official-gens")
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--out", required=True)
    parser.add_argument("--permutations", type=int, default=10000)
    args = parser.parse_args(argv)

    import pyarrow.parquet as pq

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = pq.read_table(args.data).to_pylist()
    report = {"preregistered": __doc__.split("PRE-REGISTERED")[1].split("Controls")[0].strip(), "models": {}}
    print(f"{C['step']}▶ length probe: {len(rows)} official rows{C['off']}")
    candidates = args.models or sorted({r["model_id"] for r in rows})
    test_scores, test_labels, test_models, test_problems = [], [], [], []
    controls = {"problem characters": [], "generated tokens (official)": [], "did not finish (official)": []}
    for model in candidates:
        feat_math = pathlib.Path(args.features) / f"{safe_name(model)}__math.npz"
        feat_off = pathlib.Path(args.features) / f"{safe_name(model)}.npz"
        gens = load_gens(pathlib.Path(args.math_gens) / f"{safe_name(model)}.gens.jsonl")
        if not (feat_math.exists() and feat_off.exists() and gens):
            print(f"  {C['dim']}skip {model}: needs {feat_math.name}, {feat_off.name} and MATH generations{C['off']}")
            continue
        math_cache, off_cache = load_npz(feat_math), load_npz(feat_off)
        layer = (math_cache["hidden"].shape[1]) // 2
        train = [p for p in math_cache["problems"] if p in gens]
        X = math_cache["hidden"][[math_cache["index"][p] for p in train], layer, :]
        y = np.log(np.array([max(1, gens[p]["new_tokens"]) for p in train], dtype=float))
        if len(y) < 10 or not np.ptp(y) > 0:
            # e.g. every MATH generation hit the cap (likely for long reasoners at 4K): no length
            # signal to learn. Skip this model instead of crashing the whole test (found by the dry run).
            print(f"  {C['warn']}skip {model}: {len(y)} MATH generations, no length variation under the cap{C['off']}")
            report["models"][model] = {"math_problems": len(y), "skipped": "no length variation under the cap"}
            continue
        r2, lam, cv_pred = choose_lambda(X, y)
        model_rows = [r for r in rows if r["model_id"] == model and r["reasoning_effort"] == "default"
                      and label_from_max_drop(r["max_drop"]) is not None and r["problem"] in off_cache["index"]]
        info = {"math_problems": len(train), "layer": int(layer), "lambda": lam, "cv_r2": round(float(r2), 3),
                "cv_spearman": round(spearman(cv_pred, y), 3),
                "finished_under_cap": round(float(np.mean([gens[p]["terminated"] for p in train])), 3),
                "official_rows": len(model_rows)}
        if any("correct" in gens[p] for p in train):
            info["math_accuracy"] = round(float(np.mean([bool(gens[p].get("correct")) for p in train])), 3)
        report["models"][model] = info
        print(f"  {model:42s} MATH n={len(train)} L{layer} λ={lam:g} CV R²={r2:.3f} ρ={info['cv_spearman']:.3f}; "
              f"official rows {len(model_rows)}")
        if not model_rows:
            continue
        X_off = off_cache["hidden"][[off_cache["index"][r["problem"]] for r in model_rows], layer, :]
        pred = ridge_fit_predict(X, y, X_off, lam)
        official_gens = load_gens(pathlib.Path(args.official_gens) / f"{safe_name(model)}.gens.jsonl") if args.official_gens else {}
        for r, p in zip(model_rows, pred):
            test_scores.append(float(p))
            test_labels.append(not label_from_max_drop(r["max_drop"]))  # True = non-robust
            test_models.append(model)
            test_problems.append(r["problem"])
            controls["problem characters"].append(len(r["problem"]))
            g = official_gens.get(r["problem"])
            controls["generated tokens (official)"].append(g["new_tokens"] if g else np.nan)
            controls["did not finish (official)"].append((0.0 if g["terminated"] else 1.0) if g else np.nan)

    if not test_scores:
        print(f"{C['err']}✘ no test rows: nothing to evaluate{C['off']}")
        report["verdict"] = "INCONCLUSIVE: no test rows (no model had MATH features, generations and length variation)"
        (out / "report.json").write_text(json.dumps(report, indent=2))
        (out / "report.md").write_text("# Length probe (pre-registered)\n\n**" + report["verdict"] + "**\n\n"
                                       + "\n".join(f"- {m}: {i}" for m, i in report["models"].items()) + "\n")
        return 1
    labels = np.array(test_labels)
    scores = zscore_by(test_scores, test_models)
    headline_auc, headline_p = within_model_permutation_p(scores, labels, test_models, test_problems, args.permutations)
    report["headline"] = {"auc_nonrobust": round(float(headline_auc), 3), "perm_p": round(float(headline_p), 4),
                          "rows": len(labels), "nonrobust": int(labels.sum()),
                          "problems": len(set(test_problems)), "models": sorted(set(test_models))}
    report["headline"]["adjusted_p"] = min(1.,10*headline_p)
    report["controls"] = {}
    exact_controls = []
    for name, values in controls.items():
        values = np.array(values, dtype=float)
        keep = ~np.isnan(values)
        if keep.sum() < 10 or len(set(labels[keep])) < 2:
            report["controls"][name] = None
            continue
        idx = np.flatnonzero(keep)
        z = zscore_by(values[keep], [test_models[i] for i in idx])  # ties stay ties (AUC counts them as 0.5)
        a, p = within_model_permutation_p(z, labels[keep], [test_models[i] for i in idx],
                                          [test_problems[i] for i in idx], args.permutations)
        exact_controls.append(a)
        report["controls"][name] = {"auc_nonrobust": round(float(a), 3), "perm_p": round(float(p), 4), "adjusted_p": min(1., 10*p), "rows": int(keep.sum())}
    report["per_model_auc"] = {m: (round(float(auc(scores[[i for i, x in enumerate(test_models) if x == m]],
                                                      labels[[i for i, x in enumerate(test_models) if x == m]])), 3)
                                   if len(set(labels[[i for i, x in enumerate(test_models) if x == m]])) > 1 else None)
                               for m in sorted(set(test_models))}
    best_control = max([c["auc_nonrobust"] for c in report["controls"].values() if c] or [0.5])
    h = report["headline"]
    if headline_auc < 0.5:
        verdict = "FAILED: sign flip (longer predicted reasoning went with ROBUST rows)"
    elif len(exact_controls) != 3 or any(c["rows"] != len(labels) for c in report["controls"].values()):
        verdict = "INCONCLUSIVE: incomplete control coverage"
    elif headline_p < .005 and headline_auc > max(exact_controls or [.5]) and h["auc_nonrobust"] > best_control:
        verdict = "WORKED by the pre-registered rule"
    elif headline_p < .005:
        verdict = "NOT ENOUGH: significant, but a no-fit control is as good"
    else:
        verdict = "DID NOT WORK: not significant after ten-slot Bonferroni"
    report["verdict"] = verdict
    colour = C["ok"] if verdict.startswith("WORKED") else C["warn"]
    print(f"{colour}  HEADLINE AUC {h['auc_nonrobust']:.3f}, permutation p {h['perm_p']:.4f} "
          f"({h['rows']} rows, {h['problems']} problems) → {verdict}{C['off']}")
    for name, c in report["controls"].items():
        print(f"  control {name:30s} " + (f"AUC {c['auc_nonrobust']:.3f}  p {c['perm_p']:.4f}" if c else "not available"))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    lines = ["# Length probe (pre-registered)", "", f"**{verdict}**", "",
             f"Headline AUC (non-robust) {h['auc_nonrobust']}, permutation p {h['perm_p']}, "
             f"adjusted p {h['adjusted_p']:.5f}, {h['rows']} rows / {h['problems']} problems / {len(h['models'])} models.", "",
             "| control | AUC | p |", "| --- | --- | --- |"]
    lines += [f"| {n} | {c['auc_nonrobust']} | {c['perm_p']} |" if c else f"| {n} | n/a | n/a |"
              for n, c in report["controls"].items()]
    lines += ["", "| model | MATH n | CV R² | CV ρ | finished under cap | official rows | AUC |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {m} | {i['math_problems']} | {i.get('cv_r2', i.get('skipped'))} | {i.get('cv_spearman', '')} | "
              f"{i.get('finished_under_cap', '')} | {i.get('official_rows', 0)} | {report['per_model_auc'].get(m)} |"
              for m, i in report["models"].items()]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"{C['ok']}✔ {out / 'report.md'}{C['off']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
