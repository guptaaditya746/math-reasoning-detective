"""Grouped-CV probes on cached forward-pass features (CPU, seconds).

Usage:
  python scripts/run_probe.py --data train-main-v2.parquet --features features/ --out probe/ \
      [--reader Qwen/Qwen3.5-4B] [--permutations 200]

Two ways to use a model's features (see docs/ideas-log.md):
* READER: one fixed model reads every problem; its features describe the PROBLEM. Combined
  with one-hot model_id / reasoning_effort, this covers all 80 labelled rows, gpt-oss
  rows included, without running gpt-oss.
* SELF: each row uses features from the model the row is about (only rows whose model was
  extracted). This is what an `are_robust` entry could compute at test time.

Pre-registered headline (decided before seeing numbers): READER = Qwen/Qwen3.5-4B, middle
layer, final prompt token, plus metadata, ridge with nested penalty choice. It "works" if the
permutation p < 0.05, where the null gives each problem ANOTHER problem's hidden state and
keeps labels and metadata in place (so it asks: does the hidden state add anything?).
Pooled out-of-fold AUC is biased in small grouped CV (one-hot model_id alone scores below
0.5 on real labels), so every set is judged against its own permutation null, not 0.5.
Everything else is exploratory: several layers are tried, so the best of them is optimistic.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from math_reasoning_detective.probe import (  # noqa: E402
    block_weights, evaluate, label_from_max_drop, permute_labels, permute_problem_columns,
)

C = {"h": "\033[1;36m", "ok": "\033[1;32m", "bad": "\033[1;31m", "warn": "\033[1;33m", "dim": "\033[2m", "off": "\033[0m"}
LAYER_FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def one_hot(values):
    levels = sorted(set(values))
    return np.array([[v == level for level in levels] for v in values], dtype=float), levels


def load_cache(features_dir, model_id, effort="default"):
    name = f"{model_id.replace('/', '__')}__{effort}"
    path = pathlib.Path(features_dir) / f"{name}.npz"
    if not path.exists():
        return None
    data = np.load(path)
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    index = {problem: i for i, problem in enumerate(data["problems"].tolist())}
    return {"index": index, "hidden": data["hidden"].astype(np.float32), "scalars": data["scalars"],
            "scalar_names": data["scalar_names"].tolist(), "meta": meta}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reader", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--no-layer-curves", action="store_true",
                        help="Skip AUC at every layer of every cached model (exploratory, for the plots)")
    args = parser.parse_args()

    import pyarrow.parquet as pq

    rows = pq.read_table(args.data).to_pylist()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = [r["is_robust"] if r["is_robust"] is not None else None for r in rows]
    rule = [label_from_max_drop(r["max_drop"]) for r in rows]
    mismatches = sum(1 for a, b in zip(labels, rule) if a is not None and a != b)
    problems = [r["problem"] for r in rows]
    group_ids = {p: i for i, p in enumerate(dict.fromkeys(problems))}
    groups = np.array([group_ids[p] for p in problems])
    meta_X, meta_levels = one_hot([f"{r['model_id']}|{r['reasoning_effort']}" for r in rows])
    length = np.log([len(p) for p in problems])[:, None]

    labelled = [v for v in labels if v is not None]
    print(f"{C['h']}━━ AIMO robustness probe (train-main-v2: {len(rows)} rows, {len(group_ids)} problems, "
          f"{len(labelled)} labelled, {np.mean(labelled):.0%} robust) ━━{C['off']}")
    print(f"  label rule check: {mismatches} rows disagree with the max_drop rule"
          + (f" {C['warn']}(check the data revision){C['off']}" if mismatches else ""))
    print(f"  majority-class accuracy: {max(np.mean(labelled), 1 - np.mean(labelled)):.3f}; chance AUC 0.5")
    print(f"  {C['dim']}grouped by problem, {args.repeats} repeated 6-fold splits, cluster bootstrap over problems{C['off']}")

    results, timing = [], []
    common = {"repeats": args.repeats}

    def run(name, X, y=labels, row_groups=groups, model="ridge", permute=permute_labels, reference=None, **kwargs):
        result, scores = evaluate(name, X, y, row_groups, model=model, permutations=args.permutations,
                                  permute=permute, reference_scores=reference, **common, **kwargs)
        result["null"] = getattr(permute, "__name__", "custom")
        results.append(result)
        significant = result.get("permutation_p", 1.0) < 0.05
        colour = C["ok"] if significant else C["warn"]
        extra = ""
        if "permutation_p" in result:
            extra = (f"  null mean {result['null_auc_mean']:.2f}, 95th {result['null_auc_95th']:.2f}, "
                     f"p={result['permutation_p']:.3f}")
        print(f"  {colour}{name:50s} AUC {result['auc']:.3f} [{result['auc_low']:.2f}, {result['auc_high']:.2f}]{C['off']}"
              f"  n={result['rows']} d={result['features']}{extra}", flush=True)
        return scores

    print(f"\n{C['h']}▶ baselines{C['off']}")
    meta_scores = run("meta (model_id x effort one-hot)", meta_X, model="logistic")
    run("meta + log problem length", np.hstack([meta_X, length]), model="logistic", reference=meta_scores,
        permute=permute_problem_columns(groups, [meta_X.shape[1]]))

    reader = load_cache(args.features, args.reader)
    if reader is None:
        print(f"{C['bad']}✘ no cached features for reader {args.reader} in {args.features}{C['off']}")
    else:
        timing.append(reader["meta"])
        index = [reader["index"][p] for p in problems]
        hidden = reader["hidden"][index]
        n_layers = hidden.shape[1] - 1
        mid = max(1, round(0.5 * n_layers))
        print(f"\n{C['h']}▶ READER {args.reader}: {n_layers} layers, hidden size {hidden.shape[2]}{C['off']}")
        X = np.hstack([hidden[:, mid, :], meta_X])
        weights = block_weights(hidden.shape[2], meta_X.shape[1])
        hidden_columns = np.arange(hidden.shape[2])
        run(f"HEADLINE reader L{mid} (mid) + meta", X, weights=weights, reference=meta_scores,
            permute=permute_problem_columns(groups, hidden_columns))
        for fraction in LAYER_FRACTIONS:
            layer = max(1, round(fraction * n_layers))
            run(f"reader L{layer} ({fraction:.0%}) alone", hidden[:, layer, :],
                permute=permute_problem_columns(groups, hidden_columns))
        scalars = reader["scalars"][index]
        run("reader scalars (surprisal, entropy, ...) + meta", np.hstack([scalars, meta_X]), model="logistic",
            reference=meta_scores, permute=permute_problem_columns(groups, np.arange(scalars.shape[1])))
        target = -np.array([r["max_drop"] for r in rows], dtype=float)  # higher = more robust
        run(f"reader L{mid} + meta, regress max_drop (94 rows)", X, weights=weights,
            regression_target=target, fit_mask=np.isfinite(target), reference=meta_scores,
            permute=permute_problem_columns(groups, hidden_columns))

    # SELF: rows whose own model has cached features
    print(f"\n{C['h']}▶ SELF features (the row's own model){C['off']}")
    caches = {}
    for model_id in sorted({r["model_id"] for r in rows}):
        efforts = sorted({r["reasoning_effort"] for r in rows if r["model_id"] == model_id})
        for effort in efforts:
            cache = load_cache(args.features, model_id, effort)
            if cache is not None:
                caches[(model_id, effort)] = cache
                if cache["meta"] and cache["meta"] not in timing:
                    timing.append(cache["meta"])
    keep = [i for i, r in enumerate(rows) if (r["model_id"], r["reasoning_effort"]) in caches]
    if len(keep) < 20:
        print(f"  {C['warn']}only {len(keep)} rows have own-model features; skipped{C['off']}")
    else:
        sub_labels = [labels[i] for i in keep]
        sub_groups = groups[keep]
        own = np.array([caches[(rows[i]["model_id"], rows[i]["reasoning_effort"])]["scalars"][
            caches[(rows[i]["model_id"], rows[i]["reasoning_effort"])]["index"][rows[i]["problem"]]] for i in keep])
        sub_meta = meta_X[keep][:, meta_X[keep].any(axis=0)]
        base = run("meta only, self rows", sub_meta, y=sub_labels, model="logistic",
                   row_groups=sub_groups)
        owners = np.array([rows[i]["model_id"] for i in keep])

        def shuffle_within_model(rng, X, y, width=own.shape[1]):
            """Each row gets its own model's scalars for a different problem."""
            Xp = np.array(X, float, copy=True)
            for model_id in np.unique(owners):
                members = np.flatnonzero(owners == model_id)
                Xp[members, :width] = np.asarray(X, float)[members[rng.permutation(len(members))], :width]
            return Xp, y

        run("own-model scalars + meta", np.hstack([own, sub_meta]), y=sub_labels, model="logistic",
            row_groups=sub_groups, reference=base, permute=shuffle_within_model)

    layer_curves = {}
    if not args.no_layer_curves:
        print(f"\n{C['h']}▶ exploratory: AUC at every layer, each cached model as READER (no nulls; for plots){C['off']}")
        for (model_id, effort), cache in sorted(caches.items()):
            if effort != "default":
                continue
            index = [cache["index"][p] for p in problems]
            stack = cache["hidden"][index]
            curve = []
            for layer in range(1, stack.shape[1]):
                result, _ = evaluate(f"{model_id} L{layer}", stack[:, layer, :], labels, groups, model="ridge",
                                     repeats=2)
                curve.append(result["auc"])
            layer_curves[model_id] = curve
            best = max(range(len(curve)), key=lambda i: curve[i])
            print(f"  {model_id:42s} {len(curve)} layers; best L{best + 1} AUC {curve[best]:.3f} (optimistic: picked after looking)")

    if timing:
        print(f"\n{C['h']}▶ forward-pass timing vs the 3600 s whole-run cap{C['off']}")
        for t in timing:
            print(f"  {t.get('model', '?'):42s} load {t.get('load_seconds', '?'):>6}s  "
                  f"{t.get('seconds_per_prompt', '?')}s/prompt  ~{t.get('projected_prompts_in_cap', '?')} prompts fit")

    report = {"rows": len(rows), "labelled": len(labelled), "problems": len(group_ids),
              "robust_rate": float(np.mean(labelled)), "label_rule_mismatches": mismatches,
              "reader": args.reader, "results": results, "timing": timing, "layer_curves": layer_curves,
              "note": "Grouped-by-problem CV on 80 labelled rows. Learning experiment; not a competition score."}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    lines = ["| feature set | model | rows | AUC | bootstrap 95% | null mean | null 95th | perm p |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        null = (f"{r['null_auc_mean']:.2f} | {r['null_auc_95th']:.2f} | {r['permutation_p']:.3f}"
                if "permutation_p" in r else " | | ")
        lines.append(f"| {r['name']} | {r['model']} | {r['rows']} | {r['auc']:.3f} | [{r['auc_low']:.2f}, {r['auc_high']:.2f}] | {null} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    headline = [r for r in results if r["name"].startswith("HEADLINE")]
    if headline:
        h = headline[0]
        worked = h.get("permutation_p", 1.0) < 0.05
        verdict = (f"WORKED (p={h['permutation_p']:.3f} < 0.05 against the problem-shuffled null)" if worked
                   else f"DID NOT WORK (p={h.get('permutation_p', float('nan')):.3f}; hidden state adds nothing detectable)")
        colour = C["ok"] if worked else C["warn"]
        print(f"\n{colour}headline: AUC {h['auc']:.3f} vs null mean {h.get('null_auc_mean', float('nan')):.3f} -> {verdict}{C['off']}")
    print(f"{C['dim']}wrote {out / 'report.json'} and report.md{C['off']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
