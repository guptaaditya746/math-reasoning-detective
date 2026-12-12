"""R6 label-structure tests on aimo-interp/train-main-v2 (runtime download, licence 'other').

No problems, labels or outputs are exported. Rules: physics-through-ai-eyes cluster/NEXT_RUN_PLAN.md,
"R6 lock". R6 math tests use their own Bonferroni budget of 12 slots (raw p < .05/12); the R5
ten-slot rule is unchanged.

shared  Is fragility a property of the problem? Each labelled row is scored by the mean max_drop of
        OTHER models' rows (all efforts) on the same problem; within-stratum AUC for non-robust vs shorter
        text, problem-paired bootstrap, permutation of the problem -> score map within model.
effort  Does more test-time compute buy robustness? max_drop(medium) - max_drop(high) for gpt-oss
        on problems with both; exact one-sided sign-flip test.
"""
from collections import defaultdict
from itertools import product

import numpy as np

SLOTS = 12
THRESHOLD = 0.05 / SLOTS


def labelled(row):
    d = row["max_drop"]
    return d is not None and (d <= 0.10 or d >= 0.25)


def shared_scores(rows):
    """Row index -> mean max_drop of OTHER models' rows (any effort) on the same problem (NaN if none).
    Constant within (model, problem), so the within-model permutation below is exact."""
    by_problem = defaultdict(list)
    for i, r in enumerate(rows):
        if r["max_drop"] is not None:
            by_problem[r["problem"]].append(i)
    scores = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        others = [rows[j]["max_drop"] for j in by_problem[r["problem"]] if rows[j]["model_id"] != r["model_id"]]
        if others:
            scores[i] = float(np.mean(others))
    return scores


def _strata(rows, scores):
    strata = defaultdict(lambda: [[], []])
    for i, r in enumerate(rows):
        if labelled(r) and np.isfinite(scores[i]):
            strata[r["model_id"], r.get("reasoning_effort")][int(r["max_drop"] >= 0.25)].append(i)
    return strata


def stratified_auc(rows, scores):
    """Pairs (nonrobust i, robust j) within strata; returns edges over problems and pair outcomes
    [shorter text wins, score wins] (higher score / shorter text = predicted non-robust)."""
    problems = list(dict.fromkeys(r["problem"] for r in rows))
    pindex = {p: k for k, p in enumerate(problems)}
    edges, outcomes = [], []
    for robust_nonrobust in _strata(rows, scores).values():
        robust, nonrobust = robust_nonrobust
        for i in nonrobust:
            for j in robust:
                a, b = pindex[rows[i]["problem"]], pindex[rows[j]["problem"]]
                if a == b:
                    continue
                text = len(rows[i]["problem"]) - len(rows[j]["problem"])  # longer text -> non-robust
                s = scores[i] - scores[j]
                edges.append((a, b))
                outcomes.append([(text > 0) + 0.5 * (text == 0), (s > 0) + 0.5 * (s == 0)])
    if not edges:
        raise ValueError("no within-stratum pairs")
    e = np.array(edges).T
    return np.unique(e, return_inverse=True)[1].reshape(2, -1), np.array(outcomes, float)


def shared_permutation(rows, scores, reps=10000, seed=746):
    """Null: within each model the problem -> score map is shuffled (efforts move together)."""
    pairs = [(i, j) for robust, nonrobust in _strata(rows, scores).values()
             for i in nonrobust for j in robust if rows[i]["problem"] != rows[j]["problem"]]
    if not pairs:
        raise ValueError("no within-stratum pairs")
    a, b = np.array(pairs).T
    observed = float(np.mean((scores[a] > scores[b]) + 0.5 * (scores[a] == scores[b])))
    rng = np.random.default_rng(seed)
    plans = []
    by_model = defaultdict(list)
    for i, r in enumerate(rows):
        if np.isfinite(scores[i]):
            by_model[r["model_id"]].append(i)
    for idx in by_model.values():
        problems = sorted({rows[i]["problem"] for i in idx})
        first = {p: next(i for i in idx if rows[i]["problem"] == p) for p in problems}  # constant per problem
        position = np.array([problems.index(rows[i]["problem"]) for i in idx])
        plans.append((np.array(idx), position, scores[[first[p] for p in problems]]))
    null = np.empty(reps)
    shuffled = scores.copy()
    for rep in range(reps):
        for idx, position, values in plans:
            shuffled[idx] = rng.permutation(values)[position]
        d = shuffled[a] - shuffled[b]
        null[rep] = np.mean((d > 0) + 0.5 * (d == 0))
    p = float((1 + (null >= observed - 1e-12).sum()) / (reps + 1))
    return observed, p, null


def effort_pairs(rows, low="medium", high="high", model_prefix="openai/"):
    drops = defaultdict(dict)
    for r in rows:
        if r["model_id"].startswith(model_prefix) and r["max_drop"] is not None:
            drops[r["problem"]][r.get("reasoning_effort")] = r["max_drop"]
    return np.array([[v[low], v[high]] for _, v in sorted(drops.items()) if low in v and high in v])


def sign_flip_p(differences):
    """Exact one-sided p for mean(differences) > 0 under random sign flips (n <= 20), plus-one free."""
    d = np.asarray(differences, float)
    if len(d) > 20:
        raise ValueError("use a Monte Carlo test for more than 20 problems")
    observed = d.mean()
    signs = np.array(list(product((1, -1), repeat=len(d))))
    return float(((signs * d).mean(1) >= observed - 1e-12).mean())


def study(kind, out, data, **_):
    import pyarrow.parquet as pq

    rows = pq.read_table(data).to_pylist()
    if kind == "effort":
        pairs = effort_pairs(rows)
        if len(pairs) < 10:
            return {"unit": "problems", "n": len(pairs), "context": "too few problems with both efforts",
                    "names": ["Medium effort", "High effort"], "metric": "max_drop", "direction": -1}
        p = sign_flip_p(pairs[:, 0] - pairs[:, 1])
        low_high = effort_pairs(rows, "low", "high")
        diff = pairs[:, 0] - pairs[:, 1]
        panel = {"title": "max_drop, medium minus high, per problem", "xlabel": "Difference", "reference": 0,
                 "labels": [f"problem {i + 1}" for i in range(len(diff))], "values": diff.tolist()}
        return {"pairs": pairs, "unit": "problems", "direction": -1, "names": ["Medium effort", "High effort"],
                "panel": panel,
                "metric": "max_drop", "permutation_p": p, "adjusted_p": min(1.0, SLOTS * p),
                "gates": {f"exact sign-flip p < {THRESHOLD:.5f}": p < THRESHOLD},
                "diagnostics": {"low_vs_high_n": len(low_high),
                                "low_vs_high_mean_difference": float((low_high[:, 0] - low_high[:, 1]).mean())
                                if len(low_high) else None},
                "context": f"AIMO fa8af758 • gpt-oss medium vs high • {len(pairs)} problems • exact sign flips"}
    if kind != "shared":
        raise ValueError(kind)
    scores = shared_scores(rows)
    edges, outcomes = stratified_auc(rows, scores)
    observed, p, null = shared_permutation(rows, scores)
    covered = sum(1 for i, r in enumerate(rows) if labelled(r) and np.isfinite(scores[i]))
    panel = {"title": "Observed AUC vs permutation null", "xlabel": "Stratified AUC", "reference": 0.5,
             "labels": ["Observed", "Null 2.5%", "Null 97.5%"],
             "values": [float(observed), *np.quantile(null, [0.025, 0.975]).tolist()]}
    return {"pairs": outcomes, "edges": edges, "unit": "problems", "direction": 1, "panel": panel,
            "names": ["Shorter text", "Other models' drop"], "metric": "Stratified AUC",
            "permutation_p": p, "adjusted_p": min(1.0, SLOTS * p),
            "null95": np.quantile(null, [0.025, 0.975]).tolist(),
            "gates": {"AUC > 0.5": observed > 0.5, f"permutation p < {THRESHOLD:.5f}": p < THRESHOLD},
            "diagnostics": {"labelled_rows_scored": covered,
                            "labelled_rows": sum(labelled(r) for r in rows)},
            "context": f"AIMO fa8af758 • {covered} labelled rows with another model's label • within-stratum pairs"}
