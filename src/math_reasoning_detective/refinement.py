"""No-fit robustness diagnostics. Runtime aimo-interp/train-main-v2 (licence
'other'), MATH via EleutherAI/hendrycks_math (upstream terms, licence unverified), pinned by cluster driver. No prompts or hidden states exported.
"""

from collections import defaultdict

import numpy as np

READERS = [
    "Qwen__Qwen3.5-4B",
    "Skywork__Skywork-OR1-Math-7B",
    "allenai__Olmo-3-7B-Think",
    "deepseek-ai__DeepSeek-R1-0528-Qwen3-8B",
]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def signal(kind, x):
    if kind == "consensus":
        # Midranks: a tied reader never introduces arbitrary problem ordering.
        p = (
            (x[:, :, None] > x[:, None, :]) + 0.5 * (x[:, :, None] == x[:, None, :])
        ).mean(-1)
        return -p.std(0)
    m = x.shape[1] // 2
    if kind in ("efficiency", "neighbours"):
        first, last = (x.shape[1] - 1) // 4, 3 * (x.shape[1] - 1) // 4
        if kind == "efficiency":
            length = np.linalg.norm(
                np.diff(x[:, first : last + 1], axis=1), axis=2
            ).sum(1)
            return np.linalg.norm(x[:, last] - x[:, first], axis=1) / np.maximum(
                length, 1e-12
            )

        def nearest(layer):
            v = unit(x[:, layer])
            sim = v @ v.T
            np.fill_diagonal(sim, -np.inf)
            return np.argsort(-sim, axis=1, kind="stable")[:, :5]

        return np.array(
            [len(set(a) & set(b)) / 5 for a, b in zip(nearest(first), nearest(last))]
        )
    if kind == "turn":
        return (unit(x[:, m] - x[:, m - 1]) * unit(x[:, m + 1] - x[:, m])).sum(1) - 1
    vec = unit(x[:, m])
    sim = vec @ vec.T
    np.fill_diagonal(sim, 0)
    return sim.sum(1) / (len(x) - 1)


def contrasts(rows, problems, scores):
    """Fixed corpus. Reweight both ends of each permissible AUC pair."""
    strata = defaultdict(lambda: [[], []])
    index = {p: i for i, p in enumerate(problems)}
    for row in rows:
        d = row["max_drop"]
        if d is not None and (d <= 0.10 or d >= 0.25):
            strata[row["model_id"], row.get("reasoning_effort")][int(d <= 0.10)].append(
                index[row["problem"]]
            )
    edges = [(i, j) for neg, pos in strata.values() for i in pos for j in neg if i != j]
    if not edges:
        raise ValueError("no within-stratum pairs")
    i, j = np.array(edges).T
    values = np.column_stack(([-len(p) for p in problems], scores))
    diff = values[i] - values[j]
    return np.unique([i, j], return_inverse=True)[1].reshape(2, -1), (
        diff > 0
    ) + 0.5 * (diff == 0)


def study(kind, out, data, **_):
    import pyarrow.parquet as pq

    rows = pq.read_table(data).to_pylist()
    problems = list(dict.fromkeys(r["problem"] for r in rows))
    inputs = []
    for reader in READERS if kind == "consensus" else READERS[:1]:
        with np.load(out / "math" / "features" / (reader + "__default.npz")) as f:
            idx = {p: i for i, p in enumerate(f["problems"])}
            order = [idx[p] for p in problems]
            if kind == "consensus":
                inputs.append(
                    f["scalars"][order, list(f["scalar_names"]).index("final_entropy")]
                )
            else:
                inputs.append(f["hidden"][order].astype(float))
    if not np.isfinite(inputs).all():
        raise ValueError("nonfinite reader state")
    if kind == "termination":
        try:
            scores = transfer(out / "math", inputs[0])
        except ValueError as error:  # a missing prerequisite is inconclusive, not a crash
            return {"n": 0, "unit": "problems", "context": f"Termination ridge unavailable: {error}"}
    else:
        scores = signal(kind, np.array(inputs) if kind == "consensus" else inputs[0])
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite probe score")
    edges, pairs = contrasts(rows, problems, scores)
    return {
        "names": [
            "Shorter text",
            {
                "turn": "Low turn",
                "density": "Typicality",
                "consensus": "Agreement",
                "efficiency": "Efficiency",
                "neighbours": "Retention",
                "termination": "Finish ridge",
            }[kind],
        ],
        "metric": "Stratified AUC",
        "unit": "problems",
        "direction": 1,
        "pairs": pairs,
        "edges": edges,
        **permutation(
            rows, problems, scores, generations(out / "math" / "gens" / "official")
        ),
        "context": f"AIMO fa8af758 • {len(rows)} rows • {len(pairs)} within-stratum pairs • fixed corpus",
    }


def permutation(rows, problems, scores, gens, reps=10000):
    """Shuffle the problem map once per model, shared by all reasoning efforts."""
    idx = {p: i for i, p in enumerate(problems)}
    models = defaultdict(lambda: defaultdict(lambda: [[], []]))
    for row in rows:
        d = row["max_drop"]
        if d is not None and (d <= 0.1 or d >= 0.25):
            models[row["model_id"]][row.get("reasoning_effort")][int(d <= 0.1)].append(
                idx[row["problem"]]
            )
    rng = np.random.default_rng(746)
    null = np.zeros(reps)
    controls = defaultdict(list)
    own = []
    complete = True
    count = 0
    for model, groups in sorted(models.items()):
        ids = sorted({i for g in groups.values() for side in g for i in side})
        pairs = [
            (i, j) for neg, pos in groups.values() for i in pos for j in neg if i != j
        ]
        if not pairs:
            continue
        i, j = np.array(pairs).T
        a, b = np.searchsorted(ids, [i, j])
        values = scores[ids]
        shuffled = values[rng.random((reps, len(ids))).argsort(axis=1)]
        for start in range(0, len(a), 128):
            block = slice(start, start + 128)
            diff = shuffled[:, a[block]] - shuffled[:, b[block]]
            null += ((diff > 0) + 0.5 * (diff == 0)).sum(1)
        count += len(i)
        for u, v in pairs:
            p, q = problems[u], problems[v]
            controls["characters"].append(np.sign(len(q) - len(p)))
            for key, source in (
                ("reader", READERS[0]),
                ("own", model.replace("/", "__")),
            ):
                g = gens.get(source, {})
                if p not in g or q not in g:
                    if key == "reader":
                        complete = False
                    continue
                controls[key + " length"].append(
                    np.sign(g[q]["new_tokens"] - g[p]["new_tokens"])
                )
                controls[key + " finish"].append(
                    int(g[p]["terminated"]) - int(g[q]["terminated"])
                )
                if key == "own":
                    own.append(np.sign(scores[u] - scores[v]))
    if not count:
        raise ValueError("no eligible pairs")
    null /= count
    observed = float(contrasts(rows, problems, scores)[1][:, 1].mean())
    rates = {k: float(0.5 + 0.5 * np.mean(v)) for k, v in controls.items()}
    matched = {
        k: float(0.5 + 0.5 * np.mean(own)) if k.startswith("own") else observed
        for k in rates
    }
    p = float((1 + (null >= observed - 1e-12).sum()) / (reps + 1))
    return {
        "permutation_p": p,
        "adjusted_p": min(1.0, 10 * p),
        "null95": np.quantile(null, [0.025, 0.975]).tolist(),
        "controls": rates,
        "matched_auc": matched,
        "complete": complete,
        "gates": {
            "AUC > 0.5": observed > 0.5,
            "Bonferroni p < .05": p < 0.005,
            "beats all matched controls": complete
            and all(matched[k] > v for k, v in rates.items()),
        },
    }


def generations(folder):
    import json

    return {
        f.name.split("__default.gens")[0]: {
            r["problem"]: r
            for r in (
                json.loads(line) for line in f.read_text().splitlines() if line.strip()
            )
        }
        for f in folder.glob("*__default.gens.jsonl")
    }


def transfer(folder, x):
    """MATH termination proxy only. No official outcomes in the ridge fit."""
    train = generations(folder / "gens" / "math")[READERS[0]]
    with np.load(folder / "features" / (READERS[0] + "__default__math.npz")) as f:
        problems = f["problems"]
        ids = [i for i, p in enumerate(problems) if p in train]
        y = np.array([train[problems[i]]["terminated"] for i in ids], float)
        if len(y) < 10 or not y.std():
            raise ValueError("insufficient termination variation")
        mid = x.shape[1] // 2
        features = f["hidden"][ids, mid].astype(float)
    mean = features.mean(0)
    scale = features.std(0) + 1e-6
    z = (features - mean) / scale
    kernel = z @ z.T / z.shape[1]
    alpha = np.linalg.solve(kernel + np.eye(len(y)), y - y.mean())
    return ((x[:, mid] - mean) / scale) @ (z.T @ alpha) / z.shape[1]
