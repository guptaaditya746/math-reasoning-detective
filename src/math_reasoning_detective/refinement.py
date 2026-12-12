"""No-fit robustness diagnostics. Runtime aimo-interp/train-main-v2 (licence
'other'), pinned by cluster driver. No prompts or hidden states exported.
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
    scores = signal(kind, np.array(inputs) if kind == "consensus" else inputs[0])
    edges, pairs = contrasts(rows, problems, scores)
    return {
        "names": [
            "Shorter text",
            {"turn": "Low turn", "density": "Typicality", "consensus": "Agreement"}[
                kind
            ],
        ],
        "metric": "Stratified AUC",
        "unit": "problems",
        "direction": 1,
        "pairs": pairs,
        "edges": edges,
        "gates": {"AUC > 0.5": bool(pairs[:, 1].mean() > 0.5)},
        "context": f"AIMO fa8af758 • {len(rows)} rows • {len(pairs)} within-stratum pairs • fixed corpus",
    }
