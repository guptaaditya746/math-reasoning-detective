"""One-minute demo on MADE-UP data: why "the best of 36 layers" is not evidence.

Usage: python scripts/demo.py [--out results/demo.json] [--figure docs/figures/demo.png]

No download, no GPU, no real data. We invent 36 problems and 80 rows, and give every
problem random numbers instead of hidden states. So the right answer is known: there is
nothing to find. Then we run the same probe functions as the real study:

1. probe all 36 layers and look at the best one,
2. test one layer that was fixed in advance,
3. test the best layer twice: the wrong way and the fair way,
4. plant a real signal, to check that the test is able to say yes.
"""
import argparse
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # tiny matrices: more threads are slower
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from math_reasoning_detective.probe import (  # noqa: E402
    auc, cluster_bootstrap_auc, cross_validated_scores, permute_problem_columns,
)

LAYERS, WIDTH = 36, 64
FIXED_LAYER = 18  # the middle layer, chosen here, before any result is seen
ROWS_PER_PROBLEM = [1, 2, 3, 3] * 8 + [1, 2, 2, 3]  # 36 problems, 80 rows


def made_up_world(seed, layers=LAYERS, signal=0.0):
    """Invent labels and features. Returns (groups, labels, X) with X of shape (rows, layers, width).

    Each problem has a hidden difficulty that drives the labels of all its rows. The features
    are pure noise, one vector per problem, unless `signal` > 0 writes the difficulty into them.
    """
    rng = np.random.default_rng(seed)
    n_problems = len(ROWS_PER_PROBLEM)
    groups = np.repeat(np.arange(n_problems), ROWS_PER_PROBLEM)
    difficulty = rng.normal(size=n_problems)
    labels = (difficulty[groups] + 0.5 * rng.normal(size=len(groups)) < 0.7).tolist()  # about 74% robust
    features = rng.normal(size=(n_problems, layers, WIDTH))
    direction = rng.normal(size=WIDTH)
    direction /= np.linalg.norm(direction)
    features += signal * difficulty[:, None, None] * direction
    return groups, labels, features[groups]


def probe_auc(X, labels, groups):
    """Cross-validated AUC of the ridge probe, with whole problems held out."""
    scores, _ = cross_validated_scores(X, labels, groups, repeats=1)
    return auc(scores, labels), scores


def layer_aucs(X, labels, groups):
    return np.array([probe_auc(X[:, layer], labels, groups)[0] for layer in range(X.shape[1])])


def shuffled_aucs(X, labels, groups, permutations, seed=1):
    """AUC of every layer after giving each problem another problem's features. Shape (permutations, layers)."""
    rng = np.random.default_rng(seed)
    flat = X.reshape(len(X), -1)
    permute = permute_problem_columns(groups, np.arange(flat.shape[1]))
    return np.array([layer_aucs(permute(rng, flat, labels)[0].reshape(X.shape), labels, groups)
                     for _ in range(permutations)])


def p_value(observed, null):
    """Share of shuffled results at least as good as ours; the +1 counts our own result."""
    return float((1 + (null >= observed).sum()) / (1 + len(null)))


def run(permutations=99, worlds=20):
    groups, labels, X = made_up_world(seed=0)
    curve = layer_aucs(X, labels, groups)
    null = shuffled_aucs(X, labels, groups, permutations)
    fixed, best = FIXED_LAYER - 1, int(curve.argmax())
    _, scores = probe_auc(X[:, fixed], labels, groups)
    interval = cluster_bootstrap_auc(scores, labels, groups)

    repeats = [layer_aucs(world_X, y, g) for g, y, world_X in
               (made_up_world(seed) for seed in range(1, worlds + 1))]

    s_groups, s_labels, s_X = made_up_world(seed=0, layers=1, signal=4.0)
    s_auc, _ = probe_auc(s_X[:, 0], s_labels, s_groups)
    s_null = shuffled_aucs(s_X, s_labels, s_groups, permutations)[:, 0]

    return {
        "note": "MADE-UP DATA. Random numbers stand in for hidden states. Not a result about any model.",
        "rows": len(labels), "problems": len(ROWS_PER_PROBLEM), "layers": LAYERS,
        "robust_rate": float(np.mean(labels)), "permutations": permutations,
        "noise_world": {
            "layer_aucs": curve.tolist(),
            "fixed_layer": FIXED_LAYER, "fixed_auc": float(curve[fixed]),
            "fixed_ci95": [interval["auc_low"], interval["auc_high"]],
            "fixed_p": p_value(curve[fixed], null[:, fixed]),
            "best_layer": best + 1, "best_auc": float(curve[best]),
            "best_p_wrong": p_value(curve[best], null[:, best]),
            "best_p_fair": p_value(curve[best], null.max(axis=1)),
            "null_95th_one_layer": float(np.percentile(null[:, fixed], 95)),
            "null_95th_best_layer": float(np.percentile(null.max(axis=1), 95)),
        },
        "repeated_noise_worlds": {
            "fixed_aucs": [float(c[fixed]) for c in repeats],
            "best_aucs": [float(c.max()) for c in repeats],
        },
        "planted_signal_world": {"auc": s_auc, "p": p_value(s_auc, s_null)},
    }


def draw(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, ink, grey = "#257de0", "#f47230", "#191919", "#898781"
    noise, repeated = result["noise_world"], result["repeated_noise_worlds"]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": grey, "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), sharey=True, width_ratios=[3, 2])
    fig.suptitle("Made-up data with nothing to find: the best of 36 layers still looks good",
                 x=0.06, ha="left", fontsize=15, fontweight="bold", color=ink)

    layers = np.arange(1, result["layers"] + 1)
    left.plot(layers, noise["layer_aucs"], color=grey, linewidth=2)
    for layer, value, colour, name, offset in (
            (noise["fixed_layer"], noise["fixed_auc"], blue, "fixed in advance", (8, 26)),
            (noise["best_layer"], noise["best_auc"], orange, "best after looking", (9, 9))):
        left.plot(layer, value, "o", color=colour, markersize=11, markeredgecolor="white", markeredgewidth=2)
        left.annotate(f"{name}: {value:.2f}", (layer, value), xytext=offset, textcoords="offset points", color=ink)
    for level, name in ((noise["null_95th_one_layer"], "bar for\none layer"),
                        (noise["null_95th_best_layer"], "bar for the\nbest of 36")):
        left.plot([0, 37], [level, level], color=ink, linewidth=1, linestyle="--")
        left.text(37.5, level, f"{name}: {level:.2f}", color=ink, fontsize=10, va="center")
    left.set(xlabel="layer", ylabel="AUC of the probe", xlim=(0, 46), xticks=range(0, 37, 6))
    left.set_title("One made-up study (bar = 95% of shuffled results are below)", loc="left", fontsize=11)

    jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(repeated["fixed_aucs"]))
    for x, (key, colour) in enumerate((("fixed_aucs", blue), ("best_aucs", orange))):
        right.scatter(x + jitter, repeated[key], s=70, color=colour, edgecolor="white", linewidth=1.5, zorder=3)
        right.text(x + 0.22, np.mean(repeated[key]), f"mean\n{np.mean(repeated[key]):.2f}", va="center", color=ink)
    right.set_xticks([0, 1], ["layer fixed\nin advance", "best of\n36 layers"])
    right.set_xlim(-0.5, 1.6)
    right.set_title(f"{len(jitter)} more made-up studies", loc="left", fontsize=11)
    for axis in (left, right):
        axis.axhline(0.5, color=grey, linewidth=1, linestyle=":", zorder=0)
    right.text(1.6, 0.505, "coin flip", color="#52514e", fontsize=9, ha="right")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ROOT / "results" / "demo.json"))
    parser.add_argument("--figure", default=str(ROOT / "docs" / "figures" / "demo.png"))
    parser.add_argument("--permutations", type=int, default=99)
    parser.add_argument("--worlds", type=int, default=20)
    args = parser.parse_args()
    start = time.time()
    print("MADE-UP DATA: random numbers instead of hidden states. The true answer is 'nothing here'.\n")
    result = run(args.permutations, args.worlds)
    noise, repeated, planted = (result[k] for k in ("noise_world", "repeated_noise_worlds", "planted_signal_world"))
    low, high = noise["fixed_ci95"]
    print(f"1. Layer {noise['fixed_layer']}, fixed in advance   AUC {noise['fixed_auc']:.2f} "
          f"[{low:.2f}, {high:.2f}]  p = {noise['fixed_p']:.2f}")
    print(f"2. Layer {noise['best_layer']}, best of {result['layers']}         AUC {noise['best_auc']:.2f}")
    print(f"     wrong test (as if it was the only layer)   p = {noise['best_p_wrong']:.2f}")
    print(f"     fair test (best of 36 against best of 36)  p = {noise['best_p_fair']:.2f}")
    print(f"3. {len(repeated['best_aucs'])} more noise studies: fixed layer averages {np.mean(repeated['fixed_aucs']):.2f}, "
          f"best layer {np.mean(repeated['best_aucs']):.2f} "
          f"(from {min(repeated['best_aucs']):.2f} to {max(repeated['best_aucs']):.2f})")
    print(f"4. With a planted signal          AUC {planted['auc']:.2f}  p = {planted['p']:.2f}  <- the test can say yes")
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    draw(result, args.figure)
    print(f"\nWrote {out} and {args.figure} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
