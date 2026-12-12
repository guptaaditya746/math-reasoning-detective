"""CPU checks for the run-3 length probe, on synthetic features only."""
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import length_probe as lp  # noqa: E402
import prepare_math  # noqa: E402

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402


def _world(tmp, signal, seed=0, n_math=200, n_off=36, models=("org/a", "org/b"), d=64, layers=5):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=d)
    feats, gens, official = tmp / "features", tmp / "gens", tmp / "official"
    for p in (feats, gens, official):
        p.mkdir()
    off_problems = [f"official {i}" for i in range(n_off)]
    rows = []
    for m in models:
        name = lp.safe_name(m)
        X = rng.normal(size=(n_math, layers, d)).astype(np.float16)
        mid = X[:, layers // 2, :].astype(float)
        tokens = np.exp(6 + 0.4 * mid @ w / np.sqrt(d) + 0.1 * rng.normal(size=n_math))
        probs = [f"math {i}" for i in range(n_math)]
        np.savez_compressed(feats / f"{name}__math.npz", problems=np.array(probs), hidden=X)
        (gens / f"{name}.gens.jsonl").write_text("".join(
            json.dumps({"problem": p, "new_tokens": int(t), "terminated": bool(t < 3000)}) + "\n"
            for p, t in zip(probs, tokens)))
        Xo = rng.normal(size=(n_off, layers, d)).astype(np.float16)
        np.savez_compressed(feats / f"{name}.npz", problems=np.array(off_problems), hidden=Xo)
        latent = Xo[:, layers // 2, :].astype(float) @ w / np.sqrt(d)
        for p, z in zip(off_problems, latent):
            nonrobust = (z + rng.normal() * 0.5 > 0.3) if signal else rng.random() < 0.35
            rows.append({"model_id": m, "reasoning_effort": "default", "problem": p, "is_robust": not nonrobust,
                         "max_drop": 0.5 if nonrobust else 0.0})
        (official / f"{name}.gens.jsonl").write_text("".join(
            json.dumps({"problem": p, "new_tokens": int(rng.integers(500, 5000)), "terminated": True}) + "\n"
            for p in off_problems))
    pq.write_table(pa.Table.from_pylist(rows), tmp / "train.parquet")
    return tmp


def _run(tmp):
    code = lp.main(["--data", str(tmp / "train.parquet"), "--features", str(tmp / "features"),
                    "--math-gens", str(tmp / "gens"), "--official-gens", str(tmp / "official"),
                    "--out", str(tmp / "report"), "--permutations", "400"])
    return code, json.loads((tmp / "report" / "report.json").read_text())


def test_planted_length_signal_is_found(tmp_path):
    code, report = _run(_world(tmp_path, signal=True))
    assert code == 0
    assert report["headline"]["rows"] == 72
    assert all(info["cv_r2"] > 0.3 for info in report["models"].values())
    assert report["headline"]["auc_nonrobust"] > 0.7
    assert report["headline"]["perm_p"] < 0.05
    assert report["verdict"].startswith("WORKED")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_signal_is_not_called_a_success(tmp_path, seed):
    _, report = _run(_world(tmp_path, signal=False, seed=seed))
    assert not report["verdict"].startswith("WORKED")


def test_within_model_permutation_p_is_uniform_ish_under_null():
    rng = np.random.default_rng(0)
    hits = 0
    for rep in range(60):
        models = ["a"] * 30 + ["b"] * 30
        problems = [f"p{i}" for i in range(30)] * 2
        scores = rng.normal(size=60)
        labels = rng.random(60) < 0.4
        _, p = lp.within_model_permutation_p(scores, labels, models, problems, 200, seed=rep)
        hits += p < 0.05
    assert hits <= 9  # about 3 expected out of 60


def test_math_selection_is_seeded_level5_and_excludes_official():
    rows = [{"problem": f"q{i}", "level": "Level 5" if i % 2 else "Level 3", "solution": f"so \\boxed{{{i}}}"}
            for i in range(100)]
    a = prepare_math.select(rows, 10, seed=7, exclude=["q1", "q3"])
    b = prepare_math.select(rows, 10, seed=7, exclude=["q1", "q3"])
    assert a == b and len(a) == 10
    assert all(int(r["problem"][1:]) % 2 == 1 and r["problem"] not in ("q1", "q3") for r in a)
    assert all(r["answer"] == r["problem"][1:] for r in a)
