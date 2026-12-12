"""R6 label-structure tests: shared fragility across models and reasoning effort."""
import numpy as np
import pytest

from math_reasoning_detective import r6


def _rows(rng, n_problems=24, planted=True):
    rows = []
    fragility = rng.random(n_problems)
    for p in range(n_problems):
        text = f"problem {p} " + "x" * int(rng.integers(5, 60))
        for model in ("m/a", "m/b", "m/c"):
            drop = fragility[p] * 0.5 if planted else rng.random() * 0.5
            rows.append({"model_id": model, "reasoning_effort": "default", "problem": text, "max_drop": drop})
    return rows


def test_shared_scores_exclude_same_model():
    rows = [{"model_id": "a", "reasoning_effort": "low", "problem": "p", "max_drop": 0.9},
            {"model_id": "a", "reasoning_effort": "high", "problem": "p", "max_drop": 0.0},
            {"model_id": "b", "reasoning_effort": "default", "problem": "p", "max_drop": 0.3},
            {"model_id": "b", "reasoning_effort": "default", "problem": "q", "max_drop": 0.3}]
    s = r6.shared_scores(rows)
    assert s[0] == s[1] == 0.3  # only model b counts for model a, whatever a's other effort says
    assert s[2] == pytest.approx(0.45)
    assert np.isnan(s[3])


def test_sign_flip_exact():
    assert r6.sign_flip_p([1.0] * 10) == pytest.approx(1 / 1024)
    assert r6.sign_flip_p([0.0] * 4) == 1.0
    with pytest.raises(ValueError):
        r6.sign_flip_p(np.ones(21))


def test_permutation_finds_planted_and_rejects_noise():
    rng = np.random.default_rng(1)
    rows = _rows(rng)
    scores = r6.shared_scores(rows)
    observed, p, _ = r6.shared_permutation(rows, scores, reps=500)
    assert observed > 0.8 and p < 0.01
    noise = _rows(rng, planted=False)
    observed, p, _ = r6.shared_permutation(noise, r6.shared_scores(noise), reps=500)
    assert p > 0.01


def test_effort_pairs_and_study(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = []
    for p in range(12):
        for effort, drop in (("medium", 0.3 + 0.01 * p), ("high", 0.1), ("low", 0.5)):
            rows.append({"model_id": "openai/gpt-oss-120b", "reasoning_effort": effort, "problem": f"p{p}",
                         "is_robust": drop <= 0.1, "max_drop": drop})
    path = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    spec = r6.study("effort", tmp_path, path)
    assert spec["permutation_p"] == pytest.approx(1 / 4096)
    assert all(spec["gates"].values()) and spec["diagnostics"]["low_vs_high_n"] == 12
    assert len(spec["panel"]["values"]) == 12
    few = tmp_path / "few.parquet"
    pq.write_table(pa.Table.from_pylist(rows[:9]), few)
    assert "pairs" not in r6.study("effort", tmp_path, few)  # 3 problems: inconclusive


def test_shared_study_shapes(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = _rows(np.random.default_rng(2))
    path = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    spec = r6.study("shared", tmp_path, path)
    assert spec["pairs"].shape[1] == 2 and spec["edges"].shape[0] == 2
    assert spec["edges"].shape[1] == len(spec["pairs"])
    assert spec["gates"]["AUC > 0.5"]


def test_length_probe_skips_capped_model_instead_of_crashing(tmp_path):
    """Found by the CPU dry run: every MATH generation at the cap gave a NumPy shape error."""
    import json
    import pathlib
    import sys

    import pyarrow as pa
    import pyarrow.parquet as pq

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    import length_probe as lp

    model = "m/x"
    feats, gens = tmp_path / "f", tmp_path / "g"
    feats.mkdir()
    gens.mkdir()
    problems = [f"p{i}" for i in range(12)]
    for suffix in ("__math", ""):
        np.savez(feats / f"{lp.safe_name(model)}{suffix}.npz", problems=np.array(problems),
                 hidden=np.random.default_rng(0).normal(size=(12, 3, 4)).astype(np.float16))
    (gens / f"{lp.safe_name(model)}.gens.jsonl").write_text(
        "\n".join(json.dumps({"problem": p, "new_tokens": 24, "terminated": False}) for p in problems))
    data = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist([{"model_id": model, "reasoning_effort": "default", "problem": p,
                                          "is_robust": True, "max_drop": 0.0} for p in problems]), data)
    code = lp.main(["--data", str(data), "--features", str(feats), "--math-gens", str(gens),
                    "--out", str(tmp_path / "o"), "--permutations", "10"])
    assert code == 1
    assert "INCONCLUSIVE" in (tmp_path / "o" / "report.md").read_text()


def test_termination_without_variation_is_inconclusive(tmp_path, monkeypatch):
    from math_reasoning_detective import refinement

    def boom(*_):
        raise ValueError("insufficient termination variation")

    monkeypatch.setattr(refinement, "transfer", boom)
    monkeypatch.setattr(refinement, "READERS", ["r"])
    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "math" / "features").mkdir(parents=True)
    np.savez(tmp_path / "math" / "features" / "r__default.npz", problems=np.array(["a", "b"]),
             hidden=np.zeros((2, 3, 4)), scalars=np.zeros((2, 1)), scalar_names=np.array(["final_entropy"]))
    data = tmp_path / "d.parquet"
    pq.write_table(pa.Table.from_pylist([{"model_id": "m", "reasoning_effort": "default", "problem": p,
                                          "max_drop": 0.0} for p in "ab"]), data)
    spec = refinement.study("termination", tmp_path, data)
    assert spec["n"] == 0 and "pairs" not in spec
