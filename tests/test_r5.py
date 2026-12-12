import json

import numpy as np
from math_reasoning_detective.refinement import READERS, permutation, signal, transfer


def world():
    texts = ["x" * i for i in range(1, 21)]
    rows = [
        {
            "problem": p,
            "model_id": "m",
            "reasoning_effort": e,
            "max_drop": 0.4 if i < 10 else 0,
        }
        for e in ["a", "b"]
        for i, p in enumerate(texts)
    ]
    return texts, rows


def test_permutation_preserves_effort_and_detects_signal():
    texts, rows = world()
    gen = {p: {"new_tokens": 3, "terminated": True} for p in texts}
    a = permutation(rows, texts, np.arange(20), {READERS[0]: gen})
    b = permutation(rows[:20], texts, np.arange(20), {READERS[0]: gen})
    assert a["null95"] == b["null95"] and a["permutation_p"] == b["permutation_p"]
    assert a["adjusted_p"] < 0.05 and all(a["gates"].values())


def test_no_fit_tie_blocks_success():
    texts, rows = world()
    gen = {p: {"new_tokens": 30 - i, "terminated": True} for i, p in enumerate(texts)}
    result = permutation(rows, texts, np.arange(20), {READERS[0]: gen}, 500)
    assert not all(result["gates"].values())


def test_missing_controls_and_constant_null():
    texts, rows = world()
    result = permutation(rows, texts, np.ones(20), {}, 100)
    assert result["permutation_p"] == 1 and not result["complete"]


def test_path():
    x = np.arange(9, dtype=float)[None, :, None]
    assert signal("efficiency", x)[0] == 1
    x[0, 4] = 20
    assert 0 < signal("efficiency", x)[0] < 1


def test_retention():
    x = np.random.default_rng(42).normal(size=(15, 9, 3))
    x[:, 6] = x[:, 2]
    np.testing.assert_allclose(signal("neighbours", x), 1)


def test_finish_transfer(tmp_path):
    folder = tmp_path / "gens" / "math"
    folder.mkdir(parents=True)
    (tmp_path / "features").mkdir()
    x = np.tile(np.arange(12)[:, None, None], (1, 3, 2))
    names = list(map(str, range(12)))
    np.savez(
        tmp_path / "features" / (READERS[0] + "__default__math.npz"),
        hidden=x,
        problems=names,
    )
    (folder / (READERS[0] + "__default.gens.jsonl")).write_text(
        "\n".join(json.dumps({"problem": p, "terminated": int(p) > 5}) for p in names)
    )
    assert transfer(tmp_path, x)[-1] > transfer(tmp_path, x)[0]
