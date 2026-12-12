import numpy as np
from math_reasoning_detective.refinement import READERS, contrasts, signal, study


def test_turn():
    x = np.array([[[0, 0], [1, 0], [2, 0]], [[0, 0], [1, 0], [0, 0]]], float)
    np.testing.assert_allclose(signal("turn", x), [0, -2])


def test_density_excludes_self():
    np.testing.assert_allclose(
        signal("density", np.array([[[1.0, 0]], [[1, 0]], [[0, 1]]])), [0.5, 0.5, 0]
    )


def test_agreement_tied():
    np.testing.assert_allclose(signal("consensus", np.ones((4, 9))), 0)


def test_auc_strata_and_thresholds():
    rows = [
        {"problem": p, "model_id": "m", "max_drop": d, "reasoning_effort": e}
        for p, d, e in zip("abcd", [0.1, 0.25, 0.16, 0.3], "lllh")
    ]
    edges, values = contrasts(rows, list("abcd"), np.arange(4))
    assert values.tolist() == [[0.5, 0]] and edges.shape == (2, 1)


def test_reader_join(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    folder = tmp_path / "math" / "features"
    folder.mkdir(parents=True)
    for reader in READERS:
        np.savez(
            folder / (reader + "__default.npz"),
            problems=["bb", "a"],
            scalar_names=["final_entropy"],
            scalars=[[1], [2]],
            hidden=np.array([[[0], [1], [0]], [[0], [1], [2]]]),
        )
    data = tmp_path / "test.parquet"
    pq.write_table(
        pa.table(
            {"problem": ["a", "bb"], "model_id": ["m", "m"], "max_drop": [0.0, 0.3]}
        ),
        data,
    )
    assert study("turn", tmp_path, data)["pairs"].tolist() == [[1, 1]]
    assert study("consensus", tmp_path, data)["pairs"].tolist() == [[1, 0.5]]
