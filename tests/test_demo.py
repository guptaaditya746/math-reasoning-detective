"""The demo and the committed example must match the code. Made-up data only."""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import demo  # noqa: E402
import example_rule  # noqa: E402


def test_made_up_world_has_the_shape_of_the_study():
    groups, labels, X = demo.made_up_world(0)
    assert X.shape == (80, 36, demo.WIDTH) and len(set(groups)) == 36
    assert (X[groups == 1] == X[groups == 1][0]).all()  # one feature vector per problem


def test_demo_is_reproducible_and_best_layer_faces_a_higher_bar():
    saved = json.loads((ROOT / "results" / "demo.json").read_text())["noise_world"]
    small = demo.run(permutations=3, worlds=1)["noise_world"]
    new, old = np.array(small["layer_aucs"]), np.array(saved["layer_aucs"])
    fixed = 18 - 1  # layer 18, fixed in advance
    assert new.argmax() == old.argmax()
    assert new[[fixed, old.argmax()]] == pytest.approx(old[[fixed, old.argmax()]], abs=0.01)
    # Another CPU rounds differently. That can tip a near-tied penalty choice and move one single
    # layer (by 0.066 on an old CPU kernel), so the other layers are compared on average.
    assert np.abs(new - old).mean() < 0.01
    assert saved["null_95th_best_layer"] > saved["null_95th_one_layer"]
    assert saved["best_p_fair"] > saved["best_p_wrong"]


def test_p_value_counts_the_observed_result():
    assert demo.p_value(0.9, np.array([0.1, 0.2, 0.3])) == 0.25


def test_committed_example_is_the_real_output():
    saved = json.loads((ROOT / "results" / "example_rule.json").read_text())
    assert saved == json.loads(json.dumps(example_rule.build()))
    scores = {name: case["output"]["spurious_score"] for name, case in saved["cases"].items()}
    assert scores["fragile"] == pytest.approx(0.625) and scores["unfinished"] is None
