"""CPU checks for the grouped-CV probe, on synthetic data only."""
import numpy as np
import pytest

from math_reasoning_detective.probe import (
    auc, block_weights, cluster_bootstrap_auc, cross_validated_scores, evaluate, grouped_folds,
    label_from_max_drop, logistic_scores, permute_problem_columns, ridge_scores,
)


def test_label_rule():
    assert label_from_max_drop(-0.05) is True
    assert label_from_max_drop(0.10) is True
    assert label_from_max_drop(0.15) is None
    assert label_from_max_drop(0.25) is False
    assert label_from_max_drop(float("nan")) is None


def test_auc_basics():
    assert auc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == 1.0
    assert auc([0.9, 0.8, 0.2, 0.1], [False, False, True, True]) == 0.0
    assert auc([0.5, 0.5, 0.5, 0.5], [False, True, False, True]) == 0.5
    assert auc([1, 2], [True, True]) is None


def test_grouped_folds_never_split_a_group():
    groups = np.repeat(np.arange(36), [1, 2, 3, 4, 5] * 7 + [1])
    folds = grouped_folds(groups, 6, seed=3)
    assert sorted(np.concatenate(folds).tolist()) == list(range(len(groups)))
    for fold in folds:
        others = np.setdiff1d(np.arange(len(groups)), fold)
        assert not set(groups[fold]) & set(groups[others])
    sizes = [len(f) for f in folds]
    assert max(sizes) - min(sizes) <= 5


def _synthetic(signal, n_groups=36, per_group=(1, 2, 3, 4), dims=200, seed=0):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=dims)
    direction /= np.linalg.norm(direction)  # a dense direction, as a probe direction in a hidden state is
    groups, X, y = [], [], []
    for g in range(n_groups):
        difficulty = rng.normal()
        centre = rng.normal(size=dims)  # rows of one problem share most of their features
        for _ in range(per_group[g % len(per_group)]):
            row = centre + 0.3 * rng.normal(size=dims) + signal * difficulty * direction
            X.append(row)
            y.append(bool(difficulty + 0.3 * rng.normal() < 0.6))  # about 70% robust
            groups.append(g)
    return np.array(X), y, np.array(groups)


def test_ridge_finds_a_real_signal():
    X, y, groups = _synthetic(signal=5.0)
    result, _ = evaluate("signal", X, y, groups, model="ridge", repeats=2)
    assert result["auc"] > 0.8 and result["auc_low"] > 0.5


def test_no_signal_gives_an_interval_around_chance():
    X, y, groups = _synthetic(signal=0.0, seed=4)
    result, _ = evaluate("noise", X, y, groups, model="ridge", repeats=2, permutations=20)
    assert result["auc_low"] < 0.5 < result["auc_high"]
    assert result["permutation_p"] > 0.05


def test_group_leakage_would_be_caught():
    """Rows of one problem share features, so an ungrouped split would look good; grouped CV must not."""
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(30), 3)
    labels_by_group = rng.random(30) < 0.7
    centres = rng.normal(size=(30, 50))
    X = centres[groups] + 0.01 * rng.normal(size=(90, 50))  # problem identity only
    y = [bool(labels_by_group[g]) for g in groups]
    result, _ = evaluate("identity", X, y, groups, model="ridge", repeats=3)
    assert result["auc_low"] < 0.5 < result["auc_high"]


def test_logistic_and_ridge_rank_a_clear_feature():
    x = np.linspace(-2, 2, 40)[:, None]
    y = (x[:, 0] > 0)
    assert auc(logistic_scores(x, y, x), y) == 1.0
    assert auc(ridge_scores(x, y, x, 0.1), y) == 1.0


def test_unlabelled_rows_are_scored_but_not_fitted_or_counted():
    X, y, groups = _synthetic(signal=5.0)
    y = list(y)
    y[0] = None
    y[5] = None
    scores, _ = cross_validated_scores(X, y, groups, repeats=1)
    assert len(scores) == len(y) and np.isfinite(scores).all()
    result, _ = evaluate("partial", X, y, groups, repeats=1)
    assert result["rows"] == len(y) - 2


def test_regression_target_may_use_unlabelled_rows():
    X, y, groups = _synthetic(signal=5.0)
    target = np.where(np.array(y), 0.0, -0.5) + 0.01 * np.arange(len(y)) % 0.05
    y = list(y)
    y[1] = None  # unlabelled for the classifier, still has a regression target
    fit = np.ones(len(y), bool)
    scores, _ = cross_validated_scores(X, y, groups, regression_target=target, fit_mask=fit, repeats=1)
    mask = np.array([v is not None for v in y])
    assert auc(scores[mask], np.array([bool(v) for v in np.array(y, dtype=object)[mask]])) > 0.8


def test_paired_bootstrap_difference():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(40), 2)
    labels = rng.random(80) < 0.7
    good = labels + 0.3 * rng.normal(size=80)
    bad = rng.normal(size=80)
    result = cluster_bootstrap_auc(good, labels, groups, reps=500, other_scores=bad)
    assert result["diff_low"] > 0


def test_too_few_groups_is_an_error():
    with pytest.raises(ValueError):
        grouped_folds([1, 1, 1], 3)


def _problem_level(signal, seed, n_groups=36, dims=64):
    """Labels correlated within a problem; features constant within a problem (like reader features)."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 6, size=n_groups)
    groups = np.repeat(np.arange(n_groups), sizes)
    difficulty = rng.normal(size=n_groups)
    direction = rng.normal(size=dims)
    direction /= np.linalg.norm(direction)
    feats = rng.normal(size=(n_groups, dims)) + signal * difficulty[:, None] * direction
    meta = np.eye(4)[rng.integers(0, 4, size=len(groups))]
    X = np.hstack([feats[groups], meta])
    y = [bool(difficulty[g] + 0.5 * rng.normal() < 0.6) for g in groups]
    return X, y, groups, dims


def test_problem_level_null_is_calibrated_on_random_features():
    """The check that found the row-shuffle problem: random per-problem features must not look significant."""
    small_p = 0
    for seed in range(6):
        X, y, groups, dims = _problem_level(0.0, seed)
        result, _ = evaluate("random", X, y, groups, model="ridge", repeats=1, permutations=30,
                             permute=permute_problem_columns(groups, np.arange(dims)),
                             weights=block_weights(dims, 4), seed=seed)
        small_p += result["permutation_p"] < 0.05
    assert small_p <= 1


def test_problem_level_null_detects_real_signal():
    X, y, groups, dims = _problem_level(4.0, 11)
    result, _ = evaluate("signal", X, y, groups, model="ridge", repeats=1, permutations=30,
                         permute=permute_problem_columns(groups, np.arange(dims)), weights=block_weights(dims, 4))
    assert result["permutation_p"] < 0.05 and result["auc"] > result["null_auc_95th"]


def test_problem_column_permutation_keeps_other_columns():
    groups = np.array([0, 0, 1, 2, 2])
    X = np.array([[0, 9], [0, 8], [1, 7], [2, 6], [2, 5]], float)
    Xp, y = permute_problem_columns(groups, [0])(np.random.default_rng(0), X, [True] * 5)
    assert (Xp[:, 1] == X[:, 1]).all()
    assert Xp[0, 0] == Xp[1, 0] and Xp[3, 0] == Xp[4, 0]  # still constant within a problem
    assert sorted(set(Xp[:, 0])) == [0, 1, 2]
