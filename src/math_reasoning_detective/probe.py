"""Grouped cross-validated probes for "is this model robust on this problem?" (numpy only).

Data: `aimo-interp/train-main-v2` (94 rows, 36 problems; columns model_id,
reasoning_effort, problem, is_robust, max_drop). The label rule is public: robust iff
max_drop <= 0.10, non-robust iff max_drop >= 0.25, otherwise unlabelled.

Every evaluation is cross-validated GROUPED BY PROBLEM, so no problem is ever in both the
training and the test fold (rows for the same problem under different models are not
independent). Out-of-fold scores are pooled into one AUC, and the interval is a cluster
bootstrap over problems. A permutation test re-fits on shuffled labels to show what
"no signal" looks like with this exact pipeline. With 80 labelled rows, expect wide
intervals: this is a learning experiment, not a leaderboard estimate.

Feature sets are matrices built by the caller; this module only fits and scores.
"""
import numpy as np

ROBUST_MAX = 0.10
NON_ROBUST_MIN = 0.25


def label_from_max_drop(max_drop):
    """True / False / None following the dataset's published rule."""
    if max_drop is None or max_drop != max_drop:
        return None
    if max_drop <= ROBUST_MAX:
        return True
    if max_drop >= NON_ROBUST_MIN:
        return False
    return None


# ---------------------------------------------------------------- metrics
def auc(scores, labels):
    """Mann-Whitney AUC with tie handling; None if one class is missing."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    values = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(values))
    i = 0
    while i < len(values):  # average ranks over ties
        j = i
        while j + 1 < len(values) and values[j + 1] == values[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    full = np.empty(len(values))
    full[order] = ranks
    rank_sum = full[: len(pos)].sum()
    return float((rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cluster_bootstrap_auc(scores, labels, groups, reps=2000, seed=0, other_scores=None):
    """Percentile 95% interval of AUC, resampling whole problems with replacement.

    With `other_scores`, also returns the interval of AUC(scores) - AUC(other_scores) on
    the same resamples (a paired comparison).
    """
    rng = np.random.default_rng(seed)
    scores, labels, groups = np.asarray(scores, float), np.asarray(labels, bool), np.asarray(groups)
    unique = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in unique}
    draws, diffs = [], []
    for _ in range(reps):
        pick = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([members[g] for g in pick])
        value = auc(scores[index], labels[index])
        if value is None:
            continue
        draws.append(value)
        if other_scores is not None:
            other = auc(np.asarray(other_scores, float)[index], labels[index])
            diffs.append(value - other)
    result = {"auc_low": float(np.percentile(draws, 2.5)), "auc_high": float(np.percentile(draws, 97.5)),
              "bootstrap_reps": len(draws)}
    if other_scores is not None:
        result.update(diff_low=float(np.percentile(diffs, 2.5)), diff_high=float(np.percentile(diffs, 97.5)))
    return result


# ---------------------------------------------------------------- folds
def grouped_folds(groups, k, seed=0):
    """Split row indices into k folds so that each group lands in exactly one fold.

    Groups are shuffled, then assigned greedily to the currently smallest fold, which keeps
    fold sizes even when groups have different sizes.
    """
    groups = np.asarray(groups)
    unique = np.unique(groups)
    k = int(min(k, len(unique)))
    if k < 2:
        raise ValueError("need at least two groups")
    rng = np.random.default_rng(seed)
    unique = unique[rng.permutation(len(unique))]
    sizes = {g: int((groups == g).sum()) for g in unique}
    folds = [[] for _ in range(k)]
    totals = [0] * k
    for g in sorted(unique, key=lambda g: -sizes[g]):  # stable for equal sizes after the shuffle
        target = int(np.argmin(totals))
        folds[target].append(g)
        totals[target] += sizes[g]
    return [np.flatnonzero(np.isin(groups, fold)) for fold in folds]


# ---------------------------------------------------------------- models
def _standardize(train, test):
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std < 1e-8] = 1.0
    return (train - mean) / std, (test - mean) / std


def ridge_scores_multi(X_train, y_train, X_test, lams, weights=None):
    """Kernel (dual) ridge on standardized features for several penalties at once.

    `y_train` may be boolean (ridge classifier, targets +-1) or real (regression).
    Each `lam` is relative: the penalty is lam * trace(K) / n. `weights` multiplies
    standardized columns, so a small block (e.g. 9 metadata columns) is not drowned by
    thousands of hidden-state columns; see `block_weights`. One eigendecomposition of the
    kernel serves every penalty. Returns an array (len(lams), n_test).
    """
    Xtr, Xte = _standardize(np.asarray(X_train, float), np.asarray(X_test, float))
    if weights is not None:
        Xtr, Xte = Xtr * weights, Xte * weights
    y = np.asarray(y_train)
    y = 2.0 * y.astype(float) - 1.0 if y.dtype == bool else y.astype(float)
    offset = y.mean()
    K = Xtr @ Xtr.T
    cross = Xte @ Xtr.T
    n = len(y)
    scale = np.trace(K) / n if np.trace(K) > 0 else 1.0
    eigenvalues, eigenvectors = np.linalg.eigh(K)
    projected = eigenvectors.T @ (y - offset)
    out = []
    for lam in lams:
        alpha = eigenvectors @ (projected / (np.maximum(eigenvalues, 0) + lam * scale))
        out.append(cross @ alpha + offset)
    return np.array(out)


def ridge_scores(X_train, y_train, X_test, lam, weights=None):
    """Single-penalty form of `ridge_scores_multi`."""
    return ridge_scores_multi(X_train, y_train, X_test, [lam], weights)[0]


def logistic_scores(X_train, y_train, X_test, lam=1.0, iterations=50):
    """L2-penalised logistic regression by Newton's method (for few features)."""
    Xtr, Xte = _standardize(np.asarray(X_train, float), np.asarray(X_test, float))
    Xtr = np.hstack([np.ones((len(Xtr), 1)), Xtr])
    Xte = np.hstack([np.ones((len(Xte), 1)), Xte])
    y = np.asarray(y_train, float)
    w = np.zeros(Xtr.shape[1])
    penalty = lam * np.eye(len(w))
    penalty[0, 0] = 0.0  # no penalty on the intercept
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xtr @ w, -30, 30)))
        gradient = Xtr.T @ (p - y) + penalty @ w
        hessian = (Xtr * (p * (1 - p))[:, None]).T @ Xtr + penalty + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(hessian, gradient)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return Xte @ w


LAMBDA_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)


def block_weights(*block_sizes):
    """Column weights giving each block the same total variance after standardization."""
    largest = max(block_sizes)
    return np.concatenate([np.full(size, np.sqrt(largest / size)) for size in block_sizes])


def _choose_lambda(X, y, groups, grid, seed, inner_k=4, weights=None):
    """Inner grouped CV on the training rows only; ties go to the larger penalty."""
    if len(np.unique(groups)) < inner_k or len(set(np.asarray(y, bool))) < 2:
        return grid[len(grid) // 2]
    grid = sorted(grid, reverse=True)
    scores = np.zeros((len(grid), len(y)))
    for test in grouped_folds(groups, inner_k, seed=seed):
        train = np.setdiff1d(np.arange(len(y)), test)
        scores[:, test] = ridge_scores_multi(X[train], y[train], X[test], grid, weights)
    best, best_auc = grid[0], -1.0
    for lam, row in zip(grid, scores):
        value = auc(row, np.asarray(y, bool))
        if value is not None and value > best_auc + 1e-12:
            best, best_auc = lam, value
    return best


def cross_validated_scores(X, y, groups, model="ridge", k=6, repeats=5, seed=0,
                           regression_target=None, fit_mask=None, lambda_grid=LAMBDA_GRID, weights=None):
    """Out-of-fold scores (higher = more likely robust), averaged over repeated splits.

    `model`: "ridge" (nested lambda choice), "logistic" (lam=1) or "constant".
    `regression_target`: if given (e.g. -max_drop), ridge regresses it instead of the label,
    and may train on rows whose label is None (`fit_mask` selects rows usable for fitting).
    Scores are returned for every row; evaluate them on labelled rows only.
    """
    X = np.asarray(X, float)
    groups = np.asarray(groups)
    n = len(groups)
    labels = np.array([bool(v) if v is not None else False for v in y])
    labelled = np.array([v is not None for v in y])
    fit_mask = labelled if fit_mask is None else np.asarray(fit_mask, bool)
    total = np.zeros(n)
    lambdas = []
    for r in range(repeats):
        scores = np.zeros(n)
        for test in grouped_folds(groups, k, seed=seed + r):
            train = np.setdiff1d(np.arange(n), test)
            train = train[fit_mask[train]]
            if model == "constant":
                scores[test] = 0.0
                continue
            if regression_target is not None:
                target = np.asarray(regression_target, float)[train]
                lam = 1.0
                scores[test] = ridge_scores(X[train], target, X[test], lam, weights)
            elif model == "ridge":
                lam = _choose_lambda(X[train], labels[train], groups[train], lambda_grid, seed + r,
                                     weights=weights)
                lambdas.append(lam)
                scores[test] = ridge_scores(X[train], labels[train], X[test], lam, weights)
            elif model == "logistic":
                scores[test] = logistic_scores(X[train], labels[train], X[test])
            else:
                raise ValueError(f"unknown model {model}")
        total += scores
    return total / repeats, lambdas


def permute_labels(rng, X, y):
    """Null for features that vary by row (e.g. model_id): shuffle labels among labelled rows."""
    y = list(y)
    labelled = [i for i, v in enumerate(y) if v is not None]
    shuffled = list(y)
    for i, j in zip(labelled, rng.permutation(len(labelled))):
        shuffled[i] = y[labelled[j]]
    return X, shuffled


def permute_problem_columns(groups, columns):
    """Null for per-problem features: give each problem another problem's feature vector.

    Labels and all other columns (e.g. metadata) stay in place, so this asks exactly
    "do these columns add anything beyond the rest?". It keeps the within-problem label
    correlation that a row-level label shuffle would destroy (a row-level shuffle was
    anti-conservative on random features in our own check, 2026-12-11).
    """
    groups = np.asarray(groups)
    unique = np.unique(groups)
    first_row = {g: int(np.flatnonzero(groups == g)[0]) for g in unique}
    columns = np.asarray(columns)

    def permute(rng, X, y):
        mapping = dict(zip(unique, unique[rng.permutation(len(unique))]))
        source = np.array([first_row[mapping[g]] for g in groups])
        Xp = np.array(X, float, copy=True)
        Xp[:, columns] = np.asarray(X, float)[source][:, columns]
        return Xp, y
    return permute


def permutation_null(X, y, groups, permute=permute_labels, model="ridge", permutations=100, seed=0, **kwargs):
    """AUCs of the full CV pipeline (same repeats as the observed score) on permuted data."""
    rng = np.random.default_rng(seed + 7919)
    values = []
    for p in range(permutations):
        Xp, yp = permute(rng, X, y)
        scores, _ = cross_validated_scores(Xp, yp, groups, model=model, seed=seed, **kwargs)
        mask = np.array([v is not None for v in yp])
        value = auc(scores[mask], np.array([bool(v) for v in np.array(yp, dtype=object)[mask]]))
        if value is not None:
            values.append(value)
    return np.array(values)


def evaluate(name, X, y, groups, model="ridge", permutations=0, reference_scores=None, seed=0,
             permute=permute_labels, **kwargs):
    """Cross-validate one feature set and return a JSON-able summary.

    The pooled out-of-fold AUC is biased (below 0.5 for features that only encode small
    group base rates, e.g. one-hot model_id), so judge a feature set by `permutation_p` and
    `null_auc_mean` from the same pipeline, not by distance from 0.5 alone.
    """
    scores, lambdas = cross_validated_scores(X, y, groups, model=model, seed=seed, **kwargs)
    mask = np.array([v is not None for v in y])
    labels = np.array([bool(v) for v in np.array(y, dtype=object)[mask]])
    value = auc(scores[mask], labels)
    reference = None if reference_scores is None else np.asarray(reference_scores)[mask]
    boot = cluster_bootstrap_auc(scores[mask], labels, np.asarray(groups)[mask], seed=seed,
                                 other_scores=reference)
    result = {"name": name, "model": model, "rows": int(mask.sum()), "features": int(np.asarray(X).shape[1]),
              "robust_rate": float(labels.mean()), "auc": value, **boot,
              "interval_excludes_half": bool(boot["auc_low"] > 0.5 or boot["auc_high"] < 0.5)}
    if lambdas:
        values, counts = np.unique(lambdas, return_counts=True)
        result["chosen_lambdas"] = {f"{v:g}": int(c) for v, c in zip(values, counts)}
    if permutations:
        null = permutation_null(X, y, groups, permute=permute, model=model, permutations=permutations,
                                seed=seed, **kwargs)
        result["permutation_p"] = float((1 + (null >= value).sum()) / (1 + len(null)))
        result["null_auc_mean"] = float(null.mean())
        result["null_auc_95th"] = float(np.percentile(null, 95))
        result["permutations"] = int(len(null))
    return result, scores
