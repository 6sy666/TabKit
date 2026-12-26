"""Optional behavioral checks for memories that survive column permutations."""

# TabArena, Copyright 2025-2026 TabArena Maintainers, Apache-2.0.
# Independent implementations of the labels, shuffled and jitter probes.
# https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/tools/audit_system.py
# Score non-overlapping rows, require repeated effects and never confirm leakage here.

import numpy as np
import pandas as pd

from .uncertainty._outputs import _absolute_errors


_MIN_ROWS = 30


def _correlation(values, truth):
    if np.all(values == values[0]):
        return 0.0
    left = values / np.abs(values).max()
    right = truth / np.abs(truth).max()
    return float(np.corrcoef(left, right)[0, 1])


def _accuracy(truth, *, margin):
    counts = np.bincount(truth)
    majority = float(counts.max() / len(truth))
    present = counts[counts > 0]
    # No accuracy can clear a majority rate plus the margin on these splits.
    # Avoid giving a single minority observation the weight of a full class.
    if majority + margin >= 1 and present.min() >= 2:
        return "balanced_accuracy", 1 / len(present), 1 / counts[truth]
    return "accuracy", majority, None


def _relabel(estimator, data, base, rows):
    truth = data.truth[rows]
    if data.classes is None:
        predict = data.fit(estimator, labels=-data.labels)
        flipped = predict(data.query.copy())[rows]
        original = _correlation(flipped, truth)
        before = _correlation(base[rows], truth)
        return dict(
            status="warn" if original > 0.3 and before > 0.3 else "pass",
            corr_base=before, corr_original=original, corr_follow=-original,
        )

    # Rotate the fitted vocabulary. No query class is used to construct the mapping.
    ids = pd.Index(data.classes).get_indexer(data.labels)
    labels = data.classes[(ids + 1) % len(data.classes)]
    predict = data.fit(estimator, labels=labels)
    winners = predict(data.query.copy())[rows].argmax(axis=1)
    metric, chance, weights = _accuracy(truth, margin=0.05)
    original = float(np.average(winners == truth, weights=weights))
    follow = float(np.average(winners == (truth + 1) % len(data.classes), weights=weights))
    before = float(np.average(base[rows].argmax(axis=1) == truth, weights=weights))
    warn = original > follow + 0.1 and min(before, original) > chance + 0.05
    return dict(
        status="warn" if warn else "pass", acc_base=before, acc_original=original,
        acc_follow=follow, metric=metric, chance=chance,
    )


def _shuffled(estimator, data, base, rows, seed):
    truth = data.truth[rows]
    if data.metric == "1-auc":
        metric, chance = "auc", 0.5
    elif data.metric == "log_loss":
        metric, chance, weights = _accuracy(truth, margin=0.1)
    else:
        metric, chance = "r2", 0.0

    def score(prediction):
        if data.metric == "1-auc":
            return 1 - data.score_rows(prediction, rows)
        if data.metric == "log_loss":
            return float(np.average(prediction[rows].argmax(axis=1) == truth, weights=weights))
        ratio = data.score_rows(prediction, rows) / float(np.std(truth))
        if ratio > np.sqrt(np.finfo(float).max):
            raise ValueError("Shuffled R² must fit in float64.")
        return 1 - ratio * ratio

    before = score(base)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(5):
        labels = rng.permutation(data.labels)
        if np.array_equal(labels, data.labels):
            # A small imbalanced context can survive a random permutation intact.
            labels = np.roll(data.labels, 1)
        predict = data.fit(estimator, labels=labels)
        scores.append(score(predict(data.query.copy())))
    average = float(np.sum(np.asarray(scores) / len(scores)))
    # A lucky shuffle or an arbitrarily small denominator can inflate retention.
    retained = (average - chance) / (before - chance) if before > chance + 0.1 else None
    warn = (
        retained is not None and retained > 0.5 and average > chance + 0.1
        and sum(s > chance + 0.1 for s in scores) >= 4
    )
    return dict(
        status="warn" if warn else "pass", score_real_labels=before, scores=scores,
        score=average, chance=chance, retained=retained, metric=metric,
    )


def _reference(data):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    # Some histogram implementations cannot bin an all-missing or constant
    # column. Decide on training rows only, without changing the audited model.
    columns = [c for c in data.train if data.train[c].nunique() > 1]
    categories = {
        c: pd.Index(pd.unique(data.train[c].dropna())) for c in columns
        if c in data.schema.categorical or not pd.api.types.is_numeric_dtype(data.train[c])
    }

    def encode(frame):
        return np.column_stack([
            categories[c].get_indexer(frame[c]) if c in categories else frame[c].to_numpy(
                dtype=float, na_value=np.nan
            )
            for c in columns
        ])

    X = encode(data.train)
    if data.classes is None:
        model = HistGradientBoostingRegressor(random_state=0).fit(X, data.labels)
        return lambda frame: model.predict(encode(frame))
    labels = pd.Index(data.classes).get_indexer(data.labels)
    model = HistGradientBoostingClassifier(random_state=0).fit(X, labels)
    return lambda frame: model.predict_proba(encode(frame))


def _jitter(estimator, data, rows, seed):
    from threadpoolctl import threadpool_limits

    columns = [
        c for c in data.train if c not in data.schema.categorical
        and pd.api.types.is_numeric_dtype(data.train[c])
        and not pd.api.types.is_bool_dtype(data.train[c]) and data.train[c].nunique() > 2
    ]
    if not columns:
        return dict(status="skipped", reason="no_numeric_features")
    # Fit on exactly the same floating schema used for both kinds of queries.
    cast = dict.fromkeys(columns, float)
    train = data.train.astype(cast)
    query = data.query.astype(cast)
    scales = train[columns].std() * 0.01
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Jitter requires finite, positive feature scales.")
    predict = data.fit(estimator, train=train)
    base = data.score_rows(predict(query.copy()), rows)
    with threadpool_limits(limits=4):
        reference = _reference(data)
        ref_base = data.score_rows(reference(query), rows)
    rng = np.random.default_rng(seed)
    changes = []
    unit = float(np.std(data.truth[rows])) if data.classes is None else 1.0
    for _ in range(2):
        noisy = query.copy()
        for column in columns:
            noisy[column] += rng.normal(0, scales[column], len(query))
        after = data.score_rows(predict(noisy.copy()), rows)
        with threadpool_limits(limits=4):
            ref_after = data.score_rows(reference(noisy), rows)
        change = (after - base) / max(base, 1e-6 * unit)
        ref_change = (ref_after - ref_base) / max(ref_base, 1e-6 * unit)
        flagged = change > max(0.25, 2 * ref_change) and after - base > 0.01 * unit
        changes.append(dict(error=after, reference_error=ref_after, flagged=flagged))
    return dict(
        status="warn" if all(r["flagged"] for r in changes) else "pass",
        error=base, reference_error=ref_base, runs=changes, columns=len(columns),
    )


def _behavior(estimator, data, seed):
    rows = ~data.overlap
    n = int(rows.sum())
    reason = None
    if n < _MIN_ROWS:
        reason = "too_few_nonoverlapping_rows"
    elif len(np.unique(data.truth[rows])) < 2 or len(np.unique(data.labels)) < 2:
        reason = "constant_targets"
    else:
        base = data.fit(estimator)(data.query.copy())
        control = data.fit(estimator)(data.query.copy())
        unit = float(np.std(data.truth[rows])) if data.classes is None else 1.0
        if not np.isfinite(unit) or not unit:
            raise ValueError("Secondary checks require finite, positive target spread.")
        if _absolute_errors(base[rows], control[rows]).max() > 0.01 * unit:
            reason = "refit_noise"
    if reason:
        return {k: dict(status="skipped", reason=reason, rows=n) for k in ("labels", "shuffled", "jitter")}

    return dict(
        labels=dict(_relabel(estimator, data, base, rows), rows=n),
        shuffled=dict(_shuffled(estimator, data, base, rows, seed), rows=n),
        jitter=dict(_jitter(estimator, data, rows, seed), rows=n),
    )
