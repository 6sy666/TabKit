"""Optional behavioral checks for memories that survive column permutations."""

# TabArena, Copyright 2025-2026 TabArena Maintainers, Apache-2.0.
# Independent implementations of the labels and shuffled probes.
# https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/tools/audit_system.py
# Score non-overlapping rows, require repeated effects and never confirm leakage here.

import numpy as np
import pandas as pd

from ._audit_jitter import _jitter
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


def _behavior(estimator, data, seed, modes, scale, continuous):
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
        skipped = dict(status="skipped", reason=reason, rows=n)
        return dict(
            labels=skipped.copy(), shuffled=skipped.copy(),
            jitter=dict(skipped, scale=scale, modes={m: skipped.copy() for m in modes}, warnings=[]),
        )

    return dict(
        labels=dict(_relabel(estimator, data, base, rows), rows=n),
        shuffled=dict(_shuffled(estimator, data, base, rows, seed), rows=n),
        jitter=dict(_jitter(estimator, data, rows, seed, modes, scale, continuous), rows=n),
    )
