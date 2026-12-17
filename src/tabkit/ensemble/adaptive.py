"""Select rows for additional fitted models using first-stage disagreement."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd

from .disagreement import _classification, _regression


@dataclass(frozen=True)
class AdaptivePrediction:
    """Final predictions, first-stage scores and a positional second-stage mask.

    Classification includes probabilities and their class order. Both fields
    are None for regression. Disagreement is measured before routing, in nats
    for classification and target units for regression.
    """

    predictions: np.ndarray
    disagreement: np.ndarray
    routed: np.ndarray
    probabilities: np.ndarray | None = None
    classes: np.ndarray | None = None


def _validate(fraction, threshold, random_state):
    if (fraction is None) == (threshold is None):
        raise ValueError("Supply exactly one of fraction or threshold.")
    value = fraction if threshold is None else threshold
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not 0 <= value <= np.finfo(float).max
    ):
        raise ValueError("fraction or threshold must be finite and nonnegative.")
    if fraction is not None and fraction > 1:
        raise ValueError("fraction must be between 0 and 1.")
    if (
        not isinstance(random_state, Integral)
        or isinstance(random_state, bool)
        or random_state < 0
    ):
        raise ValueError("random_state must be a nonnegative integer.")


def _select(scores, fraction, threshold, random_state):
    if threshold is not None:
        return scores > threshold
    count = round(float(fraction) * len(scores))
    mask = np.zeros(len(scores), dtype=bool)
    if count:
        # Seeded tie breaks avoid always sending the first rows of a tied batch.
        tie = np.random.default_rng(int(random_state)).random(len(scores))
        mask[np.lexsort((tie, -scores))[:count]] = True
    return mask


def _subset(X, indices):
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[indices]
    if isinstance(X, (list, tuple)):
        return type(X)(X[i] for i in indices)
    return X[indices]


def _adaptive(
    X, outputs, early, classes, active_count, fraction, threshold, random_state
):
    _validate(fraction, threshold, random_state)
    rows = len(X)
    shape = (rows,) if classes is None else (rows, len(classes))
    partial = np.zeros(shape)

    def first_outputs():
        # Keep the original full-weight sum for routed rows. Reconstructing it
        # from normalized probabilities would lose per-row rounding residuals.
        for i, (weight, values) in enumerate(outputs(X, slice(len(early)))):
            with np.errstate(over="ignore"):
                partial[:] += weight * values
            yield early[i], values

    if classes is None:
        first = _regression(first_outputs(), rows, early, False)
        result, scores = first.mean, first.standard_deviation
    else:
        first = _classification(first_outputs(), rows, classes, early, False)
        result, scores = first.probabilities, first.disagreement

    routed = np.zeros(rows, dtype=bool)
    if active_count > len(early):
        routed = _select(scores, fraction, threshold, random_state)
    indices = np.flatnonzero(routed)
    if len(indices):
        query = _subset(X, indices)
        combined = partial[indices]
        for weight, values in outputs(query, slice(len(early), None)):
            with np.errstate(over="ignore"):
                combined += weight * values
        if classes is None:
            limit = np.finfo(float).max
            result[indices] = np.clip(combined, -limit, limit)
        else:
            result[indices] = combined / combined.sum(axis=1, keepdims=True)
    if classes is None:
        return AdaptivePrediction(result, scores, routed)
    return AdaptivePrediction(
        classes[result.argmax(axis=1)], scores, routed, result, classes.copy()
    )
