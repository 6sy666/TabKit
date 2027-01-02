"""Calibrate and apply a rejection threshold for fitted probability classifiers."""

# Inspired by Lattice's selective predictions and TabTune's risk-controlled
# abstention. TabKit exposes one generic classifier wrapper, an exact
# one-sided calibration bound and explicit risk-coverage evaluation.
# See docs/extensions/selective-classification.md#references for revisions.

from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.exceptions import NotFittedError

from ..ensemble import FittedClassifierEnsemble
from ..uncertainty._validation import label_vector
from ._validation import validation_data

_CONFIDENCES = ("confidence", "margin")


@dataclass(frozen=True)
class SelectivePrediction:
    """Proposed labels, confidence scores and an acceptance mask."""

    labels: np.ndarray
    confidence: np.ndarray
    accepted: np.ndarray


@dataclass(frozen=True)
class SelectiveCalibration:
    """Selected threshold and its held-out error and coverage statistics."""

    threshold: float | None
    n_samples: int
    n_accepted: int
    n_errors: int
    error_upper_bound: float | None

    @property
    def coverage(self):
        return self.n_accepted / self.n_samples


@dataclass(frozen=True)
class SelectiveMetrics:
    """Empirical risk and coverage for one acceptance mask."""

    sample_count: int
    accepted_count: int
    coverage: float
    errors: int
    risk: float | None


def _probability(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or not 0 < value < 1
    ):
        raise ValueError(f"{name} must be a finite number strictly between 0 and 1.")
    return float(value)


def _threshold_grid(thresholds):
    if thresholds is None:
        return np.linspace(0.0, 1.0, 21)
    raw = np.asarray(thresholds, dtype=object)
    if raw.ndim != 1 or not raw.size:
        raise ValueError("thresholds must be a nonempty one-dimensional array.")
    values = []
    for value in raw:
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Real)
            or not np.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError("thresholds must contain finite real numbers in [0, 1].")
        values.append(float(value))
    return np.unique(np.asarray(values, dtype=float))


def _check_indices(*values):
    indexes = [
        value.index
        for value in values
        if isinstance(value, (pd.Series, pd.DataFrame))
    ]
    if indexes and any(not index.equals(indexes[0]) for index in indexes[1:]):
        raise ValueError("Input, target and prediction indices must match in order.")


def _scores(probabilities, method):
    p = np.asarray(probabilities, dtype=float)
    if method == "confidence":
        return p.max(axis=1)
    part = np.partition(p, -2, axis=1)
    return part[:, -1] - part[:, -2]


def _acceptance_errors(scores, errors, grid):
    order = np.argsort(scores, kind="stable")
    ordered_scores = scores[order]
    ordered_errors = errors[order].astype(np.int64)
    starts = np.searchsorted(ordered_scores, grid, side="left")
    cumulative = np.r_[0, np.cumsum(ordered_errors)]
    accepted = len(scores) - starts
    error_count = cumulative[-1] - cumulative[starts]
    return accepted, error_count


class SelectiveClassifier:
    """Reject uncertain predictions from a fitted probability classifier.

    ``confidence`` scores each row by the largest class probability or by the
    gap between the two largest probabilities. Supply a manual threshold or
    call ``calibrate`` on independent labeled rows to choose the lowest grid
    threshold whose one-sided error bound meets ``max_error``. Keep the fitted
    classifier fixed and recalibrate after refitting it.
    """

    def __init__(self, classifier, *, confidence="confidence", threshold=None):
        if confidence not in _CONFIDENCES:
            raise ValueError("confidence must be 'confidence' or 'margin'.")
        if threshold is not None:
            if (
                isinstance(threshold, (bool, np.bool_))
                or not isinstance(threshold, Real)
                or not np.isfinite(threshold)
                or not 0 <= threshold <= 1
            ):
                raise ValueError("threshold must be a finite number in [0, 1].")
            threshold = float(threshold)
        self.classifier = classifier
        self.confidence = confidence
        self._checked = FittedClassifierEnsemble([classifier])
        self.classes_ = self._checked.classes_.copy()
        if len(self.classes_) < 2:
            raise ValueError(
                "Selective classification requires a classifier with at least two classes."
            )
        self.threshold_ = threshold
        self.calibration_ = None
        self._calibrated = False

    def _probabilities(self, X):
        if not np.array_equal(self.classes_, self._checked.classes_):
            raise ValueError("Class order changed. Rebuild the selective classifier.")
        return next(self._checked._probabilities(X))[1]

    def predict_proba(self, X):
        """Return the wrapped classifier's probabilities in classes_ order."""
        return self._probabilities(X)

    def calibrate(
        self, X, y, *, max_error=0.05, delta=0.05, thresholds=None
    ):
        """Choose a rejection threshold with a finite-sample risk guarantee.

        Every candidate on the fixed grid receives a one-sided Clopper-Pearson
        upper bound on the error rate among accepted rows, with a Bonferroni
        correction across the grid. The lowest qualifying threshold is kept.
        If none qualifies, every future row is rejected. The guarantee assumes
        calibration rows are independent of the fitted classifier and i.i.d.
        with future deployment rows.
        """
        max_error = _probability(max_error, "max_error")
        delta = _probability(delta, "delta")
        grid = _threshold_grid(thresholds)
        p, ids = validation_data(self._checked, X, y)
        if not np.array_equal(self.classes_, self._checked.classes_):
            raise ValueError("Class order changed. Rebuild the selective classifier.")
        scores = _scores(p, self.confidence)
        errors = p.argmax(axis=1) != ids
        accepted, error_count = _acceptance_errors(scores, errors, grid)
        testable = (accepted > 0) & (error_count < accepted)
        bounds = np.ones(len(grid))
        bounds[testable] = beta.isf(
            delta / len(grid),
            error_count[testable] + 1,
            accepted[testable] - error_count[testable],
        )
        eligible = np.flatnonzero(bounds <= max_error)
        if len(eligible):
            i = int(eligible[0])
            self.threshold_ = float(grid[i])
            self.calibration_ = SelectiveCalibration(
                self.threshold_,
                len(ids),
                int(accepted[i]),
                int(error_count[i]),
                float(bounds[i]),
            )
        else:
            self.threshold_ = None
            self.calibration_ = SelectiveCalibration(None, len(ids), 0, 0, None)
        self._calibrated = True
        return self

    def predict(self, X) -> SelectivePrediction:
        """Return proposed labels, confidence scores and the acceptance mask."""
        if self.threshold_ is None and not self._calibrated:
            raise NotFittedError(
                "Calibrate the selective classifier before predicting."
            )
        p = self._probabilities(X)
        labels = self.classes_[p.argmax(axis=1)]
        scores = _scores(p, self.confidence)
        if self.threshold_ is None:
            accepted = np.zeros(len(scores), dtype=bool)
        else:
            accepted = scores >= self.threshold_
        return SelectivePrediction(labels, scores, accepted)


def selective_metrics(y_true, predictions, accepted) -> SelectiveMetrics:
    """Report coverage and selective error risk for an acceptance mask."""
    _check_indices(y_true, predictions, accepted)
    actual = label_vector(y_true, "Targets")
    predicted = label_vector(predictions, "Predictions")
    if len(actual) != len(predicted):
        raise ValueError("Expected one prediction per target.")
    mask = np.ma.is_masked(accepted)
    array = np.asarray(accepted)
    if mask or array.dtype != bool or array.shape != actual.shape:
        raise ValueError("accepted must be one Boolean per row.")
    count = int(array.sum())
    errors = int(np.count_nonzero(actual[array] != predicted[array]))
    return SelectiveMetrics(
        sample_count=len(actual),
        accepted_count=count,
        coverage=count / len(actual),
        errors=errors,
        risk=errors / count if count else None,
    )


def risk_coverage_curve(y_true, predictions, confidence, *, thresholds=None):
    """Return accepted counts, coverage and risk at each confidence cutoff."""
    _check_indices(y_true, predictions, confidence)
    actual = label_vector(y_true, "Targets")
    predicted = label_vector(predictions, "Predictions")
    if len(actual) != len(predicted):
        raise ValueError("Expected one prediction per target.")
    raw = np.asarray(confidence)
    probe = np.asarray(confidence, dtype=object)
    if (
        raw.dtype.kind not in "iuf"
        or raw.shape != actual.shape
        or any(isinstance(value, (bool, np.bool_)) for value in probe.ravel())
    ):
        raise ValueError("confidence must contain one finite real score per row.")
    scores = raw.astype(float)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("confidence must contain one finite real score per row.")
    grid = _threshold_grid(thresholds)
    errors = actual != predicted
    accepted, error_count = _acceptance_errors(scores, errors, grid)
    with np.errstate(divide="ignore", invalid="ignore"):
        risk = np.where(accepted > 0, error_count / np.maximum(accepted, 1), np.nan)
    return pd.DataFrame(
        dict(
            threshold=grid,
            accepted=accepted,
            coverage=accepted / len(actual),
            errors=error_count,
            risk=risk,
        )
    )
