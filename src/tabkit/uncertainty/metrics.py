"""Evaluate prediction intervals and sets on labeled test rows."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._validation import finite_array, interval_bounds, label_vector, targets


@dataclass(frozen=True)
class IntervalMetrics:
    coverage: float
    mean_width: float


@dataclass(frozen=True)
class PredictionSetMetrics:
    coverage: float
    mean_size: float
    empty_rate: float
    singleton_rate: float


def interval_metrics(y_true, intervals):
    """Return empirical coverage with inclusive endpoints and mean interval width."""
    actual = targets(y_true)
    lower, upper = interval_bounds(intervals, len(actual)).T
    with np.errstate(over="ignore"):
        widths = finite_array(upper - lower, "Interval widths")
    covered = (lower <= actual) & (actual <= upper)
    scale = float(widths.max())
    mean_width = scale * float((widths / scale).mean()) if scale else 0.0
    return IntervalMetrics(float(covered.mean()), mean_width)


def prediction_set_metrics(y_true, prediction_sets):
    """Return empirical coverage, mean size, and empty and singleton set rates."""
    covered, sizes = _set_details(y_true, prediction_sets)
    return PredictionSetMetrics(
        float(covered.mean()),
        float(sizes.mean()),
        float((sizes == 0).mean()),
        float((sizes == 1).mean()),
    )


def _set_details(y_true, prediction_sets, classes=None):
    actual = label_vector(y_true, "Labels")
    if isinstance(prediction_sets, pd.DataFrame):
        prediction_sets = prediction_sets.to_numpy()
    # Boolean masks compare equal to integer labels 0 and 1 in Python sets.
    mask_error = (
        "Supply label collections from predict_sets() instead of a Boolean mask."
    )
    if isinstance(prediction_sets, np.ndarray) and prediction_sets.dtype.kind == "b":
        raise ValueError(mask_error)
    allowed = classes if classes is not None else set(actual)
    boolean_labels = any(isinstance(v, (bool, np.bool_)) for v in allowed)
    try:
        rows = list(prediction_sets)
    except TypeError as error:
        raise ValueError("Expected an iterable of prediction sets.") from error
    if len(rows) != len(actual):
        raise ValueError("Expected one prediction set per label.")

    covered = []
    sizes = []
    for actual_label, row in zip(actual, rows, strict=True):
        try:
            if isinstance(row, (str, bytes)):
                raise TypeError("a label is not a collection")
            values = row if isinstance(row, np.ndarray) else list(row)
        except TypeError as error:
            raise ValueError(
                "Each prediction set must be a collection of labels."
            ) from error
        values = label_vector(values, "Predicted labels", allow_empty=True)
        if not boolean_labels and any(isinstance(v, (bool, np.bool_)) for v in values):
            raise ValueError(mask_error)
        labels = set(values)
        if len(labels) != len(values):
            raise ValueError("Prediction sets must contain distinct labels.")
        if classes is not None and not labels.issubset(classes):
            raise ValueError("Prediction sets contain an unknown class.")
        covered.append(actual_label in labels)
        sizes.append(len(labels))

    return np.asarray(covered), np.asarray(sizes)
