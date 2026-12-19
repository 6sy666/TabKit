"""Evaluate probabilities, prediction sets and regression intervals on held-out rows."""

# Inspired by TabTune's uncertainty report and size-stratified coverage.
# See docs/extensions/prediction-tools.md#references for the source revisions.

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from ._outputs import _absolute_errors, _index, _outputs
from ._validation import interval_bounds
from .metrics import _set_details, interval_metrics


@dataclass(frozen=True)
class UncertaintyReport:
    """Overall metrics, confidence bins and optional empirical coverage by group."""

    metrics: dict[str, float]
    reliability: pd.DataFrame | None
    coverage: pd.DataFrame | None


def _classification(p, ids, bins):
    rows = np.arange(len(ids))
    predicted = p.argmax(axis=1)
    confidence = p[rows, predicted]
    correct = predicted == ids
    # Divide each boundary directly so 0.6 starts the seventh of ten bins.
    edges = np.arange(bins + 1) / bins
    bucket = np.searchsorted(edges[1:-1], confidence, side="right")
    count = np.bincount(bucket, minlength=bins)

    def averages(values):
        total = np.bincount(bucket, weights=values, minlength=bins)
        return np.divide(total, count, out=np.full(bins, np.nan), where=count > 0)

    acc = averages(correct)
    mean = averages(confidence)
    gap = np.abs(acc - mean)
    table = pd.DataFrame(
        dict(
            lower=edges[:-1],
            upper=edges[1:],
            count=count,
            confidence=mean,
            accuracy=acc,
            gap=gap,
        )
    )
    loss = -np.log(np.maximum(p[rows, ids], np.finfo(float).eps))
    p[rows, ids] -= 1
    metrics = dict(
        accuracy=float(correct.mean()),
        log_loss=float(loss.mean()),
        brier=float(np.sum(p * p, axis=1).mean()),
        ece=float(np.nansum(count * gap) / len(ids)),
        mce=float(np.nanmax(gap)),
    )
    return metrics, table


def _interval_groups(actual, bounds, bins):
    lower, upper = bounds.T
    width = upper - lower
    # A fixed radius can give slightly different widths after endpoint rounding.
    tolerance = (4 * np.finfo(float).eps) * np.maximum(np.abs(lower), np.abs(upper))
    with np.errstate(over="ignore"):
        constant = (width - tolerance).max() <= (width + tolerance).min()
    if constant:
        bucket = np.zeros(len(width), dtype=int)
    else:
        cuts = np.quantile(width, np.arange(1, bins) / bins, method="inverted_cdf")
        bucket = np.searchsorted(cuts, width)
    table = pd.DataFrame(dict(width=width, hit=(lower <= actual) & (actual <= upper)))
    return (
        table.groupby(bucket)
        .agg(
            min_width=("width", "min"),
            max_width=("width", "max"),
            count=("hit", "size"),
            coverage=("hit", "mean"),
        )
        .reset_index(drop=True)
    )


def uncertainty_report(
    y_true,
    predictions,
    *,
    classes=None,
    n_bins=10,
    prediction_sets=None,
    intervals=None,
):
    """Summarize independent predictions in the original class order and target units.

    Probability columns require class names. Reliability bins use maximum class
    confidence. Brier scores sum squared errors over classes. Optional coverage
    groups use exact set sizes or quantiles of interval width. Empty confidence
    bins have count zero and undefined averages. No parameters are fitted.
    """
    if (
        isinstance(n_bins, bool)
        or not isinstance(n_bins, Integral)
        or not 1 <= n_bins <= 1000
    ):
        raise ValueError("n_bins must be an integer from 1 to 1000.")
    n_bins = int(n_bins)
    _index(y_true, predictions, prediction_sets, intervals)
    y, values, labels, ids = _outputs(y_true, predictions, classes)
    coverage = None
    if labels is not None:
        if intervals is not None:
            raise ValueError("Intervals require regression predictions.")
        metrics, reliability = _classification(values, ids, n_bins)
        if prediction_sets is not None:
            hit, size = _set_details(y, prediction_sets, set(labels))
            metrics.update(
                coverage=float(hit.mean()),
                mean_size=float(size.mean()),
                empty_rate=float((size == 0).mean()),
                singleton_rate=float((size == 1).mean()),
            )
            coverage = (
                pd.DataFrame(dict(size=size, hit=hit))
                .groupby("size", as_index=False)
                .agg(count=("hit", "size"), coverage=("hit", "mean"))
            )
    else:
        if prediction_sets is not None:
            raise ValueError("Prediction sets require classification probabilities.")
        reliability = None
        error = _absolute_errors(y, values)
        scale = float(error.max()) or 1.0
        scaled = error / scale
        metrics = dict(
            mae=scale * float(scaled.mean()),
            rmse=scale * float(np.sqrt((scaled**2).mean())),
        )
        if intervals is not None:
            bounds = interval_bounds(intervals, len(y))
            overall = interval_metrics(y, bounds)
            metrics.update(coverage=overall.coverage, mean_width=overall.mean_width)
            coverage = _interval_groups(y, bounds, n_bins)
    return UncertaintyReport(metrics, reliability, coverage)
