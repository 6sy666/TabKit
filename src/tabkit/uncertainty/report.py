"""Evaluate probabilities, prediction sets and regression intervals on held-out rows."""

# Inspired by TabTune's uncertainty report and size-stratified coverage.
# See docs/extensions/prediction-tools.md#references for the source revisions.

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd

from ..task import RegressionPrediction
from ._outputs import _absolute_errors, _index, _outputs
from ._validation import interval_bounds, targets
from .metrics import _set_details, interval_metrics

_DEFAULT_LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)
_DEFAULT_CRPS_LEVELS = tuple((i + 0.5) / 25 for i in range(25))


@dataclass(frozen=True)
class UncertaintyReport:
    """Overall metrics, optional confidence, coverage and quantile tables."""

    metrics: dict[str, float]
    reliability: pd.DataFrame | None
    coverage: pd.DataFrame | None
    quantiles: pd.DataFrame | None = None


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


def _check_levels(levels):
    if levels is None:
        return _DEFAULT_LEVELS
    raw = np.asarray(levels, dtype=object)
    if raw.ndim != 1 or not raw.size:
        raise ValueError("levels must be a nonempty one-dimensional array.")
    values = []
    for value in raw:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(
                "levels must contain real numbers strictly between 0 and 1."
            )
        value = float(value)
        if not np.isfinite(value) or not 0 < value < 1:
            raise ValueError(
                "levels must contain real numbers strictly between 0 and 1."
            )
        values.append(value)
    if len(set(values)) != len(values):
        raise ValueError("levels must be distinct.")
    return tuple(values)


def _is_law(value):
    return all(callable(getattr(value, name, None)) for name in ("quantile", "cdf"))


def _own_distribution(predictions):
    """Return the predictive law carried by a RegressionPrediction, if complete."""
    if not isinstance(predictions, RegressionPrediction):
        return None
    if predictions.distribution is not None:
        return predictions.distribution
    # PredictiveDistribution.from_quantiles needs at least two distinct levels.
    if len(predictions.levels) >= 2:
        return predictions.as_distribution()
    return None


def _distribution_law(predictions, distribution, rows):
    own = _own_distribution(predictions)
    if own is not None:
        if distribution is not None:
            raise ValueError(
                "Pass either a distribution-bearing prediction or distribution=, not both."
            )
        law = own
    elif not isinstance(predictions, RegressionPrediction) and _is_law(predictions):
        if distribution is not None:
            raise ValueError(
                "Pass either a distribution-bearing prediction or distribution=, not both."
            )
        law = predictions
    else:
        law = distribution
    if law is None:
        return None
    if isinstance(law, RegressionPrediction):
        if law.distribution_kind is None:
            raise ValueError("The distribution must provide a predictive law.")
        law = law.as_distribution()
    if not _is_law(law):
        raise TypeError("distribution must provide quantile() and cdf().")
    try:
        size = len(law)
    except TypeError as error:
        raise TypeError("distribution must provide one law per row.") from error
    if size != rows:
        raise ValueError("Expected one distribution per row.")
    return law


def _safe_mean(values):
    values = np.asarray(values, dtype=float)
    scale = float(values.max()) if values.size else 0.0
    return scale * float((values / scale).mean()) if scale else 0.0


def _distribution_metrics(law, y, levels):
    try:
        quantiles = np.asarray(
            law.quantile(np.asarray(levels, dtype=float)), dtype=float
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Distribution quantiles must be finite real numbers.") from error
    if quantiles.ndim == 1 and len(levels) == 1:
        quantiles = quantiles[:, None]
    if quantiles.shape != (len(y), len(levels)):
        raise ValueError(
            "Distribution quantiles must have one value per row and level."
        )
    if not np.isfinite(quantiles).all():
        raise ValueError("Distribution quantiles must be finite.")
    with np.errstate(over="ignore", invalid="ignore"):
        diff = y[:, None] - quantiles
        losses = np.maximum(
            np.asarray(levels, dtype=float)[None, :] * diff,
            (np.asarray(levels, dtype=float)[None, :] - 1) * diff,
        )
    if not np.isfinite(losses).all():
        raise ValueError("Quantile losses must fit in float64.")
    per_level = np.array([_safe_mean(losses[:, j]) for j in range(len(levels))])
    coverage = (y[:, None] <= quantiles).mean(axis=0)
    pit = np.asarray(law.cdf(y), dtype=float)
    if pit.shape != (len(y),):
        raise ValueError("Distribution cdf must return one value per row.")
    if not np.isfinite(pit).all():
        raise ValueError("Distribution cdf must return finite probabilities.")
    if np.any((pit < -1e-12) | (pit > 1 + 1e-12)):
        raise ValueError("Distribution cdf must return probabilities in [0, 1].")
    pit = np.clip(pit, 0.0, 1.0)
    ordered = np.sort(pit)
    ranks = np.arange(1, len(ordered) + 1) / len(ordered)
    ks = max(
        float(np.max(ranks - ordered)),
        float(np.max(ordered - (np.arange(len(ordered)) / len(ordered)))),
    )
    table = pd.DataFrame(
        dict(
            level=np.asarray(levels, dtype=float),
            count=np.full(len(levels), len(y), dtype=int),
            coverage=coverage,
            pinball_loss=per_level,
        )
    )
    metrics = dict(pinball_loss=float(_safe_mean(per_level)), pit_ks=ks)
    return metrics, table


def _crps_from_law(law, y, levels):
    """CRPS via 2 * integral pinball_tau(y, Q(tau)) d tau on a level grid."""
    grid = np.asarray(levels, dtype=float)
    try:
        quantiles = np.asarray(law.quantile(grid), dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Distribution quantiles must be finite real numbers.") from error
    if quantiles.ndim == 1 and len(grid) == 1:
        quantiles = quantiles[:, None]
    if quantiles.shape != (len(y), len(grid)):
        raise ValueError("Distribution quantiles must have one value per row and level.")
    if not np.isfinite(quantiles).all():
        raise ValueError("Distribution quantiles must be finite.")
    with np.errstate(over="ignore", invalid="ignore"):
        diff = y[:, None] - quantiles
        pinball = np.maximum(grid[None, :] * diff, (grid[None, :] - 1) * diff)
    if not np.isfinite(pinball).all():
        raise ValueError("Quantile losses must fit in float64.")
    per_row = np.array([_safe_mean(pinball[i]) for i in range(len(y))])
    with np.errstate(over="ignore"):
        crps = 2.0 * per_row
    if not np.isfinite(crps).all():
        raise ValueError("CRPS must fit in float64.")
    return float(_safe_mean(crps))


def crps_score(y_true, predictions, *, distribution=None, levels=None):
    """Mean continuous ranked probability score on a quantile level grid.

    ``CRPS(F, y) = 2 * integral_0^1 pinball_tau(y, Q(tau)) d tau`` is evaluated
    by an equal-weight midpoint rule on ``levels`` (25 levels by default).
    A predictive law with ``quantile()`` and ``cdf()`` is required; sparse
    quantile grids give coarse approximations.
    """
    _index(y_true, predictions, distribution)
    y = targets(y_true)
    grid = _DEFAULT_CRPS_LEVELS if levels is None else _check_levels(levels)
    law = None
    if not isinstance(predictions, RegressionPrediction) and _is_law(predictions):
        if distribution is not None:
            raise ValueError(
                "Pass either a distribution-bearing prediction or distribution=, not both."
            )
        law = predictions
    else:
        law = _distribution_law(predictions, distribution, len(y))
    if law is None:
        raise ValueError("CRPS requires a regression predictive distribution.")
    return _crps_from_law(law, y, grid)


def uncertainty_report(
    y_true,
    predictions,
    *,
    classes=None,
    n_bins=10,
    prediction_sets=None,
    intervals=None,
    distribution=None,
    levels=None,
    crps=False,
):
    """Summarize independent predictions in the original class order and target units.

    Probability columns require class names. Reliability bins use maximum class
    confidence. Brier scores sum squared errors over classes. Optional coverage
    groups use exact set sizes or quantiles of interval width. Empty confidence
    bins have count zero and undefined averages. A regression distribution
    (``RegressionPrediction``, ``PredictiveDistribution`` or a mixture) adds
    per-level pinball loss, empirical quantile coverage and a PIT KS distance.
    Set ``crps=True`` to add the mean CRPS on a fixed 25-level midpoint grid.
    No parameters are fitted.
    """
    if (
        isinstance(n_bins, bool)
        or not isinstance(n_bins, Integral)
        or not 1 <= n_bins <= 1000
    ):
        raise ValueError("n_bins must be an integer from 1 to 1000.")
    if not isinstance(crps, (bool, np.bool_)):
        raise ValueError("crps must be a boolean.")
    n_bins = int(n_bins)
    crps = bool(crps)
    checked_levels = _check_levels(levels) if levels is not None else None
    _index(y_true, predictions, prediction_sets, intervals)
    law = None
    if not isinstance(predictions, RegressionPrediction) and _is_law(predictions):
        if classes is not None:
            raise ValueError("Regression predictions do not have classes.")
        if distribution is not None:
            raise ValueError(
                "Pass either a distribution-bearing prediction or distribution=, not both."
            )
        mean = getattr(predictions, "mean", None)
        points = mean() if callable(mean) else predictions.quantile(0.5)
        y, values, labels, ids = _outputs(y_true, points, None)
        law = predictions
    else:
        y, values, labels, ids = _outputs(y_true, predictions, classes)
    coverage = None
    quantiles = None
    if labels is not None:
        if crps:
            raise ValueError("CRPS requires a regression predictive distribution.")
        if distribution is not None or _own_distribution(predictions) is not None:
            raise ValueError("Distribution metrics require regression predictions.")
        if levels is not None:
            raise ValueError("levels requires a regression distribution.")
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
        if law is None:
            law = _distribution_law(predictions, distribution, len(y))
        if law is None and levels is not None:
            raise ValueError("levels requires a regression distribution.")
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
        if law is not None:
            extra, quantiles = _distribution_metrics(
                law, y, _DEFAULT_LEVELS if checked_levels is None else checked_levels
            )
            metrics.update(extra)
            if crps:
                metrics["crps"] = _crps_from_law(law, y, _DEFAULT_CRPS_LEVELS)
        elif crps:
            raise ValueError("CRPS requires a regression predictive distribution.")
    return UncertaintyReport(metrics, reliability, coverage, quantiles)
