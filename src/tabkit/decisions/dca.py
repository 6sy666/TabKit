"""Decision curve analysis for binary probability predictions."""

# Inspired by Vickers & Elkin's net benefit and tabpfn-iml's decision curve.
# See docs/extensions/decision-curve.md#references for upstream revisions.

from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd

from ..uncertainty._validation import label_vector
from .abstention import _check_indices, _threshold_grid

# Threshold-equivalent cost t/(1-t) is unbounded at t=1, so the default grid
# for that mode stops at 0.95. A fixed harm allows the full [0, 1] grid.
_DEFAULT_THRESHOLDS = tuple(np.linspace(0.0, 1.0, 21)[:-1])


@dataclass(frozen=True)
class DecisionCurve:
    """Net benefit and intervention counts across probability cutoffs."""

    thresholds: np.ndarray
    net_benefit: np.ndarray
    treat_all: np.ndarray
    treat_none: np.ndarray
    true_positives: np.ndarray
    false_positives: np.ndarray
    interventions: np.ndarray
    harm: np.ndarray
    sample_count: int
    prevalence: float
    positive_label: object


def _harm_value(value):
    if value is None:
        return None
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError("harm must be a finite nonnegative number or None.")
    return float(value)


def decision_curve(
    y_true,
    probabilities,
    *,
    positive_label=1,
    thresholds=None,
    harm=None,
):
    """Compare a binary probability rule with treat-all and treat-none baselines.

    ``net_benefit = (TP - harm * FP) / n`` uses a fixed harm-to-benefit ratio
    when ``harm`` is supplied. With ``harm=None``, the standard threshold
    equivalent ``harm = threshold / (1 - threshold)`` is used, so thresholds
    must lie strictly below 1. All outputs are arrays aligned to ``thresholds``.
    """
    _check_indices(y_true, probabilities)
    actual = label_vector(y_true, "Targets")
    labels = set(actual)
    if len(labels) != 2:
        raise ValueError("decision_curve requires exactly two target classes.")
    try:
        matches = positive_label in labels
    except TypeError as error:
        raise ValueError("positive_label must match one of the target classes.") from error
    if not matches:
        raise ValueError("positive_label must match one of the target classes.")
    scores = np.asarray(probabilities, dtype=object)
    if (
        np.ma.is_masked(probabilities)
        or scores.ndim != 1
        or len(scores) != len(actual)
        or any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            for value in scores
        )
    ):
        raise ValueError("probabilities must be one finite real score per row.")
    scores = scores.astype(float)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("probabilities must be one finite real score per row.")
    cost = _harm_value(harm)
    grid = _threshold_grid(
        _DEFAULT_THRESHOLDS if thresholds is None and cost is None else thresholds
    )
    if cost is None and grid[-1] >= 1.0:
        raise ValueError(
            "thresholds must be strictly below 1 when harm is derived from the cutoff."
        )
    costs = grid / (1.0 - grid) if cost is None else np.full(len(grid), cost)

    positive = actual == positive_label
    prevalence = float(positive.mean())
    order = np.argsort(scores, kind="stable")
    ordered = scores[order]
    cumulative = np.r_[0, np.cumsum(positive[order].astype(np.int64))]
    starts = np.searchsorted(ordered, grid, side="left")
    interventions = len(scores) - starts
    true_positives = cumulative[-1] - cumulative[starts]
    false_positives = interventions - true_positives
    with np.errstate(over="ignore"):
        net_benefit = (true_positives - costs * false_positives) / len(scores)
        treat_all = prevalence - costs * (1.0 - prevalence)
    if not np.isfinite(net_benefit).all() or not np.isfinite(treat_all).all():
        raise ValueError("Decision curve net benefits must fit in float64.")
    return DecisionCurve(
        thresholds=grid,
        net_benefit=net_benefit,
        treat_all=treat_all,
        treat_none=np.zeros(len(grid)),
        true_positives=true_positives,
        false_positives=false_positives,
        interventions=interventions,
        harm=costs,
        sample_count=len(scores),
        prevalence=prevalence,
        positive_label=positive_label,
    )
