"""Row-wise disagreement across fitted models, before any external calibration."""

from dataclasses import dataclass

import numpy as np
from scipy.special import entr


@dataclass(frozen=True)
class ClassificationDisagreement:
    """Entropy and weighted Jensen-Shannon divergence in nats, one per row."""

    classes: np.ndarray
    weights: np.ndarray
    probabilities: np.ndarray
    ensemble_entropy: np.ndarray
    mean_member_entropy: np.ndarray
    disagreement: np.ndarray
    member_probabilities: np.ndarray | None


@dataclass(frozen=True)
class RegressionDisagreement:
    """Weighted population spread of point predictions, one value per row."""

    weights: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    standard_deviation: np.ndarray
    member_predictions: np.ndarray | None


def _classification(outputs, rows, classes, weights, return_members):
    pooled = np.zeros((rows, len(classes)))
    members = np.empty((rows, len(weights), len(classes))) if return_members else None
    entropy_sum = np.zeros(rows)
    for i, (weight, prob) in enumerate(outputs):
        if members is not None:
            members[:, i] = prob
        pooled += weight * prob
        # The fitted wrapper normalizes after pooling. If a member's row
        # sums to slightly more or less than one, its contribution to the
        # mixture is proportional to both its weight and its row mass.
        mass = prob.sum(axis=1)
        entropy_sum += weight * mass * entr(prob / mass[:, None]).sum(axis=1)

    total = pooled.sum(axis=1)
    pooled /= total[:, None]
    entropy = entr(pooled).sum(axis=1)
    mean_entropy = entropy_sum / total
    # Entropy subtraction can produce a few positive ulps even when all
    # members agree. Do not route identical predictions on rounding noise.
    tolerance = 8 * len(weights) * np.finfo(float).eps * entropy
    mean_entropy = np.where(entropy - mean_entropy <= tolerance, entropy, mean_entropy)
    js = entropy - mean_entropy
    return ClassificationDisagreement(
        classes.copy(), weights, pooled, entropy, mean_entropy, js, members
    )


def _regression(outputs, rows, weights, return_members):
    members = np.empty((rows, len(weights))) if return_members else None
    pooled = np.zeros(rows)
    spread = np.zeros(rows)
    center = np.zeros(rows)
    mass = 0.0
    for i, (weight, points) in enumerate(outputs):
        if members is not None:
            members[:, i] = points
        with np.errstate(over="ignore", invalid="ignore"):
            pooled += weight * points
            if i == 0:
                origin = points.copy()
            else:
                # Weighted online population variance. Keep the running
                # mean relative to the heavier group's origin for precision
                # at large offsets. Half differences avoid overflow.
                half_delta = (points * 0.5 - origin * 0.5) - center
                new_mass = mass + weight
                scale = 2 * np.sqrt(weight) * np.sqrt(mass / new_mass)
                spread = np.hypot(spread, half_delta * scale)
                if weight > mass:
                    origin = points.copy()
                    center = -half_delta * (mass / new_mass)
                else:
                    center += half_delta * (weight / new_mass)
            mass += weight
    spread /= np.sqrt(mass)
    with np.errstate(over="ignore"):
        variance = spread**2
    if not np.isfinite(variance).all():
        raise ValueError("Between-model variance must fit in float64.")
    limit = np.finfo(np.float64).max
    return RegressionDisagreement(
        weights, np.clip(pooled, -limit, limit), variance, spread, members
    )
