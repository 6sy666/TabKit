"""Learn a convex blend of fitted predictors on independent validation rows."""

# Copyright 2026 Hachure-AI
# SPDX-License-Identifier: Apache-2.0
# Adapted from Lattice's ensemble/ensemble_weights.py for fitted estimators,
# scale-independent regression penalties and adaptive prior regularization.
# License and attribution: ../models/lattice/LICENSE and NOTICE.

from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ._validation import _check_rows, _normalize_weights, _numbers
from .fitted import FittedClassifierEnsemble, FittedRegressorEnsemble


@dataclass(frozen=True)
class EnsembleWeights:
    """Weights in input order and unpenalized validation losses in original units."""

    weights: np.ndarray
    prior_weights: np.ndarray
    regularization: float
    metric: Literal["log_loss", "mse"]
    uniform_loss: float
    prior_loss: float
    fitted_loss: float


def _strength(value, rows):
    if isinstance(value, str) and value == "auto":
        return 10.0 / rows
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            value = float(value)
        except OverflowError as error:
            raise ValueError("regularization must fit in float64.") from error
        if np.isfinite(value) and value >= 0:
            return value
    raise ValueError("regularization must be 'auto' or a finite nonnegative number.")


def _validation_matrix(models, X, y, classification):
    # Reuse the fitted wrappers' task, row, class and prediction checks.
    # Store just one value per row and model, even for many classes.
    matrix = np.empty((len(y), len(models)))
    if classification:
        ensemble = FittedClassifierEnsemble(models)
        labels = pd.Index(ensemble.classes_).get_indexer(y)
        if (labels < 0).any():
            raise ValueError("Validation labels must belong to the fitted classes.")
        rows = np.arange(len(y))
        for i, (_, prob) in enumerate(ensemble._probabilities(X)):
            matrix[:, i] = prob[rows, labels] / prob.sum(axis=1)
    else:
        targets = _numbers(y, "Regression targets").astype(np.float64, copy=False)
        ensemble = FittedRegressorEnsemble(models)
        for i, (_, points) in enumerate(ensemble._points(X)):
            with np.errstate(over="ignore"):
                matrix[:, i] = points - targets
        if not np.isfinite(matrix).all():
            raise ValueError("Regression residuals must fit in float64.")
    return matrix


def _solve(objective, initial, scale=1.0):
    size = len(initial)

    def scaled(w):
        loss, gradient = objective(w)
        return scale * loss, scale * gradient

    result = minimize(
        scaled,
        initial,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * size,
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - 1,
            "jac": lambda w: np.ones(size),
        },
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    if (
        not result.success
        or np.shape(result.x) != (size,)
        or not np.isfinite(result.x).all()
        or np.min(result.x) < -1e-8
        or abs(result.x.sum() - 1) > 1e-8
    ):
        raise RuntimeError(f"Ensemble weight optimization failed: {result.message}")
    candidate = np.clip(result.x, 0, 1)
    candidate /= candidate.sum()
    return candidate


def _gap(objective, weights):
    # The linearized objective over the simplex is minimized at a vertex.
    _, gradient = objective(weights)
    if not np.isfinite(gradient).all():
        return np.inf
    return gradient @ weights - gradient.min()


def _optimize(matrix, classification, prior, strength):
    rows, size = matrix.shape
    uniform = np.full(size, 1 / size)
    eps = np.finfo(float).eps
    if classification:
        design = np.maximum(matrix, eps)
        # Extend -log by its tangent below a bound the optimum cannot reach.
        # At a simplex optimum, grad[j] >= w @ grad implies
        # mean(design[:, j] / (design @ w)) <= 1 + 4 * strength.
        # This keeps trial steps onto zero-probability faces well conditioned.
        floor = design.max(axis=1) / rows / (1 + 4 * strength) / 2
    else:
        # Divide MSE by the average individual MSE, without squaring large targets.
        design = matrix / (np.abs(matrix).max() or 1.0)
        design /= np.sqrt(np.mean(design**2)) or 1.0

    def objective(w):
        v = design @ w
        if classification:
            safe = np.maximum(v, floor)
            loss = np.mean(-np.log(safe) + (safe - v) / safe)
            grad = -(design.T @ (1 / safe)) / rows
        else:
            loss = v @ v / rows
            grad = 2 * (design.T @ v) / rows
        diff = w - prior
        # A common scale preserves the minimizer even for very strong priors.
        scale, penalty = max(1.0, strength), min(1.0, strength)
        return loss / scale + penalty * (diff @ diff), grad / scale + 2 * penalty * diff

    def report(w):
        if classification:
            # Apply the probability floor before blending, as in the objective.
            return float(-np.log(design @ w).mean())
        v = matrix @ w
        # Avoid overflow in the sum of squares when the mean is representable.
        largest = np.abs(v).max() or 1.0
        with np.errstate(over="ignore"):
            loss = np.mean((v / largest) ** 2) * largest * largest
        if not np.isfinite(loss):
            raise ValueError("Validation MSE must fit in float64.")
        return float(loss)

    weights = prior.copy() if strength else uniform.copy()
    if size > 1 and not np.all(design == design[:, :1]):
        candidate = _solve(objective, uniform)
        # A very rare class can make the loss nearly flat in absolute terms
        # while its derivative is still steep. Retry once with a tighter
        # effective absolute tolerance, then enforce the same optimality test.
        if _gap(objective, candidate) > 1e-5:
            candidate = _solve(objective, candidate, scale=100)

        # Avoid running an extra model for numerical noise at a simplex boundary.
        if np.any((candidate > 0) & (candidate < 1e-10)):
            sparse = np.where(candidate < 1e-10, 0.0, candidate)
            sparse /= sparse.sum()
            if (
                objective(sparse)[0] <= objective(candidate)[0] + 1e-12
                and _gap(objective, sparse) <= 1e-5
            ):
                candidate = sparse
        if objective(candidate)[0] < objective(weights)[0]:
            weights = candidate

        if _gap(objective, weights) > 1e-5:
            raise RuntimeError("Ensemble weight optimization did not converge.")

    return EnsembleWeights(
        weights=weights,
        prior_weights=prior,
        regularization=strength,
        metric="log_loss" if classification else "mse",
        uniform_loss=report(uniform),
        prior_loss=report(prior),
        fitted_loss=report(weights),
    )


def learn_ensemble_weights(
    models,
    X_val,
    y_val,
    *,
    task: Literal["classification", "regression"],
    prior_weights=None,
    regularization: float | Literal["auto"] = "auto",
) -> EnsembleWeights:
    """Learn nonnegative weights summing to one on a separate labeled holdout.

    Each fitted model predicts once. All models participate, including those
    with zero prior weight. The prior defaults to equal shares. Classification
    minimizes log loss and regression minimizes MSE relative to the mean
    individual MSE. Both add a squared distance penalty to the normalized
    prior. Its coefficient is 10 / len(y_val) for "auto" or a nonnegative
    number. Use zero to disable it.

    Keep test rows separate. Pass the returned weights to the fitted ensemble
    in the same model order, rebuilding the wrapper after any member refit.
    """
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'.")
    models = tuple(models)
    prior = _normalize_weights(prior_weights, len(models))
    _check_rows(X_val, y_val)
    classification = task == "classification"
    y = np.asarray(y_val, dtype=object if classification else None)
    if y.ndim != 1 or not len(y) or len(y) != len(X_val) or pd.isna(y).any():
        raise ValueError(
            "Supply a nonempty vector with one non-missing target per validation row."
        )
    strength = _strength(regularization, len(y))
    matrix = _validation_matrix(models, X_val, y, classification)
    return _optimize(matrix, classification, prior, strength)
