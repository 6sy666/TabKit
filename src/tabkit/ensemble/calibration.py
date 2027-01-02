"""Probability calibration from independent predictions or cross-fitted classifiers."""

# Inspired by temperature tuning in TabPFN, binary Platt scaling in TabFM,
# per-class isotonic recalibration in TabTune, and vector scaling from Guo et al.
# All methods accept held-out probabilities from different model families.
# See docs/extensions/oof.md#references for upstream revisions.

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.base import ClassifierMixin, TransformerMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.utils.validation import check_is_fitted

from ..task import class_probabilities
from ._validation import _check_rows, _probability_order
from .fitted import FittedClassifierEnsemble
from .oof import (
    _class_order,
    _CrossFitted,
    _ordered_probabilities,
    _targets,
    oof_predict,
)


_METHODS = ("temperature", "platt", "isotonic", "vector")


def _aligned_probabilities(probabilities, classes, *, normalize=False):
    if isinstance(probabilities, pd.DataFrame):
        order = _probability_order(probabilities.columns, classes)
        probabilities = probabilities.iloc[:, order]
    p = class_probabilities(probabilities, len(classes)).astype(float, copy=False)
    if normalize:
        p = p / p.sum(axis=1, keepdims=True)
    return p


def _log_probs(probabilities, classes):
    p = _aligned_probabilities(probabilities, classes)
    return np.log(np.maximum(p, np.finfo(float).eps))


def _isotonic_maps(probabilities, ids, n_classes):
    calibrators = []
    for k in range(n_classes):
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        calibrators.append(iso.fit(probabilities[:, k], (ids == k).astype(float)))
    return tuple(calibrators)


def _vector_scale(logits, ids, rows, n_classes):
    """Fit softmax(w * log p + b), anchoring the first class bias at zero."""
    if n_classes < 2:
        raise ValueError("Vector scaling requires at least two classes.")
    size = 2 * n_classes - 1
    start = np.r_[np.ones(n_classes), np.zeros(n_classes - 1)]
    lower = np.r_[np.full(n_classes, 0.05), np.full(n_classes - 1, -30.0)]
    upper = np.r_[np.full(n_classes, 20.0), np.full(n_classes - 1, 30.0)]

    def objective(theta):
        weights = theta[:n_classes]
        biases = np.r_[0.0, theta[n_classes:]]
        scores = logits * weights + biases
        loss = (logsumexp(scores, axis=1) - scores[rows, ids]).mean()
        residual = softmax(scores, axis=1)
        residual[rows, ids] -= 1
        grad = np.r_[
            (residual * logits).sum(axis=0) / len(rows),
            residual[:, 1:].sum(axis=0) / len(rows),
        ]
        return loss, grad

    fit = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(lower, upper, strict=True)),
        options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 500, "maxls": 50},
    )
    if (
        not fit.success
        or np.shape(fit.x) != (size,)
        or not np.isfinite(fit.x).all()
        or not np.isfinite(fit.fun)
        or np.any(fit.x < lower)
        or np.any(fit.x > upper)
    ):
        raise RuntimeError(f"Calibration failed: {fit.message}")
    _, gradient = objective(fit.x)
    step = np.clip(fit.x - gradient, lower, upper) - fit.x
    if not np.isfinite(step).all() or np.max(np.abs(step)) > 1e-5:
        raise RuntimeError("Calibration did not converge.")
    return fit.x[:n_classes].copy(), np.r_[0.0, fit.x[n_classes:]]


class ProbabilityCalibrator(TransformerMixin, _CrossFitted):
    """Learn a calibrated mapping on held-out class probabilities.

    ``temperature`` multiplies log probabilities by a positive scalar and
    applies softmax. ``platt`` adds a binary log-odds intercept. ``isotonic``
    fits one monotone one-vs-rest map per class and renormalizes rows.
    ``vector`` learns a positive scale and bias per class in log space.
    Fit with the class order of the input columns. For a DataFrame the column
    labels provide the order. Transformed arrays follow classes_.
    """

    def __init__(self, method="temperature"):
        self.method = method

    def fit(self, probabilities, y, *, classes=None):
        self._reset()
        _check_rows(probabilities, y)
        if self.method not in _METHODS:
            raise ValueError(
                "method must be 'temperature', 'platt', 'isotonic' or 'vector'."
            )
        labels = _targets(probabilities, y, True)
        if classes is None:
            classes = (
                probabilities.columns
                if isinstance(probabilities, pd.DataFrame)
                else np.unique(labels)
            )
        classes = np.asarray(classes).copy()
        if (
            classes.ndim != 1
            or not pd.Index(classes).is_unique
            or pd.isna(classes).any()
        ):
            raise ValueError(
                "Provide distinct class labels in probability column order."
            )
        positions = {label: i for i, label in enumerate(classes)}
        ids = np.array([positions.get(label, -1) for label in labels])
        if (ids < 0).any() or len(np.unique(ids)) != len(classes):
            raise ValueError(
                "Calibration labels must cover exactly the supplied classes."
            )
        if self.method == "platt" and len(classes) != 2:
            raise ValueError("Platt scaling requires binary probabilities.")
        logits = _log_probs(probabilities, classes)
        rows = np.arange(len(labels))
        if self.method == "isotonic":
            aligned = _aligned_probabilities(probabilities, classes, normalize=True)
            calibrators = _isotonic_maps(aligned, ids, len(classes))
        elif self.method == "vector":
            weights, biases = _vector_scale(logits, ids, rows, len(classes))

        if self.method == "isotonic":
            self.calibrators_ = calibrators
        elif self.method == "vector":
            self.weights_, self.biases_ = weights, biases
        else:
            def objective(x):
                scores = x[0] * logits
                if len(x) == 2:
                    scores[:, 1] += x[1]
                loss = (logsumexp(scores, axis=1) - scores[rows, ids]).mean()
                residual = softmax(scores, axis=1)
                residual[rows, ids] -= 1
                grad = [np.sum(residual * logits) / len(rows)]
                if len(x) == 2:
                    grad.append(residual[:, 1].mean())
                return loss, np.array(grad)

            # Constrain separation on small or perfectly predicted calibration sets.
            start = [1.0] if self.method == "temperature" else [1.0, 0.0]
            bounds = [(0.05, 20.0)] if len(start) == 1 else [(0.05, 20.0), (-30.0, 30.0)]
            fit = minimize(
                objective,
                start,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 500, "maxls": 50},
            )
            lower, upper = np.asarray(bounds).T
            if (
                not fit.success
                or np.shape(fit.x) != lower.shape
                or not np.isfinite(fit.x).all()
                or not np.isfinite(fit.fun)
                or np.any(fit.x < lower)
                or np.any(fit.x > upper)
            ):
                raise RuntimeError(f"Calibration failed: {fit.message}")
            # At a constrained optimum a projected gradient step leaves x unchanged.
            _, gradient = objective(fit.x)
            step = np.clip(fit.x - gradient, lower, upper) - fit.x
            if not np.isfinite(step).all() or np.max(np.abs(step)) > 1e-5:
                raise RuntimeError("Calibration did not converge.")
            self.scale_ = float(fit.x[0])
            self.intercept_ = float(fit.x[1]) if self.method == "platt" else 0.0
            if self.method == "temperature":
                self.temperature_ = 1 / self.scale_
        self.classes_ = classes
        self._fit_classes_ = classes.copy()
        return self

    def transform(self, probabilities):
        check_is_fitted(self, "classes_")
        if not np.array_equal(
            self.classes_, getattr(self, "_fit_classes_", self.classes_)
        ):
            raise ValueError("The class order changed. Refit the calibrator.")
        if self.method == "isotonic":
            p = _aligned_probabilities(probabilities, self.classes_, normalize=True)
            calibrated = np.column_stack(
                [iso.predict(p[:, k]) for k, iso in enumerate(self.calibrators_)]
            )
            totals = calibrated.sum(axis=1, keepdims=True)
            out = p.copy()
            np.divide(calibrated, totals, out=out, where=totals > 0)
            return out
        if self.method == "vector":
            scores = _log_probs(probabilities, self.classes_) * self.weights_
            scores += self.biases_
            return softmax(scores, axis=1)
        scores = self.scale_ * _log_probs(probabilities, self.classes_)
        scores[:, 1] += self.intercept_
        return softmax(scores, axis=1)


class CalibratedClassifier(ClassifierMixin, _CrossFitted):
    """Fit a calibrator on OOF predictions and apply it to a full-data refit."""

    def __init__(self, estimator, *, method="temperature", cv=5, random_state=0):
        self.estimator = estimator
        self.method = method
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y, *, groups=None, categorical_columns=None):
        self._reset()
        result = oof_predict(
            self.estimator,
            X,
            y,
            task="classification",
            cv=self.cv,
            groups=groups,
            random_state=self.random_state,
            categorical_columns=categorical_columns,
            refit=True,
        )
        cal = ProbabilityCalibrator(self.method).fit(
            result.predictions, y, classes=result.classes
        )
        fitted = FittedClassifierEnsemble([result.estimator])
        self.class_order_ = _class_order(fitted, result.classes)
        self.fitted_ = fitted
        self.fold_ids_ = result.fold_ids
        self.classes_ = result.classes
        self.oof_predictions_ = result.predictions
        self.calibrator_ = cal
        self.estimator_ = result.estimator
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        if not np.array_equal(self.calibrator_.classes_, self.classes_):
            raise ValueError(
                "The calibrated class order changed. Refit the classifier."
            )
        prob = _ordered_probabilities(self.fitted_, X, self.classes_, self.class_order_)
        return self.calibrator_.transform(prob)

    def predict(self, X):
        p = self.predict_proba(X)
        return self.classes_[p.argmax(1)]
