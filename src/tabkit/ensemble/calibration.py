"""Probability calibration from independent predictions or cross-fitted classifiers."""

# Inspired by temperature tuning in TabPFN and binary Platt scaling in TabFM.
# Both methods accept held-out probabilities from different model families.
# See docs/extensions/oof.md#references for upstream revisions.

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.base import ClassifierMixin, TransformerMixin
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


def _log_probs(probabilities, classes):
    if isinstance(probabilities, pd.DataFrame):
        order = _probability_order(probabilities.columns, classes)
        probabilities = probabilities.iloc[:, order]
    p = class_probabilities(probabilities, len(classes))
    return np.log(np.maximum(p, np.finfo(float).eps))


class ProbabilityCalibrator(TransformerMixin, _CrossFitted):
    """Learn a positive temperature or binary Platt scaling on held-out probabilities.

    Fit with the class order of the input columns. For a DataFrame the column
    labels provide the order. Transformed arrays follow classes_.
    """

    def __init__(self, method="temperature"):
        self.method = method

    def fit(self, probabilities, y, *, classes=None):
        self._reset()
        _check_rows(probabilities, y)
        if self.method not in ("temperature", "platt"):
            raise ValueError("method must be 'temperature' or 'platt'.")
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
        self.classes_ = classes
        self._fit_classes_ = classes.copy()
        self.scale_ = float(fit.x[0])
        self.intercept_ = float(fit.x[1]) if self.method == "platt" else 0.0
        if self.method == "temperature":
            self.temperature_ = 1 / self.scale_
        return self

    def transform(self, probabilities):
        check_is_fitted(self, "scale_")
        if not np.array_equal(
            self.classes_, getattr(self, "_fit_classes_", self.classes_)
        ):
            raise ValueError("The class order changed. Refit the calibrator.")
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
