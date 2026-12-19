# Copyright (C) 2026 Xiaomi Corporation
# SPDX-License-Identifier: Apache-2.0
# Adapted for cloneable classifiers, independent views and bounded prior matching.
# See THIRD_PARTY_LICENSES.md for the original inference recipe.

"""Opt-in classification strategies inspired by Xiaomi-TabLDM v2.

Each fitted view is one member of the outer ensemble. The classifier inside
a view needs only the sklearn probability interface, even for a second pass.
"""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import QuantileTransformer
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from ..estimator import TabEstimator
from ..task import TabSchema, class_probabilities, context_labels
from .fitted import FittedClassifierEnsemble


def _log_prob(p):
    return np.log(np.maximum(p, 1e-12))


def _pool(predictions):
    if len(predictions) == 1:
        return predictions[0]
    return softmax(np.mean([_log_prob(p) for p in predictions], axis=0), axis=1)


def _prior_target(mean, prior, radius):
    """Keep each marginal within the band and redistribute any remaining mass."""
    lower = np.maximum(prior - radius, 0)
    upper = np.minimum(prior + radius, 1)
    target = np.clip(mean, lower, upper)
    # Each pass either closes the gap or saturates another class.
    for _ in range(len(mean) + 1):
        gap = 1 - target.sum()
        if abs(gap) < 1e-14:
            return target
        room = upper - target if gap > 0 else target - lower
        free = room > 0
        weights = mean[free]
        if not weights.sum():
            weights = room[free]
        target[free] += np.sign(gap) * np.minimum(room[free], abs(gap) * weights / weights.sum())
    raise RuntimeError("Could not normalize the bounded class prior.")


def match_class_prior(probabilities, prior, *, mode="deadzone"):
    """Reweight one query batch to match a positive prior in probability-column order.

    'exact' targets the supplied frequencies. 'deadzone' allows one row of
    deviation per class. Pass the whole batch, never labels from the query.
    """
    if mode not in ("exact", "deadzone"):
        raise ValueError("mode must be 'exact' or 'deadzone'.")
    prior = np.asarray(prior, dtype=float)
    if (
        prior.ndim != 1
        or len(prior) < 2
        or not np.isfinite(prior).all()
        or np.any(prior <= 0)
        or not np.isclose(prior.sum(), 1)
    ):
        raise ValueError("Expected positive class frequencies summing to one.")
    prior = prior / prior.sum()
    p = class_probabilities(probabilities, len(prior))
    if not len(p):
        raise ValueError("Prior matching needs a nonempty query batch.")
    p = p / p.sum(axis=1, keepdims=True)
    mean = p.mean(axis=0)
    radius = 1 / len(p) if mode == "deadzone" else 0
    if np.all(np.abs(mean - prior) <= radius + 1e-14):
        return p
    target = _prior_target(mean, prior, radius)
    # A class can have a zero target at the edge of the band.
    active = target > 0
    p[:, ~active] = 0
    p[:, active] = _balance(np.maximum(p[:, active], 1e-12), target[active])
    return p


def _balance(q, target):
    """Scale rows to one and columns to the requested marginal probabilities."""
    for step in range(512):
        if step == 32:
            q = _accelerate(q, target)
        q *= target / q.mean(axis=0)
        q /= q.sum(axis=1, keepdims=True)
        if np.max(np.abs(q.mean(axis=0) - target)) < 1e-10:
            return q

    if not np.isfinite(q).all() or np.max(np.abs(q.mean(axis=0) - target)) > 1e-7:
        raise RuntimeError("Class prior matching did not converge.")
    return q


def _accelerate(q, target):
    """Warm-start stalled proportional fitting by optimizing class log weights."""
    logits = np.log(np.maximum(q, np.finfo(float).tiny))
    scale = np.sqrt(np.maximum(target, 1e-4))

    def objective(x):
        offset = x / scale
        scores = logits + offset
        log_z = logsumexp(scores, axis=1)
        marginal = np.exp(scores - log_z[:, None]).mean(axis=0)
        return log_z.mean() - target @ offset, (marginal - target) / scale

    result = minimize(
        objective,
        np.zeros_like(target),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 500},
    )
    return softmax(logits + result.x / scale, axis=1)


@dataclass(frozen=True)
class ConfidenceReuse:
    """Select confident pseudo-labels and uncertain queries for a temporary refit."""

    high_threshold: float = 0.85
    low_threshold: float = 0.60
    blend: float = 0.40
    max_inject: float | int = 0.5
    min_samples: int = 50
    gate: int = 30000

    def __post_init__(self):
        for name in ("high_threshold", "low_threshold", "blend", "max_inject"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number.")
        if not 0 <= self.low_threshold <= self.high_threshold <= 1:
            raise ValueError("Expected 0 <= low_threshold <= high_threshold <= 1.")
        if not 0 <= self.blend <= 1:
            raise ValueError("blend must be in [0, 1].")
        if self.max_inject < 0 or (
            self.max_inject >= 1 and int(self.max_inject) != self.max_inject
        ):
            raise ValueError("max_inject must be a fraction below one or a nonnegative count.")
        for name in ("min_samples", "gate"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")

    def select(self, confidence, n_support):
        """Return positions of injected rows and rows to recompute."""
        confidence = np.asarray(confidence)
        if (
            confidence.ndim != 1
            or confidence.dtype.kind not in "iuf"
            or not np.isfinite(confidence).all()
            or np.any((confidence < 0) | (confidence > 1))
        ):
            raise ValueError("confidence must be a vector of finite probabilities.")
        if isinstance(n_support, bool) or not isinstance(n_support, Integral) or n_support < 0:
            raise ValueError("n_support must be a nonnegative integer.")
        empty = np.empty(0, dtype=int)
        if (
            n_support < self.min_samples
            or (self.gate and n_support >= self.gate)
            or not self.blend
            or not self.max_inject
        ):
            return empty, empty
        high = np.flatnonzero(confidence >= self.high_threshold)
        low = np.flatnonzero(confidence < self.low_threshold)
        if not len(high) or not len(low):
            return empty, empty
        limit = self.max_inject
        if limit < 1:
            limit = max(1, int(len(confidence) * limit))
        if len(high) > limit:
            high = high[np.argsort(-confidence[high], kind="stable")[: int(limit)]]
        return high, low


class _View:
    """Learn the outer transformation exclusively on the original support rows."""

    def __init__(self, name, frame, schema, seed):
        self.name = name
        self.columns = []
        self.categorical = schema.categorical
        if name == "quantile":
            self.columns = [
                c for c in frame if c not in self.categorical and frame[c].notna().any()
            ]
            if self.columns:
                self.transformer = QuantileTransformer(
                    n_quantiles=min(1000, len(frame)),
                    output_distribution="normal",
                    random_state=seed,
                ).fit(frame[self.columns].to_numpy(dtype=float, na_value=np.nan))
        elif name == "onehot":
            self.columns = [
                c for c in self.categorical if 3 <= frame[c].nunique(dropna=False) <= 10
            ]
            if self.columns:
                self.levels = {c: pd.Index(frame[c].dropna().unique()) for c in self.columns}
                self.missing = {c for c in self.columns if frame[c].isna().any()}
                self.keep = [c for c in frame if c not in self.columns]
                # Use positions for the new schema to avoid collisions with user names.
                self.categorical = tuple(
                    i for i, c in enumerate(self.keep) if c in self.categorical
                )

    def transform(self, frame):
        if not self.columns:
            return frame
        if self.name == "quantile":
            out = frame.copy()
            out[self.columns] = self.transformer.transform(
                frame[self.columns].to_numpy(dtype=float, na_value=np.nan)
            )
            return out
        blocks = [frame[self.keep]]
        for c, levels in self.levels.items():
            codes = levels.get_indexer(frame[c])
            if c in self.missing:
                codes[frame[c].isna()] = len(levels)
            width = len(levels) + int(c in self.missing)
            indicators = codes[:, None] == np.arange(width)
            blocks.append(pd.DataFrame(indicators.astype(float), index=frame.index))
        return pd.concat(blocks, axis=1, ignore_index=True)


def _fit_view(estimator, frame, labels, categorical):
    model = clone(estimator)
    options = {}
    if isinstance(model, TabEstimator) and categorical is not None:
        options["categorical_columns"] = categorical
    model.fit(frame, labels, **options)
    return FittedClassifierEnsemble([model])


def _aligned(model, frame, classes):
    order = pd.Index(model.classes_).get_indexer(classes)
    if len(model.classes_) != len(classes) or (order < 0).any():
        raise ValueError("Fitted classes do not match training labels.")
    return model.predict_proba(frame)[:, order]


class EnhancedClassifier(ClassifierMixin, BaseEstimator):
    """Combine input views, confidence reuse and batch prior matching independently.

    Pass a cloneable classifier with fit, classes_ and predict_proba. Enable
    confidence_reuse with ConfidenceReuse() and prior_matching with 'deadzone'
    or 'exact'. Both are transductive and depend on the full query batch.
    """

    def __init__(
        self,
        estimator,
        *,
        views=("original",),
        confidence_reuse=None,
        prior_matching=None,
        random_state=0,
    ):
        self.estimator = estimator
        self.views = views
        self.confidence_reuse = confidence_reuse
        self.prior_matching = prior_matching
        self.random_state = random_state

    def _clear_fit(self):
        # A failed refit must not leave predictions or support rows from a previous split.
        for key in (
            "classes_",
            "class_prior_",
            "schema_",
            "n_features_in_",
            "views_",
            "_support",
            "_reuse_rule",
            "_prior_mode",
            "reuse_info_",
        ):
            self.__dict__.pop(key, None)

    def set_params(self, **params):
        """Invalidate all views when the estimator or enhancement settings change."""
        if params:
            self._clear_fit()
        return super().set_params(**params)

    def fit(self, X, y, *, categorical_columns=None):
        """Fit one estimator per view and record the training class frequencies."""
        self._clear_fit()
        if not callable(getattr(self.estimator, "predict_proba", None)):
            raise TypeError("Expected a classifier with predict_proba.")
        if self.confidence_reuse is not None and not isinstance(
            self.confidence_reuse, ConfidenceReuse
        ):
            raise TypeError("Pass ConfidenceReuse() or None.")
        if self.prior_matching not in (None, "deadzone", "exact"):
            raise ValueError("prior_matching must be None, 'deadzone' or 'exact'.")
        if (
            not isinstance(self.views, (list, tuple))
            or not self.views
            or any(v not in ("original", "quantile", "onehot") for v in self.views)
            or len(set(self.views)) != len(self.views)
        ):
            raise ValueError("Choose distinct views from 'original', 'quantile' and 'onehot'.")
        schema, frame = TabSchema.fit(X, categorical_columns)
        if isinstance(X, pd.DataFrame) and isinstance(y, (pd.Series, pd.DataFrame)):
            if not X.index.equals(y.index):
                raise ValueError("Target index must match X in order.")
        labels = context_labels(y, len(frame)).copy()
        if isinstance(y, (list, tuple)) and not np.array_equal(
            np.asarray(y, dtype=object).reshape(-1), labels.astype(object)
        ):
            raise ValueError("Label coercion would change class identities.")
        if labels.dtype == object:
            labels = pd.Series(labels).infer_objects().to_numpy()
        check_classification_targets(labels)
        classes, counts = np.unique(labels, return_counts=True)
        fitted = []
        for name in self.views:
            view = _View(name, frame, schema, self.random_state)
            if categorical_columns is None:
                # Let each family infer its own categorical policy.
                view.categorical = None
            model = _fit_view(self.estimator, view.transform(frame), labels, view.categorical)
            fitted.append((view, model))
        support = (frame.copy(), labels, clone(self.estimator)) if self.confidence_reuse else None
        self.classes_ = classes
        self.class_prior_ = counts / counts.sum()
        self.schema_ = schema
        self.n_features_in_ = len(schema.columns)
        self.views_ = fitted
        self._support = support
        self._reuse_rule = self.confidence_reuse
        self._prior_mode = self.prior_matching
        self.reuse_info_ = None
        return self

    def _reuse(self, query, predictions):
        support, labels, template = self._support
        rule = self._reuse_rule
        confidence = np.mean([p.max(axis=1) for p in predictions], axis=0)
        high, low = rule.select(confidence, len(labels))
        info = {"injected": high, "reinferred": low}
        if not len(low):
            return info
        for (view, _), first in zip(self.views_, predictions, strict=True):
            pseudo = self.classes_[first[high].argmax(axis=1)]
            expanded = pd.concat(
                [view.transform(support), view.transform(query.iloc[high])], ignore_index=True
            )
            temporary = _fit_view(
                template, expanded, np.concatenate([labels, pseudo]), view.categorical
            )
            second = _aligned(temporary, view.transform(query.iloc[low]), self.classes_)
            if rule.blend == 1:
                first[low] = second
            else:
                first[low] = softmax(
                    (1 - rule.blend) * _log_prob(first[low]) + rule.blend * _log_prob(second),
                    axis=1,
                )
            del temporary
        return info

    def predict_proba(self, X):
        """Predict one batch, discarding any temporary augmented contexts."""
        check_is_fitted(self, "views_")
        self.reuse_info_ = None
        query = self.schema_.align(X)
        if not len(query):
            raise ValueError("Expected a nonempty query batch.")
        predictions = [
            _aligned(model, view.transform(query), self.classes_) for view, model in self.views_
        ]
        info = self._reuse(query, predictions) if self._reuse_rule is not None else None
        p = _pool(predictions)
        if self._prior_mode is not None:
            p = match_class_prior(p, self.class_prior_, mode=self._prior_mode)
        self.reuse_info_ = info
        return p

    def predict(self, X):
        """Return labels in the original target space."""
        p = self.predict_proba(X)
        return self.classes_[p.argmax(axis=1)]
