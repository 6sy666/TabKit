"""Restore training class priors after sampling a classification context."""

# Inspired by TabPFN's downsample_correction.py. TabKit uses the observed
# counts in one shared support set for any cloneable probability classifier.
# See docs/extensions/imbalanced-classification.md#references for the source.

from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.utils.validation import check_is_fitted, has_fit_parameter

from ..selection import (
    BalancedContext,
    StratifiedContext,
    _check_support,
    _support_categories,
    resolve_selector,
)
from ._smote import smote_plan, smote_sample
from ._validation import _check_rows, _estimator_kind
from .fitted import FittedClassifierEnsemble
from .oof import (
    _class_order,
    _CrossFitted,
    _estimators,
    _fit,
    _ordered_probabilities,
    _rows,
    _targets,
)


class PriorCorrectionClassifier(ClassifierMixin, _CrossFitted):
    """Fit on a sampled context and correct probabilities for the change in priors.

    Pass a cloneable classifier and a BalancedContext or StratifiedContext.
    With BalancedContext, oversampling="smote" fills class shortfalls
    within the budget using at most k_neighbors neighbors per example.
    context_indices_ identifies real rows. n_synthetic_ counts added rows.
    The correction assumes sampling changes only the class proportions.
    Fit this wrapper inside each training fold, before any calibration.
    """

    def __init__(self, estimator, context_selector, *, oversampling=None, k_neighbors=5):
        self.estimator = estimator
        self.context_selector = context_selector
        self.oversampling = oversampling
        self.k_neighbors = k_neighbors

    def _policy(self):
        policy = resolve_selector(self.context_selector)
        if type(policy) not in (BalancedContext, StratifiedContext):
            raise TypeError("Use BalancedContext or StratifiedContext for prior correction.")
        if self.oversampling is not None:
            if not isinstance(self.oversampling, str) or self.oversampling != "smote":
                raise ValueError('Expected oversampling=None or "smote".')
            if not isinstance(policy, BalancedContext):
                raise ValueError("SMOTE requires BalancedContext.")
        if type(self.k_neighbors) is not int or self.k_neighbors < 1:
            raise ValueError("k_neighbors must be a positive integer.")
        if _estimator_kind(self.estimator) not in (None, "classifier") or not callable(
            getattr(self.estimator, "predict_proba", None)
        ):
            raise TypeError("Expected a classifier with predict_proba.")
        for member in _estimators(self.estimator):
            params = member.get_params(deep=False)
            if params.get("context_selector") is not None:
                raise ValueError("Set context_selector only on PriorCorrectionClassifier.")
            if callable(getattr(member, "fit_resample", None)):
                raise ValueError("A second sampler would change the context priors.")
            if self.oversampling and "cv" in params:
                raise ValueError("Fit SMOTE inside each cross-validation fold.")
        return policy

    def fit(self, X, y, *, categorical_columns=None, groups=None):
        self._reset()
        policy = self._policy()
        _check_support(X, y)
        labels = _targets(X, y, True)
        classes, ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
        rows = policy(X, ids, task="classification", seed=0)
        strategy = {}
        if self.oversampling:
            rows, strategy, seed = smote_plan(rows, ids, policy.seed or 0)
        support = _support_categories(_rows(X, rows))
        if groups is not None:
            _check_rows(X, groups)
            _check_rows(y, groups)
            if np.shape(groups) != (len(X),) or np.any(pd.isna(groups)):
                raise ValueError("Provide one non-missing group per training row.")
            if strategy and has_fit_parameter(self.estimator, "groups"):
                raise ValueError("Cannot assign training groups to synthetic rows.")
            groups = None if strategy else _rows(groups, rows)
        sampled = ids[rows]
        if strategy:
            support, sampled = smote_sample(
                support, sampled, categorical_columns, strategy, seed, self.k_neighbors
            )
        model = _fit(
            self.estimator, support, classes[sampled], deepcopy(categorical_columns), groups
        )
        used = getattr(model, "context_indices_", None)
        if used is not None and not np.array_equal(used, np.arange(len(sampled))):
            raise ValueError("The estimator changed the sampled support.")

        fitted = FittedClassifierEnsemble([model])
        self.class_order_ = _class_order(fitted, classes)
        self.classes_ = classes
        self.class_prior_ = counts / len(labels)
        self.context_prior_ = np.bincount(sampled) / len(sampled)
        self.context_indices_ = rows
        self.n_synthetic_ = len(sampled) - len(rows)
        self.estimator_ = model
        self.fitted_ = fitted
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        prob = _ordered_probabilities(self.fitted_, X, self.classes_, self.class_order_)
        corrected = prob * (self.class_prior_ / self.context_prior_)
        return corrected / corrected.sum(axis=1, keepdims=True)

    def predict(self, X):
        prob = self.predict_proba(X)
        return self.classes_[prob.argmax(axis=1)]
