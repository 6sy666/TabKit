#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
# SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit from https://github.com/PriorLabs/tabpfn-extensions
# See THIRD_PARTY_LICENSES.md#prediction-extensions for the revision and modifications.
"""Fit column conditionals for imputation, density scoring and generation."""

from graphlib import CycleError, TopologicalSorter
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from ..conditional import TabConditionalPredictor
from ..estimator import TabEstimator
from ..ensemble import FittedClassifierEnsemble, FittedRegressorEnsemble
from ._table import _categories, _encode, _frame, _restore


def _integer(value, minimum=1):
    return (
        isinstance(value, Integral) and not isinstance(value, bool) and value >= minimum
    )


def _graph(dag, width):
    if dag is None:
        return None
    if (
        not isinstance(dag, dict)
        or set(dag) != set(range(width))
        or any(not _integer(k, 0) for k in dag)
    ):
        raise ValueError("DAG keys must cover all zero-based feature positions.")
    for parents in dag.values():
        if (
            not isinstance(parents, (tuple, list))
            or any(not _integer(p, 0) or p >= width for p in parents)
            or len(set(parents)) != len(parents)
        ):
            raise ValueError("Invalid DAG parent positions.")
    try:
        return list(TopologicalSorter(dag).static_order())
    except CycleError as exc:
        raise ValueError("DAG contains a cycle.") from exc


def _vector(values, n):
    v = np.asarray(values)
    if v.shape != (n,) or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
        raise ValueError("Expected one finite prediction per row.")
    return v


class UnsupervisedModel(BaseEstimator):
    """Model each feature from other columns using fresh estimator clones.

    Categorical positions are zero-based. String, categorical and Boolean
    columns are detected automatically. Use explicit positions for coded labels.
    The fitted table supplies all context, including fill values for parents.
    """

    def __init__(
        self, classifier, regressor, *, categorical_features=(), random_state=0
    ):
        self.classifier = classifier
        self.regressor = regressor
        self.categorical_features = categorical_features
        self.random_state = random_state

    def fit(self, X, y=None):
        frame = _frame(X)
        if not _integer(self.random_state, 0):
            raise ValueError("random_state must be a nonnegative integer.")
        if frame.isna().all().any():
            raise ValueError("Every feature needs at least one observed value.")
        cats = tuple(self.categorical_features)
        if any(not _integer(i, 0) or i >= frame.shape[1] for i in cats) or len(
            set(cats)
        ) != len(cats):
            raise ValueError("Invalid categorical feature positions.")
        categories = _categories(frame, cats)
        values = _encode(frame, categories)
        fill = np.nanmedian(values, axis=0)
        for j in categories:
            fill[j] = np.bincount(
                values[np.isfinite(values[:, j]), j].astype(int)
            ).argmax()
        self.columns_ = frame.columns.copy()
        self.categories_ = categories
        self._frame_output = isinstance(X, pd.DataFrame)
        self._observed = np.isfinite(values)
        self._fill = fill
        self._train = np.where(self._observed, values, fill)
        models = {
            key: template
            for key in ("classifier", "regressor")
            if isinstance(template := getattr(self, key), TabEstimator)
        }
        self._conditionals = (
            TabConditionalPredictor(
                values, categorical_columns=cats, conditioning_fill=dict(enumerate(fill)), **models
            )
            if models else None
        )
        return self

    def _query(self, X):
        check_is_fitted(self, "columns_")
        frame = _frame(X)
        if not frame.columns.equals(self.columns_):
            raise ValueError("Query columns must match the fitted table in order.")
        return frame, _encode(frame, self.categories_)

    def _conditional(self, j, parents, query, rng, *, sample=False, truth=None):
        valid = self._observed[:, j]
        target = self._train[valid, j]
        n = len(query)
        fit = bool(len(parents)) and np.ptp(target) > 0
        if fit:
            features = query[:, parents]

            def training_features():
                return self._train[np.ix_(valid, parents)]
        if j in self.categories_:
            labels = target.astype(int)
            if fit:
                if isinstance(self.classifier, TabEstimator):
                    with self._conditionals.prepare_context(j, given=parents) as context:
                        prediction = context.predict(features)
                    classes, probs = prediction.classes, prediction.probabilities
                else:
                    clf = clone(self.classifier).fit(training_features(), labels)
                    member = FittedClassifierEnsemble([clf])
                    classes, probs = member.classes_, member.predict_proba(features)
                order = pd.Index(classes).get_indexer(np.arange(len(self.categories_[j])))
                if (order < 0).any() or len(classes) != len(order):
                    raise ValueError("Unexpected categorical classes.")
                probs = probs[:, order]
            else:
                probs = np.broadcast_to(
                    np.bincount(labels) / len(labels), (n, len(self.categories_[j]))
                )
            if truth is not None:
                return np.log(
                    np.maximum(
                        probs[np.arange(n), truth.astype(int)], np.finfo(float).tiny
                    )
                )
            if not sample:
                return probs.argmax(axis=1)
            cdf = probs.cumsum(axis=1)
            cdf[:, -1] = 1.0
            return (rng.random((n, 1)) >= cdf).sum(axis=1)

        if fit:
            dist = None
            if isinstance(self.regressor, TabEstimator):
                with self._conditionals.prepare_context(j, given=parents) as context:
                    if self.regressor.supports_distribution:
                        dist = context.predict(features).as_distribution()
                    else:
                        mean = context.predict_point(features)
                        if truth is None and not sample:
                            return mean
                        residuals = target - context.predict_point(training_features())
            else:
                train = training_features()
                model = clone(self.regressor).fit(train, target)
                if getattr(model, "supports_distribution", True) and callable(
                    getattr(model, "predict_distribution", None)
                ):
                    dist = model.predict_distribution(features).as_distribution()
                else:
                    reg = FittedRegressorEnsemble([model])
                    mean = reg.predict(features)
                    if truth is None and not sample:
                        return mean
                    residuals = target - reg.predict(train)
            if dist is not None:
                if truth is not None:
                    return dist.log_prob(truth)
                return dist.sample(random_state=rng)[0] if sample else dist.quantile(0.5)
            scale = np.sqrt(np.mean(residuals ** 2))
        else:
            if truth is None:
                return (
                    rng.choice(target, n) if sample else np.full(n, np.median(target))
                )
            mean, scale = target.mean(), target.std()
        scale = max(scale, target.std() * 1e-3, 1e-8)
        return (
            norm.logpdf(truth, loc=mean, scale=scale)
            if truth is not None
            else rng.normal(mean, scale)
        )

    def _complete(self, values, dag, sample, generate, rng):
        width = values.shape[1]
        order = _graph(dag, width)
        if order is None:
            order = rng.permutation(width)
        completed = np.where(np.isnan(values), self._fill, values)
        prior = []
        for j in order:
            missing = np.isnan(values[:, j])
            if missing.any():
                if dag is not None:
                    parents = list(dag[j])
                elif generate:
                    parents = prior
                else:
                    parents = [p for p in range(width) if p != j]
                predictions = self._conditional(
                    j, parents, completed[missing], rng, sample=sample
                )
                completed[missing, j] = _vector(predictions, missing.sum())
            prior.append(j)
        return completed

    def impute(self, X, *, sample=False, dag=None):
        """Fill missing cells and leave all observed values in place."""
        frame, values = self._query(X)
        if not isinstance(sample, bool):
            raise TypeError("sample must be Boolean.")
        data = self._complete(
            values, dag, sample, False, np.random.default_rng(self.random_state)
        )
        return _restore(
            data,
            frame.index,
            columns=self.columns_,
            categories=self.categories_,
            frame_output=self._frame_output,
            original=frame,
        )

    def generate_synthetic_data(self, n_samples=100, *, dag=None):
        """Sample a new table using a random chain or an explicit parent graph."""
        check_is_fitted(self, "columns_")
        if not _integer(n_samples):
            raise ValueError("n_samples must be a positive integer.")
        data = self._complete(
            np.full((n_samples, len(self.columns_)), np.nan),
            dag,
            True,
            True,
            np.random.default_rng(self.random_state),
        )
        return _restore(
            data,
            pd.RangeIndex(n_samples),
            columns=self.columns_,
            categories=self.categories_,
            frame_output=self._frame_output,
        )

    def outliers(self, X, *, n_permutations=3, dag=None):
        """Return approximate log densities. Lower scores indicate unusual rows."""
        _, values = self._query(X)
        if not _integer(n_permutations) or np.isnan(values).any():
            raise ValueError(
                "Scoring needs complete rows and a positive permutation count."
            )
        width = values.shape[1]
        order = _graph(dag, width)
        rng = np.random.default_rng(self.random_state)
        count = n_permutations if order is None else 1
        scores = []
        for _ in range(count):
            logp = np.zeros(len(values))
            prior = []
            for j in rng.permutation(width) if order is None else order:
                parents = prior if dag is None else list(dag[j])
                term = self._conditional(j, parents, values, rng, truth=values[:, j])
                logp += _vector(term, len(values))
                prior.append(j)
            scores.append(logp)
        return logsumexp(scores, axis=0) - np.log(count)


def simple_impute(X, *, classifier, regressor, categorical_features=(), random_state=0):
    """Fill missing values from other rows of this same table."""
    return (
        UnsupervisedModel(
            classifier,
            regressor,
            categorical_features=categorical_features,
            random_state=random_state,
        )
        .fit(X)
        .impute(X)
    )
