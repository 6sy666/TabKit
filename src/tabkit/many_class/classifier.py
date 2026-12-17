#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
# SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit from https://github.com/PriorLabs/tabpfn-extensions
# See THIRD_PARTY_LICENSES.md#prediction-extensions for the revision and modifications.
"""Decompose classification into smaller tasks with unique class codes."""

from numbers import Integral

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from ..ensemble import FittedClassifierEnsemble


def _codes(size, base, repeats, seed):
    if size <= base:
        return np.arange(size)[None, :]
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(repeats):
        # The first digit is a reversible shift of every higher digit. Each
        # full block of base consecutive IDs uses every symbol in each row.
        ids = rng.permutation(size)
        first = ids % base
        rows.append(first)
        power = base
        while power < size:
            rows.append((ids // power + first) % base)
            power *= base
    return np.stack(rows)


def _table(X):
    if isinstance(X, pd.DataFrame):
        if not X.columns.is_unique:
            raise ValueError("Feature names must be unique.")
    else:
        X = np.asarray(X)
    if X.ndim != 2 or not all(X.shape):
        raise ValueError("Expected a nonempty two-dimensional table.")
    return X


class ManyClassClassifier(ClassifierMixin, BaseEstimator):
    """Fit one clone per code digit and decode by mean log probability.

    The default uses the declared class capacity or ten if unknown. Each repetition
    assigns a distinct code to every class. At or below capacity, fit just one
    model. All estimator fits use the same feature table and encoded targets.
    """

    def __init__(
        self, estimator, *, alphabet_size="auto", n_estimators_redundancy=2, random_state=0
    ):
        self.estimator = estimator
        self.alphabet_size = alphabet_size
        self.n_estimators_redundancy = n_estimators_redundancy
        self.random_state = random_state

    def fit(self, X, y):
        X = _table(X)
        base = self.alphabet_size
        if isinstance(base, str) and base == "auto":
            base = getattr(self.estimator, "class_capacity", None) or 10
        for name, minimum in (
            ("alphabet_size", 2),
            ("n_estimators_redundancy", 1),
            ("random_state", 0),
        ):
            value = base if name == "alphabet_size" else getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if (
            isinstance(X, pd.DataFrame)
            and isinstance(y, pd.Series)
            and not X.index.equals(y.index)
        ):
            raise ValueError("Target index must match X in order.")
        original = np.asarray(y, dtype=object)
        if original.shape != (len(X),) or pd.isna(original).any():
            raise ValueError("Provide one non-missing label per row.")
        # Do not silently merge labels such as integer 1 and string "1".
        y = np.asarray(y)
        if not np.array_equal(original, y.astype(object)):
            raise ValueError("Label coercion would change class identities.")
        check_classification_targets(y)
        classes, indices = np.unique(y, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("At least two classes are required.")
        codes = _codes(
            len(classes),
            int(base),
            self.n_estimators_redundancy,
            self.random_state,
        )
        members = []
        for row in codes:
            member = clone(self.estimator).fit(X, row[indices])
            checked = FittedClassifierEnsemble([member])
            symbols = pd.Index(checked.classes_)
            if not symbols.sort_values().equals(pd.Index(np.unique(row))):
                raise ValueError("Fitted classes must match the code symbols.")
            members.append(checked)
        self.classes_ = classes
        self.alphabet_size_ = int(base)
        self.codebook_ = codes
        self.estimators_ = members
        self.n_features_in_ = X.shape[1]
        self._columns = X.columns.copy() if isinstance(X, pd.DataFrame) else None
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "codebook_")
        X = _table(X)
        columns = X.columns if isinstance(X, pd.DataFrame) else None
        if X.shape[1] != self.n_features_in_ or (
            self._columns is not None and not self._columns.equals(columns)
        ):
            raise ValueError("Query features must match fitted columns in order.")
        total = np.zeros((len(X), len(self.classes_)))
        for member, row in zip(self.estimators_, self.codebook_, strict=True):
            order = pd.Index(member.classes_).get_indexer(row)
            if (order < 0).any():
                raise ValueError("Unknown code symbol.")
            p = member.predict_proba(X)[:, order]
            if len(self.codebook_) == 1:
                return p
            total += np.log(np.maximum(p, np.finfo(float).tiny))
        return softmax(total / len(self.codebook_), axis=1)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
