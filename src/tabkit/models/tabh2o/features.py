# Copyright 2026 H2O.ai, Inc.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from tabicl v2.1.1 (BSD-3-Clause); modified by H2O.ai.

import itertools
import math
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer

from ...preprocessing.sklearn import TransformToNumerical
from ...table_tensor import TableTensor

NORM_METHODS = ("none", "power")
OUTLIER_THRESHOLD = 4.0
MAX_LATIN_FEATURES = 4000
CATEGORICAL_DTYPES = ["string", "object", "category", "bool"]


@dataclass(frozen=True)
class Member:
    """One ensemble member: a normalization, a feature order with per-feature
    sign flips, and whether its labels are reversed."""

    norm: str
    order: list[int]
    signs: np.ndarray
    flipped: bool


def column_kinds(X: pd.DataFrame | TableTensor) -> dict:
    """Each column's kind: "categorical", "numeric" or None (unsupported)."""
    if isinstance(X, TableTensor):
        mapping = {"categorical": "categorical", "numerical": "numeric"}
        return {c: mapping.get(kind) for c, kind in X.types.items()}
    categorical = set(X.select_dtypes(include=CATEGORICAL_DTYPES).columns)
    numeric = set(
        X.select_dtypes(include="number", exclude=["complex", "timedelta"]).columns
    )
    return {
        c: "categorical" if c in categorical else "numeric" if c in numeric else None
        for c in X.columns
    }


def encode(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple[np.ndarray, ...]:
    """Ordinal-code categorical columns (unseen and missing as -1) and
    mean-impute numeric ones; categorical columns come first."""
    encoder = fit_encoder(X_train)
    return encoder.transform(_nan_for_na(X_train)), encoder.transform(_nan_for_na(X_test))


def fit_encoder(X_train):
    # TabH2O uses categorical-first ordinal codes, then mean imputation with
    # empty numerical columns dropped. Resolve kinds before touching nulls.
    indices = [i for i, kind in enumerate(column_kinds(X_train).values()) if kind == "categorical"]
    return TransformToNumerical(
        categorical_indices=indices, keep_empty_features=False
    ).fit(_nan_for_na(X_train))


def _nan_for_na(X):
    """Replace pandas NA in categorical columns before sklearn sees the data."""
    if isinstance(X, TableTensor):
        return X
    labels = X.select_dtypes(include=CATEGORICAL_DTYPES).columns
    if labels.empty:
        return X
    X = X.copy()
    for column in labels:
        values = X[column].astype(object)
        na = pd.isna(values.to_numpy())
        na[na] = [v is pd.NA for v in values.to_numpy()[na]]
        X[column] = values.mask(na, np.nan)
    return X


def informative(X_train: np.ndarray) -> np.ndarray:
    """Columns with more than one distinct training value; all columns for a
    single training row."""
    if len(X_train) <= 1:
        return np.ones(X_train.shape[1], dtype=bool)
    return (X_train != X_train[0]).any(axis=0)


def normalize(
    X_train: np.ndarray, X_test: np.ndarray, method: str
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize (clipped to +-100), optionally Yeo-Johnson transform, then
    softly clip outliers; every statistic comes from the training rows."""
    view = NormalizedView(X_train, method)
    return view.train, view.transform(X_test)


class NormalizedView:
    def __init__(self, train, method):
        self.mean, self.scale = train.mean(axis=0), train.std(axis=0) + 1e-6
        train = np.clip((train - self.mean) / self.scale, -100, 100)
        self.power = None
        if method == "power":
            self.domain = (train.min(axis=0), train.max(axis=0))
            self.power = PowerTransformer(method="yeo-johnson", standardize=True).set_output(
                transform="default"
            )
            train = self.power.fit_transform(train)
        self.bounds = _outlier_bounds(train)
        self.train = _soft_clip(train, *self.bounds)

    def transform(self, values):
        values = np.clip((values - self.mean) / self.scale, -100, 100)
        if self.power is not None:
            try:
                values = self.power.transform(values)
            except ValueError:
                values = self.power.transform(np.clip(values, *self.domain))
        return _soft_clip(values, *self.bounds)


def _outlier_bounds(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean +- OUTLIER_THRESHOLD standard deviations, re-estimated without
    the values outside the first such bounds."""
    ddof = 1 if len(X) > 1 else 0

    def bounds(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.nanmean(X, axis=0)
        std = np.maximum(np.nanstd(X, axis=0, ddof=ddof), 1e-6)
        return mean - OUTLIER_THRESHOLD * std, mean + OUTLIER_THRESHOLD * std

    low, high = bounds(X)
    return bounds(np.where((X < low) | (X > high), np.nan, X))


def _soft_clip(X: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    X = np.maximum(-np.log1p(np.abs(X)) + low, X)
    return np.minimum(np.log1p(np.abs(X)) + high, X)


def ensemble(n_features: int, n_estimators: int, seed: int, methods=NORM_METHODS) -> list[Member]:
    """The members, cycling the normalizations over shared feature orders;
    every second member has reversed labels."""
    orders = feature_orders(n_features, n_estimators, seed, method_count=len(methods))
    plan = list(itertools.product(orders, methods))[:n_estimators]
    signs = np.random.RandomState(seed).choice([-1.0, 1.0], (len(plan), n_features))
    return [
        Member(norm, order, sign.astype(np.float32), index % 2 == 1)
        for index, ((order, norm), sign) in enumerate(zip(plan, signs))
    ]


def feature_orders(
    n_features: int, n_estimators: int, seed: int, *, method_count=len(NORM_METHODS)
) -> list[list[int]]:
    """The distinct feature orders the members use, in member order: columns
    of a random Latin square over the features, or random permutations above
    MAX_LATIN_FEATURES features."""
    if n_estimators == 1:
        return [list(range(n_features))]
    rng = random.Random(seed)
    needed = math.ceil(n_estimators / method_count)
    if n_features > MAX_LATIN_FEATURES:
        orders = [
            rng.sample(range(n_features), n_features) for _ in range(n_estimators)
        ]
        random.Random(seed).shuffle(orders)
        return orders[:needed]
    column = _latin_square_columns(n_features, rng)
    picked = list(range(n_features))
    random.Random(seed).shuffle(picked)
    return [column(index) for index in picked[:needed]]


def _latin_square_columns(n: int, rng: random.Random):
    """Columns of a random n x n Latin square, built without materializing it.

    The square takes ``n - 1`` symbols ``s_n, ..., s_2`` drawn in turn from
    the remaining ones, plus the last one ``r``. Row 0 is ``s_n .. s_2, r``;
    row ``i > 0`` is ``s_i .. s_2, r, s_n .. s_(i+2), s_(i+1)``. The rows and
    then the columns are shuffled. Returns a function of the column index.
    """
    symbols, drawn = list(range(n)), []
    while len(symbols) > 1:
        symbol = rng.choice(symbols)
        symbols.remove(symbol)
        drawn.append(symbol)
    last = symbols[0]
    rows, columns = list(range(n)), list(range(n))
    rng.shuffle(rows)
    rng.shuffle(columns)

    def s(k: int) -> int:
        return drawn[n - k]

    def entry(i: int, c: int) -> int:
        if i == 0:
            return s(n - c) if c < n - 1 else last
        if c < i - 1:
            return s(i - c)
        if c == i - 1:
            return last
        return s(n - c + i) if c < n - 1 else s(i + 1)

    return lambda index: [entry(i, columns[index]) for i in rows]
