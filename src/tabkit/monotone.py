"""Monotone point predictions and binary probabilities for tabular estimators."""

# Inspired by the reference-row construction in TabPFN Extensions. TabKit
# projects grid scores by isotonic regression and interpolates linearly.
# See docs/extensions/monotone.md#references for the upstream revision.

from collections.abc import Mapping
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.base import ClassifierMixin, RegressorMixin
from sklearn.isotonic import isotonic_regression
from sklearn.utils.validation import check_is_fitted

from .ensemble._validation import _check_rows, _estimator_kind, _numbers
from .ensemble.fitted import FittedClassifierEnsemble, FittedRegressorEnsemble
from .ensemble.oof import _class_order, _CrossFitted, _fit, _ordered_probabilities, _targets
from .selection import _check_support, _support_categories
from .task import TabSchema


def _directions(constraints, schema):
    columns = pd.Index(schema.columns)
    if isinstance(constraints, Mapping):
        entries = constraints.items()
    else:
        values = np.asarray(constraints, dtype=object)
        if values.shape != (len(columns),):
            raise ValueError("Provide one monotone constraint per feature.")
        entries = enumerate(values)

    directions = {}
    for key, sign in entries:
        if isinstance(key, str) and key in columns:
            pos = columns.get_loc(key)
        elif isinstance(key, Integral) and not isinstance(key, bool) and 0 <= key < len(columns):
            pos = int(key)
        else:
            raise ValueError(f"Unknown feature in monotone constraints: {key!r}")
        if pos in directions:
            raise ValueError("Duplicate monotone constraint for one feature.")
        if isinstance(sign, bool) or not isinstance(sign, Integral) or sign not in (-1, 0, 1):
            raise ValueError("Monotone constraints must be integers -1, 0 or 1.")
        if sign and columns[pos] in schema.categorical:
            raise ValueError("Only numeric features can have monotone constraints.")
        directions[pos] = int(sign)
    active = {i: s for i, s in sorted(directions.items()) if s}
    if not active:
        raise ValueError("Specify at least one nonzero monotone constraint.")
    return active


def _values(frame, pos):
    column = frame.iloc[:, pos]
    if pd.api.types.is_bool_dtype(column.dtype):
        raise ValueError("Expected a numeric constrained feature.")
    try:
        values = column.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ValueError("Expected a numeric constrained feature.") from error
    return _numbers(values, "Constrained features")


def _table(frame, schema):
    return frame if schema.named else frame.to_numpy()


def _interpolate(grid, curves, codes, values):
    """Interpolate each row on its own curve and hold the endpoints constant."""
    left = np.searchsorted(grid, values).clip(1, len(grid) - 1) - 1
    x = values.clip(grid[0], grid[-1])
    fraction = (x - grid[left]) / (grid[left + 1] - grid[left])
    low = curves[codes, left]
    high = curves[codes, left + 1]
    # Clamp rounding at shared knots so a segment cannot overshoot the next.
    y = low + fraction * (high - low)
    return np.clip(y, np.minimum(low, high), np.maximum(low, high))


class _Monotone(_CrossFitted):
    def __init__(self, estimator, monotone_constraints, *, grid_size=9, batch_size=128):
        self.estimator = estimator
        self.monotone_constraints = monotone_constraints
        self.grid_size = grid_size
        self.batch_size = batch_size

    def fit(self, X, y, *, categorical_columns=None, groups=None):
        """Clone the estimator and learn the reference grids on training rows."""
        self._reset()
        _check_support(X, y)
        if type(self.grid_size) is not int or self.grid_size < 2:
            raise ValueError("grid_size must be an integer of at least two.")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        classification = isinstance(self, ClassifierMixin)
        kind = "classifier" if classification else "regressor"
        method = "predict_proba" if classification else "predict"
        if _estimator_kind(self.estimator) not in (None, kind) or not callable(
            getattr(self.estimator, method, None)
        ):
            raise TypeError(f"Expected a {kind} with {method}.")
        schema, frame = TabSchema.fit(X, categorical_columns)
        directions = _directions(self.monotone_constraints, schema)
        targets = _targets(X, y, classification)
        if groups is not None:
            _check_rows(X, groups)
            _check_rows(y, groups)
            if np.shape(groups) != (len(X),) or np.any(pd.isna(groups)):
                raise ValueError("Provide one non-missing group per training row.")
        if classification:
            classes = np.unique(targets)
            if len(classes) != 2:
                raise ValueError("MonotoneClassifier requires binary labels.")

        grids = {}
        for pos in directions:
            values = _values(frame, pos)
            if not np.isfinite(float(values.max()) - float(values.min())):
                raise ValueError("Constrained feature range is too large. Rescale it.")
            grid = np.unique(np.quantile(values, np.linspace(0, 1, self.grid_size)))
            if len(grid) < 2:
                raise ValueError("A constrained feature must vary in the training data.")
            grids[pos] = grid

        support = _table(_support_categories(frame), schema)
        model = _fit(self.estimator, support, targets, categorical_columns, groups)
        if classification:
            fitted = FittedClassifierEnsemble([model])
            self.class_order_ = _class_order(fitted, classes)
            self.classes_ = classes
        else:
            fitted = FittedRegressorEnsemble([model])
        self.schema_ = schema
        self.directions_ = directions
        self.grids_ = grids
        self.n_features_in_ = len(schema.columns)
        self.fitted_ = fitted
        self.estimator_ = model
        return self

    def _curves(self, reference):
        # Every probe keeps all other constrained features at fixed anchors.
        # The first column in the score matrix is the shared reference score.
        probes = [reference]
        for pos, grid in self.grids_.items():
            for value in np.delete(grid, len(grid) // 2):
                probe = reference.copy(deep=False)
                probe[reference.columns[pos]] = value
                probes.append(probe)
        table = _table(pd.concat(probes, ignore_index=True), self.schema_)
        if isinstance(self, ClassifierMixin):
            p = _ordered_probabilities(self.fitted_, table, self.classes_, self.class_order_)
            scores = logit(np.clip(p[:, 1], 1e-12, 1 - 1e-12))
        else:
            scores = self.fitted_.predict(table)
        return scores.reshape(len(probes), len(reference)).T

    def _predict(self, X):
        check_is_fitted(self, "estimator_")
        frame = self.schema_.align(X)
        if not len(frame):
            raise ValueError("Provide at least one query row.")
        values = {i: _values(frame, i) for i in self.grids_}
        reference = frame.copy(deep=False)
        for pos, grid in self.grids_.items():
            reference[frame.columns[pos]] = grid[len(grid) // 2]

        # Reuse one set of curves for identical free coordinates, including
        # sweeps of a constrained feature across multiple query batches.
        codes, _ = pd.factorize(pd.MultiIndex.from_frame(reference))
        rows = np.unique(codes, return_index=True)[1]
        reference = reference.iloc[rows]
        scores = np.concatenate(
            [
                self._curves(reference.iloc[start:start + self.batch_size])
                for start in range(0, len(reference), self.batch_size)
            ]
        )
        result = scores[codes, 0].copy()
        offset = 1
        for pos, grid in self.grids_.items():
            anchor = len(grid) // 2
            block = scores[:, offset:offset + len(grid) - 1]
            block = np.insert(block, anchor, scores[:, 0], axis=1)
            increasing = self.directions_[pos] > 0
            curves = np.stack(
                [isotonic_regression(row, increasing=increasing) for row in block]
            )
            prediction = _interpolate(grid, curves, codes, values[pos])
            if len(self.grids_) == 1:
                return _numbers(prediction, "Monotone predictions")
            # Add only the change from the reference. Each term depends on
            # one constrained coordinate and the free features.
            result += prediction - curves[codes, anchor]
            offset += len(grid) - 1
        return _numbers(result, "Monotone predictions")


class MonotoneClassifier(ClassifierMixin, _Monotone):
    """Constrain the probability of classes_[1] along numeric features.

    Pass a mapping from names or positions to +1 (increasing) or -1
    (decreasing), or a vector with zeros for unconstrained columns.
    The base classifier must make deterministic, row-independent predictions.
    """

    def predict_proba(self, X):
        positive = expit(self._predict(X))
        return np.column_stack((1 - positive, positive))

    def predict(self, X):
        prob = self.predict_proba(X)
        return self.classes_[prob.argmax(axis=1)]


class MonotoneRegressor(RegressorMixin, _Monotone):
    """Constrain point predictions along numeric features.

    Pass a mapping from names or positions to +1 (increasing) or -1
    (decreasing), or a vector with zeros for unconstrained columns.
    The base regressor must make deterministic, row-independent predictions.
    """

    def predict(self, X):
        return self._predict(X)
