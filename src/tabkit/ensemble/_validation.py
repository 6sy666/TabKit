"""Shared checks for prediction arrays and normalized ensemble weights."""

# Copyright 2026 Hachure-AI
# SPDX-License-Identifier: Apache-2.0
# Extracted from the fitted ensembles adapted from Lattice.
# License and attribution: ../models/lattice/LICENSE and NOTICE.

import numpy as np
import pandas as pd


def _estimator_kind(model):
    # Older scikit-learn estimators advertise their task via _estimator_type.
    tags = getattr(model, "__sklearn_tags__", None)
    return tags().estimator_type if tags else getattr(model, "_estimator_type", None)


def _probability_order(columns, classes):
    if not columns.is_unique or len(columns) != len(classes):
        raise ValueError("Expected one probability column per class.")
    # Use exact labels. IntervalIndex.get_indexer also matches interior points.
    positions = {label: i for i, label in enumerate(columns)}
    try:
        return [positions[label] for label in classes]
    except KeyError as error:
        raise ValueError("Probability columns must match classes.") from error


def _numbers(values, name):
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
        raise ValueError(f"{name} must contain finite real numbers.")
    if (
        raw.dtype.kind == "f"
        and raw.dtype.itemsize > 8
        and np.any(np.abs(raw) > np.finfo(np.float64).max)
    ):
        raise ValueError(f"{name} must fit in float64.")
    return raw


def _check_rows(X, values):
    if (
        isinstance(getattr(X, "index", None), pd.Index)
        and isinstance(values, (pd.Series, pd.DataFrame))
        and not values.index.equals(X.index)
    ):
        raise ValueError("Prediction index must match the query index in order.")


def _normalize_weights(weights, size):
    if weights is None:
        weights = np.ones(size)
    raw = _numbers(weights, "Weights")
    w = raw.astype(np.float64)
    if w.shape != (size,) or np.any(raw < 0) or not np.any(w > 0):
        raise ValueError("Supply one nonnegative weight per component with a positive total.")
    # Avoid overflow when several weights are near the largest float.
    w /= w.max()
    w /= w.sum()
    if np.any((raw > 0) & (w == 0)):
        raise ValueError("A positive weight underflowed during normalization.")
    return w
