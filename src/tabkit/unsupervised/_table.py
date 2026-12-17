#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
# SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit from https://github.com/PriorLabs/tabpfn-extensions
# See THIRD_PARTY_LICENSES.md#prediction-extensions for the revision and modifications.
"""Validate, encode and restore mixed tables without changing observed values."""

import numpy as np
import pandas as pd


def _frame(X):
    if not isinstance(X, pd.DataFrame):
        if np.ndim(X) != 2:
            raise ValueError("Expected a two-dimensional table.")
        frame = pd.DataFrame(X)
        if isinstance(X, (list, tuple)):
            # A missing cell can make pandas infer float64 and round integer IDs.
            raw_table = np.asarray(X, dtype=object)
            for j, dtype in enumerate(frame.dtypes):
                if pd.api.types.is_float_dtype(dtype):
                    raw = raw_table[:, j]
                    if any(
                        isinstance(v, (int, np.integer)) and abs(int(v)) > 2**53
                        for v in raw
                    ):
                        frame.isetitem(j, raw)
        X = frame
    if X.empty or not X.columns.is_unique:
        raise ValueError("Expected nonempty rows and unique feature columns.")
    return X


def _encode(frame, categories):
    data = np.empty(frame.shape)
    for j, (_, series) in enumerate(frame.items()):
        if j in categories:
            codes = categories[j].get_indexer(series)
            if ((codes < 0) & series.notna().to_numpy()).any():
                raise ValueError(f"Unknown category in column {j}.")
            data[:, j] = np.where(codes < 0, np.nan, codes)
        else:
            if pd.api.types.is_complex_dtype(series):
                raise ValueError("Expected real features.")
            data[:, j] = pd.to_numeric(series, errors="raise").to_numpy(
                dtype=float, na_value=np.nan
            )
            if (np.isnan(data[:, j]) & series.notna().to_numpy()).any():
                raise ValueError(f"Invalid numeric value in column {j}.")
    if np.isinf(data).any():
        raise ValueError("Infinite values are not supported.")
    return data


def _categories(frame, cats):
    categories = {}
    for j, (_, s) in enumerate(frame.items()):
        # Mixed NumPy tables often give every column object dtype.
        numeric_object = pd.api.types.is_object_dtype(s) and pd.api.types.infer_dtype(
            s, skipna=True
        ) in (
            "integer",
            "floating",
            "mixed-integer-float",
        )
        if (
            j in cats
            or (not pd.api.types.is_numeric_dtype(s) and not numeric_object)
            or pd.api.types.is_bool_dtype(s)
        ):
            categories[j] = pd.Index(s.dropna().unique())
    return categories


def _restore(data, index, *, columns, categories, frame_output, original=None):
    frame = pd.DataFrame(data, index=index, columns=columns)
    for j, levels in categories.items():
        frame.isetitem(j, levels.take(data[:, j].astype(int)).array)
    if original is not None:
        # Only overwrite missing cells. A float64 round trip can otherwise
        # change observed integers above 2**53, even in complete columns.
        for j, (_, series) in enumerate(original.items()):
            missing = series.isna().to_numpy()
            if not missing.any():
                frame.isetitem(j, series.copy())
            elif j not in categories:
                observed = series.to_numpy(dtype=object, copy=True)
                if not np.array_equal(
                    observed[~missing], data[~missing, j].astype(object)
                ):
                    observed[missing] = data[missing, j]
                    frame.isetitem(j, observed)
    if frame_output:
        return frame
    if original is not None and all(
        pd.api.types.is_object_dtype(dtype) for dtype in original.dtypes
    ):
        return frame.to_numpy(dtype=object)
    result = frame.to_numpy()
    if result.dtype.kind == "f":
        # Stacking integer IDs with floating features can round the IDs again.
        for j, (_, series) in enumerate(frame.items()):
            if pd.api.types.is_integer_dtype(series) and not np.array_equal(
                series.to_numpy(dtype=object), result[:, j].astype(object)
            ):
                return frame.to_numpy(dtype=object)
    return result
