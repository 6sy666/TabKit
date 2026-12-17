#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
# SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit from https://github.com/PriorLabs/tabpfn-extensions
# See THIRD_PARTY_LICENSES.md#prediction-extensions for the revision and modifications.
"""Optional Shapley value and interaction explanations."""

from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.base import clone

from ..ensemble import FittedClassifierEnsemble, FittedRegressorEnsemble


def get_shapiq_explainer(
    model,
    data,
    *,
    index="SV",
    max_order=1,
    imputer="baseline",
    class_index=None,
    labels=None,
    random_state=0,
):
    """Build a shapiq explainer for one class probability or regression output.

    Use baseline or marginal imputation, explicit infinity masking for models
    that support it, or refit a clone on subsets with imputer="refit".
    """
    import shapiq
    from shapiq.imputer import BaselineImputer, TabPFNImputer

    values = np.asarray(data)
    if (
        values.ndim != 2
        or not all(values.shape)
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
    ):
        raise ValueError("Provide a finite numerical background table.")
    columns = data.columns if isinstance(data, pd.DataFrame) else None
    if columns is not None and not columns.is_unique:
        raise ValueError("Feature names must be unique.")
    if callable(getattr(model, "predict_proba", None)):
        fitted = FittedClassifierEnsemble([model])
        if class_index is None:
            if len(fitted.classes_) != 2:
                raise ValueError("Select a class_index for multiclass predictions.")
            class_index = 1
        if (
            isinstance(class_index, bool)
            or not isinstance(class_index, Integral)
            or not 0 <= class_index < len(fitted.classes_)
        ):
            raise ValueError("Invalid class_index.")
    else:
        if class_index is not None:
            raise ValueError("class_index requires a classifier.")
        fitted = FittedRegressorEnsemble([model])

    def predict(rows):
        X = pd.DataFrame(rows, columns=columns) if columns is not None else rows
        if class_index is None:
            return fitted.predict(X)
        return fitted.predict_proba(X)[:, class_index]

    if imputer == "refit":
        if np.shape(labels) != (len(values),) or (
            columns is not None
            and isinstance(labels, pd.Series)
            and not labels.index.equals(data.index)
        ):
            raise ValueError("Refitting requires aligned labels for all training rows.")
        if class_index is not None:
            classes = pd.Index(fitted.classes_)
            if not np.array_equal(
                np.asarray(labels, dtype=object), np.asarray(labels).astype(object)
            ) or not classes.sort_values().equals(pd.Index(np.unique(labels))):
                raise ValueError("Refit labels must match the fitted class order.")

        def refitted_prediction(estimator, rows):
            if class_index is None:
                return estimator.predict(rows)
            # A clone may expose its probability columns in a different order.
            subset = FittedClassifierEnsemble([estimator])
            order = pd.Index(subset.classes_).get_indexer(classes)
            if len(order) != len(subset.classes_) or (order < 0).any():
                raise ValueError("Refitted classifier changed the class set.")
            return subset.predict_proba(rows)[:, order[class_index]]

        imputer = TabPFNImputer(
            model=clone(model),
            x_train=values,
            y_train=np.asarray(labels),
            empty_prediction=float(predict(values).mean()),
            predict_function=refitted_prediction,
        )
    elif imputer == "infinity":
        imputer = BaselineImputer(predict, np.full((1, values.shape[1]), np.inf))
    elif imputer not in ("baseline", "marginal"):
        raise ValueError("Unknown imputer.")
    explainer = shapiq.TabularExplainer(
        model=predict,
        data=values,
        imputer=imputer,
        index=index,
        max_order=max_order,
        random_state=random_state,
    )
    explainer._table_columns = columns
    return explainer


def shapiq_to_shap_explanation(explainer, X, *, budget, feature_names=None):
    """Convert first-order explanations while preserving per-row baselines."""
    import shap

    # Discarding pairwise contributions would break local accuracy.
    if (
        getattr(explainer, "max_order", 1) != 1
        or getattr(explainer, "index", "SV") != "SV"
    ):
        raise ValueError("The SHAP bridge requires first-order SV explanations.")
    values = np.asarray(X)
    if (
        values.ndim != 2
        or not all(values.shape)
        or isinstance(budget, bool)
        or not isinstance(budget, Integral)
        or budget < 1
    ):
        raise ValueError("Provide a nonempty table and a positive integer budget.")
    columns = getattr(explainer, "_table_columns", None)
    if (
        columns is not None
        and isinstance(X, pd.DataFrame)
        and not X.columns.equals(columns)
    ):
        raise ValueError("Query columns must match the background in order.")
    if feature_names is None and isinstance(X, pd.DataFrame):
        feature_names = list(X.columns)
    if feature_names is not None and len(feature_names) != values.shape[1]:
        raise ValueError("Provide one feature name per column.")
    results = [explainer.explain(x=row, budget=budget) for row in values]
    scores = np.stack([r.get_n_order_values(1) for r in results])
    baselines = np.asarray([r.baseline_value for r in results])
    if (
        scores.shape != values.shape
        or not np.isfinite(scores).all()
        or not np.isfinite(baselines).all()
    ):
        raise ValueError("Invalid Shapley values or baselines.")
    return shap.Explanation(
        values=scores, base_values=baselines, data=values, feature_names=feature_names
    )
