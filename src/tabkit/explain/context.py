"""Explain changes in a query batch when one support row is removed."""

# Inspired by TFM Toolkit's context_effects.
# See docs/extensions/context-tools.md#references for the source revision.

from copy import deepcopy

import numpy as np
import pandas as pd

from ..ensemble._validation import _check_rows, _estimator_kind, _numbers
from ..ensemble.oof import _class_order, _fit, _rows, _targets
from ..selection import _check_support, _positions, _support_categories
from ..task import class_probabilities


def _score(model, query, classes, column):
    X = deepcopy(query)
    if classes is None:
        result = model.predict(X)
        _check_rows(query, result)
        values = _numbers(result, "Predictions")
        if values.shape != (len(query),):
            raise ValueError("Expected one regression prediction per query.")
        return values.astype(float)
    order = _class_order(model, classes)
    if len(model.classes_) != len(classes):
        raise ValueError("Expected one distinct label per probability column.")
    result = model.predict_proba(X)
    _check_rows(query, result)
    if not np.array_equal(np.asarray(model.classes_)[order], classes):
        raise ValueError("The fitted class order changed during prediction.")
    if isinstance(result, pd.DataFrame) and not np.array_equal(
        result.columns, model.classes_
    ):
        raise ValueError("Probability columns must follow classes_.")
    probabilities = class_probabilities(result, len(classes), rows=len(query))
    return probabilities[:, order[column]].copy()


def context_influence(
    estimator,
    X,
    y,
    X_query,
    *,
    positions=None,
    class_label=None,
    task=None,
    categorical_columns=None,
):
    """Refit fresh clones on a fixed support and omit each requested row in turn.

    Report the change (reduced minus full) in one class probability or regression
    prediction. Positions refer to X and X_query in input order. The second sorted
    class is the binary default. A removal that loses a class has no valid score.
    """
    inferred = {"classifier": "classification", "regressor": "regression"}.get(
        _estimator_kind(estimator)
    )
    if task is None:
        task = inferred
    if task not in ("classification", "regression"):
        raise ValueError("Specify task='classification' or 'regression'.")
    if inferred is not None and task != inferred:
        raise ValueError("The requested task does not match the estimator.")
    method = "predict_proba" if task == "classification" else "predict"
    if not callable(getattr(estimator, method, None)):
        raise TypeError(f"Context influence requires {method}.")
    if len(X) < 2 or not len(X_query):
        raise ValueError("Provide at least two support rows and one query.")
    if any(
        key.split("__")[-1] == "context_selector" and value is not None
        for key, value in estimator.get_params().items()
    ):
        raise ValueError("Pass the selected support directly without a context_selector.")
    classification = task == "classification"
    _check_support(X, y)
    labels = _targets(X, y, classification)
    classes = column = None
    if classification:
        classes, ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
        if class_label is None and len(classes) == 2:
            class_label = classes[1]
        lookup = {label: i for i, label in enumerate(classes)}
        if class_label not in lookup:
            raise ValueError("Specify a class_label present in the support.")
        column = lookup[class_label]
    elif class_label is not None:
        raise ValueError("class_label requires classification.")

    rows = np.arange(len(X))
    selected = rows if positions is None else _positions(positions, len(X))

    def score(train):
        support = _support_categories(_rows(X, train))
        targets = labels[train]
        if isinstance(y, pd.Series):
            targets = pd.Series(targets, index=y.index[train], name=y.name)
        model = _fit(estimator, support, targets, deepcopy(categorical_columns), None)
        used = getattr(model, "context_indices_", None)
        if used is not None and not np.array_equal(used, np.arange(len(train))):
            raise ValueError("The estimator changed the supplied support.")
        return _score(model, X_query, classes, column)

    baseline = score(rows)
    missing = np.zeros(len(selected), dtype=bool)
    if classification:
        missing = counts[ids.ravel()[selected]] == 1
    reduced = np.full((len(selected), len(X_query)), np.nan)
    for i in np.flatnonzero(~missing):
        reduced[i] = score(rows[rows != selected[i]])
    with np.errstate(over="raise"):
        change = reduced - baseline
    return pd.DataFrame(
        dict(
            context_position=np.repeat(selected, len(X_query)),
            query_position=np.tile(np.arange(len(X_query)), len(selected)),
            baseline=np.tile(baseline, len(selected)),
            prediction=reduced.ravel(),
            change=change.ravel(),
            missing_class=np.repeat(missing, len(X_query)),
        )
    )
