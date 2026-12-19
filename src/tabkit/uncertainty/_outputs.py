"""Shared alignment for diagnostics and distillation from stored predictions."""

import numpy as np
import pandas as pd

from ..ensemble.oof import OOFResult
from ..task import class_probabilities
from ._validation import label_vector, targets


def _index(*values):
    indexes = []
    for value in values:
        if isinstance(value, OOFResult):
            if value.index is not None:
                indexes.append(value.index)
            parts = (value.predictions, value.fold_ids)
        else:
            parts = (value,)
        indexes.extend(
            part.index for part in parts if isinstance(part, (pd.Series, pd.DataFrame))
        )
    if not indexes:
        return None
    if any(not i.equals(indexes[0]) for i in indexes[1:]):
        raise ValueError("Input, target and prediction indices must match in order.")
    return indexes[0]


def _outputs(y, predictions, classes):
    """Return labels, outputs, class order and integer label IDs for one task."""
    if isinstance(predictions, OOFResult):
        if classes is not None:
            raise ValueError("OOFResult already specifies its classes.")
        folds = np.asarray(predictions.fold_ids)
        if (
            folds.shape != (len(y),)
            or folds.dtype.kind not in "iu"
            or (folds < 0).any()
            or (predictions.index is not None and len(predictions.index) != len(y))
        ):
            raise ValueError("OOF predictions must cover every row.")
        if not folds.size or (folds == folds[0]).all():
            raise ValueError("Complete OOF predictions require at least two folds.")
        classes = predictions.classes
        predictions = predictions.predictions
    if classes is None and isinstance(predictions, pd.DataFrame):
        classes = predictions.columns
    if classes is None:
        if np.ndim(predictions) == 2:
            raise ValueError("Specify classes in probability column order.")
        actual = targets(y)
        points = targets(predictions, "Point predictions")
        if len(actual) != len(points):
            raise ValueError("Expected one prediction per row.")
        return actual, points, None, None

    labels = label_vector(classes, "Classes")
    actual = label_vector(y, "Targets")
    if isinstance(predictions, pd.DataFrame):
        columns = predictions.columns
        if not columns.is_unique or len(labels) != len(columns):
            raise ValueError("Expected one probability column per class.")
        # Use exact labels. IntervalIndex.get_indexer also matches interior points.
        positions = {label: i for i, label in enumerate(columns)}
        try:
            order = [positions[label] for label in labels]
        except KeyError as error:
            raise ValueError("Probability columns must match classes.") from error
        predictions = predictions.iloc[:, order]
    lookup = {label: j for j, label in enumerate(labels)}
    if len(labels) < 2 or len(lookup) != len(labels):
        raise ValueError("Provide at least two distinct classes.")
    try:
        ids = np.array([lookup[label] for label in actual])
    except KeyError as error:
        raise ValueError("Every target must belong to classes.") from error
    p = class_probabilities(predictions, len(labels), rows=len(actual))
    return actual, p / p.sum(axis=1, keepdims=True), labels, ids


def _absolute_errors(actual, points):
    with np.errstate(over="ignore"):
        errors = np.abs(actual - points)
    if not np.isfinite(errors).all():
        raise ValueError("Absolute errors must fit in float64.")
    return errors
