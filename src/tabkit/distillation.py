"""Train a standalone student from held-out teacher predictions."""

# Inspired by TabTune's cross-fitted teachers and AutoGluon's soft targets.
# See docs/extensions/prediction-tools.md#references for the source revisions.

from copy import deepcopy
from numbers import Integral, Real

import numpy as np
import pandas as pd
from sklearn.utils.validation import has_fit_parameter

from .ensemble.oof import _fresh_clone, _rows, _targets
from .uncertainty._outputs import _index, _outputs


def distill(
    student,
    X,
    y,
    teacher_predictions,
    *,
    classes=None,
    alpha=0.5,
    max_expanded_rows=1_000_000,
):
    """Fit and return a fresh student using a fraction alpha of teacher supervision.

    Pass an OOFResult or aligned independent teacher predictions. Classification
    students must accept sample_weight. Each nonzero target probability becomes
    a weighted example. For regression, fit the blended point targets directly.
    The caller supplies student-ready features and controls preprocessing.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, Real) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be a finite teacher fraction in [0, 1].")
    if (
        isinstance(max_expanded_rows, bool)
        or not isinstance(max_expanded_rows, Integral)
        or max_expanded_rows < 1
    ):
        raise ValueError("max_expanded_rows must be a positive integer.")
    _index(X, y, teacher_predictions)
    actual, values, labels, ids = _outputs(y, teacher_predictions, classes)
    if len(X) != len(actual):
        raise ValueError("Expected one target and teacher output per input row.")
    model = _fresh_clone(student)
    # Older scikit-learn estimators advertise their task via _estimator_type.
    tags = getattr(model, "__sklearn_tags__", None)
    kind = tags().estimator_type if tags else getattr(model, "_estimator_type", None)
    alpha = float(alpha)
    if labels is None:
        if kind not in (None, "regressor") or not callable(
            getattr(model, "predict", None)
        ):
            raise TypeError("Point predictions require a regression student.")
        blended = (1 - alpha) * actual + alpha * values
        if not np.isfinite(blended).all():
            raise ValueError("Blended regression targets must be finite.")
        # Some estimators center their training data in place (copy_X=False).
        return model.fit(deepcopy(X), blended)

    if kind not in (None, "classifier") or not has_fit_parameter(
        model, "sample_weight"
    ):
        raise TypeError("A classification student must accept sample_weight in fit.")
    if len(np.unique(ids)) != len(labels):
        raise ValueError("Training labels must cover all teacher classes.")
    _targets(X, y, True)
    # The normalized output is private. A row's weights sum to one even when
    # classes have zero mass. Linear losses in the weights match soft targets.
    values *= alpha
    values[np.arange(len(ids)), ids] += 1 - alpha
    if (values.sum(axis=0) == 0).any():
        raise ValueError("Every class must have positive training weight.")
    if np.count_nonzero(values) > max_expanded_rows:
        raise ValueError(
            "Soft targets exceed max_expanded_rows. Use a smaller table or raise the limit."
        )
    rows, columns = np.nonzero(values)
    targets = pd.Series(labels[columns]).infer_objects().to_numpy()
    model.fit(_rows(X, rows), targets, sample_weight=values[rows, columns])
    fitted = getattr(model, "classes_", None)
    if fitted is None or len(fitted) != len(labels) or set(fitted) != set(labels):
        raise ValueError("The student must preserve the teacher's class set.")
    return model
