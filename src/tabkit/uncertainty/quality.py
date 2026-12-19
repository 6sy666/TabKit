"""Rank labels for manual review using predictions made without those labels."""

# Inspired by Cleanlab's self-confidence, normalized margin and residual scores.
# See docs/extensions/prediction-tools.md#references for the source revisions.

import numpy as np
import pandas as pd

from ._outputs import _absolute_errors, _index, _outputs


def label_quality(y, predictions, *, classes=None, method=None):
    """Return one row per observed label in input order. Review low scores first.

    Supply complete OOF predictions or independent predictions. For probabilities
    use "margin" (default) or "self_confidence". For regression, "residual"
    maps absolute error e to s / (s + e), with s the median positive error.
    Scores are diagnostic ranks, not probabilities that the label is correct.
    """
    index = _index(y, predictions)
    actual, values, labels, ids = _outputs(y, predictions, classes)
    if labels is None:
        if method not in (None, "residual"):
            raise ValueError("Regression requires the residual method.")
        errors = _absolute_errors(actual, values)
        positive = errors[errors > 0]
        quality = np.ones(len(errors))
        if positive.size:
            # Avoid overflowing the sum for extreme targets.
            scale = np.quantile(positive, 0.5)
            with np.errstate(over="ignore"):
                quality = 1 / (1 + errors / scale)
        data = dict(prediction=values, quality=quality, absolute_error=errors)
    else:
        if method not in (None, "margin", "self_confidence"):
            raise ValueError("Choose margin or self_confidence for classification.")
        rows = np.arange(len(ids))
        predicted = labels[values.argmax(axis=1)]
        confidence = values[rows, ids]
        # _outputs returns a new normalized array, so masking cannot edit the caller.
        values[rows, ids] = -np.inf
        margin = confidence - values.max(axis=1)
        quality = confidence if method == "self_confidence" else (1 + margin) / 2
        data = dict(
            prediction=predicted,
            quality=quality,
            self_confidence=confidence,
            margin=margin,
        )
    return pd.DataFrame(dict(label=actual, **data), index=index)
