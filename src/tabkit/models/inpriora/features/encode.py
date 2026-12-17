# Adapted from Inpriora (dde547d), Copyright 2026 Ant Group. See ../NOTICE.
# Uses version-compatible validation and accepts NumPy boolean columns.
"""Input feature encoding."""

from __future__ import annotations

from ....preprocessing.sklearn import TransformToNumerical
from .validation import check_features


class InputEncoder(TransformToNumerical):
    """Use the shared ordinal layout while preserving missing and unknown values."""

    def __init__(self, verbose=False):
        super().__init__(verbose, preserve_missing=True)

    def fit_transform(self, X, y=None):
        values = check_features(super().fit_transform(X, y))
        self.n_features_in_ = values.shape[1]
        self.categorical_positions_ = self.categorical_mask_.nonzero()[0].tolist()
        return values

    def transform(self, X):
        return check_features(super().transform(X))
