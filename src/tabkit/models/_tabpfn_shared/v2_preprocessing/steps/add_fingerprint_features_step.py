# Adapted from Prior Labs TabPFN e1a3550 for TabKit.
#  Copyright (c) Prior Labs GmbH 2026.

"""Add Fingerprint Features Step."""

from __future__ import annotations

from typing_extensions import override

import numpy as np
import torch

from ...fingerprints import fingerprints
from ..datamodel import FeatureModality, FeatureSchema
from ..pipeline_interface import (
    PreprocessingStep,
)


class AddFingerprintFeaturesStep(PreprocessingStep):
    """Adds a fingerprint feature to the features based on hash of each row.

    If `is_test = True`, it keeps the first hash even if there are collisions.
    If `is_test = False`, it handles hash collisions by counting up and rehashing
    until a unique hash is found.

    The idea is basically to add a random feature to help the model distinguish between
    identical rows. We use hashing to make sure the result does not depend on the order
    of the rows.

    The fingerprint column is returned via `added_columns` in the result, and the
    pipeline handles concatenation. The step does NOT modify the input array.
    """

    def __init__(self):
        super().__init__()
        self.added_fingerprint: np.ndarray | torch.Tensor | None = None

    @override
    def _fit(
        self,
        X: np.ndarray | torch.Tensor,
        feature_schema: FeatureSchema,
    ) -> FeatureSchema:
        # Store n_cells as a deterministic salt appended to every hash input.
        # This prevents the fingerprint for a given row from being the same
        # across different datasets, reducing the chance the model learns to
        # overfit on this feature.
        self.n_cells_ = X.shape[0] * X.shape[1]
        # Return input schema unchanged - pipeline handles adding fingerprint column
        return feature_schema

    @override
    def _transform(  # type: ignore
        self,
        X: np.ndarray | torch.Tensor,
        *,
        is_test: bool = False,
    ) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor, FeatureModality]:
        """Transform the input and compute fingerprint.

        Args:
            X: Input array of shape (n_samples, n_features).
            is_test: If True, duplicate rows share the same fingerprint.

        Returns:
            The input X unchanged. Fingerprint is available via _get_added_columns().
        """
        X_h = fingerprints(X, self.n_cells_, support=not is_test)

        if isinstance(X, torch.Tensor):
            added_fingerprint = (
                torch.from_numpy(X_h).float().reshape(-1, 1).to(X.device)
            )
        else:
            added_fingerprint = X_h.reshape(-1, 1)

        return X, added_fingerprint, FeatureModality.NUMERICAL

    @override
    def num_added_features(self, n_samples: int, feature_schema: FeatureSchema) -> int:
        """Return the number of added features."""
        del n_samples, feature_schema
        return 1

    @override
    def added_feature_prefix(self) -> str:
        return "fingerprint"


__all__ = [
    "AddFingerprintFeaturesStep",
]
