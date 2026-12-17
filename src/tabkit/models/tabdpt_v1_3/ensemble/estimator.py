"""The released 1.3 preprocessing path with groupwise target normalization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..._tabdpt_shared.utils import generate_random_permutation, normalize_data, pad_x
from ..._tabdpt_shared.v2_table import TabDPTEstimator as StackedEstimator


class TabDPTEstimator(StackedEstimator):
    @dataclass
    class PreprocessResult:
        X_ctx: torch.Tensor
        y_ctx: torch.Tensor
        X_query: torch.Tensor
        feat_perm: torch.Tensor
        mean_y: torch.Tensor | None
        std_y: torch.Tensor | None
        indices_nni: torch.Tensor | None

    def _preprocess(
        self,
        X: np.ndarray,
        context_size: int | None = None,
        seed: int | None = None,
        class_perm: np.ndarray | None = None,
        normalize_y_ctx: bool = False
    ) -> TabDPTEstimator.PreprocessResult:
        if context_size is None:
            context_size = np.inf
        X_ctx, y_ctx, X_query, X, feat_perm = self._prepare_prediction(X, class_perm, seed)

        if feat_perm is None:
            if seed is not None:
                feat_perm = generate_random_permutation(X_ctx.shape[1], seed)
                X_ctx = X_ctx[:, feat_perm]
                X_query = X_query[:, feat_perm]
            else:
                feat_perm = torch.arange(X_ctx.shape[1])

        if normalize_y_ctx:
            y_ctx, mean_y, std_y = normalize_data(y_ctx, return_mean_std=True)
        else:
            mean_y, std_y = None, None

        if not self._uses_stacked_context(context_size):
            indices_nni = self._get_context_indices(
                X, context_size=context_size, seed=seed
            )
            X_ctx = pad_x(X_ctx, self.max_features)
            X_query = pad_x(X_query.unsqueeze(1), self.max_features).to(self.device)
            return self.PreprocessResult(X_ctx, y_ctx, X_query, feat_perm, mean_y, std_y, torch.tensor(indices_nni))

        X_ctx, y_ctx = self._prepare_stacked_context(X_ctx, y_ctx, X, context_size, seed)
        X_query = pad_x(X_query[None, :, :], self.max_features).to(self.device)
        return self.PreprocessResult(X_ctx, y_ctx, X_query, feat_perm, mean_y, std_y, None)

    def _default_batch_size(self):
        return 4096 if self.device == "cpu" else 128*1024
