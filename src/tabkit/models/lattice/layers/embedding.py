# Adapted from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. BSD 3-Clause License; see NOTICE and
# src/lattice/_model/LICENSE.

from __future__ import annotations

import torch
from torch import Tensor

from ..._tabicl_shared.columns import ColumnStage
from .inference import InferenceManager
from .inference_config import InferenceConfig
from .kv_cache import KVCache


class ColEmbedding(ColumnStage):
    """Supply Fourier group metadata to the shared cell projection."""

    manager_cls = InferenceManager
    config_cls = InferenceConfig

    def __init__(self, embed_dim: int, *, ecdf_rank_metadata: bool = False, **options):
        super().__init__(embed_dim, **options)
        self.ecdf_rank_metadata = ecdf_rank_metadata

    def _ecdf_stats(self, X_support: Tensor) -> dict[str, Tensor]:
        """Support-side ECDF reference used by the cached inference path.

        Only the sorted support values and the clamped midranks of the two
        support extremes are kept, which is all ``_ecdf_apply`` needs to rank
        an arbitrary number of query cells against the same distribution.
        """
        n = X_support.shape[1]
        sorted_train = (
            X_support.transpose(1, 2).contiguous().sort(dim=-1).values
        )  # (B, H, n)
        mid_lo = (
            0.5
            * torch.searchsorted(
                sorted_train, sorted_train[:, :, :1].contiguous(), right=True
            ).to(X_support.dtype)
            / n
        )
        mid_hi = (
            0.5
            * (
                torch.searchsorted(
                    sorted_train, sorted_train[:, :, -1:].contiguous(), right=False
                ).to(X_support.dtype)
                + n
            )
            / n
        )
        return {"sorted": sorted_train, "mid_lo": mid_lo, "mid_hi": mid_hi}

    def _ecdf_apply(self, X: Tensor, stats: dict[str, Tensor]) -> Tensor:
        """Per-cell midrank of ``X`` against precomputed support statistics."""
        sorted_train = stats["sorted"]
        n = sorted_train.shape[-1]
        values = X.transpose(1, 2).contiguous()  # (B, H, T), reused for both searches
        below = torch.searchsorted(sorted_train, values, right=False).to(X.dtype)
        at_most = torch.searchsorted(sorted_train, values, right=True).to(X.dtype)
        ranks = 0.5 * (below + at_most) / n
        return ranks.clamp(stats["mid_lo"], stats["mid_hi"]).transpose(
            1, 2
        )  # (B, T, H)

    def _ranks(self, x: Tensor, y: Tensor | None, cache: KVCache | None) -> Tensor:
        if y is not None:
            stats = self._ecdf_stats(x[:, : y.shape[1]])
            if cache is not None:
                cache.ecdf = {name: value.detach() for name, value in stats.items()}
        elif cache is not None and cache.ecdf is not None:
            stats = cache.ecdf
        else:
            raise ValueError(
                "Rank embeddings require support statistics in the column cache"
            )
        return self._ecdf_apply(x, stats)

    def _column_inputs(self, x, y, cache, *, cat_mask=None):
        if cat_mask is not None and cat_mask.shape != (x.size(0), x.size(2)):
            raise ValueError(f"cat_mask must have shape {(x.size(0), x.size(2))}")
        features = self._columns(x)
        if cat_mask is not None:
            cat_mask = self._columns(cat_mask.unsqueeze(1), 0.0)
        ranks = None
        if self.ecdf_rank_metadata:
            if self.feature_group:
                ranks = self._columns(self._ranks(x, y, cache), 0.0)
            else:
                # Ungrouped checkpoints rank reserved columns along with the input.
                padded = features.squeeze(-1).transpose(1, 2)
                ranks = self._ranks(padded, y, cache).transpose(1, 2).unsqueeze(-1)
        return {"features": features, "cat_mask": cat_mask, "ecdf_rank": ranks}

    def _variable_columns(self, inputs, counts):
        if self.ecdf_rank_metadata:
            raise ValueError("Variable column counts do not support ECDF ranks")
        return super()._variable_columns(inputs, counts)

    def _shuffled(self, inputs, shuffles):
        if self.ecdf_rank_metadata:
            raise ValueError("Feature shuffling does not support ECDF ranks")
        return super()._shuffled(inputs, shuffles)

    def project_features(self, features, *, cat_mask=None, ecdf_rank=None):
        return self.in_linear(features, cat_mask=cat_mask, ecdf_rank=ecdf_rank)
