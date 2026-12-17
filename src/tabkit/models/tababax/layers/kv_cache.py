# This file is based on TabICL v2 and has been modified by TabAbax.
# https://github.com/soda-inria/tabicl
#
# Original copyright:
# Copyright (c) 2025, Soda team @ Inria
#
# TabAbax modifications:
# Copyright (c) 2026 TabAbax
#
# The original TabICL-derived portions remain under BSD-3-Clause.
# See NOTICE and LICENSES/BSD-3-Clause.txt.

"""Support state for the two column passes and the ICL encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch import Tensor

from ....nn.kv_cache import KVCache


@dataclass
class TabAbaxCache:
    """Top-level cache container for the entire TabAbax model.

    This aggregates caches for different components of TabAbax:

    - ColEmbedding cache (for ISAB blocks in column embedding)
    - ICLearning cache (for Encoder layers in the ICL transformer)

    Attributes
    ----------
    col_cache : Optional[KVCache]
        Cache for ColEmbedding ISAB blocks.

    row_repr : Optional[Tensor]
        Cached row representations from the model.

    icl_cache : Optional[KVCache]
        Cache for ICLearning Encoder layers.

    train_shape : Tuple[int, int, int]
        Shape ``(batch_size, train_size, num_features)`` of training data the
        cache was built with.

    num_classes : Optional[int]
        Number of classes in classification tasks (0 for regression).
        Stored when caching to ensure consistent output shape during cache use.
    """

    col_cache: Optional[KVCache] = None
    row_repr: Optional[Tensor] = None
    icl_cache: Optional[KVCache] = None
    train_shape: Tuple[int, int, int] = (0, 0, 0)
    num_classes: Optional[int] = None

    def __post_init__(self):
        """Initialize sub-caches if not provided."""
        if self.col_cache is None:
            self.col_cache = KVCache()
        if self.icl_cache is None:
            self.icl_cache = KVCache()

    @property
    def cache_type(self) -> str:
        """Return the cache type: 'kv', 'repr', or 'empty'."""
        if self.row_repr is not None:
            return "repr"
        col_populated = self.col_cache is not None and self.col_cache.kv
        icl_populated = self.icl_cache is not None and self.icl_cache.kv
        if col_populated or icl_populated:
            return "kv"
        return "empty"

    def cache_size_mb(self) -> int:
        """Return the memory occupied by cached tensors in MB."""
        total = 0
        # Count memory from ColEmbedding
        if self.col_cache:
            for kv in self.col_cache.kv.values():
                if kv.key is not None:
                    total += kv.key.numel() * kv.key.element_size()
                if kv.value is not None:
                    total += kv.value.numel() * kv.value.element_size()
        # Count memory from row representations
        if self.row_repr is not None:
            total += self.row_repr.numel() * self.row_repr.element_size()
        # Count memory from ICLearning
        if self.icl_cache:
            for kv in self.icl_cache.kv.values():
                if kv.key is not None:
                    total += kv.key.numel() * kv.key.element_size()
                if kv.value is not None:
                    total += kv.value.numel() * kv.value.element_size()

        return total // (1024 * 1024)

    def is_empty(self) -> bool:
        """Check if the cache is empty."""
        col_empty = self.col_cache is None or not self.col_cache.kv
        row_empty = self.row_repr is None
        icl_empty = self.icl_cache is None or not self.icl_cache.kv

        return col_empty and row_empty and icl_empty

    def slice_batch(self, start: int, end: int) -> TabAbaxCache:
        """Slice this cache along the batch dimension (dim 0).

        Parameters
        ----------
        start : int
            Start index of the batch slice.

        end : int
            End index of the batch slice (exclusive).

        Returns
        -------
        TabAbaxCache
            New cache with sliced tensors (views of the original tensors).
        """
        indices = slice(start, end)
        return TabAbaxCache(
            col_cache=self.col_cache[indices] if self.col_cache else KVCache(),
            row_repr=self.row_repr[indices] if self.row_repr is not None else None,
            icl_cache=self.icl_cache[indices] if self.icl_cache else KVCache(),
            train_shape=(end - start, self.train_shape[1], self.train_shape[2]),
            num_classes=self.num_classes,
        )

    def to(self, device, dtype=None) -> TabAbaxCache:
        """Move all cached tensors to the given device and optionally cast dtype.

        Parameters
        ----------
        device : str or torch.device
            Target device (e.g. ``'cpu'``, ``'cuda:0'``).

        dtype : torch.dtype or None
            Target dtype. If None, preserves the existing dtype.

        Returns
        -------
        TabAbaxCache
            New cache with all tensors on the target device.
        """
        return TabAbaxCache(
            col_cache=self.col_cache.to(device, dtype=dtype) if self.col_cache else KVCache(),
            row_repr=self.row_repr.to(device=device, dtype=dtype) if self.row_repr is not None else None,
            icl_cache=self.icl_cache.to(device, dtype=dtype) if self.icl_cache else KVCache(),
            train_shape=self.train_shape,
            num_classes=self.num_classes,
        )

    @staticmethod
    def concat(caches: List[TabAbaxCache], dim: int = 0) -> TabAbaxCache:
        """Concatenate multiple TabAbaxCache objects along the batch dimension.

        Parameters
        ----------
        caches : List[TabAbaxCache]
            Caches to concatenate.

        dim : int, default=0
            Dimension to concatenate along (batch dimension).

        Returns
        -------
        TabAbaxCache
            New cache with concatenated ``col_cache`` and ``icl_cache`` tensors.
        """
        col_caches = [c.col_cache for c in caches if c.col_cache is not None]
        row_reprs = [c.row_repr for c in caches if c.row_repr is not None]
        icl_caches = [c.icl_cache for c in caches if c.icl_cache is not None]

        total_batch = sum(c.train_shape[0] for c in caches)
        train_size = caches[0].train_shape[1]
        n_features = caches[0].train_shape[2]

        return TabAbaxCache(
            col_cache=KVCache.concat(col_caches, dim=dim) if col_caches else KVCache(),
            row_repr=torch.cat(row_reprs, dim=dim) if row_reprs else None,
            icl_cache=KVCache.concat(icl_caches, dim=dim) if icl_caches else KVCache(),
            train_shape=(total_batch, train_size, n_features),
            num_classes=caches[0].num_classes,
        )
