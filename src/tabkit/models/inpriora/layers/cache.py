# Adapted from Inpriora (dde547d), Copyright 2026 Ant Group. See ../NOTICE.
# Uses the shared member-cache mover and keeps cache ownership in each fitted context.
"""Context cache objects for cached inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch import Tensor
from torch.utils._pytree import register_dataclass

from ....nn.kv_cache import LayerInputCache, QuantizedProjection, map_projection

Projection = Tensor | QuantizedProjection


@dataclass
class LayerCache:
    """Projected key and value tensors for one attention layer."""

    keys: Projection
    values: Projection
    query_scale: Tensor | None = None


@dataclass
class StackCache:
    """Indexable layer projections, optionally stored separately for host offload."""

    keys: Tensor | tuple[Projection, ...]
    values: Tensor | tuple[Projection, ...]
    query_scales: Tensor | None = None

    @classmethod
    def from_layers(cls, layers: List[LayerCache]) -> "StackCache":
        if not layers:
            raise ValueError("At least one layer cache is required.")
        scales = [layer.query_scale for layer in layers]
        if any(s is None for s in scales) and not all(s is None for s in scales):
            raise ValueError("Inconsistent query calibration across Inpriora layers")
        query_scales = torch.stack(scales) if scales[0] is not None else None
        if isinstance(layers[0].keys, QuantizedProjection):
            # Each layer owns its scales. Retain the packed pair without a second
            # full-stack allocation before host staging.
            return cls(tuple(layer.keys for layer in layers), tuple(layer.values for layer in layers), query_scales)
        return cls(
            keys=torch.stack([layer.keys for layer in layers], dim=0),
            values=torch.stack([layer.values for layer in layers], dim=0),
            query_scales=query_scales,
        )

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int) -> LayerCache:
        scale = self.query_scales[index] if self.query_scales is not None else None
        return LayerCache(self.keys[index], self.values[index], scale)

    def is_empty(self) -> bool:
        return not len(self) or self.keys[0].shape.numel() == 0

    def for_host_offload(self) -> StackCache:
        # Pinning multi-GiB stacks in a single allocation can fail even with
        # enough total host memory. The decoder already reads one layer at a time.
        def host_leaves(projection):
            if isinstance(projection, Tensor) and projection.nbytes > 1 << 30:
                return projection.unbind(0)
            return projection

        return StackCache(host_leaves(self.keys), host_leaves(self.values), self.query_scales)

    def slice_batch(self, start: int, end: int) -> "StackCache":
        def sliced(projection):
            if isinstance(projection, Tensor):
                return projection[:, start:end]
            return tuple(map_projection(lambda t: t[start:end], layer) for layer in projection)

        scales = self.query_scales[:, start:end] if self.query_scales is not None else None
        return StackCache(sliced(self.keys), sliced(self.values), scales)

    def to(self, device, dtype=None) -> "StackCache":
        def moved(projection):
            if isinstance(projection, Tensor):
                return projection.to(device=device, dtype=dtype)
            return tuple(
                map_projection(lambda t: t.to(device=device), layer)
                if isinstance(layer, QuantizedProjection) else layer.to(device=device, dtype=dtype)
                for layer in projection
            )

        scales = self.query_scales.to(device) if self.query_scales is not None else None
        return StackCache(moved(self.keys), moved(self.values), scales)


@dataclass
class ContextCache:
    """Reusable state built from a labeled Context table."""

    column: StackCache
    refiner: StackCache
    frequencies: Tensor
    context_size: int
    n_classes: int
    mode: str
    icl: StackCache | LayerInputCache | None = None
    context_rows: Optional[Tensor] = None
    context_shape: Tuple[int, int, int] = (0, 0, 0)

    def is_empty(self) -> bool:
        return self.column.is_empty()

    def slice_batch(self, start: int, end: int) -> "ContextCache":
        return ContextCache(
            column=self.column.slice_batch(start, end),
            refiner=self.refiner.slice_batch(start, end),
            frequencies=self.frequencies[start:end],
            context_size=self.context_size,
            n_classes=self.n_classes,
            mode=self.mode,
            icl=(
                self.icl[start:end] if isinstance(self.icl, LayerInputCache)
                else self.icl.slice_batch(start, end) if self.icl is not None else None
            ),
            context_rows=(
                self.context_rows[start:end] if self.context_rows is not None else None
            ),
            context_shape=(end - start, self.context_shape[1], self.context_shape[2]),
        )

    def to(self, device, dtype=None) -> "ContextCache":
        return ContextCache(
            column=self.column.to(device, dtype),
            refiner=self.refiner.to(device, dtype),
            frequencies=self.frequencies.to(device=device),
            context_size=self.context_size,
            n_classes=self.n_classes,
            mode=self.mode,
            icl=self.icl.to(device, dtype) if self.icl is not None else None,
            context_rows=(
                self.context_rows.to(device=device, dtype=dtype)
                if self.context_rows is not None
                else None
            ),
            context_shape=self.context_shape,
        )


# MemberBatchCache must see these tensors even when only the backbone is imported.
register_dataclass(StackCache)
register_dataclass(ContextCache)
