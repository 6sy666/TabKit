"""Key/value projections for column and prediction layers."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..._causilo.cache import KVPair as KVPair, LayerState


@dataclass
class BlockCache:
    """Map each layer index to its prepared context."""

    layers: dict[int, LayerState] = field(default_factory=dict)

    def __getitem__(self, indices) -> BlockCache:
        """Slice all layers along the leading batch axes."""
        return BlockCache({index: pair[indices] for index, pair in self.layers.items()})

    def to(self, device) -> BlockCache:
        """Move all layers to the requested device."""
        return BlockCache({index: pair.to(device) for index, pair in self.layers.items()})
