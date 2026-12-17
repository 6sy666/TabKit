# Copyright 2026 H2O.ai, Inc.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

from ..validation import config_fields, positive_int

MODEL_TYPE = "tabh2o"

ROPE_BASE = 100_000.0
LOGIT_SOFTCAP = 30.0
SSMAX_BOUND = 10.0
SSMAX_HIDDEN = 64


@dataclass(frozen=True)
class TabH2OConfig:
    """The architecture a checkpoint's config.json describes."""

    max_classes: int
    num_quantiles: int
    embed_dim: int
    ff_factor: int
    col_num_blocks: int
    col_nhead: int
    col_num_inds: int
    col_feature_group_size: int
    row_num_blocks: int
    row_nhead: int
    row_num_cls: int
    icl_num_blocks: int
    icl_nhead: int

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TabH2OConfig:
        """Validate a parsed config.json and build the config."""
        names = [f.name for f in fields(cls)]
        return cls(**config_fields(data, MODEL_TYPE, "TabH2O", names))

    def __post_init__(self) -> None:
        for f in fields(self):
            positive_int(getattr(self, f.name), f.name)
        if self.max_classes < 2 or self.num_quantiles < 2:
            raise ValueError("max_classes and num_quantiles must be at least 2")
        for name in ("col_nhead", "row_nhead"):
            if self.embed_dim % getattr(self, name):
                raise ValueError(f"embed_dim must be divisible by {name}")
        if (self.embed_dim // self.row_nhead) % 2:
            raise ValueError("embed_dim // row_nhead must be even for RoPE")
        if self.icl_dim % self.icl_nhead:
            raise ValueError("embed_dim * row_num_cls must be divisible by icl_nhead")

    @property
    def icl_dim(self) -> int:
        """Width of a row representation: the concatenated CLS outputs."""
        return self.embed_dim * self.row_num_cls
