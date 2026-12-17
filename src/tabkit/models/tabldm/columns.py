# Copyright (C) 2026 Xiaomi Corporation. SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit. See LICENSE-Xiaomi.txt.
"""Local and dilated cell groups share one learned projection and one column encoder."""

import torch
import torch.nn.functional as F
from typing import List

from .._tabicl_shared.layers.embedding import ColEmbedding


class DualStreamColumns(ColEmbedding):
    def __init__(self, *, global_dilation, global_max_span, **kwargs):
        super().__init__(**kwargs)
        self.global_dilation = global_dilation
        self.global_max_span = global_max_span

    def feature_grouping(self, x):
        width, size = x.shape[-1], self.feature_group_size
        if width <= size:
            local = F.pad(x, (0, (-width) % size)).reshape(*x.shape[:2], -1, size)
            return torch.cat((local, local), dim=-1)
        local = super().feature_grouping(x)
        index = torch.arange(width, device=x.device)
        shifts = self._compute_global_shifts(width)
        global_groups = torch.stack(
            [x[..., (index + shift) % width] for shift in shifts], dim=-1
        )
        return torch.cat((local, global_groups), dim=-1)

    def project_features(self, features):
        local, global_groups = features.chunk(2, dim=-1)
        return self.in_linear(local) + self.in_linear(global_groups)

    def _compute_global_shifts(self, H: int) -> List[int]:
        """Compute global stream dilation shifts based on strategy and current H."""
        size = self.feature_group_size
        dilation = self.global_dilation

        if dilation is None or dilation == "default":
            return [2**i for i in range(size)]

        if dilation == "adaptive":
            max_span = min(self.global_max_span, H - 1) if H > 1 else 1
            if size == 1:
                return [1]
            rates = []
            for i in range(size):
                r = int(round(max_span ** (i / (size - 1))))
                r = max(1, r)
                rates.append(r)
            rates = self._ensure_distinct_mod_h(rates, H)
            return rates

        if isinstance(dilation, (list, tuple)):
            rates = list(dilation)
            if len(rates) != size:
                raise ValueError(
                    f"global_dilation list length ({len(rates)}) must match "
                    f"feature_group_size ({size})"
                )
            rates = self._ensure_distinct_mod_h(rates, H)
            return rates

        raise ValueError(f"Unknown global_dilation: {dilation}")

    @staticmethod
    def _ensure_distinct_mod_h(rates: List[int], H: int) -> List[int]:
        """Adjust shift rates so they are all distinct modulo H."""
        if H <= 1:
            return [0] * len(rates)

        result = []
        seen_mod = set()
        for r in rates:
            mod_val = r % H
            if mod_val == 0:
                mod_val = 1
            attempts = 0
            while mod_val in seen_mod and attempts < H:
                mod_val = (mod_val + 1) % H
                if mod_val == 0:
                    mod_val = 1
                attempts += 1
            seen_mod.add(mod_val)
            result.append(mod_val)
        return result
