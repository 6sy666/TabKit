# Derived from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. Modifications (c) 2026 TabAbax.
# BSD-3-Clause. See tabkit/models/tababax/NOTICE and LICENSES/BSD-3-Clause.txt.
"""Length-dependent and query-aware scaling for multi-head attention."""

from __future__ import annotations

import math

import torch
from torch import nn


def _logn(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Compute log(n) without casting long lengths to FP16."""
    return torch.tensor(math.log(max(n, 1)), device=device, dtype=dtype)


class SSMax(nn.Module):
    """Scalable Softmax with learnable per-head scaling factors."""

    def __init__(self, num_heads: int):
        super().__init__()
        self.scales = nn.Parameter(torch.ones(num_heads))

    def forward(self, q: torch.Tensor, n: int) -> torch.Tensor:
        """Apply SSMax scaling to queries."""
        logn = _logn(n, q.device, q.dtype)
        scales = self.scales.view(1, -1, 1, 1) * logn
        return q * scales


class SSMaxMLP(nn.Module):
    """Scalable Softmax using an MLP to compute scaling factors."""

    def __init__(
        self,
        num_heads: int,
        n_hidden: int = 64,
        elementwise: bool = False,
        head_dim: int = None,
    ):
        super().__init__()
        self.elementwise = elementwise
        if elementwise:
            if head_dim is None:
                raise ValueError("head_dim must be provided when elementwise=True")
            out_dim = num_heads * head_dim
        else:
            out_dim = num_heads
        self.mlp = nn.Sequential(
            nn.Linear(1, n_hidden), nn.GELU(), nn.Linear(n_hidden, out_dim)
        )
        self.num_heads = num_heads

    def forward(self, q: torch.Tensor, n: int) -> torch.Tensor:
        """Apply SSMax scaling to queries."""
        logn = _logn(n, q.device, q.dtype).reshape(1, 1)
        scales = self.mlp(logn)
        if self.elementwise:
            # scales: (1, num_heads * head_dim) -> (1, num_heads, 1, head_dim)
            head_dim = q.shape[-1]
            scales = scales.view(1, self.num_heads, 1, head_dim)
        else:
            scales = scales.view(1, self.num_heads, 1, 1)
        return q * scales


class QASSMaxMLP(nn.Module):
    """Query-Aware Scalable Softmax using MLPs to compute scaling factors."""

    query_projection = nn.Linear
    # Inference kernels can share a per-model cache of sequence lengths.
    _logn = staticmethod(_logn)

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        n_hidden: int = 64,
        elementwise: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.elementwise = elementwise

        if elementwise:
            base_out_dim = num_heads * head_dim
            query_out_dim = head_dim
        else:
            base_out_dim = num_heads
            query_out_dim = 1

        self.base_mlp = nn.Sequential(
            nn.Linear(1, n_hidden), nn.GELU(), nn.Linear(n_hidden, base_out_dim)
        )
        self.query_mlp = nn.Sequential(
            self.query_projection(head_dim, n_hidden),
            nn.GELU(),
            nn.Linear(n_hidden, query_out_dim),
        )

        # ensures initial modulation is zero
        nn.init.zeros_(self.query_mlp[-1].weight)
        nn.init.zeros_(self.query_mlp[-1].bias)

    def forward(self, q: torch.Tensor, n: int) -> torch.Tensor:
        """Apply QASSMax scaling to queries."""
        logn = self._logn(n, q.device, q.dtype).reshape(1, 1)
        scale = self.base_mlp(logn).view(1, self.num_heads, 1, -1)
        modulation = 1 + torch.tanh(self.query_mlp(q))
        return q * (scale * modulation)


def create_ssmax_layer(
    ssmax_type: str | bool, num_heads: int, embed_dim: int, *, query_aware=QASSMaxMLP
):
    """Factory function to create SSMax layer based on type."""

    if isinstance(ssmax_type, bool):
        ssmax_type = "qassmax-mlp-elementwise" if ssmax_type else "none"
    if ssmax_type == "none":
        return None
    elif ssmax_type == "ssmax":
        return SSMax(num_heads)
    elif ssmax_type == "ssmax-mlp":
        return SSMaxMLP(num_heads)
    elif ssmax_type == "ssmax-mlp-elementwise":
        return SSMaxMLP(num_heads, head_dim=embed_dim // num_heads, elementwise=True)
    elif ssmax_type == "qassmax-mlp":
        return query_aware(num_heads, embed_dim // num_heads)
    elif ssmax_type == "qassmax-mlp-elementwise":
        return query_aware(num_heads, embed_dim // num_heads, elementwise=True)
    else:
        raise ValueError(f"Unknown {ssmax_type=}")
