# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
from __future__ import annotations

from functools import partial

import torch
from torch import nn

from ....nn.ssmax import QASSMaxMLP as BaseQASSMaxMLP
from ....nn.ssmax import create_ssmax_layer as make_scaling
from .attention import linear_over_tokens


class _QueryProjection(nn.Linear):
    sdm_numerics = False

    def forward(self, x):
        if (
            not self.sdm_numerics
            and x.is_cuda
            and not x.is_contiguous()
            and not self.weight.requires_grad
            and not torch.is_grad_enabled()
        ):
            # Q is a transposed multi-head tensor. The SDK folds its token axes
            # for this projection even under no_grad, with a separate bias add.
            return linear_over_tokens(x, self.weight, self.bias)
        return super().forward(x)


class QASSMaxMLP(BaseQASSMaxMLP):
    """Preserve the TabICL projection layout and the SDM rounding order."""

    query_projection = _QueryProjection
    sdm_numerics = False

    def forward(self, q: torch.Tensor, n: int) -> torch.Tensor:
        """Apply QASSMax scaling to queries."""
        if self.sdm_numerics:
            # SDM projects [batch, tokens, heads, channels] and applies each
            # scale to the query in sequence, rounding each product in its dtype.
            query = q.transpose(-3, -2)
            logn = q.new_full((1, 1), max(n, 1), dtype=torch.float32).log().to(q.dtype)
            scale = self.base_mlp(logn).view(self.num_heads, -1)
            gate = 1 + self.query_mlp(query).tanh()
            return (query * scale * gate).transpose(-3, -2)
        return super().forward(q, n)


create_ssmax_layer = partial(make_scaling, query_aware=QASSMaxMLP)
