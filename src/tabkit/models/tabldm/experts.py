# Copyright (C) 2026 Xiaomi Corporation. SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit. See LICENSE-Xiaomi.txt.
"""Shared and top-k routed feed-forward experts in the final ICL blocks."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn, Tensor
import torch.nn.functional as F


class FeedForwardExpert(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        dropout: float = 0.0,
        activation: str | Callable = "gelu",
    ):
        super().__init__()
        self.linear1 = nn.Linear(d_model, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        if isinstance(activation, str):
            if activation == "gelu":
                self.activation = F.gelu
            elif activation == "relu":
                self.activation = F.relu
            else:
                raise ValueError(f"Unsupported activation for MoE expert: {activation}")
        else:
            self.activation = activation
        nn.init.zeros_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class SparseMoEFeedForward(nn.Module):
    def __init__(self, width, hidden, config):
        super().__init__()
        self.top_k = config.moe_top_k
        self.router_weight_mode = config.moe_router_weight_mode
        self.router = nn.Linear(width, config.moe_num_experts, bias=False)

        def experts(count):
            return nn.ModuleList(
                FeedForwardExpert(width, hidden, config.dropout, config.activation)
                for _ in range(count)
            )

        self.experts = experts(config.moe_num_experts)
        self.shared_experts = experts(config.moe_num_shared_experts)
        self.register_buffer(
            "residual_format",
            torch.tensor(2 if config.moe_auxiliary_free else 1, dtype=torch.uint8),
        )
        self.register_buffer(
            "bias",
            torch.zeros(config.moe_num_experts) if config.moe_auxiliary_free else None,
        )

    def forward(self, x: Tensor) -> Tensor:
        orig_shape = x.shape
        flat_x = x.reshape(-1, orig_shape[-1])
        router_input = flat_x.float()
        logits = self.router(router_input)
        probs = torch.softmax(logits, dim=-1)
        if self.bias is not None:
            top_indices = torch.topk(
                probs + self.bias.to(probs.dtype), k=self.top_k, dim=-1
            ).indices
            top_probs = probs.gather(-1, top_indices)
        else:
            top_probs, top_indices = torch.topk(probs, k=self.top_k, dim=-1)
        if self.router_weight_mode == "raw":
            top_weights = top_probs
        else:
            top_weights = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(
                1e-9
            )

        routed_out = torch.zeros_like(flat_x)
        for expert_idx, expert in enumerate(self.experts):
            selected = top_indices == expert_idx
            if not selected.any():
                continue
            token_idx, slot_idx = selected.nonzero(as_tuple=True)
            expert_out = expert(flat_x.index_select(0, token_idx)).to(
                dtype=routed_out.dtype
            )
            weights = (
                top_weights[token_idx, slot_idx]
                .to(dtype=routed_out.dtype)
                .unsqueeze(-1)
            )
            routed_out.index_add_(0, token_idx, expert_out * weights)

        if self.shared_experts:
            base_out = torch.zeros_like(flat_x)
            for expert in self.shared_experts:
                base_out = base_out + expert(flat_x).to(dtype=base_out.dtype)
            base_out = base_out / len(self.shared_experts)
        else:
            base_out = torch.zeros_like(flat_x)

        return (routed_out + base_out).reshape(orig_shape)
