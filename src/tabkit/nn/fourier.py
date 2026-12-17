# SPDX-FileCopyrightText: Copyright 2026 Google LLC and NVIDIA Corporation & Affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Grouped numerical and categorical Fourier cell projections for TabFM and Kumo."""

import torch
from torch import nn


class FourierCellEmbedding(nn.Module):
    def __init__(self, width, group_size=3, num_frequencies=32):
        super().__init__()
        self.group_offsets = tuple(2**i - 1 for i in range(group_size))
        self.num_freq = nn.Parameter(torch.randn(group_size, num_frequencies))
        self.cat_freq = nn.Parameter(torch.randn(group_size, num_frequencies))
        self.num_lin = nn.Linear(2 * num_frequencies, width)
        self.cat_lin = nn.Linear(2 * num_frequencies, width)

    def group_indices(self, x):
        columns = torch.arange(x.size(-1), device=x.device)
        offsets = columns.new_tensor(self.group_offsets)
        return (columns[:, None] + offsets) % x.size(-1)

    def project(self, x, categorical, group, *, out=None):
        kind = categorical[..., group]
        freq = torch.where(
            kind[..., None], self.cat_freq.float(), self.num_freq.float()
        )
        phase = x[..., group, None].float() * freq.unsqueeze(-4)
        fourier = (
            torch.cat((phase.sin(), phase.cos()), -1).transpose(-4, -3).flatten(-2)
        )
        weight = torch.where(
            kind[..., None, None], self.cat_lin.weight, self.num_lin.weight
        )
        weight = weight.transpose(-3, -2).flatten(-2).mT
        bias = torch.where(kind[..., None], self.cat_lin.bias, self.num_lin.bias).sum(
            -2
        )
        if out is not None:
            torch.matmul(
                fourier.to(out.dtype), weight.to(out.dtype), out=out.transpose(-3, -2)
            )
            out.add_(bias.to(out.dtype).unsqueeze(-3))
            return out
        return (fourier.to(weight.dtype) @ weight).transpose(-3, -2) + bias.unsqueeze(
            -3
        )

    def forward(self, x, categorical):
        out = None
        if not torch.is_grad_enabled() and torch.is_autocast_enabled(x.device.type):
            # SDM writes Fourier projections into the inference workspace in AMP dtype.
            out = x.new_empty(
                (*x.shape, self.num_lin.out_features),
                dtype=torch.get_autocast_dtype(x.device.type),
            )
        return self.project(x, categorical, self.group_indices(x), out=out)
