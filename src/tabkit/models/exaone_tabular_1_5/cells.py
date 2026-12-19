# Copyright (c) 2026 the LG AI Research. All rights reserved. See LICENSE.
# Adapted from EXAONE-Tabular v1.5 (4e9b5fb), _inference/model/cells.py.
"""Periodic values, empirical ranks and missing indicators for groups of three."""

import math

import torch
from torch import nn

from .configuration_exaone_tabular_1_5 import EXAONETabular15Config


def _statistics(context):
    mean = context.double().nanmean(-2, keepdim=True).nan_to_num().float()
    ordered = torch.where(context.isnan(), mean, context).mT.sort(-1).values.contiguous()
    rows = ordered.size(-1)
    count = min(rows, EXAONETabular15Config.rank_knots)
    if rows <= count:
        knots = ordered
    else:
        # Retain all distinct knots when possible. Otherwise sample by row rank.
        dense = torch.zeros_like(ordered, dtype=torch.int32)
        dense[..., 1:] = (ordered[..., 1:] != ordered[..., :-1]).cumsum(-1)
        step = torch.arange(count, device=context.device, dtype=torch.float32)
        last = dense[..., -1:]
        positions = torch.searchsorted(dense, (step * (last.float() / (count - 1))).round().int())
        uniform = (step * ((rows - 1) / (count - 1))).round().long()
        knots = ordered.gather(-1, torch.where(last >= count, uniform, positions))
    left = torch.searchsorted(ordered, knots).float()
    right = torch.searchsorted(ordered, knots, right=True).float()
    return mean, knots, left / rows, right / rows


def _ranks(values, knots, left, right):
    """Use mid-ranks at ties and interpolate only across distinct knots."""
    values = values.mT.contiguous()
    position = torch.searchsorted(knots, values)
    current = position.clamp_max(knots.size(-1) - 1)
    previous = (position - 1).clamp_min(0)
    hi, lo = knots.gather(-1, current), knots.gather(-1, previous)
    a, b = right.gather(-1, previous), left.gather(-1, current)
    fraction = (values - lo) / torch.where(hi > lo, hi - lo, 1.0)
    between = torch.lerp(a, b, fraction)
    between = torch.where(position == 0, 0.0, between)
    between = torch.where(position == knots.size(-1), 1.0, between)
    return torch.where(values == hi, (b + right.gather(-1, current)) * 0.5, between).mT


class RankCells(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.numeric = nn.Parameter(torch.randn(3, 32))
        self.categorical = nn.Parameter(torch.randn(3, 32))
        self.projection = nn.Linear(128 + 24 + 6, width)

    def forward(self, x, categorical, ncontext, cache):
        if ncontext:
            stats = _statistics(x[..., :ncontext, :])
            if cache is not None:
                cache["rank_tables"] = stats
        else:
            stats = cache["rank_tables"]
        mean, *tables = stats
        missing = x.isnan()
        filled = torch.where(missing, mean, x)
        ranks = _ranks(filled, *tables)
        columns = torch.arange(x.size(-1), device=x.device)
        group = (columns[:, None] + columns.new_tensor([1, 2, 4])) % x.size(-1)
        flags = categorical[..., group, None]
        freq = torch.where(flags, self.categorical, self.numeric)
        harmonics = torch.arange(1, 5, device=x.device) * math.pi
        # Bound the transient Fourier workspace on wide context tables.
        chunk = max(1, (1 << 16) // (x.numel() // x.size(-2)))
        blocks = []
        for start in range(0, x.size(-2), chunk):
            rows = slice(start, start + chunk)
            values = filled[..., rows, :][..., group]
            phase = values[..., None] * freq.unsqueeze(-4)
            waves = torch.cat((phase.sin(), phase.cos()), -1)
            angles = ranks[..., rows, :][..., group, None] * harmonics
            features = torch.cat((
                waves.masked_fill(flags.unsqueeze(-4), 0).sum(-2),
                waves.masked_fill(~flags.unsqueeze(-4), 0).sum(-2),
                torch.cat((angles.sin(), angles.cos()), -1).flatten(-2),
                values, missing[..., rows, :][..., group].float(),
            ), -1)
            blocks.append(self.projection(features).float())
        return torch.cat(blocks, -3)
