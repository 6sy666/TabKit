# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# Portions derived from TabFM, Copyright 2026 Google LLC.
# SPDX-License-Identifier: Apache-2.0
"""Lattice 1.1 additions to the interleaved column and row encoder."""

import math

import torch
from torch import nn

from ...modeling_outputs import record_query_layer
from ...nn._backends import fused_kernels_enabled, observe
from ...nn.attention import configured_group_backend, group_setting
from ...nn.fourier import FourierCellEmbedding, fourier_pairs
from ...nn.kv_cache import context_projections
from ...nn.rmsnorm import AutocastRMSNorm
from ..kumo.attention import QueryScaling
from ..kumo.layers import Block, CellEmbedding, LabelEmbedding, RowEmbedding
from ..lattice.layers.blocks import SwiGLU


class RankedCells(FourierCellEmbedding):
    """Append raw values to each Fourier group and add support-relative ranks."""

    def __init__(self, width):
        super().__init__(width, include_raw=True)
        group = len(self.group_offsets)
        self.nan_lin = nn.Linear(group, width, bias=False)
        self.ecdf_lin = nn.Linear(group * 8, width, bias=False)
        self.output_norm = nn.LayerNorm(width)

    def forward(self, x, categorical, ncontext, cache, *, out=None):
        mean = CellEmbedding.support_mean(x, ncontext, cache)
        if cache is not None and "reference" in cache:
            reference = cache["reference"]
        else:
            support = x[..., :ncontext, :]
            support = torch.where(support.isnan(), mean, support)
            reference = support.float().transpose(-2, -1).contiguous().sort(-1).values
            if cache is not None:
                cache["reference"] = reference
        return self.project(
            x, categorical, self.group_indices(x), out=out, mean=mean, reference=reference
        )

    def _project_rows(self, x, group, freq, weight, bias, *, out, scratch, mean, reference):
        missing = x.isnan()
        x = torch.where(missing, mean, x)
        values = x.float().transpose(-2, -1).clamp(reference[..., :1], reference[..., -1:])
        values = values.contiguous()
        left = torch.searchsorted(reference, values)
        right = torch.searchsorted(reference, values, right=True)
        count = left.new_full((*left.shape[:-2], 1, 1), reference.size(-1))
        rank = ((left + right) * 0.5 / count).transpose(-2, -1)

        result = super()._project_rows(
            x, group, freq, weight, bias, out=out, scratch=scratch
        )
        harmonics = torch.arange(1, 5, device=x.device).float() * math.pi
        features = fourier_pairs(rank[..., group, None] * harmonics).flatten(-2)
        result += self.ecdf_lin(features.to(self.ecdf_lin.weight.dtype)).to(result.dtype)
        normalized = self.output_norm(result).to(result.dtype)
        normalized += self.nan_lin(missing[..., group].to(result.dtype))
        return normalized if out is None else out.copy_(normalized)


class LatticeBlock(Block):
    def query_projection(self, rows, length):
        # The fused gate changes BF16 rounding. Keep the checkpoint's tanh and
        # multiplication order on rows while retaining fused rotary RMSNorm.
        scaling = self.attn.sdpa.query_scaling
        if scaling is not None and scaling.gate is not None:
            query = self.attn.query(self.query_norm(rows))
            return self.attn.sdpa.scale_query(query, length)
        return super().query_projection(rows, length)

    @staticmethod
    def make_mlp(width):
        return nn.Sequential(AutocastRMSNorm(width), SwiGLU(width, 2 * width))


class LatticeRows(RowEmbedding):
    cell_class = RankedCells
    block_class = LatticeBlock
    family = "lattice_v1_1"


class BlockAttentionResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.key_gain = nn.Parameter(torch.ones(width))
        self.score = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, completed, partial):
        # Score before scaling. Reversing these operations changes BF16 predictions.
        values = torch.stack((*completed, partial), dim=-2).float()
        inverse_rms = (values.square().mean(dim=-1) + 1e-6).rsqrt()
        weight = self.key_gain.float() * self.score.weight[0].float()
        logits = (values * weight).sum(dim=-1) * inverse_rms
        return (values * logits.softmax(dim=-1).unsqueeze(-1)).sum(-2).to(partial.dtype)


def _mix(module, completed, partial):
    return module(completed, partial)


def _mixer(x):
    if (
        fused_kernels_enabled() and x.is_cuda and not torch.is_grad_enabled()
        and x.ndim == 3 and x.size(0) * x.size(1) >= 16 and x.numel() * 7 < 2**31
    ):
        try:
            from .fused import Mixer
        except ImportError:
            pass
        else:
            observe("lattice_v1_1.attn_res", "triton")
            return Mixer(x)
    observe("lattice_v1_1.attn_res", "torch")
    return _mix


class LatticeICL(LabelEmbedding):
    """Gated attention with two-layer block attention residuals."""

    def __init__(self, config):
        width = config.icl_channels
        super().__init__(width, config.task == "classification")
        self.kv_cache_format = group_setting(config.kv_cache_format, "icl")
        backend = configured_group_backend(config, "icl", native="sdpa")
        self.layers = nn.ModuleList()
        for _ in range(config.num_icl_layers):
            layer = LatticeBlock(
                width, config.num_icl_heads, QueryScaling(config.num_icl_heads),
                backend=backend, chunk=config.attention_chunk_size, site="lattice_v1_1.icl.rows",
            )
            layer.attn.gate = nn.Sequential(nn.Linear(width, width), nn.Sigmoid())
            self.layers.append(layer)
        self.attn_res_attention = nn.ModuleList(
            BlockAttentionResidual(width) for _ in self.layers[1:]
        )
        self.attn_res_ffn = nn.ModuleList(BlockAttentionResidual(width) for _ in self.layers)
        self.attn_res_output = BlockAttentionResidual(width)
        self.norm = AutocastRMSNorm(width)

    def forward(self, x, y, cache=None, *, cache_content="kv"):
        n = y.size(-1)
        if n:
            labels = self.embed_labels(y).to(x.dtype)
            x = torch.cat((x[..., :n, :] + labels, x[..., n:, :]), -2)
        mix = _mixer(x) if len(self.layers) == 12 and x.size(-1) in (256, 512) else _mix
        completed, partial = (), x
        for i, layer in enumerate(self.layers):
            if i:
                x = mix(self.attn_res_attention[i - 1], completed, partial)
            if i % 2 == 0:
                completed = (*completed, partial)
                partial = None
            kv = context_projections(
                layer, x, n, cache, ("icl", i), storage_format=self.kv_cache_format,
                site=layer.site,
            )
            if i == len(self.layers) - 1 and n:
                # The final support keys are needed even when there are no query rows.
                x = x[..., n:, :]
                completed = tuple(t[..., n:, :] for t in completed)
                partial = partial[..., n:, :]
            query = layer.query_norm(x)
            attn = layer.attn
            q = attn.scaled_query(query, kv[0].shape[-3])
            mixed = attn.sdpa(q, *kv).flatten(-2)
            update = attn.out_lin(mixed * attn.gate(query))
            partial = update if partial is None else partial + update
            partial = partial + layer.mlp(mix(self.attn_res_ffn[i], completed, partial))
            record_query_layer(layer, partial)
        return self.norm(mix(self.attn_res_output, completed, partial))
