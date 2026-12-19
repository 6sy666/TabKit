# Copyright (C) 2026 Xiaomi Corporation. SPDX-License-Identifier: Apache-2.0
# Adapted from xiaomi-research/xiaomi-tabldm at 544706e, v2/_model/encoder.py
# and moe.py. See ../tabldm/LICENSE-Xiaomi.txt and ../kumo/LICENSE-Kumo.txt.
"""TabLDM v2 uses a second grouping of the same cell projections and sparse ICL layers."""

import torch
from torch import nn

from ..kumo.layers import CellEmbedding, ICLBlock, RowEmbedding
from ..kumo.modeling_kumo import KumoModel, KumoNetwork, _KumoHead
from ..tabldm.experts import SparseMoEFeedForward
from .configuration_tabldm_v2 import TabLDMv2Config
from .processing_tabldm_v2 import TabLDMv2Context


class DualStreamCells(CellEmbedding):
    def __init__(self, width):
        super().__init__(width)
        self.dual_gate = nn.Parameter(torch.zeros(()))

    def forward(self, x, categorical, ncontext, cache, *, out=None):
        missing = x.isnan()
        filled = torch.where(missing, self.support_mean(x, ncontext, cache), x)
        local = self.group_indices(x)
        cells = self.embed_group(filled, categorical, missing, local, out=out)
        width = x.size(-1)
        # Three slots, including the anchor. Both projections share the imputation mean.
        wide = local
        if width > 3:
            span = min(width - 1, TabLDMv2Config.max_span)
            wide = (local[:, :1] + local.new_tensor([0, round(span**0.5), span])) % width
        gate = self.dual_gate.to(cells.dtype)
        if out is None:
            return cells + gate * self.embed_group(filled, categorical, missing, wide)
        # Both streams round the projection bias to the workspace dtype before
        # adding the missing indicator. Bound the second stream by row tiles.
        chunk = max(1, (1 << 16) // (x.numel() // x.size(-2)))
        for start in range(0, x.size(-2), chunk):
            rows = slice(start, start + chunk)
            part = cells[..., rows, :, :]
            update = self.embed_group(
                filled[..., rows, :], categorical, missing[..., rows, :], wide,
                out=torch.empty_like(part),
            )
            part.add_(gate * update)
        return cells


class DualStreamRows(RowEmbedding):
    cell_class = DualStreamCells


class SparseICL(ICLBlock):
    def __init__(self, config):
        super().__init__(config)
        width = config.icl_channels
        for block in self.layers[-config.moe_layers:]:
            block.mlp = nn.Sequential(
                block.mlp[0], SparseMoEFeedForward(width, 2 * width, config)
            )


class TabLDMv2Network(KumoNetwork):
    row_class = DualStreamRows
    icl_class = SparseICL


class TabLDMv2Backbone(KumoModel):
    config_class = TabLDMv2Config
    network_class = TabLDMv2Network


class _TabLDMv2Head(TabLDMv2Backbone, _KumoHead):
    context_class = TabLDMv2Context

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        config = cls.config_class(task=cls.task, **options)
        return cls._load_network(config, raw["state_dict"])


class TabLDMv2ForTabClassification(_TabLDMv2Head):
    # The support-fitted sklearn quantile view has no differentiable query path.
    tensor_query_requires = None
    task = "classification"


class TabLDMv2ForTabRegression(_TabLDMv2Head):
    task = "regression"
    supports_distribution = True
