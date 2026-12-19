# Copyright (c) 2026 the LG AI Research. All rights reserved. See LICENSE.
# Based on EXAONE-Tabular v1.5 (4e9b5fb), _inference/model/{tokens,context}.py.
"""EXAONE-Tabular 1.5 column summaries, row tokens and full-head context attention."""

import torch
from torch import nn

from ...nn.kv_cache import context_projections
from ...nn.rmsnorm import RMSNorm
from ..kumo.layers import ICLBlock, RowEmbedding
from ..kumo.modeling_kumo import KumoModel, KumoNetwork, _KumoHead
from .cells import RankCells
from .configuration_exaone_tabular_1_5 import EXAONETabular15Config
from .processing_exaone_tabular_1_5 import EXAONEContext


class LabelProjection:
    def embed_labels(self, y):
        if hasattr(self, "y_emb"):
            return self.y_emb(y) + self.label_bias
        return self.y_lin(y.unsqueeze(-1)) + self.label_bias


class SummaryRows(LabelProjection, RowEmbedding):
    cell_class = RankCells
    heads = EXAONETabular15Config.embedding_heads

    def __init__(self, config):
        super().__init__(config)
        width = config.cell_channels
        self.label_bias = nn.Parameter(torch.zeros(width))
        self.headers = nn.Parameter(torch.randn(config.column_tokens, width) * 0.02)
        self.scale = nn.Linear(config.column_tokens * width, width)
        self.norm = RMSNorm(width)

    def forward(self, x, y, categorical, cache=None):
        n = y.size(-1)
        cells = self.cell_embedding(x, categorical, n, cache)
        if n:
            cells = torch.cat((
                cells[..., :n, :, :] + self.embed_labels(y).unsqueeze(-2),
                cells[..., n:, :, :],
            ), -3)
        tokens = self.readout_token.expand(*cells.shape[:-2], *self.readout_token.shape)
        count = self.headers.size(0) if n else 0
        if n:
            headers = self.headers.expand(*cells.shape[:-3], x.size(-1), -1, -1)
        for i, (column, row) in enumerate(zip(self.col_blocks, self.row_blocks, strict=True)):
            features = cells.transpose(-2, -3)
            if n:
                features = torch.cat((headers, features), -2)
            kv = context_projections(
                column, features, n + count, cache, ("column_attention", i),
                dtype=self.kv_cache_dtype, site=column.output_block.attn.sdpa.site,
            )
            features = column(features, kv, inplace=not torch.is_grad_enabled())
            headers, cells = features.split((count, x.size(-2)), -2)
            last = i == len(self.col_blocks) - 1
            if last:
                if n:
                    scale = self.scale(headers.flatten(-2)).float() + 1
                    if cache is not None:
                        cache["column_scale"] = scale
                else:
                    scale = cache["column_scale"]
                cells = cells * scale.unsqueeze(-2)
            # Column summary rows never participate in within-row attention.
            sequence = torch.cat((tokens, cells.transpose(-2, -3)), -2)
            length = tokens.size(-2) if last else sequence.size(-2)
            result = self._mix_rows(row, sequence, length, inplace=not torch.is_grad_enabled())
            if last:
                return self.norm(result).flatten(-2)
            tokens, cells = result.split((tokens.size(-2), x.size(-1)), -2)


class FullContext(LabelProjection, ICLBlock):
    def __init__(self, config):
        super().__init__(config)
        self.label_bias = nn.Parameter(torch.zeros(config.icl_channels))
        self.norm = RMSNorm(config.icl_channels)


class ResidualHead(nn.Module):
    def __init__(self, width, outputs):
        super().__init__()
        self.hidden = nn.Sequential(
            RMSNorm(width),
            nn.Linear(width, 2 * width, bias=False),
            nn.GELU(),
            nn.Linear(2 * width, width, bias=False),
        )
        self.output = nn.Linear(width, outputs)

    def forward(self, rows):
        return self.output(rows + self.hidden(rows))


class EXAONENetwork(KumoNetwork):
    row_class = SummaryRows
    icl_class = FullContext
    head_class = ResidualHead


class EXAONETabular15Backbone(KumoModel):
    config_class = EXAONETabular15Config
    network_class = EXAONENetwork


class _EXAONEHead(EXAONETabular15Backbone, _KumoHead):
    context_class = EXAONEContext

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        from safetensors.torch import load_file

        from .checkpoint import convert_weights

        config = cls.config_class(task=cls.task, **options)
        return cls._load_network(config, convert_weights(load_file(path), config))


class EXAONETabular15ForTabClassification(_EXAONEHead):
    task = "classification"


class EXAONETabular15ForTabRegression(_EXAONEHead):
    task = "regression"
    supports_distribution = True
