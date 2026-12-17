# Adapted from Prior Labs TabPFN e1a3550. See LICENSE and NOTICE.
# Copyright (c) Prior Labs GmbH 2026.
"""From grouped cells to row tokens for TabPFN-3 and 3.5."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .layers import RotaryEmbedding, SoftmaxScalingMLP
from .runtime import chunked_evaluate_maybe_inplace


class InducedSelfAttentionBlock(nn.Module):
    """Summarize a column's support rows, then condition every cell on the summary."""

    def __init__(self, config, block_cls, norm_factory, **factory_kwargs):
        super().__init__()
        width = config.embed_dim
        heads = config.dist_embed_num_heads
        options = dict(
            emsize=width,
            nhead=heads,
            dim_feedforward=width * config.ff_factor,
            norm_factory=norm_factory,
            **factory_kwargs,
        )
        self.cross_attn_block1 = block_cls(
            **options,
            softmax_scaling_layer=SoftmaxScalingMLP(
                num_heads=heads,
                head_dim=width // heads,
                n_hidden=config.softmax_scaling_mlp_hidden_dim,
            ),
        )
        self.cross_attn_block2 = block_cls(**options)
        self.inducing_vectors = nn.Parameter(
            torch.empty(config.dist_embed_num_inducing_points, width)
        )
        nn.init.trunc_normal_(self.inducing_vectors, std=0.02)

    def summarize(self, support: Tensor, **options) -> Tensor:
        vectors = self.inducing_vectors.unsqueeze(0).expand(support.size(0), -1, -1)
        return self.cross_attn_block1(vectors, support, **options)

    def _condition(self, cells, train_rows, cached_hidden, **options):
        if cached_hidden is None:
            hidden = self.summarize(cells[:, :train_rows], **options)
        else:
            hidden = cached_hidden.to(cells.dtype)
        return self.cross_attn_block2(cells, hidden, **options)

    def forward(
        self,
        cells: Tensor,
        train_rows: int | None,
        *,
        save_peak_memory_factor: int | None,
        cached_hidden: Tensor | None = None,
        return_hidden: bool = False,
        **options,
    ) -> tuple[Tensor, Tensor | None]:
        batch, rows, columns, width = cells.shape
        flat = cells.transpose(1, 2).contiguous().view(batch * columns, rows, width)
        if return_hidden:
            hidden = self.summarize(flat[:, :train_rows], **options)
            output = self.cross_attn_block2(flat, hidden, **options)
            hidden = hidden.detach()
        else:
            hidden = None
            output = chunked_evaluate_maybe_inplace(
                self._condition,
                flat,
                save_peak_memory_factor,
                residual=False,
                batch_dims=1,
                train_rows=train_rows,
                cached_hidden=cached_hidden,
                **options,
            )
        result = output.reshape(batch, columns, rows, width).transpose(1, 2)
        return result.contiguous(), hidden


class FeatureDistributionEmbedder(nn.Module):
    """Column blocks for both the full-table pass and bounded-memory replay."""

    def __init__(self, config, block_cls, norm_factory, **factory_kwargs):
        super().__init__()
        self.layers = nn.ModuleList(
            InducedSelfAttentionBlock(config, block_cls, norm_factory, **factory_kwargs)
            for _ in range(config.dist_embed_num_blocks)
        )

    def support_summaries(self, cells: Tensor, **options) -> list[Tensor]:
        """Compute one summary per block without running the last cell update."""
        batch, rows, columns, width = cells.shape
        flat = cells.transpose(1, 2).contiguous().view(batch * columns, rows, width)
        summaries = []
        for i, layer in enumerate(self.layers):
            hidden = layer.summarize(flat, **options)
            summaries.append(hidden.reshape(batch, columns, -1, width))
            if i + 1 < len(self.layers):
                flat = layer.cross_attn_block2(flat, hidden, **options)
        return summaries

    def forward(
        self,
        cells: Tensor,
        train_rows: int,
        *,
        save_peak_memory_factor: int | None,
        force_recompute_layer: bool,
        cached_hidden: list[Tensor] | None,
        return_hidden: bool,
        **options,
    ) -> tuple[Tensor, list[Tensor] | None]:
        if return_hidden and force_recompute_layer:
            raise ValueError("Cannot collect hidden states while recomputing layers")
        summaries = [] if return_hidden else None
        for i, layer in enumerate(self.layers):
            if force_recompute_layer:
                cells, _ = checkpoint(
                    layer,
                    cells,
                    train_rows,
                    use_reentrant=False,
                    save_peak_memory_factor=save_peak_memory_factor,
                    **options,
                )
            else:
                cells, hidden = layer(
                    cells,
                    train_rows,
                    save_peak_memory_factor=save_peak_memory_factor,
                    cached_hidden=None if cached_hidden is None else cached_hidden[i],
                    return_hidden=return_hidden,
                    **options,
                )
                if summaries is not None:
                    summaries.append(hidden)
        return cells, summaries


class ColumnAggregator(nn.Module):
    """Pool each row into class tokens, querying only those tokens in the final block."""

    def __init__(
        self, config, block_cls, norm_factory, *, use_rope=True, **factory_kwargs
    ):
        super().__init__()
        width = config.embed_dim
        heads = config.feat_agg_num_heads
        self.num_cls_tokens = config.feat_agg_num_cls_tokens
        self.blocks = nn.ModuleList(
            block_cls(
                emsize=width,
                nhead=heads,
                dim_feedforward=width * config.ff_factor,
                norm_factory=norm_factory,
                **factory_kwargs,
            )
            for _ in range(config.feat_agg_num_blocks)
        )
        self.rope = (
            RotaryEmbedding(
                dim=width // heads,
                theta=int(config.feat_agg_rope_base),
                interleaved=False,
            )
            if use_rope
            else None
        )
        self.cls_tokens = nn.Parameter(torch.empty(self.num_cls_tokens, width))
        nn.init.trunc_normal_(self.cls_tokens, std=0.02)
        self.out_ln = norm_factory(width)

    def forward(
        self,
        cells: Tensor,
        *,
        save_peak_memory_factor: int | None,
        force_recompute_layer: bool,
        **options,
    ) -> Tensor:
        batch, rows, _, width = cells.shape
        tokens = self.cls_tokens.expand(batch, rows, self.num_cls_tokens, width).to(
            cells.device
        )
        x = torch.cat((tokens, cells), dim=2)
        for block in self.blocks[:-1]:
            if force_recompute_layer:
                x = checkpoint(
                    block,
                    x,
                    self.rope,
                    save_peak_memory_factor,
                    use_reentrant=False,
                    **options,
                )
            else:
                x = block(
                    x,
                    rope=self.rope,
                    save_peak_memory_factor=save_peak_memory_factor,
                    **options,
                )
        queries = x[..., : self.num_cls_tokens, :]
        cross = self.blocks[-1].forward_cross
        if force_recompute_layer:
            out = checkpoint(
                cross, queries, x, self.rope, use_reentrant=False, **options
            )
        else:
            out = cross(queries, x, self.rope, **options)
        return self.out_ln(out)


class TabPFNRowEncoder(nn.Module):
    """Shared column and row passes. Each generation groups and projects its own inputs."""

    def _process_col_chunk(
        self,
        *,
        x_grouped_chunk_BNCjG: Tensor,
        y_col_emb_BNE: Tensor | None,
        num_train: int,
        enable_torch_compile: bool = False,
    ) -> list[Tensor]:
        cells = self.x_embed(x_grouped_chunk_BNCjG)
        if y_col_emb_BNE is not None and num_train > 0:
            cells = cells + y_col_emb_BNE.unsqueeze(2)
        options = {"enable_torch_compile": True} if enable_torch_compile else {}
        return self.feature_distribution_embedder.support_summaries(cells, **options)

    def _process_row_chunk(
        self,
        x_grouped_chunk_BRjCG: Tensor,
        y_col_emb: Tensor | None,
        chunk_start: int,
        chunk_end: int,
        effective_num_train: int,
        precomputed_hidden: list[Tensor] | None,
        save_peak_memory_factor: int | None,
        *,
        force_recompute_layer: bool,
        return_inducing_hidden: bool,
        is_full_path: bool,
        enable_torch_compile: bool = False,
    ) -> tuple[Tensor, list[Tensor] | None]:
        count = max(0, min(effective_num_train - chunk_start, chunk_end - chunk_start))
        cells = self.x_embed(x_grouped_chunk_BRjCG)
        if y_col_emb is not None and count:
            labels = y_col_emb[:, chunk_start : chunk_start + count]
            cells[:, :count] = cells[:, :count] + labels.unsqueeze(2)

        options = {"enable_torch_compile": True} if enable_torch_compile else {}
        recompute = force_recompute_layer and is_full_path
        cells, hidden = self.feature_distribution_embedder(
            cells,
            count,
            cached_hidden=precomputed_hidden,
            save_peak_memory_factor=save_peak_memory_factor if is_full_path else None,
            force_recompute_layer=recompute,
            return_hidden=return_inducing_hidden and is_full_path,
            **options,
        )
        rows = self.column_aggregator(
            cells,
            save_peak_memory_factor=save_peak_memory_factor,
            force_recompute_layer=recompute,
            **options,
        )
        return rows, hidden
