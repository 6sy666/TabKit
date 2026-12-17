# Adapted from Prior Labs TabPFN e1a3550. See LICENSE and NOTICE.
# Copyright (c) Prior Labs GmbH 2026.
"""TabPFN-3 linear cell embedding and support-conditioned row encoding."""

from __future__ import annotations

import logging as _logging

import torch
from torch import nn

from ...compilation import compile_region
from .._tabpfn_shared.cache import TabPFNCache
from .._tabpfn_shared.encoding import (
    _generate_nan_and_inf_indicator,
    _impute_nan_and_inf_with_mean,
    embed_targets,
    prepare_targets,
)
from .._tabpfn_shared.row_encoder import TabPFNRowEncoder
from .._tabpfn_shared.runtime import PerformanceOptions, is_oom_error

_logger = _logging.getLogger(__name__)


class TabPFN3RowEncoder(TabPFNRowEncoder):
    def _preprocess_raw(
        self,
        x_RiBC: torch.Tensor,
        num_train: int,
        scaler_cache: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        """NaN indicator capture → imputation → standardisation → transpose.

        When *scaler_cache* is provided the scaler is applied without refitting
        (inference mode); otherwise it is fitted on the first *num_train* rows
        *after* imputation, so the statistics are finite even when the raw input
        carried +/-inf (the ``passthrough_inf`` path).

        Returns ``(x_BRiC, nan_ind_BRiC, scaler_stats)`` where the first two are
        of shape ``(B, Ri, C)`` and ``scaler_stats`` is the (finite) scaler cache
        used for the standardisation. Returning it lets the caller store exactly
        these statistics in the inference cache, so test rows are standardised
        with the same statistics the train rows were — see :meth:`forward`.
        """
        nan_ind_BRiC: torch.Tensor | None = None
        if self.use_nan_indicators:
            # Note: Indicators need to be computed before imputation.
            nan_indicator_RiBC = _generate_nan_and_inf_indicator(x_RiBC)
            nan_ind_BRiC = nan_indicator_RiBC.transpose(0, 1)

        x_RiBC, _ = _impute_nan_and_inf_with_mean(x_RiBC, num_train, scaler_cache)
        if scaler_cache is None:
            # Fit on the imputed train rows (matching ``__call__``'s split), so the
            # returned statistics are exactly those applied here and can be reused.
            fit_data = x_RiBC[:num_train] if num_train > 0 else x_RiBC
            scaler_cache = self.standard_scaler.fit(fit_data)
        x_RiBC = self.standard_scaler.transform(x_RiBC, fitted_cache=scaler_cache)
        x_BRiC = x_RiBC.transpose(0, 1)

        return x_BRiC, nan_ind_BRiC, scaler_cache

    def _group_features(
        self,
        x_BRiC: torch.Tensor,
        nan_ind_BRiC: torch.Tensor | None,
    ) -> torch.Tensor:
        """Build the full grouped + indicator-concatenated tensor."""
        size = self.feature_group_size
        x_grouped = [torch.roll(x_BRiC, shifts=-(2**i), dims=2) for i in range(size)]
        x_grouped = torch.stack(x_grouped, dim=-1)
        if nan_ind_BRiC is not None:
            ind_grouped = [
                torch.roll(nan_ind_BRiC, shifts=-(2**i), dims=2) for i in range(size)
            ]
            ind_grouped = torch.stack(ind_grouped, dim=-1)
            x_grouped = torch.cat([x_grouped, ind_grouped], dim=-1)
        return x_grouped

    def _compute_all_inducing_hidden(
        self,
        dist_embedder_layers: nn.ModuleList,
        x_grouped_BRiCG: torch.Tensor,
        num_train: int,
        y_col_emb_BNE: torch.Tensor | None,
        col_chunk_size: int,
        *,
        enable_torch_compile: bool,
    ) -> list[torch.Tensor]:
        """Pre-compute inducing hidden states for every dist-embedder block.

        Processes columns in chunks of *col_chunk_size* to avoid
        materialising ``(B*C_out, N_train, embedding_size)`` all at once.

        Returns one ``(B*C, num_inducing, embedding_size)`` tensor per block.
        """
        num_columns = x_grouped_BRiCG.shape[2]
        num_blocks = len(dist_embedder_layers)
        # I: num inducing vectors.
        # Collect (B, Cj, I, E) per column-chunk, per block
        hidden_per_block: list[list[torch.Tensor]] = [[] for _ in range(num_blocks)]

        x_grouped_train_BNCG = x_grouped_BRiCG[:, :num_train]

        for c0 in range(0, num_columns, col_chunk_size):
            c1 = min(c0 + col_chunk_size, num_columns)
            x_grouped_chunk_BNCjG = x_grouped_train_BNCG[:, :, c0:c1]
            if enable_torch_compile:
                torch._dynamo.mark_dynamic(x_grouped_chunk_BNCjG, index=0)
                torch._dynamo.mark_dynamic(x_grouped_chunk_BNCjG, index=1)
                # Will compile two versions: one with cols dynamic and one with
                # cols static for the fixed chunk size.
                if (c1 - c0) != col_chunk_size:
                    torch._dynamo.mark_dynamic(x_grouped_chunk_BNCjG, index=2)

            chunk_outputs_BCjIE = self._process_col_chunk(
                enable_torch_compile=enable_torch_compile,
                x_grouped_chunk_BNCjG=x_grouped_chunk_BNCjG,
                y_col_emb_BNE=y_col_emb_BNE,
                num_train=num_train,
            )
            for blk_idx, h in enumerate(chunk_outputs_BCjIE):
                hidden_per_block[blk_idx].append(h)

        # Concatenate and flatten column chunks (B * C_out, I, E) per block.
        return [torch.cat(chunks, dim=1).flatten(0, 1) for chunks in hidden_per_block]

    @compile_region(row_dim=0)
    def _preprocess_and_group(
        self,
        rows_RiBC: torch.Tensor,
        y: torch.Tensor,
        num_train: int,
        scaler_cache: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        """Preprocess rows, embed y for the col stage, and group features.

        Combines the three pre-chunk-loop steps into one compiled pass.
        Returns the grouped x of shape `(B, Ri, C, G)` tensor, optionally
        the `(B, N_train, E)` y embedding, and the scaler statistics fitted
        during preprocessing (for reuse in the inference cache).
        """
        B = rows_RiBC.shape[1]
        x_BRiC, nan_ind_BRiC, scaler_stats = self._preprocess_raw(
            rows_RiBC, num_train, scaler_cache
        )
        y_col_emb_BNE: torch.Tensor | None = None
        if scaler_cache is None and num_train > 0:
            y_col_BN = prepare_targets(y, num_train, B, self.task_type)
            y_col_emb_BNE = embed_targets(self.col_y_encoder, y_col_BN, self.task_type)

        x_grouped_BRiCG = self._group_features(x_BRiC, nan_ind_BRiC)
        return x_grouped_BRiCG, y_col_emb_BNE, scaler_stats

    def encode_rows(
        self,
        x_RiBC: torch.Tensor,
        y: torch.Tensor,
        task_type: str,
        *,
        performance_options: PerformanceOptions,
        return_inducing_hidden: bool,
        kv_cache: TabPFNCache | None,
        x_is_test_only: bool,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None, dict[str, torch.Tensor]]:
        """Stages 0-2: feature embedding, distribution embedding, column aggregation.

        Handles all three computation paths (cache / chunked / full) and returns
        ``(x_BRiClE, inducing_hidden, scaler_stats)``.  ``inducing_hidden`` is
        ``None`` unless ``return_inducing_hidden`` is True (full path) or
        row-chunking is active (chunked path, where it is always computed as an
        intermediate).  ``scaler_stats`` is the scaler cache fitted during
        preprocessing (on the cache-consumption path it is the passed-in cache).
        """
        if performance_options.enable_torch_compile:
            torch._dynamo.mark_dynamic(x_RiBC, index=[0, 1, 2])
        num_train = y.shape[0]
        if performance_options.use_chunkwise_inference and not self.training:
            # A chunk holds a fixed number of cells summed over the batch, so a batch
            # of ensemble members costs the memory of a single one and narrow inputs
            # take more rows per chunk.
            _, batch, columns = x_RiBC.shape
            row_chunk_size = max(1, self.inference_chunk_cells // (batch * columns))
            col_chunk_size = self.inference_col_chunk_size
        else:
            row_chunk_size = None
            col_chunk_size = None

        force_recompute_layer = performance_options.force_recompute_layer
        save_peak_memory_factor = performance_options.save_peak_memory_factor

        if kv_cache is not None and not kv_cache.is_empty():
            rows_RiBC = x_RiBC if x_is_test_only else x_RiBC[num_train:]
            scaler_cache = kv_cache.scaler_cache
            precomputed_hidden: list[torch.Tensor] | None = kv_cache.inducing_hidden
            effective_num_train = 0
        else:
            rows_RiBC = x_RiBC
            scaler_cache = None
            precomputed_hidden = None
            effective_num_train = num_train

        # --- Preprocess + y col-embed + feature grouping (single compiled pass). ---
        x_grouped_BRiCG, y_col_emb_BNE, scaler_stats = self._preprocess_and_group(
            rows_RiBC, y, num_train, scaler_cache,
            enable_torch_compile=performance_options.enable_torch_compile,
        )
        num_rows, C = x_grouped_BRiCG.shape[1], x_grouped_BRiCG.shape[2]

        # --- Phase 1: compute inducing hidden when chunking w/o a pre-built cache. ---
        use_chunks = row_chunk_size is not None and row_chunk_size < num_rows

        if use_chunks and precomputed_hidden is None:
            eff_col_chunk = col_chunk_size if col_chunk_size is not None else C
            while True:
                try:
                    precomputed_hidden = self._compute_all_inducing_hidden(
                        self.feature_distribution_embedder.layers,
                        x_grouped_BRiCG,
                        num_train,
                        y_col_emb_BNE,
                        eff_col_chunk,
                        enable_torch_compile=performance_options.enable_torch_compile,
                    )
                    break
                except RuntimeError as e:
                    if not is_oom_error(e) or eff_col_chunk <= 1:
                        raise
                    torch.cuda.empty_cache()
                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    eff_col_chunk //= 2
                    _logger.warning("OOM: halving col_chunk_size to %d", eff_col_chunk)
                    self.inference_col_chunk_size = eff_col_chunk

        # --- Shared per-chunk loop: embed → dist-embedder → column-aggregator ---
        # When not chunking, the single iteration covers all rows. force_recompute_layer
        # and return_hidden only apply on the full path (see below).
        is_full_path = not use_chunks and precomputed_hidden is None
        effective_chunk_size = row_chunk_size if use_chunks else num_rows

        while True:
            parts: list[torch.Tensor] = []
            inducing_hidden: list[torch.Tensor] | None = None
            try:
                for row_chunk_start in range(0, num_rows, effective_chunk_size):
                    row_chunk_end = min(
                        row_chunk_start + effective_chunk_size, num_rows
                    )
                    x_grouped_chunk = x_grouped_BRiCG[:, row_chunk_start:row_chunk_end]
                    if performance_options.enable_torch_compile:
                        torch._dynamo.mark_dynamic(x_grouped_chunk, index=0)
                        torch._dynamo.mark_dynamic(x_grouped_chunk, index=2)
                        # Will compile two versions: One with dynamic rows and
                        # one with static rows for the fixed chunk size.
                        if (row_chunk_end - row_chunk_start) != row_chunk_size:
                            torch._dynamo.mark_dynamic(x_grouped_chunk, index=1)

                    row_embedding_chunk, chunk_hidden = self._process_row_chunk(
                        enable_torch_compile=performance_options.enable_torch_compile,
                        x_grouped_chunk_BRjCG=x_grouped_chunk,
                        y_col_emb=y_col_emb_BNE,
                        chunk_start=row_chunk_start,
                        chunk_end=row_chunk_end,
                        effective_num_train=effective_num_train,
                        precomputed_hidden=precomputed_hidden,
                        save_peak_memory_factor=save_peak_memory_factor,
                        force_recompute_layer=force_recompute_layer,
                        return_inducing_hidden=return_inducing_hidden,
                        is_full_path=is_full_path,
                    )
                    if chunk_hidden is not None:
                        inducing_hidden = chunk_hidden
                    parts.append(row_embedding_chunk)
                break
            except RuntimeError as e:
                if not is_oom_error(e) or not use_chunks or effective_chunk_size <= 1:
                    raise
                parts.clear()
                torch.cuda.empty_cache()
                effective_chunk_size //= 2
                _logger.warning(
                    "OOM: halving row_chunk_size to %d", effective_chunk_size
                )
                # Stored as cells summed over the batch, as it is configured.
                self.inference_chunk_cells = effective_chunk_size * batch * columns

        if use_chunks:
            inducing_hidden = precomputed_hidden
        x_BRiClE = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        return x_BRiClE, inducing_hidden, scaler_stats

    # V3 compiles an entire chunk. V3.5 compiles each attention/MLP region.
    _process_col_chunk = compile_region(TabPFNRowEncoder._process_col_chunk, row_dim=1)
    _process_row_chunk = compile_region(TabPFNRowEncoder._process_row_chunk, row_dim=1)
