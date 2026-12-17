# Adapted from Prior Labs TabPFN e1a3550. See ../_tabpfn_shared/LICENSE and NOTICE.
"""TabPFN v2 input encoding and backbone.

Column embeddings come from the seeded RNG on the fitting device.
The explicit KV cache retains those embeddings when moved to another device.

Although the transformer layers have been renamed/restructured relative to the base
architecture, checkpoints trained with the base architecture can still be loaded: see
:meth:`TabPFNV2.load_state_dict`, which translates the old key names on the fly.

Copyright (c) Prior Labs GmbH 2025.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import torch
from torch import nn
from typing_extensions import override

from ...nn.readout import MLPReadout
from .._tabpfn_shared.cache import KVCache
from .._tabpfn_shared.runtime import (
    TorchStandardScaler,
    pad_rows_with_nan,
    torch_nanmean,
)
from .._tabpfn_shared.v2_block import TabPFNBlock
from .._tabpfn_shared.v2_layers import (
    ArchitectureConfig,
    TabPFNV2Network,
    select_features,
    translate_legacy_weights,
)

# Indicator values appended to the feature/target encodings to flag the original
# location of NaN / +Inf / -Inf cells (these match the base architecture's encoder).
NAN_INDICATOR = -2.0
INFINITY_INDICATOR = 2.0
NEG_INFINITY_INDICATOR = 4.0

# The feature/target encodings are concatenated with their NaN/Inf indicators before
# the linear projection, doubling the number of features fed into the projection.
ENCODING_SIZE_MULTIPLIER = 2


@dataclass
class TabPFNV2Config(ArchitectureConfig):
    """Configuration for the TabPFN v2 architecture."""

    name: str = "TabPFN-v2"
    emsize: int = 192
    nlayers: int = 12
    nhead: int = 6
    """Number of key/value heads to use for per-column-inter-row attention."""

    features_per_group: Literal[1, 2] = 2
    """If > 1, the features will be grouped into groups of this size and the attention
    is across groups."""

    seed: int = 0
    """Seed used to generate the per-column positional embeddings."""


class LowerPrecisionLayerNorm(torch.nn.LayerNorm):
    """Keep FP16 inputs in their dtype for narrow LayerNorm layers."""

    @override
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.dtype == torch.float16 and sum(self.normalized_shape) < 512:
            with torch.amp.autocast(input.device.type, enabled=False):
                return super().forward(input)

        return super().forward(input)


@dataclasses.dataclass
class TabPFNV2Cache(KVCache):
    """Explicit KV cache for the TabPFN v2 architecture.

    Attributes:
        kv: Per-block train key/value projections for the between-cells attention
            (only the first multi-query-attention head is stored).
        feature_cache: The fitted feature-preprocessing statistics (constant-feature
            mask, imputation means, standard-scaler mean/std and feature-group scaling),
            so test rows can be preprocessed using the training statistics without
            refitting. See :meth:`TabPFNV2._embed_features`.
        test_y_embedding: The embedded all-NaN target column for a single test row,
            of shape ``(batch_size, num_targets)``. Broadcast across all test rows to
            form the target column of the transformer input.
        train_shape: ``(batch_size, num_train)``.
    """

    feature_cache: dict[str, torch.Tensor] | None = None
    test_y_embedding: torch.Tensor | None = None
    train_shape: tuple[int, int] = (0, 0)

    @override
    def to(self, device: torch.device | str) -> TabPFNV2Cache:
        """Move all cached tensors to the given device. Returns a new cache."""
        return TabPFNV2Cache(
            kv=self._kv_to(device),
            feature_cache=self._dict_of_tensors_to(self.feature_cache, device),
            test_y_embedding=(
                None
                if self.test_y_embedding is None
                else self.test_y_embedding.to(device)
            ),
            train_shape=self.train_shape,
        )


class TabPFNV2(TabPFNV2Network):
    """TabPFN V2 with post-layernorm and self-attention on test-items."""

    def __init__(
        self,
        *,
        config: TabPFNV2Config,
        n_out: int = 1,
        feature_positional_embedding: Literal["subspace"] | None = "subspace",
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ):
        """Initializes the PerFeatureTransformer module.

        The feature and target preprocessing (NaN/Inf handling, standard scaling,
        constant-feature removal, feature-group normalization and the optional
        multiclass target densification) is implemented functionally in
        :meth:`_embed_features` / :meth:`_embed_targets`, matching the base
        architecture's encoder pipeline. The only learnable parts are the two linear
        projections into the embedding space (``feature_group_embedder`` and
        ``target_embedder``).

        Args:
            config: The model hyperparameters.
            n_out: The number of outputs the model should produce.
            feature_positional_embedding: The positional embedding type to use.
                The  positional embedding is added to the features to help the model
                distinguish them. Currently, only "subspace" is supported.
            device: The device to use for the layer parameters.
            dtype: The data type to use for the layer parameters.
        """
        super().__init__()
        if feature_positional_embedding != "subspace":
            raise ValueError("Currently only 'subspace' is supported.")
        self.input_size = config.emsize
        self.hidden_size = self.input_size * 4
        self.features_per_group = config.features_per_group
        self.n_out = n_out
        # The (ordinal) classification targets are densified with the unique training
        # labels iff the base architecture would have added a multiclass target encoder
        # step, i.e. for classification (max_num_classes >= 2).
        self.use_multiclass_target_encoding = config.max_num_classes >= 2

        device_and_dtype = {"device": device, "dtype": dtype}
        self.feature_group_embedder = nn.Linear(
            ENCODING_SIZE_MULTIPLIER * config.features_per_group,
            config.emsize,
            bias=False,
            **device_and_dtype,
        )
        self.target_embedder = nn.Linear(
            ENCODING_SIZE_MULTIPLIER, config.emsize, **device_and_dtype
        )
        self.standard_scaler = TorchStandardScaler()
        self.blocks = nn.ModuleList(
            TabPFNBlock(
                norm=partial(LowerPrecisionLayerNorm, elementwise_affine=False),
                emsize=config.emsize,
                nhead=config.nhead,
                dim_feedforward=self.hidden_size,
                device=device,
                dtype=dtype,
            )
            for _ in range(config.nlayers)
        )
        self.output_projection = MLPReadout(self.input_size, n_out, hidden=self.hidden_size)
        self.feature_positional_embedding_embeddings = nn.Linear(
            self.input_size // 4, self.input_size
        )
        self.seed = config.seed
        self._do_encoder_nan_check = True
        # TODO(Phil): This is here to not fail the memory computation. We should make
        # this a proper API.
        self.ninp = config.emsize
        self.emsize = config.emsize
        self.nhead = config.nhead

    @override
    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        """Load a state dict, translating old base-architecture key names if needed.

        Checkpoints trained with the multi-file ``base`` architecture use a different
        naming convention (and layout) for the transformer blocks and the decoder.
        """
        has_base_keys = any(
            k.startswith(("transformer_encoder.", "decoder_dict.")) for k in state_dict
        )
        if has_base_keys:
            state_dict = _replace_keys_from_base_architecture(
                dict(state_dict), num_heads=self.nhead, hidden_width=self.emsize
            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def add_column_embeddings(
        self, x_BRCX: torch.Tensor, feature_cache: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Use the same positional embeddings for context and query columns."""
        if feature_cache is not None and "column_embeddings" in feature_cache:
            return x_BRCX + feature_cache["column_embeddings"][None, None]
        # Tracing for Onnx export can't trace the Generator below, so we use the default
        # RNG.
        if torch.jit.is_tracing():
            generator = None
        else:
            generator = torch.Generator(device=x_BRCX.device).manual_seed(self.seed)
        num_cols, encoding_size = x_BRCX.shape[2], x_BRCX.shape[3]
        embs = torch.randn(
            (num_cols, encoding_size // 4),
            device=x_BRCX.device,
            dtype=x_BRCX.dtype,
            generator=generator,
        )
        embs = self.feature_positional_embedding_embeddings(embs)
        if feature_cache is not None:
            feature_cache["column_embeddings"] = embs
        return x_BRCX + embs[None, None]

    def _pad_and_group_features(
        self, x_RBC: torch.Tensor
    ) -> tuple[torch.Tensor, int, int, int]:
        """Pad and group the raw feature tensor for preprocessing.

        Returns ``(x_RSF, num_feature_groups, num_rows, batch_size)`` where
        ``S = batch_size * num_feature_groups`` and ``F = features_per_group``.
        """
        num_rows, batch_size = x_RBC.shape[:2]
        x_RSF, num_feature_groups = _pad_and_reshape_feature_groups(
            x_RBC, self.features_per_group
        )
        return x_RSF, num_feature_groups, num_rows, batch_size

    def _embed_features(
        self,
        x_RSF: torch.Tensor,
        *,
        num_train_labels: int,
        num_feature_groups: int,
        batch_size: int,
        feature_cache: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Preprocess and embed the (grouped) features, adding column embeddings.

        Feature encoder pipeline:
        remove-constant-features -> NaN/Inf indicator -> impute -> standard-scale ->
        feature-group normalization -> linear projection. The constant-feature mask and
        the feature-group statistics are fitted over all rows; the imputation means and
        the standard-scaler statistics are fitted on the training rows only (both
        matching the original architecture).

        When ``feature_cache`` is provided (the cached-inference path), the fitted
        statistics are reused instead of being refitted, so test rows are preprocessed
        with the training statistics.

        Returns ``(embedded_x_BRGX, feature_cache)``.
        """
        fitting = feature_cache is None

        column_selection_mask = (
            _constant_feature_mask(x_RSF)
            if fitting
            else feature_cache["column_selection_mask"]
        )
        x_RSF = _remove_constant_features(x_RSF, column_selection_mask)

        # The NaN/Inf indicators must be captured before imputation.
        nan_indicator_RSF = _generate_nan_and_inf_indicator(x_RSF)

        # Impute, then standard-scale. The imputation mean ignores NaN/Inf, while the
        # standard-scaler statistics are computed on the (imputed) training rows.
        feature_means = None if fitting else feature_cache["feature_means"]
        x_RSF, feature_means = _impute_nan_and_inf_with_mean(
            x_RSF, num_train_labels, feature_means
        )
        if fitting:
            scaler_stats = self.standard_scaler.fit(x_RSF[:num_train_labels])
        else:
            scaler_stats = {
                "mean": feature_cache["scaler_mean"],
                "std": feature_cache["scaler_std"],
            }
        x_RSF = self.standard_scaler.transform(x_RSF, fitted_cache=scaler_stats)

        # Feature-group normalization (fit over all rows, matching the base).
        if fitting:
            ng_non_constant_mask, ng_num_used_features = _fit_feature_group_scaling(
                x_RSF
            )
        else:
            ng_non_constant_mask = feature_cache["ng_non_constant_mask"]
            ng_num_used_features = feature_cache["ng_num_used_features"]
        x_RSF = _normalize_feature_groups(
            x_RSF,
            self.features_per_group,
            ng_non_constant_mask,
            ng_num_used_features,
        )

        x_concat_RSF = torch.cat([x_RSF, nan_indicator_RSF], dim=-1)
        x_concat_RSF = x_concat_RSF.to(self.feature_group_embedder.weight.dtype)
        embedded_x_RSX = self.feature_group_embedder(x_concat_RSF)
        embedded_x_RBGX = embedded_x_RSX.unflatten(1, [batch_size, num_feature_groups])

        if fitting:
            feature_cache = {
                "column_selection_mask": column_selection_mask,
                "feature_means": feature_means,
                "scaler_mean": scaler_stats["mean"],
                "scaler_std": scaler_stats["std"],
                "ng_non_constant_mask": ng_non_constant_mask,
                "ng_num_used_features": ng_num_used_features,
            }
        embedded_x_BRGX = self.add_column_embeddings(
            embedded_x_RBGX.transpose(0, 1), feature_cache
        )
        return embedded_x_BRGX, feature_cache

    def _embed_targets(
        self,
        y: torch.Tensor,
        *,
        num_rows: int,
        num_train_labels: int,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Preprocess and embed the targets (matches the base architecture's y-encoder).

        NaN-pads the test rows, captures NaN/Inf indicators, imputes with the training
        mean, optionally densifies the (multiclass) labels and projects into the
        embedding space.

        Returns ``(embedded_y_BRX, feature_means, unique_ys)`` where ``feature_means``
        and ``unique_ys`` are the fitted statistics needed to embed the all-NaN target
        column for the KV cache (see `_embed_nan_target`).
        """
        y_RB1 = _prepare_targets(y, num_rows, batch_size)
        nan_indicator_RB1 = _generate_nan_and_inf_indicator(y_RB1)
        y_RB1, feature_means = _impute_nan_and_inf_with_mean(y_RB1, num_train_labels)

        unique_ys: list[torch.Tensor] = []
        if self.use_multiclass_target_encoding:
            unique_ys = [
                torch.unique(y_RB1[:num_train_labels, b]) for b in range(batch_size)
            ]
            y_RB1 = _flatten_multiclass_targets(y_RB1, unique_ys)

        y_concat_RB1 = torch.cat([y_RB1, nan_indicator_RB1], dim=-1)
        y_concat_RB1 = y_concat_RB1.to(self.target_embedder.weight.dtype)
        embedded_y_RBX = self.target_embedder(y_concat_RB1)
        return embedded_y_RBX.transpose(0, 1), feature_means, unique_ys

    def _embed_nan_target(
        self,
        feature_means_B1: torch.Tensor,
        unique_ys: list[torch.Tensor],
        batch_size: int,
    ) -> torch.Tensor:
        """Embed the all-NaN target column for the KV cache.

        Every test row carries an all-NaN target (it is what we predict), so after
        imputation/densification its embedding is identical across test rows. This
        reproduces ``y_encoder(all_nan_target)`` with the fitted training statistics.

        Returns the embedded target of shape ``(batch_size, num_targets)``.
        """
        # An all-NaN target imputes to the training mean and carries a NaN indicator.
        y_1B1 = feature_means_B1.unsqueeze(0)
        if self.use_multiclass_target_encoding:
            y_1B1 = _flatten_multiclass_targets(y_1B1, unique_ys)
        nan_indicator_1B1 = torch.full(
            (1, batch_size, 1),
            NAN_INDICATOR,
            device=y_1B1.device,
            dtype=y_1B1.dtype,
        )
        y_concat_1B1 = torch.cat([y_1B1, nan_indicator_1B1], dim=-1)
        y_concat_1B1 = y_concat_1B1.to(self.target_embedder.weight.dtype)
        return self.target_embedder(y_concat_1B1)[0]

    def encode_rows(self, x, y, kv_cache, return_kv_cache, x_is_test_only):
        """Embed the table and collect the fitted transforms needed to replay queries."""
        using_cache = kv_cache is not None
        x_RSF, num_feature_groups, num_rows, batch_size = self._pad_and_group_features(
            x
        )

        if using_cache:
            # Cache path: every row in x is a test row attending to the cached train
            # K/V. Reuse the fitted feature-preprocessing statistics from the cache.
            embedded_x_BRGX, _ = self._embed_features(
                x_RSF,
                num_train_labels=0,
                num_feature_groups=num_feature_groups,
                batch_size=batch_size,
                feature_cache=kv_cache.feature_cache,
            )
            # The target column is the embedded all-NaN target, broadcast to all rows.
            test_y_BY = kv_cache.test_y_embedding.to(
                device=embedded_x_BRGX.device, dtype=embedded_x_BRGX.dtype
            )
            test_y_BRY = test_y_BY[:, None, :].expand(batch_size, num_rows, -1)
            x_BRCD = torch.cat((embedded_x_BRGX, test_y_BRY[:, :, None]), dim=2)
            del embedded_x_BRGX
            block_single_eval_pos = 0
        else:
            # Standard / cache-build path: x contains train (+ optionally test) rows.
            num_train_labels = y.shape[0]
            embedded_y_BRY, y_feature_means, unique_ys = self._embed_targets(
                y,
                num_rows=num_rows,
                num_train_labels=num_train_labels,
                batch_size=batch_size,
            )

            embedded_x_BRGX, feature_cache = self._embed_features(
                x_RSF,
                num_train_labels=num_train_labels,
                num_feature_groups=num_feature_groups,
                batch_size=batch_size,
            )

            # Add the targets as an additional column.
            x_BRCD = torch.cat((embedded_x_BRGX, embedded_y_BRY[:, :, None]), dim=2)
            # Drop refs so the (full-size) embedded feature/target tensors are freed
            # before the transformer blocks run.
            del embedded_x_BRGX, embedded_y_BRY
            self._check_cells(x_BRCD)
            block_single_eval_pos = num_train_labels

            if return_kv_cache:
                # The all-NaN target column is shared by every test row; embed it once
                # here so the cache path can broadcast it without re-running the
                # (fitted) target preprocessing.
                test_y_embedding = self._embed_nan_target(
                    y_feature_means, unique_ys, batch_size
                ).detach()
                kv_cache = TabPFNV2Cache(
                    feature_cache=feature_cache,
                    test_y_embedding=test_y_embedding,
                    train_shape=(batch_size, num_train_labels),
                )
        return x_BRCD, block_single_eval_pos, kv_cache


def _replace_keys_from_base_architecture(
    state_dict: dict[str, torch.Tensor],
    *,
    num_heads: int,
    hidden_width: int,
) -> dict[str, torch.Tensor]:
    """Translate a base-architecture state dict to the single-file v2 key names.

    The transformer blocks and the decoder are renamed/restructured, and the base
    encoder's / y-encoder's final linear projection (which is now implemented directly
    on the model as ``feature_group_embedder`` / ``target_embedder``) is renamed. The
    remaining base encoder steps only held non-persistent buffers, so they contribute no
    keys. Any keys not in the mapping are passed through unchanged.
    """
    n_layers = sum(k.endswith("self_attn_between_features._w_qkv") for k in state_dict)

    # The base encoder's final linear projection lives at ``encoder.{i}.layer`` where
    # the index ``i`` depends on which preprocessing steps the checkpoint was trained
    # with (e.g. ``remove_duplicate_features`` adds a step and shifts every later
    # index). It is the only base encoder step with persistent parameters, so locate it
    # by name rather than assuming a fixed index.
    encoder_projection_keys = [
        key
        for key in state_dict
        if key.startswith("encoder.") and key.endswith(".layer.weight")
    ]

    base_to_v2_mapping = [
        # The base encoder's final linear projection (``encoder.{i}.layer``) and target
        # projection (``y_encoder.2.layer``) are now plain ``nn.Linear`` attributes.
        *((key, "feature_group_embedder.weight") for key in encoder_projection_keys),
        # regression: target linear projection was at position 1
        ("y_encoder.1.layer.weight", "target_embedder.weight"),
        ("y_encoder.1.layer.bias", "target_embedder.bias"),
        # multiclass: target linear projection was at position 2
        ("y_encoder.2.layer.weight", "target_embedder.weight"),
        ("y_encoder.2.layer.bias", "target_embedder.bias"),
        ("decoder_dict.standard.0.weight", "output_projection.0.weight"),
        ("decoder_dict.standard.0.bias", "output_projection.0.bias"),
        ("decoder_dict.standard.2.weight", "output_projection.2.weight"),
        ("decoder_dict.standard.2.bias", "output_projection.2.bias"),
    ]
    for i in range(n_layers):
        base_to_v2_mapping.extend(
            [
                (
                    f"transformer_encoder.layers.{i}.mlp.linear1.weight",
                    f"blocks.{i}.mlp.0.weight",
                ),
                (
                    f"transformer_encoder.layers.{i}.mlp.linear2.weight",
                    f"blocks.{i}.mlp.2.weight",
                ),
                (
                    f"transformer_encoder.layers.{i}.self_attn_between_features._w_qkv",
                    f"blocks.{i}.per_sample_attention_between_features.qkv_projection.weight",
                ),
                (
                    f"transformer_encoder.layers.{i}.self_attn_between_features._w_out",
                    f"blocks.{i}.per_sample_attention_between_features.out_projection.weight",
                ),
                (
                    f"transformer_encoder.layers.{i}.self_attn_between_items._w_qkv",
                    f"blocks.{i}.per_column_attention_between_cells.qkv_projection.weight",
                ),
                (
                    f"transformer_encoder.layers.{i}.self_attn_between_items._w_out",
                    f"blocks.{i}.per_column_attention_between_cells.out_projection.weight",
                ),
            ]
        )

    return translate_legacy_weights(
        state_dict, base_to_v2_mapping, num_heads=num_heads, hidden_width=hidden_width
    )


def parse_config(config: dict[str, Any]) -> tuple[TabPFNV2Config, dict[str, Any]]:
    """Parse the config dict into a TabPFNV2Config, return unused keys.

    Args:
        config: Config dict to parse. This function should use Pydantic to
            verify that it matches the expected schema.

    Returns:
        A tuple, (parsed config, dict containing unused config items).

    Raises:
        pydantic.ValidationError: one or more of the values have the wrong type
    """
    allowed_keys = [field.name for field in dataclasses.fields(TabPFNV2Config)]
    usable_config = {k: v for k, v in config.items() if k in allowed_keys}
    unused_config = {k: v for k, v in config.items() if k not in allowed_keys}
    parsed_config = TabPFNV2Config(**usable_config)
    return parsed_config, unused_config


def _pad_and_reshape_feature_groups(
    x_RiBC: torch.Tensor, num_features_per_group: int
) -> tuple[torch.Tensor, int]:
    """Pad the columns to a multiple of the group size and fold groups into the batch.

    Returns:
        A tuple of the reshaped tensor of shape ``(Ri, B * G, F)`` and the number of
        feature groups ``G``, where:
        - Ri = number of input rows (train + test),
        - B = batch size,
        - G = number of feature groups,
        - F = number of features per group.
    """
    num_columns = x_RiBC.shape[-1]
    num_padding_features = -num_columns % num_features_per_group
    x_RiBC = torch.nn.functional.pad(x_RiBC, pad=(0, num_padding_features), value=0)
    num_rows, batch_size, num_padded_columns = x_RiBC.shape
    num_feature_groups = num_padded_columns // num_features_per_group
    x_RiBgF = x_RiBC.reshape(
        num_rows, batch_size * num_feature_groups, num_features_per_group
    )
    return x_RiBgF, num_feature_groups


def _constant_feature_mask(x_RSF: torch.Tensor) -> torch.Tensor:
    """Return a ``(S, F)`` mask that is True for non-constant features.

    A feature is constant if every row equals the first row. Padding columns (all
    zeros) are therefore flagged as constant. Matches the base architecture's
    ``RemoveEmptyFeaturesEncoderStep`` (the mask is computed over all rows).
    """
    return (x_RSF[1:] == x_RSF[0]).sum(0) != (x_RSF.shape[0] - 1)


def _remove_constant_features(
    x_RSF: torch.Tensor, non_constant_mask: torch.Tensor
) -> torch.Tensor:
    """Move non-constant features to the front and zero-pad back to the group size.

    Matches the base architecture's ``RemoveEmptyFeaturesEncoderStep._transform``:
    constant features are dropped (then re-padded with zeros so the group size stays
    constant), which also re-orders the features within each group.
    """
    orig_num_features = x_RSF.shape[-1]
    x_RSF = select_features(x_RSF, non_constant_mask.to(torch.bool))
    padding = -x_RSF.shape[-1] % orig_num_features
    return torch.nn.functional.pad(x_RSF, pad=(0, padding), value=0)


def _generate_nan_and_inf_indicator(x: torch.Tensor) -> torch.Tensor:
    """Generate the NaN/+Inf/-Inf indicator features for ``x`` (matches the base)."""
    return (
        torch.isnan(x) * NAN_INDICATOR
        + torch.logical_and(torch.isinf(x), torch.sign(x) == 1) * INFINITY_INDICATOR
        + torch.logical_and(torch.isinf(x), torch.sign(x) == -1)
        * NEG_INFINITY_INDICATOR
    ).to(x.dtype)


def _impute_nan_and_inf_with_mean(
    x: torch.Tensor,
    num_train_rows: int,
    feature_means: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace NaN/Inf cells with the per-feature mean of the (finite) training rows.

    When ``feature_means`` is given (the cached-inference path) it is used directly
    instead of being recomputed from the training rows.

    Returns:
        A tuple of ``(imputed tensor, feature_means)``.
    """
    if feature_means is None:
        feature_means = torch_nanmean(x[:num_train_rows], axis=0, include_inf=True)
    nan_mask = torch.logical_or(torch.isnan(x), torch.isinf(x))
    imputed = torch.where(nan_mask, feature_means.unsqueeze(0).expand_as(x), x)
    return imputed, feature_means


def _fit_feature_group_scaling(
    x_RSF: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the per-group scaling statistics used by ``_normalize_feature_groups``.

    Returns:
        A tuple of ``(non_constant_mask, number_of_used_features)`` of shapes ``(S, F)``
        and ``(S, 1)`` respectively.
    """
    non_constant_mask = _constant_feature_mask(x_RSF)
    number_of_used_features = torch.clip(non_constant_mask.sum(-1, keepdim=True), min=1)
    return non_constant_mask, number_of_used_features


def _normalize_feature_groups(
    x_RSF: torch.Tensor,
    num_features_per_group: int,
    non_constant_mask: torch.Tensor,
    number_of_used_features: torch.Tensor,
) -> torch.Tensor:
    """Scale feature groups so padding/constant columns do not change the variance.

    Each group is scaled by ``sqrt(num_features_per_group / num_used_features)`` and
    constant features are zeroed out. Matches the base architecture's
    ``NormalizeFeatureGroupsEncoderStep`` (with ``normalize_by_sqrt=True``).
    """
    scale = num_features_per_group / number_of_used_features.to(x_RSF.device)
    x_RSF = x_RSF * torch.sqrt(scale)
    return torch.where(
        non_constant_mask.unsqueeze(0).expand_as(x_RSF),
        x_RSF,
        torch.zeros_like(x_RSF),
    )


def _flatten_multiclass_targets(
    y_RB1: torch.Tensor, unique_ys: list[torch.Tensor]
) -> torch.Tensor:
    """Map each target to the count of smaller unique training values, per batch item.

    Matches the base architecture's ``MulticlassClassificationTargetEncoderStep``: it
    densifies the (ordinal) class labels using the unique training labels.
    """
    y_new = y_RB1.clone()
    for b in range(y_RB1.shape[1]):
        y_new[:, b, :] = (y_RB1[:, b, :].unsqueeze(-1) > unique_ys[b]).sum(dim=-1)
    return y_new


def _prepare_targets(y: torch.Tensor, num_rows: int, batch_size: int) -> torch.Tensor:
    """Reshape ``y`` to ``(num_rows, B, 1)`` and NaN-pad the missing (test) rows.

    Args:
        y: Target values of shape ``[Rt]``, ``[Rt, B]``, or ``[Rt, B, 1]`` where
            ``Rt`` is the number of train rows.
        num_rows: The total number of rows in ``x`` (train + test).
        batch_size: The batch size used to reshape ``y``.

    Returns:
        A tensor of shape ``(num_rows, B, 1)`` with the test rows set to NaN.
    """
    num_train_labels = y.shape[0]
    # Note: we allow `num_train_labels == num_rows` (i.e., no test data) to support
    # use cases like KV-caching and for consistency with the OOM check script
    # (`src/fomo_fitting/scripts/check_oom.py`).
    if num_train_labels > num_rows:
        raise ValueError("No test rows provided.")
    target_RB1 = y.view(num_train_labels, 1 if y.ndim == 1 else batch_size, -1)
    return pad_rows_with_nan(target_RB1, num_rows)


def get_architecture(config: ArchitectureConfig) -> TabPFNV2:
    """Construct TabPFNV2 based on the given config.

    This factory method implements the interface defined in
    tabpfn.architectures.interface.ArchitectureModule.get_architecture().

    Args:
        config: The config returned by parse_config(). This method should use a
            runtime isinstance() check to downcast the config to this architecture's
            specific config class.

    Returns: the constructed architecture
    """
    assert isinstance(config, TabPFNV2Config)
    n_out = config.max_num_classes or config.num_buckets
    return TabPFNV2(config=config, n_out=n_out)
