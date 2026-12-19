# Adapted from Prior Labs TabPFN e1a3550. See LICENSE and NOTICE.
"""TabPFN v2.5 and v2.6 encoders, thinking rows, two-axis backbone and cache.

Copyright (c) Prior Labs GmbH 2026.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any, Literal, Self

import torch
from torch import nn
from typing_extensions import override

from .cache import KVCache
from .runtime import (
    TorchStandardScaler,
    pad_rows_with_nan,
    torch_nanmean,
)
from .v2_block import TabPFNBlock
from .v2_layers import (
    ArchitectureConfig,
    TabPFNV2Network,
    load_column_embeddings,
    select_features,
)

NAN_INDICATOR = -2.0
INFINITY_INDICATOR = 2.0
NEG_INFINITY_INDICATOR = 4.0

# Feature group size multiplier to compute the size of the encodings projected
# to the embedding dimension. Since we add nan indicators we multiply the
# number of features groups by 2.
ENCODING_SIZE_MULTIPLIER = 2

TaskType = Literal["multiclass", "regression"]


@dataclass
class ThinkingConfig(ArchitectureConfig):
    """Shared architecture options for releases with thinking rows."""

    emsize: int = 192
    nlayers: int = 24
    nhead: int = 3
    """Number of key/value heads to use for per-column-inter-row attention."""

    features_per_group: int = 3
    """If > 1, the features will be grouped into groups of this size and the attention
    is across groups."""

    num_thinking_rows: int = 64
    """Number of "thinking rows" to prepend to each dataset, see AddThinkingRows."""

    encoder_type: Literal["linear", "mlp"] = "linear"
    """Whether to use a linear or MLP encoder in the input encoder."""

    encoder_mlp_hidden_dim: int = 1024
    """Hidden dimension for the MLP embedder."""


class AddThinkingRows(nn.Module):
    """Takes the embedded input and prepends "thinking rows" to it.

    Adjusts the single_eval_pos appropriately to account for the new, longer input.

    The thinking tokens give the model more computational capacity to perform in-context
    learning.
    """

    def __init__(self, num_thinking_rows: int, embedding_size: int) -> None:
        super().__init__()
        self.num_thinking_rows = num_thinking_rows
        # We have to work with variable numbers of features, so we use the same token
        # for each feature.
        self.row_token_values_TE = nn.Parameter(
            torch.empty(num_thinking_rows, embedding_size)
        )
        self.reset_parameters()

    @override
    def forward(
        self,
        x_BRiCE: torch.Tensor,
        single_eval_pos: int,
    ) -> tuple[torch.Tensor, int]:
        """Prepends the thinking tokens to the embedded input.

        Args:
            x_BRiCE: Input tensor of shape (B, Ri, C, E), where:
                - B: batch size
                - Ri: number of input rows (train and test)
                - C: number of feature groups
                - E: Model embedding size.
            single_eval_pos: Rows after this index are treated as evaluation rows.

        Returns:
            A tuple, (x_BRCE, updated single_eval_pos), where where x_BRCE has added
            rows, now having shape (B, R = Ri + num thinking rows, C, E).
        """
        # T: num thinking rows
        # R: Ri + T, total rows including thinking rows
        batch_size, _, num_features, _ = x_BRiCE.shape
        thinking_rows_BTCE = (
            self.row_token_values_TE.unsqueeze(0)
            .unsqueeze(2)
            .expand(batch_size, -1, num_features, -1)
        )
        x_BRCE = torch.cat([thinking_rows_BTCE, x_BRiCE], dim=1)
        single_eval_pos += self.num_thinking_rows
        return x_BRCE, single_eval_pos

    def reset_parameters(self) -> None:
        """Set the tokens to randomly-sampled values."""
        # This is the initialisation used in torch.nn.Embedding, so hopefully a
        # reasonable choice for our application.
        torch.nn.init.normal_(self.row_token_values_TE)


@dataclass
class ThinkingCache(KVCache):
    """Explicit KV cache for TabPFN with thinking rows.

    Stores everything derived from the training data that is needed to make predictions
    for test rows without the training (or thinking) rows being present:

    Attributes:
        kv: Per-block key/value projections for the between-cells attention
            (thinking + train rows, only the first multi-query-attention head is
            stored).
        scaler_cache: Fitted standard-scaler statistics (``mean``, ``std``). Reused for
            both imputation and standardisation of test-only data.
        feature_state: The remaining train-derived feature preprocessing parameters
            that depend on the full train+test input: the constant-feature column mask
            and the feature-group normalisation parameters.
        test_y_embedding: The embedded all-NaN target column for a single test row, of
            shape ``(batch_size, emsize)``. Broadcast across all test rows to form the
            target column of the transformer input.
        train_shape: ``(batch_size, num_train_labels)``.
    """

    scaler_cache: dict[str, torch.Tensor] | None = None
    feature_state: dict[str, torch.Tensor] | None = None
    test_y_embedding: torch.Tensor | None = None
    train_shape: tuple[int, int] = (0, 0)

    @override
    def to(self, device: torch.device | str) -> ThinkingCache:
        """Move all cached tensors to the given device. Returns a new cache."""
        return ThinkingCache(
            kv=self._kv_to(device),
            scaler_cache=self._dict_of_tensors_to(self.scaler_cache, device),
            feature_state=self._dict_of_tensors_to(self.feature_state, device),
            test_y_embedding=(
                None
                if self.test_y_embedding is None
                else self.test_y_embedding.to(device)
            ),
            train_shape=self.train_shape,
        )


class ThinkingBackbone(TabPFNV2Network):
    """Each release supplies its own normalization and checkpoint configuration."""

    block_class = TabPFNBlock
    config_class: type[ThinkingConfig]
    norm_layer: Callable[..., nn.Module]

    @classmethod
    def parse_config(
        cls, config: dict[str, Any]
    ) -> tuple[ThinkingConfig, dict[str, Any]]:
        """Separate architecture settings from the remaining checkpoint metadata."""
        allowed = {f.name for f in fields(cls.config_class)}
        parsed = cls.config_class(**{k: v for k, v in config.items() if k in allowed})
        return parsed, {k: v for k, v in config.items() if k not in allowed}

    @classmethod
    def from_config(cls, config: ThinkingConfig) -> Self:
        if not isinstance(config, cls.config_class):
            raise TypeError(
                f"Expected {cls.config_class.__name__}, got {type(config).__name__}"
            )
        task_type = "multiclass" if config.max_num_classes > 0 else "regression"
        n_out = (
            config.max_num_classes if task_type == "multiclass" else config.num_buckets
        )
        return cls(config=config, n_out=n_out, task_type=task_type)

    def __init__(
        self,
        *,
        config: ThinkingConfig,
        task_type: TaskType,
        n_out: int = 1,
        feature_positional_embedding: Literal["subspace"] | None = "subspace",
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ):
        """Initializes the PerFeatureTransformer module.

        Args:
            config: The model hyperparameters.
            encoder: An InputEncoder, which takes a dictionary with tensors of shape
                [num_rows, batch_size, num_cols, features] and returns a single tensor
                of shape [num_rows, batch_size, input_size].
            task_type: The type of task the model should perform.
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
        self.hidden_size = self.input_size * 2
        self.features_per_group = config.features_per_group
        self.n_out = n_out
        self.task_type: TaskType = task_type

        self.feature_group_embedder = self._get_feature_group_embedder(config)
        self.target_embedder = nn.Linear(ENCODING_SIZE_MULTIPLIER, config.emsize)
        self.add_thinking_rows = AddThinkingRows(
            num_thinking_rows=config.num_thinking_rows,
            embedding_size=config.emsize,
        )
        self.blocks = nn.ModuleList(
            self.block_class(
                norm=type(self).norm_layer,
                emsize=config.emsize,
                nhead=config.nhead,
                dim_feedforward=self.hidden_size,
                device=device,
                dtype=dtype,
            )
            for _ in range(config.nlayers)
        )
        self.output_projection = nn.Sequential(
            nn.Linear(self.input_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, n_out),
        )
        self.standard_scaler = TorchStandardScaler()

        self.pre_generated_column_embeddings = load_column_embeddings()
        self.feature_positional_embedding_embeddings = nn.Linear(
            self.input_size // 4, self.input_size
        )
        self._do_encoder_nan_check = True
        self.emsize = config.emsize
        self.nhead = config.nhead

    def _get_feature_group_embedder(self, config: ThinkingConfig) -> nn.Module:
        """Get the feature group embedder."""
        encoding_size = config.features_per_group * ENCODING_SIZE_MULTIPLIER
        hidden_dim = config.encoder_mlp_hidden_dim
        emsize = config.emsize
        if config.encoder_type == "mlp":
            embedder = nn.Sequential(
                nn.Linear(encoding_size, hidden_dim, bias=False),
                nn.GELU(),
                nn.Linear(hidden_dim, emsize, bias=False),
            )
        else:
            embedder = nn.Linear(encoding_size, emsize, bias=False)
        return embedder

    def _add_column_embeddings(self, x_BRGX: torch.Tensor) -> torch.Tensor:
        """Add a random embedding to each column to prevent feature collapse."""
        # Tracing for Onnx export can't trace the Generator below, so we use the default
        # RNG.
        if torch.jit.is_tracing():
            generator = None
        else:
            generator = torch.Generator(device=x_BRGX.device).manual_seed(42)
        num_cols, encoding_size = x_BRGX.shape[2], x_BRGX.shape[3]
        embs = torch.randn(
            (num_cols, encoding_size // 4),
            device=x_BRGX.device,
            dtype=x_BRGX.dtype,
            generator=generator,
        )
        # Random numbers vary between different devices, even with a fixed seed. Thus we
        # use the pre-generated column embeddings where possible to ensure they are
        # consistent between pretraining and inference.
        # Some tests use a smaller embedding size, in which case we do not use the saved
        # embeddings.
        if embs.shape[1] == self.pre_generated_column_embeddings.shape[1]:
            embs[:2000] = self.pre_generated_column_embeddings[: embs.shape[0]].to(
                device=embs.device, dtype=embs.dtype
            )
        embs = self.feature_positional_embedding_embeddings(embs)
        x_BRGX += embs[None, None]

        return x_BRGX

    def encode_rows(self, x, y, kv_cache, return_kv_cache, x_is_test_only):
        """Embed the table and collect the fitted transforms needed to replay queries."""
        using_cache = kv_cache is not None
        if (
            not self.training
            and self.task_type == "multiclass"
            and (y > self.n_out - 1).any()
        ):
            raise ValueError(
                "Target is out of range. Make sure to use an ordinal encoded target. "
                f"Expected target values between 0 and {self.n_out - 1}, but got values"
                f" greater than {self.n_out - 1}."
            )

        # Ri = number of input rows. In the standard / build paths these are the
        # train (+ optionally test) rows; in the cache path they are test-only rows.
        # B = batch size, C = number of columns before grouping.
        x_RiBC = x
        num_input_rows, batch_size, *_ = x_RiBC.shape
        if using_cache:
            # Cache path: every row is a test row attending to the cached thinking+train
            # K/V. The caller may pass only the test rows (``x_is_test_only=True``) or
            # the full train+test tensor, in which case the train rows are sliced off
            # here. Reuse the train-derived feature preprocessing.
            num_train_labels = kv_cache.train_shape[1]
            rows_RiBC = x_RiBC if x_is_test_only else x_RiBC[num_train_labels:]
            num_test_rows = rows_RiBC.shape[0]
            embedded_x_BRiGX, _, _ = self._preprocess_and_embed_features(
                x_RiBC=rows_RiBC,
                num_train_labels=0,
                batch_size=batch_size,
                scaler_cache=kv_cache.scaler_cache,
                feature_state=kv_cache.feature_state,
            )
            # The target column is the embedded all-NaN target, broadcast to all rows.
            test_y_BX = kv_cache.test_y_embedding.to(
                device=embedded_x_BRiGX.device, dtype=embedded_x_BRiGX.dtype
            )
            test_y_BRiX = test_y_BX[:, None, :].expand(batch_size, num_test_rows, -1)
            x_BRCD = torch.cat((embedded_x_BRiGX, test_y_BRiX[:, :, None]), dim=2)
            block_single_eval_pos = 0
        else:
            # Standard / cache-build path: x contains train (+ optionally test) rows.
            num_train_labels = y.shape[0]
            (
                embedded_x_BRiGX,
                scaler_cache,
                feature_state,
            ) = self._preprocess_and_embed_features(
                x_RiBC=x_RiBC,
                num_train_labels=num_train_labels,
                batch_size=batch_size,
                return_state=return_kv_cache,
            )
            embedded_y_BRiX = self._preprocess_and_embed_targets(
                y=y,
                num_train_rows=num_input_rows,
                num_train_labels=num_train_labels,
                batch_size=batch_size,
            )

            # Add the targets as an additional column.
            x_BRiCD = torch.cat((embedded_x_BRiGX, embedded_y_BRiX[:, :, None]), dim=2)
            # Drop refs so the (full-size) embedded feature/target tensors are freed
            # before the transformer blocks run.
            del embedded_x_BRiGX, embedded_y_BRiX
            self._check_cells(x_BRiCD)
            # R = num rows + num thinking rows
            x_BRCD, block_single_eval_pos = self.add_thinking_rows(
                x_BRiCD, single_eval_pos=num_train_labels
            )

            if return_kv_cache:
                # Every future query uses the same all-NaN target embedding.
                test_y_embedding = self._preprocess_and_embed_targets(
                    y=y,
                    num_train_rows=num_train_labels + 1,
                    num_train_labels=num_train_labels,
                    batch_size=batch_size,
                )[:, -1].detach()
                kv_cache = ThinkingCache(
                    scaler_cache=scaler_cache,
                    feature_state=feature_state,
                    test_y_embedding=test_y_embedding,
                    train_shape=(batch_size, num_train_labels),
                )
        return x_BRCD, block_single_eval_pos, kv_cache

    def _preprocess_and_embed_features(
        self,
        x_RiBC: torch.Tensor,
        num_train_labels: int,
        batch_size: int,
        *,
        scaler_cache: dict[str, torch.Tensor] | None = None,
        feature_state: dict[str, torch.Tensor] | None = None,
        return_state: bool = False,
    ) -> tuple[
        torch.Tensor, dict[str, torch.Tensor] | None, dict[str, torch.Tensor] | None
    ]:
        """Preprocess and embed input features and add column embeddings.

        When ``scaler_cache``/``feature_state`` are provided (cache path), ``x_RiBC``
        holds test-only rows and the train-derived preprocessing parameters are reused
        instead of being recomputed, so the result matches the standard forward.

        Args:
            x_RiBC: Input features of shape (Ri, B, C) where:
                - Ri: number of input rows (train + test, or test-only in the cache
                  path)
                - B: batch size
                - C: number of columns before grouping
            num_train_labels: Number of training labels for scaling (ignored when
                ``scaler_cache`` is provided).
            batch_size: Batch size for reshaping
            scaler_cache: Fitted standard-scaler statistics to reuse (cache path).
            feature_state: Constant-feature mask and feature-group normalisation
                parameters to reuse (cache path).
            return_state: If True, also return the (newly computed) ``scaler_cache``
                and ``feature_state`` for building a :class:`ThinkingCache`.

        Returns:
            A tuple ``(embedded_x_BRiGX, scaler_cache, feature_state)`` where the
            embedded features have shape (B, Ri, G, X) with G feature groups and
            embedding size X. The two state dicts are ``None`` unless ``return_state``
            is True.
        """
        using_cache = feature_state is not None

        # Remove constant features. The mask depends on the full train+test input, so
        # it is captured and reused for test-only data.
        column_mask = feature_state["column_mask"] if using_cache else None
        x_RiBC, column_mask = _remove_constant_features(
            x_RiBC=x_RiBC, column_mask=column_mask
        )
        # Bg = folded batch size (B * G) and number of feature groups (G)
        x_RiBgF, num_feature_groups = _pad_and_reshape_feature_groups(
            x_RiBC=x_RiBC,
            num_features_per_group=self.features_per_group,
        )
        nan_and_inf_indicator_RiBgF = _generate_nan_and_inf_indicator(x=x_RiBgF)
        # For consistency with old base implementation, the imputation is done before
        # the standard scaling. Imputing with the train mean preserves that mean, so the
        # standard scaler's fitted mean equals the imputation mean and is reused here
        # for the cache path.
        x_RiBgF, _ = _impute_nan_and_inf_with_mean(
            x=x_RiBgF, num_train_rows=num_train_labels, scaler_cache=scaler_cache
        )
        if using_cache:
            x_RiBgF = self.standard_scaler.transform(x_RiBgF, fitted_cache=scaler_cache)
        else:
            fit_data = x_RiBgF[:num_train_labels] if num_train_labels > 0 else x_RiBgF
            scaler_cache = self.standard_scaler.fit(fit_data)
            x_RiBgF = self.standard_scaler.transform(x_RiBgF, fitted_cache=scaler_cache)

        # Normalize feature groups. The mask and feature counts depend on the full input
        # and are captured and reused for test-only data.
        normalize_params = (
            (feature_state["normalize_mask"], feature_state["normalize_used"])
            if using_cache
            else None
        )
        x_RiBgF, normalize_params = _normalize_feature_groups(
            x_RiBF=x_RiBgF,
            num_features_per_group=self.features_per_group,
            params=normalize_params,
        )

        x_RiBgF_concat = torch.cat([x_RiBgF, nan_and_inf_indicator_RiBgF], dim=-1)
        # X = embedding size
        embedded_x_RiBgX = self.feature_group_embedder(x_RiBgF_concat)
        # G = number of feature groups (the number of columns the model will see).
        embedded_x_RiBGX = embedded_x_RiBgX.unflatten(
            1, [batch_size, num_feature_groups]
        )
        embedded_x_BRiGX = embedded_x_RiBGX.transpose(0, 1)
        embedded_x_BRiGX = self._add_column_embeddings(embedded_x_BRiGX)

        if not return_state:
            return embedded_x_BRiGX, None, None
        return (
            embedded_x_BRiGX,
            {k: v.detach() for k, v in scaler_cache.items()},
            {
                "column_mask": column_mask.detach(),
                "normalize_mask": normalize_params[0].detach(),
                "normalize_used": normalize_params[1].detach(),
            },
        )

    def _preprocess_and_embed_targets(
        self,
        y: torch.Tensor,
        num_train_rows: int,
        num_train_labels: int,
        batch_size: int,
    ) -> torch.Tensor:
        """Preprocess and embed the target values.

        Args:
            y: Target values of shape [Rt], [Rt, B], or [Rt, B, 1] where:
                - Rt: number of train rows
                - B: batch size
            num_train_rows: Total number of rows in x
            num_train_labels: Number of training labels for imputation
            batch_size: Batch size for reshaping

        Returns:
            Embedded targets of shape (B, Ri, X) where:
                - Ri: number of input rows (padded)
                - X: embedding size
        """
        y_RiB1 = _prepare_targets(
            y=y,
            num_train_rows=num_train_rows,
            batch_size=batch_size,
        )
        y_nan_and_inf_indicator_RiB1 = _generate_nan_and_inf_indicator(x=y_RiB1)
        y_RiB1 = _impute_target_nan_and_inf(
            y_RiB1=y_RiB1,
            task_type=self.task_type,
            num_train_rows=num_train_labels,
        )

        y_RiB1_concat = torch.cat([y_RiB1, y_nan_and_inf_indicator_RiB1], dim=-1)
        embedded_y_RiBX = self.target_embedder(y_RiB1_concat)

        return embedded_y_RiBX.transpose(0, 1)


def _prepare_targets(
    y: torch.Tensor,
    num_train_rows: int,
    batch_size: int,
) -> torch.Tensor:
    """Pad the targets to the number of rows in x and validate inputs.

    More specifically, we ensure that:
    1. there are test rows (i.e. y_RtB is shorter than num_train_rows),
    2. y is nan-padded to the number of rows in x.
    3. Make sure the target is 3-dimensional.

    Args:
        y: Target values of shape [Rt], [Rt, B], or [Rt, B, 1] where:
            - Rt: number of train rows
            - B: batch size
        num_train_rows: The number of rows in x.
        batch_size: Batch size for reshaping

    Returns:
        A tensor with the shape (Ri, B, 1), where
            - Ri = number of input rows (train + test)
    """
    num_train_labels = y.shape[0]

    # Check that the number of training labels is not greater than
    # the total number of rows.
    # Note: we allow `num_train_labels == num_train_rows` (i.e., no test data) to
    # support use cases like KV-caching and for consistency with the OOM check script
    # (`src/fomo_fitting/scripts/check_oom.py`).
    if num_train_labels > num_train_rows:
        raise ValueError("No test rows provided.")

    # Make sure the target is 3-dimensional.
    target_RBY = y.view(num_train_labels, 1 if y.ndim == 1 else batch_size, -1)
    return pad_rows_with_nan(target_RBY, num_train_rows)


def _remove_constant_features(
    x_RiBC: torch.Tensor, *, column_mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Removes constant features from the input data.

    The selection mask depends on the full train+test input, so when a previously
    computed ``column_mask`` is provided (cache path) it is reused instead of being
    recomputed, ensuring the same columns are kept for test-only data.

    Returns ``(selected_x, column_mask)``.
    """
    if column_mask is None:
        if x_RiBC.shape[0] <= 1:
            column_mask = torch.ones(
                x_RiBC.shape[1],
                x_RiBC.shape[2],
                dtype=torch.bool,
                device=x_RiBC.device,
            )
        else:
            column_mask = ~(x_RiBC[1:] == x_RiBC[0]).all(0)
    sel = column_mask.to(device=x_RiBC.device, dtype=torch.bool)
    return select_features(x_RiBC, sel), column_mask


def _pad_and_reshape_feature_groups(
    x_RiBC: torch.Tensor, num_features_per_group: int
) -> tuple[torch.Tensor, int]:
    """Pad the feature groups and reshape so the feature group dimension is last.

    Returns:
        A tuple of padded and reshaped tensor with shape [Ri, B * G, F] and
        the number of feature groups.
        where:
        - Ri = number of input rows (train + test, before adding thinking rows)
        - B = batch size
        - G = number of feature groups
        - F = number of features per group
    """
    num_columns = x_RiBC.shape[-1]
    num_padding_features = -num_columns % num_features_per_group
    x_RiBC_padded = torch.nn.functional.pad(
        x_RiBC, pad=(0, num_padding_features), value=0
    )
    num_rows, B, num_padded_columns = x_RiBC_padded.shape
    num_feature_groups = num_padded_columns // num_features_per_group

    x_RiBgF = x_RiBC_padded.reshape(
        num_rows, B * num_feature_groups, num_features_per_group
    )
    return x_RiBgF, num_feature_groups


def _impute_nan_and_inf_with_mean(
    x: torch.Tensor,
    num_train_rows: int,
    scaler_cache: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Impute the nan and inf with the mean of the feature.

    When ``scaler_cache`` is provided (cache path) the cached standard-scaler mean is
    reused instead of recomputing it from ``x[:num_train_rows]``. This is exact:
    imputing NaN/Inf with the train mean preserves that mean, so the scaler's fitted
    mean equals the imputation mean.

    Args:
        x: Tensor of shape [R, ...], where
            R = number of rows
        num_train_rows: The position to use for single evaluation.
        scaler_cache: Fitted standard-scaler statistics to reuse (cache path).

    Returns:
        A tuple of (imputed tensor, nan/inf mask).
    """
    if scaler_cache is not None:
        feature_means = scaler_cache["mean"].to(device=x.device, dtype=x.dtype)
    else:
        feature_means = torch_nanmean(x=x[:num_train_rows], axis=0, include_inf=True)
    nan_mask = torch.logical_or(torch.isnan(x), torch.isinf(x))
    return torch.where(nan_mask, feature_means.unsqueeze(0).expand_as(x), x), nan_mask


def _impute_target_nan_and_inf(
    y_RiB1: torch.Tensor,
    task_type: TaskType,
    num_train_rows: int,
) -> torch.Tensor:
    """Impute NaN/Inf values in the target tensor.

    Args:
        y_RiB1: Tensor of shape [Ri, B, 1], where Ri is the number of train+test rows.
        task_type: The task type ("regression" or "multiclass").
        num_train_rows: Number of training rows.

    """
    if task_type == "regression":
        y_RiB1, _ = _impute_nan_and_inf_with_mean(
            x=y_RiB1, num_train_rows=num_train_rows
        )
        return y_RiB1

    # The following class imputation is performed for backwards compatibility.
    # We impute the mean and then do a ceil() operation.
    # Only apply ceil() to imputed positions to preserve differentiability for
    # original values (e.g. during prompt tuning).
    y_RiB1, nan_inf_mask = _impute_nan_and_inf_with_mean(
        x=y_RiB1, num_train_rows=num_train_rows
    )
    return torch.where(nan_inf_mask, y_RiB1.ceil(), y_RiB1)


def _normalize_feature_groups(
    x_RiBF: torch.Tensor,
    num_features_per_group: int,
    *,
    params: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Normalize the feature groups.

    The non-constant mask and used-feature counts depend on the full train+test input,
    so when previously computed ``params`` are provided (cache path) they are reused
    instead of being recomputed from test-only data.

    Returns ``(normalized_x, (non_constant_mask, number_of_used_features))``.
    """
    if params is None:
        Ri = x_RiBF.shape[0]
        non_constant_mask = (x_RiBF[1:] == x_RiBF[0]).sum(0) != (Ri - 1)
        number_of_used_features = torch.clip(
            non_constant_mask.sum(-1).unsqueeze(-1),
            min=1,
        ).to(x_RiBF.device)
    else:
        non_constant_mask, number_of_used_features = params
        non_constant_mask = non_constant_mask.to(x_RiBF.device)
        number_of_used_features = number_of_used_features.to(x_RiBF.device)
    scale = num_features_per_group / number_of_used_features.to(x_RiBF.dtype)
    x_RiBF = x_RiBF * torch.sqrt(scale)

    return (
        torch.where(
            non_constant_mask.unsqueeze(0).expand_as(x_RiBF),
            x_RiBF,
            torch.zeros_like(x_RiBF),
        ),
        (non_constant_mask, number_of_used_features),
    )


def _generate_nan_and_inf_indicator(x: torch.Tensor) -> torch.Tensor:
    """Generate the nan and inf indicators for a generic input tensor."""
    return (
        torch.isnan(x) * NAN_INDICATOR
        + torch.logical_and(torch.isinf(x), torch.sign(x) == 1) * INFINITY_INDICATOR
        + torch.logical_and(torch.isinf(x), torch.sign(x) == -1)
        * NEG_INFINITY_INDICATOR
    ).to(x.dtype)
