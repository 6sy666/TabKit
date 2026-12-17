# Adapted from Prior Labs TabPFN e1a3550 for TabKit. See LICENSE and NOTICE.
# Copyright (c) Prior Labs GmbH 2026.
"""TabPFN-3.5 classification decoder, regression buckets and their readout heads."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from typing_extensions import override

from .._tabpfn_shared.encoding import _spline_based_regression_borders
from .._tabpfn_shared.layers import MLP, ManyClassDecoder


class _PreHeadMLP(nn.Module):
    """Residual pre-norm MLP applied to embeddings before an output head.

    At init the inner MLP's final projection is zero, so this block acts as
    the identity and existing trained heads see unchanged embeddings.
    """

    def __init__(
        self,
        emsize: int,
        dim_feedforward: int,
        norm_factory: Callable[[int], nn.Module],
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ) -> None:
        super().__init__()
        self.norm = norm_factory(emsize)
        self.mlp = MLP(emsize, dim_feedforward, device=device, dtype=dtype)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.norm(x))


class MultiTaskHeads(nn.Module):
    """Bundled output heads for multitask inference.

    Two heads share an input embedding of size `input_size`:
    - multiclass: attention-based `ManyClassDecoder` over the train targets,
      producing `(M, B, max_num_classes)` logits.
    - regression: linear layer producing `(M, B, num_buckets)` bar logits.

    A residual pre-norm MLP block is applied to the embeddings before each final
    projection — one for multiclass, a separate one for regression.
    """

    def __init__(
        self,
        *,
        input_size: int,
        max_num_classes: int,
        num_buckets: int,
        decoder_head_dim: int,
        decoder_num_heads: int,
        decoder_softmax_scaling_layer: nn.Module | None = None,
        mlp_dim_feedforward: int,
        norm_factory: Callable[[int], nn.Module],
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ):
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.many_class_decoder = ManyClassDecoder(
            max_num_classes=max_num_classes,
            input_size=input_size,
            head_dim=decoder_head_dim,
            num_heads=decoder_num_heads,
            softmax_scaling_layer=decoder_softmax_scaling_layer,
        )
        self.output_projection = nn.Linear(input_size, num_buckets, **kw)
        self.mlp_classification = _PreHeadMLP(
            emsize=input_size,
            dim_feedforward=mlp_dim_feedforward,
            norm_factory=norm_factory,
            **kw,
        )
        self.mlp_regression = _PreHeadMLP(
            emsize=input_size,
            dim_feedforward=mlp_dim_feedforward,
            norm_factory=norm_factory,
            **kw,
        )
        self.register_buffer(
            "regression_borders",
            _spline_based_regression_borders(num_buckets),
        )

    def project_decoder_keys(self, train_emb: torch.Tensor) -> torch.Tensor:
        """Many-class decoder keys for the train rows, ready to cache.

        Runs the classification pre-head MLP first, so the keys come from the same
        embeddings `forward` would have projected.
        """
        return self.many_class_decoder.project_keys(self.mlp_classification(train_emb))

    @override
    def forward(
        self,
        train_keys_BNHD: torch.Tensor | None,  # from project_decoder_keys
        test_emb: torch.Tensor,  # (B, M, D)
        y_train_BN: torch.Tensor,  # (B, N), only consumed by the multiclass head
        *,
        task_type: str,
        num_present_classes: int | None,
    ) -> torch.Tensor:
        """Apply the head selected by `task_type`.

        Returns `(M, B, max_num_classes)` for multiclass and `(M, B,
        num_buckets)` for regression. `train_keys_BNHD` is unused for regression,
        which has no many-class decoder, and may be None there.
        """
        if task_type == "regression":
            test_emb = self.mlp_regression(test_emb)
            return self.output_projection(test_emb).transpose(0, 1)
        if task_type == "multiclass":
            assert num_present_classes is not None
            assert train_keys_BNHD is not None, (
                "the multiclass head needs the decoder keys"
            )
            test_emb = self.mlp_classification(test_emb)
            return self.many_class_decoder(
                train_keys_BNHD,
                test_emb,
                # Missing labels must not contribute to any class.
                torch.where(torch.isfinite(y_train_BN), y_train_BN.long(), -1),
                num_present_classes=num_present_classes,
            )
        raise ValueError(f"Unsupported task type: {task_type}")
