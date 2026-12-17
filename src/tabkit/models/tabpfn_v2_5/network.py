# Adapted from Prior Labs TabPFN e1a3550. See ../_tabpfn_shared/LICENSE and NOTICE.
"""The TabPFN v2.5 architecture.

Compared to v2, this adds thinking rows, supports different input encoders, and reduces
the MLP hidden layer size.

Copyright (c) Prior Labs GmbH 2026.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from typing_extensions import override

from .._tabpfn_shared.v2_backbone import ThinkingBackbone, ThinkingConfig
from .._tabpfn_shared.v2_layers import translate_legacy_weights


@dataclass
class TabPFNV2p5Config(ThinkingConfig):
    name: str = "TabPFN-v2.5"


class LowerPrecisionLayerNorm(torch.nn.LayerNorm):
    """Keep FP16 and BF16 inputs in their dtype for narrow LayerNorm layers."""

    @override
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if (
            input.dtype in (torch.float16, torch.bfloat16)
            and sum(self.normalized_shape) < 512
        ):
            with torch.amp.autocast("cuda" if input.is_cuda else "cpu", enabled=False):
                return super().forward(input)

        return super().forward(input)


class TabPFNV2p5(ThinkingBackbone):
    config_class = TabPFNV2p5Config
    norm_layer = partial(LowerPrecisionLayerNorm, elementwise_affine=False)

    @override
    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        """Load a state dict, automatically translating base-architecture key names.

        If the state dict uses the old base-architecture naming convention, the
        keys are remapped to the v2.5 names before loading.
        """
        has_base_keys = any(
            k.startswith(("transformer_encoder.", "decoder_dict.", "y_encoder."))
            for k in state_dict
        )
        if has_base_keys:
            state_dict = _replace_keys_from_base_architecture(
                dict(state_dict), num_heads=self.nhead, hidden_width=self.emsize
            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


def _replace_keys_from_base_architecture(
    state_dict: dict[str, torch.Tensor],
    *,
    num_heads: int,
    hidden_width: int,
) -> dict[str, torch.Tensor]:
    """Translate a base-architecture state dict to the v2.5 key names.

    Keys not present in the mapping are passed through unchanged.
    """
    n_layers = sum(k.endswith("self_attn_between_features._w_qkv") for k in state_dict)

    base_to_v2_mapping = [
        ("encoder.5.layer.weight", "feature_group_embedder.weight"),
        ("encoder.5.mlp.0.weight", "feature_group_embedder.0.weight"),
        ("encoder.5.mlp.2.weight", "feature_group_embedder.2.weight"),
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
        (
            "feature_positional_embedding_embeddings.weight",
            "feature_positional_embedding_embeddings.weight",
        ),
        (
            "feature_positional_embedding_embeddings.bias",
            "feature_positional_embedding_embeddings.bias",
        ),
        (
            "add_thinking_tokens.row_token_values",
            "add_thinking_rows.row_token_values_TE",
        ),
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


parse_config = TabPFNV2p5.parse_config
get_architecture = TabPFNV2p5.from_config
