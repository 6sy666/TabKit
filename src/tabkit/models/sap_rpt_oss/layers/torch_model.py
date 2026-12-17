# SPDX-FileCopyrightText: 2025 SAP SE
#
# SPDX-License-Identifier: Apache-2.0

"""Prediction heads for the SAP-RPT-OSS checkpoint distributed with L2 regression."""

import re

import torch
from torch import nn
from transformers.activations import gelu
from transformers.models.roberta.modeling_roberta import RobertaConfig

from ..constants import ModelSize, QUANTILE_DIMENSION_DEFAULT
from .attention import TwoDimensionalAttentionLayer
from .embeddings import CellEmbeddings


class RPT(nn.Module):
    def __init__(self, model_size: ModelSize):
        super().__init__()
        num_layers, hidden_size = model_size.value
        self.config = RobertaConfig(
            num_hidden_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=hidden_size * 4,
            num_attention_heads=hidden_size // 64,
            layer_norm_eps=1e-5,
            type_vocab_size=1,
            hidden_dropout_prob=0.1,
        )
        self.dense_classif = nn.Linear(hidden_size, hidden_size)
        self.output_head_classif = nn.Linear(hidden_size, QUANTILE_DIMENSION_DEFAULT)
        self.dense_reg = nn.Linear(hidden_size, hidden_size)
        self.output_head_reg = nn.Linear(hidden_size, 1)
        self.embeddings = CellEmbeddings(
            self.config, regression_type="l2", is_target_content_mapping=False
        )
        self.in_context_encoder = nn.ModuleList(
            TwoDimensionalAttentionLayer(self.config) for _ in range(num_layers)
        )

    @staticmethod
    def build_context_attention_mask(data, device):
        """All rows see the context. A query additionally sees itself."""
        target = data["target"].to(device)
        if target.ndim != 1:
            raise ValueError("Expected one target per row")
        mask = torch.eye(len(target), device=device)
        mask[:, target > -99] = 1
        return (1.0 - mask) * torch.finfo(mask.dtype).min

    def forward_heads(self, encoder_outputs, is_regression):
        if is_regression:
            return self.output_head_reg(gelu(self.dense_reg(encoder_outputs)))
        return self.output_head_classif(
            gelu(self.dense_classif(encoder_outputs))
        ).squeeze(-1)

    @staticmethod
    def copy_last_layer_weights_to_all(state_dict):
        # Find encoder layers by filtering keys containing 'in_context_encoder'
        encoder_layers = [
            key for key in state_dict.keys() if "in_context_encoder" in key
        ]

        # Extract max layer number using regex (if they follow a pattern like in_context_encoder.X)
        layer_numbers = []
        for key in encoder_layers:
            match = re.search(r"in_context_encoder\.(\d+)", key)
            if match:
                layer_numbers.append(int(match.group(1)))
        last_layer_num = max(layer_numbers)

        for k in list(state_dict.keys()):
            if f"in_context_encoder.{last_layer_num}." in k:
                for layer_idx in range(last_layer_num):
                    state_dict[
                        k.replace(
                            f"in_context_encoder.{last_layer_num}.",
                            f"in_context_encoder.{layer_idx}.",
                        )
                    ] = state_dict[k]
        return state_dict

    def load_weights(
        self, checkpoint_path, device: torch.device, is_copy_last_layer=True
    ):
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)

        if is_copy_last_layer:
            state_dict = self.copy_last_layer_weights_to_all(state_dict)
        self.load_state_dict(
            {k.removeprefix("module."): v for k, v in state_dict.items()}, strict=True
        )

    def encode(self, data, is_regression):
        hidden = self.embeddings(data, is_regression)
        attention = self.build_context_attention_mask(data, hidden.device).to(
            hidden.dtype
        )
        for layer in self.in_context_encoder:
            hidden = layer(hidden, attention)
        return hidden[:, -1]

    def forward(self, data, is_regression):
        return self.forward_heads(self.encode(data, is_regression), is_regression)
