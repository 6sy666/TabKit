# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Fitted, context-only table transforms for the Kumo-Tabular v1.0.1 weights.

Adapted from NVIDIA structured-data-models (Apache-2.0). The order of draws
on the device generator is part of the checkpoint's ensemble recipe.
"""

import numpy as np
import torch
from torch import nn

from ...preprocessing.columns import InputColumns, query_frame, varying_columns
from ...preprocessing.ecoc import draw_codebook
# Keep the original Member import path for fitted v1 tables.
from ...preprocessing.ensemble import EncodedMember as Member
from ...preprocessing.ensemble import class_shift_offsets, draw_signs, fit_feature_orders
from ...preprocessing.sklearn import OrdinalFrameEncoder
from ...preprocessing.targets import StandardizedTarget
from ...preprocessing.transforms import NumericalViews
from ...processing_config import PostprocessingConfig, PreprocessingConfig
from ...task import TableSchema, context_labels, regression_targets
from .configuration_kumo import REGRESSION_OUTPUT


_CLASSIFICATION = PostprocessingConfig()
_REGRESSION = PostprocessingConfig(**REGRESSION_OUTPUT)


class KumoRecipe(nn.Module):
    def __init__(self, x, y, categorical_columns, config, device):
        super().__init__()
        preprocessing = config.preprocessing or PreprocessingConfig()
        schema, frame = TableSchema.fit(
            x,
            categorical_columns,
            preserve_tensor=True,
        )
        self.input_encoder, frame = OrdinalFrameEncoder.fit_optional(
            frame, schema, preprocessing
        )
        if self.input_encoder is not None:
            schema, frame = TableSchema.fit(frame, (), preserve_tensor=True)
        self.columns = InputColumns(schema, frame, device)
        numeric, categorical = self.columns(frame, device)
        generator = torch.Generator(device=device).manual_seed(config.seed)
        size = config.num_estimators
        # Target transforms draw first, followed by feature flips and Latin permutations.
        self.classes = None
        if config.task == "classification":
            labels = context_labels(y, len(frame))
            self.classes, codes = np.unique(labels, return_inverse=True)
            target = torch.as_tensor(codes, device=device)
            nclass = len(self.classes)
            offsets = class_shift_offsets(nclass, size, device=device, generator=generator)
        else:
            target = torch.as_tensor(
                regression_targets(y, len(frame)), dtype=torch.float32, device=device
            )
            self.target = StandardizedTarget(target)
            target = self.target(target)
            offsets = [
                draw_signs(1, like=target, generator=generator) for _ in range(size)
            ]

        self.register_buffer("numeric_index", varying_columns(numeric))
        self.register_buffer("categorical_index", varying_columns(categorical))
        numeric = numeric.index_select(-1, self.numeric_index)
        categorical = categorical.index_select(-1, self.categorical_index)
        # Generated count columns use numerical Fourier features.
        is_cat = torch.cat(
            (
                torch.zeros(numeric.size(1), device=device, dtype=torch.bool),
                self.categorical_index >= len(self.columns.count_indices),
            )
        )
        self.members = nn.ModuleList()
        self.postprocessing = config.postprocessing
        numbers = NumericalViews(preprocessing, size, seed=config.seed).fit(numeric)
        categories = NumericalViews(preprocessing, size, seed=config.seed).fit(categorical)
        for i in range(size):
            member = Member(i, numbers.view_ids[i])
            member.numeric = numbers.for_member(i)
            member.categorical = categories.for_member(i)
            member.register_buffer(
                "sign", draw_signs(numeric.size(1), like=numeric, generator=generator)
            )
            member.register_buffer("offset", offsets[i])
            self.members.append(member)
        fit_feature_orders(
            self.members, [is_cat] * size, method=config.feature_shuffle,
            max_features=config.max_features, generator=generator,
        )
        for member in self.members:
            codebook = None
            if self.classes is not None and nclass > 10:
                codebook = draw_codebook(nclass, device, generator)
            member.register_buffer("codebook", codebook)
        self._context_inputs = numeric, categorical, target

    def take_context(self):
        inputs = self._context_inputs
        del self._context_inputs
        return inputs

    @property
    def post(self):
        return self.postprocessing or (_REGRESSION if self.classes is None else _CLASSIFICATION)

    def query(self, x, *, tensor=False):
        frame = query_frame(x, self.columns.schema, self.input_encoder, tensor=tensor)
        num, cat = self.columns(frame, self.numeric_index.device)
        return num.index_select(-1, self.numeric_index), cat.index_select(
            -1, self.categorical_index
        )

    def targets(self, member, y):
        if self.classes is None:
            return y * member.offset
        return member.shift_targets(y, len(self.classes))

    def scores(self, member, output):
        if self.classes is None:
            original = self.target.inverse_transform(output * member.offset)
            return original.sort(dim=-1).values
        n = len(self.classes)
        if member.codebook is not None:
            mapping = member.codebook[:, None, :]
            scores = output.log_softmax(-1).gather(
                -1, mapping.expand(-1, output.size(-2), -1)
            )
            active = mapping != 9
            output = scores.masked_fill(~active, 0).sum(0) / active.sum(0)
        # SDM stacks class columns in the first member's order for the reduction.
        return member.align_scores(output, n, reference=self.members[0])
