# Portions derived from TabPFN Extensions:
# Copyright 2025 Prior Labs GmbH
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Generate one ensemble member's error-correcting output codebook.
import math

import torch
from torch import Tensor


def draw_codebook(
    num_classes: int,
    device: torch.device,
    generator: torch.Generator | None,
    *,
    max_classes: int = 10,
) -> Tensor:
    rest_idx = max_classes - 1
    num_codes = max(
        # Give every class its own output in at least one task.
        math.ceil(num_classes / rest_idx),
        4 * math.ceil(math.log(num_classes, max_classes)),
    )
    # Bound the quadratic distance search for large targets.
    num_draws = 50 if num_classes <= 200 else 1
    codebook = torch.full(
        size=(num_draws, num_codes, num_classes),
        fill_value=rest_idx,
        dtype=torch.long,
        device=device,
    )
    coverage = torch.zeros(num_draws, num_classes, device=device)
    for code in codebook.unbind(dim=1):
        priority = coverage + 0.1 * torch.rand(
            num_draws, num_classes, device=device, generator=generator
        )
        chosen = priority.argsort(dim=-1)[:, :rest_idx]
        symbols = torch.rand(
            num_draws, rest_idx, device=device, generator=generator
        ).argsort(dim=-1)
        code.scatter_(dim=-1, index=chosen, src=symbols)
        coverage.scatter_add_(
            dim=-1,
            index=chosen,
            src=torch.ones_like(chosen, dtype=coverage.dtype),
        )

    if num_draws == 1:
        return codebook[0]

    distance = torch.zeros(
        num_draws,
        num_classes,
        num_classes,
        dtype=torch.long,
        device=device,
    )
    for code in codebook.unbind(dim=1):
        distance += code.unsqueeze(-1) != code.unsqueeze(-2)
    rows, cols = torch.triu_indices(num_classes, num_classes, offset=1, device=device)
    pairwise = distance[:, rows, cols]
    # Prefer minimum distance, breaking ties by total pairwise distance.
    score = pairwise.amin(dim=-1) * (pairwise.size(-1) * num_codes + 1) + pairwise.sum(
        dim=-1
    )
    return codebook.index_select(0, score.argmax().view(1)).squeeze(0)
