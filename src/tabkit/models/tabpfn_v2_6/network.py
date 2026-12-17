# Adapted from Prior Labs TabPFN e1a3550. See ../_tabpfn_shared/LICENSE and NOTICE.
"""TabPFN v2.6 uses learned RMSNorm scales on the shared thinking-row backbone.

Copyright (c) Prior Labs GmbH 2026.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from typing_extensions import override

from .._tabpfn_shared.v2_backbone import ThinkingBackbone, ThinkingConfig


@dataclass
class TabPFNV2p6Config(ThinkingConfig):
    name: str = "TabPFN-v2.6"


class LowerPrecisionRMSNorm(torch.nn.RMSNorm):
    """Keep FP16 and BF16 inputs in their dtype for narrow RMSNorm layers."""

    @override
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if (
            input.dtype in (torch.float16, torch.bfloat16)
            and sum(self.normalized_shape) < 512
        ):
            with torch.amp.autocast("cuda" if input.is_cuda else "cpu", enabled=False):
                return super().forward(input)

        return super().forward(input)


class TabPFNV2p6(ThinkingBackbone):
    config_class = TabPFNV2p6Config
    norm_layer = LowerPrecisionRMSNorm


parse_config = TabPFNV2p6.parse_config
get_architecture = TabPFNV2p6.from_config
