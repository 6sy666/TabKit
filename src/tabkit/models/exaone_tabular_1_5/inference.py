"""Standard EXAONE-Tabular-1.5 checkpoints from autogluon/tabarena#798."""

from dataclasses import replace

import torch

from ...weights import Checkpoint
from ..kumo.inference import KumoBatchSizing
from ..kumo.inference import preset as kumo_preset


class EXAONEBatchSizing(KumoBatchSizing):
    @classmethod
    def from_config(cls, config, rows, columns, classes, dtype):
        # Summary rows and rank tables survive between blocks in FP32.
        cost = super().from_config(
            config, rows + config.column_tokens, columns, classes, torch.float32
        )
        width = min(2 * columns, config.max_features)
        ranks = 3 * min(rows, config.rank_knots) * width * 4
        return replace(cost, fit_per_member=cost.fit_per_member + ranks)

    def members(self, total, budget):
        return min(8, super().members(total, budget))


def preset():
    return replace(
        kumo_preset("large"),
        tensor_input=False,
        fit_offload=False,
        max_context_rows=100_000,
        checkpoint=Checkpoint(
            {
                "classification": "v1.5/exaone-tabular-classifier-v1.5_default.safetensors",
                "regression": "v1.5/exaone-tabular-regressor-v1.5_default.safetensors",
            },
            "LG-AI-Research/EXAONE-Tabular",
            "cc9242c2aaec27ebe0aea5cf6016260bd4e976a3",
        ),
        num_estimators=32,
        member_batch_size="auto",
        serving_batch_sizing=EXAONEBatchSizing.for_head,
    )
