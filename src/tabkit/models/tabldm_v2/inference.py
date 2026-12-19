"""Inductive Xiaomi-TabLDM-2 preset from autogluon/tabarena#813."""

from dataclasses import replace

from ...weights import Checkpoint
from ..kumo.inference import preset as kumo_preset


def preset():
    from .processing_tabldm_v2 import text_columns

    return replace(
        kumo_preset("large"),
        tensor_input=False,
        categorical_columns=text_columns,
        checkpoint=Checkpoint(
            {"classification": "checkpoints/v2/clf_v2.ckpt", "regression": "checkpoints/v2/reg_v2.ckpt"},
            "occams/Xiaomi-TabLDM",
            "c93f4fefab4994b6abab8e1f6ef8099ad1cd5ae5",
        ),
        member_batch_size=1,
    )
