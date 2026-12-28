"""Local Lattice 1.1 checkpoints and adaptive member sizing."""

from functools import partial
from pathlib import Path

from ...batching import ServingBatchSizing
from ...inference import InferencePreset
from ...weights import HubWeights


def checkpoint(task, root=None, *, size):
    if root is None or isinstance(root, HubWeights):
        raise ValueError("Provide local Lattice 1.1 weights with weights=path")
    path = Path(root).expanduser()
    if not path.is_dir():
        return path
    nested = path / ("default" if size == "small" else size)
    if nested.is_dir():
        path = nested
    return path / ("cls.ckpt" if task == "classification" else "reg.ckpt")


def memory(config, columns, element_bytes):
    from ..lattice.official_recipe.adaptive_batching import estimate_memory

    work, kv, fixed = estimate_memory(
        columns=columns, groups=(columns + 2) // 3 + config.num_readout_tokens,
        cell=config.cell_channels, icl=config.icl_channels, layers=config.num_icl_layers,
        blocks=config.num_embedding_layers, inducing=config.num_inducing_points,
        quantiles=999 if config.task == "regression" else 0, element_bytes=element_bytes,
    )
    return (work * 3 + 1) // 2, kv, fixed


def serving_batch_sizing(head, shape, classes, device):
    rows, columns = shape
    work, kv, fixed = memory(head.config, columns, 2 if device.type == "cuda" else 4)
    output = head.config.num_estimators * (classes or 999) * 4
    return ServingBatchSizing(rows * (work + 2 * kv) + 2 * fixed, work, output)


def preset(size):
    return InferencePreset(
        checkpoint=partial(checkpoint, size=size),
        num_estimators=8,
        member_batch_size=8,
        reuse_validation_network=True,
        independent_queries=True,
        serving_batch_sizing=serving_batch_sizing,
        cache_devices=("device", "cpu", "cpu_members"),
    )
