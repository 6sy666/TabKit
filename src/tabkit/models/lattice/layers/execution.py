# Adapted from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. BSD 3-Clause License; see NOTICE and
# src/lattice/_model/LICENSE.

from __future__ import annotations
from contextlib import contextmanager

import torch
from torch import nn

from ....nn.kv_cache import LayerInputCache, QuantizedProjection
from .kv_cache import LatticeCache


@contextmanager
def stage_on_device(module: nn.Module, device: torch.device):
    """Run ``module`` on ``device``, restoring its parameters afterwards.

    The inference manager may offload an intermediate activation to host memory
    when it does not fit on the GPU (``offload='auto'``). The next stage then
    receives a CPU tensor while its parameters still live on the GPU, which
    previously surfaced as an opaque
    ``Expected all tensors to be on the same device`` error inside
    ``native_layer_norm``. Following the activation instead keeps the pipeline
    correct (at the cost of running that stage on the host), which is the
    behaviour a user asking for an offloaded inference expects.
    """
    first_param = next(module.parameters(), None)
    if first_param is None:
        yield
        return
    origin = first_param.device
    if origin == device:
        yield
        return
    module.to(device)
    try:
        yield
    finally:
        module.to(origin)


def stage_config_on_device(config, device: torch.device):
    """Copy of a ``MgrConfig`` that pins the inference manager to ``device``."""
    from .inference_config import MgrConfig

    cfg = MgrConfig()
    if config is not None:
        for key, value in config.items():
            cfg._validate_and_set(key, value)
    cfg.device = device
    return cfg


def _align_lattice_cache(cache: LatticeCache, device: torch.device, icl_only: bool = False) -> LatticeCache:
    """Move cached K/V (and ECDF statistics) to ``device`` in place when needed.

    Only the support-side state is cached, so this is cheap; it is skipped
    entirely when the entries already live on ``device``.
    """
    if cache is None:
        return cache
    names = ("icl_cache",) if icl_only else ("col_cache", "icl_cache")
    for name in names:
        kv_cache = getattr(cache, name, None)
        if kv_cache is None or not kv_cache.kv:
            continue
        entry = next(iter(kv_cache.kv.values()))
        key = entry["rows"] if isinstance(kv_cache, LayerInputCache) else entry.key
        if isinstance(key, QuantizedProjection):
            key = key.data
        if key is None or key.device == device:
            continue
        setattr(cache, name, kv_cache.to(device))
    return cache
