# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optimizer selection and parameter grouping for Trainer.

The Muon split adapts NVIDIA structured-data-models 5560e8ab8,
train/kumo/tabular/optim.py, for TabKit's task heads.
"""

import re

import torch
from torch import nn

from .optimization import MuonAdamW


def _muon_parameter_groups(model):
    """Give label projections, readouts and query scales priority over Linear weights."""
    # Include the label and decoder module names used by TabICLv2 and TabPFNv2.
    adamw_modules = {
        "y_emb",
        "y_lin",
        "y_encoder",
        "target_embedder",
        "head",
        "decoder",
        "output_projection",
    }
    linear, adamw, scales = set(), set(), set()
    for name, module in model.named_modules():
        role = name.rpartition(".")[2]
        if isinstance(module, nn.Linear):
            linear.add(module.weight)
        if role in adamw_modules:
            adamw.update(module.parameters())
        if role in ("query_scaling", "ssmax_layer"):
            scales.update(module.parameters())

    # named_parameters deduplicates tied weights and preserves model order.
    linear.difference_update(adamw, scales)
    muon, decay, no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p in linear and p.ndim == 2:
            muon.append(p)
        elif p in scales or (
            p.ndim >= 2 and name.rpartition(".")[2] not in ("num_freq", "cat_freq")
        ):
            decay.append(p)
        else:
            no_decay.append(p)
    return muon, decay, no_decay


def _muon_adamw(model, *, weight_decay=0.01, **kwargs):
    muon, decay, no_decay = _muon_parameter_groups(model)
    groups = [
        {"params": muon, "use_muon": True},
        {"params": decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    optimizer = MuonAdamW([g for g in groups if g["params"]], weight_decay=weight_decay, **kwargs)
    # A partially frozen model may have just one active branch.
    if len(optimizer.optimizers) == 1:
        return optimizer.optimizers[0]
    return optimizer


_OPTIMIZERS = {
    "adamw": torch.optim.AdamW,
    "adamw_torch": torch.optim.AdamW,
    "adamw_torch_fused": torch.optim.AdamW,
    "adam": torch.optim.Adam,
    "sgd": torch.optim.SGD,
    "adagrad": torch.optim.Adagrad,
    "rmsprop": torch.optim.RMSprop,
    "muon_adamw": _muon_adamw,
}


def list_optimizers() -> tuple[str, ...]:
    """Return all optimizer names accepted by TrainingArguments."""
    return tuple(_OPTIMIZERS)


def register_optimizer(name, builder):
    """Register an Optimizer subclass or a factory taking (model, **kwargs)."""
    if not isinstance(name, str) or not name.strip() or not callable(builder):
        raise ValueError("Provide an optimizer name and a callable builder")
    if name in _OPTIMIZERS:
        raise ValueError(f"Optimizer {name!r} is already registered")
    _OPTIMIZERS[name] = builder


def get_optimizer_cls_and_kwargs(args, model=None):
    """Resolve a name without constructing optimizer state or modifying the model."""
    builder = _OPTIMIZERS[args.optim]
    kwargs = dict(lr=args.learning_rate, weight_decay=args.weight_decay)
    if builder in (torch.optim.Adam, torch.optim.AdamW, _muon_adamw):
        kwargs.update(betas=(args.adam_beta1, args.adam_beta2), eps=args.adam_epsilon)
    if args.optim == "adamw_torch_fused":
        kwargs["fused"] = True
    kwargs.update(args.optim_args)
    return builder, kwargs


def decay_parameter_names(model):
    """Exclude biases and normalization parameters from standard weight decay."""
    norms = (nn.LayerNorm, nn.RMSNorm, nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
    excluded = {
        p for layer in model.modules() if isinstance(layer, norms) for p in layer.parameters()
    }
    pattern = re.compile(r"bias|layernorm|rmsnorm|(?:^|[._])norm(?:$|[.])", re.IGNORECASE)
    return {
        name
        for name, p in model.named_parameters()
        if p not in excluded and not pattern.search(name)
    }


def build_optimizer(model, builder, kwargs, get_decay_parameter_names):
    """Pass parameter groups to a PyTorch class, or the whole model to a factory."""
    if builder is MuonAdamW:
        return _muon_adamw(model, **kwargs)
    if isinstance(builder, type) and issubclass(builder, torch.optim.Optimizer):
        names = get_decay_parameter_names(model)
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            if p.requires_grad:
                (decay if name in names else no_decay).append(p)
        groups = [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}]
        return builder([group for group in groups if group["params"]], **kwargs)
    optimizer = builder(model, **kwargs)
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("An optimizer factory must return a torch.optim.Optimizer")
    return optimizer
