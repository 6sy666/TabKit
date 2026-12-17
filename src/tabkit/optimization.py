# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kumo's batched Muon and schedule adapted for TabKit heads.

Based on NVIDIA structured-data-models 5560e8ab8, train/kumo/tabular/optim.py.
"""

import math
from collections import defaultdict

import torch


class _BatchedMuon(torch.optim.Muon):
    """Run Kumo's Newton-Schulz iteration on equally shaped matrices together."""

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            batches = defaultdict(list)
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                batches[p.shape, p.device, p.dtype].append((p, p.grad, state["momentum_buffer"]))

            for entries in batches.values():
                params, grads, buffers = zip(*entries, strict=True)
                momentum = group["momentum"]
                torch._foreach_lerp_(buffers, grads, 1 - momentum)
                updates = (
                    torch._foreach_lerp(grads, buffers, momentum) if group["nesterov"] else buffers
                )
                x = torch.stack(updates).bfloat16()  # [matrices, rows, columns]
                rows, columns = params[0].shape
                if rows > columns:
                    x = x.mT
                x.div_(x.norm(dim=(-2, -1), keepdim=True).clamp_min(group["eps"]))
                a, b, c = group["ns_coefficients"]
                for _ in range(group["ns_steps"]):
                    gram = x @ x.mT
                    polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                    x = torch.baddbmm(x, polynomial, x, beta=a)
                if rows > columns:
                    x = x.mT
                # match_rms_adamw scales the update, leaving weight decay at the base LR.
                scale = 0.2 * math.sqrt(max(rows, columns))
                lr = group["lr"]
                torch._foreach_mul_(params, 1 - lr * group["weight_decay"])
                torch._foreach_add_(params, x.unbind(), alpha=-lr * scale)
        return loss


class MuonAdamW(torch.optim.Optimizer):
    """A single PyTorch optimizer for Kumo's Muon and AdamW parameter groups.

    Mark matrix groups with use_muon=True. All other groups use AdamW.
    The scheduler and checkpoint see one ordered list of parameter groups.
    """

    def __init__(self, params, lr=3e-4, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, use_muon=False))
        self.defaults.update(adam_betas=betas, adam_eps=eps)
        self._bind_optimizers()

    def _bind_optimizers(self):
        # Both branches share the actual group dictionaries with the scheduler.
        # Loading an Optimizer state dict replaces them, so rebuild these views.
        branches = []
        options = dict(lr=self.defaults["lr"], weight_decay=self.defaults["weight_decay"])
        for use_muon in (True, False):
            groups = [g for g in self.param_groups if g["use_muon"] == use_muon]
            if not groups:
                continue
            if use_muon:
                opt = _BatchedMuon(groups, adjust_lr_fn="match_rms_adamw", **options)
            else:
                fused = all(p.is_cuda for g in groups for p in g["params"])
                opt = torch.optim.AdamW(
                    groups,
                    betas=self.defaults["adam_betas"],
                    eps=self.defaults["adam_eps"],
                    fused=fused,
                    **options,
                )
            for group in groups:
                for p in group["params"]:
                    if p in self.state:
                        opt.state[p] = self.state[p]
            branches.append(opt)
        self.optimizers = tuple(branches)

    def __setstate__(self, state):
        super().__setstate__(state)
        self._bind_optimizers()

    def add_param_group(self, param_group):
        if type(param_group.get("use_muon", False)) is not bool:
            raise ValueError("use_muon must be a boolean")
        super().add_param_group(param_group)
        if hasattr(self, "optimizers"):
            self._bind_optimizers()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for opt in self.optimizers:
            count = len(opt.state)
            opt.step()
            # The state tensors are shared. Only newly initialized entries need linking.
            if len(opt.state) != count:
                self.state.update(opt.state)
        return loss


def get_scheduler(
    name, optimizer, *, num_warmup_steps=0, num_training_steps=None, lr_end_factor=0.0
):
    """Return a PyTorch scheduler for one optimizer, including a hybrid optimizer."""
    if name not in ("constant", "linear", "cosine"):
        raise ValueError(f"Unsupported lr_scheduler_type: {name!r}")
    if name != "constant" and (num_training_steps is None or num_training_steps < 1):
        raise ValueError(f"Set num_training_steps for a {name} schedule")
    if num_warmup_steps < 0 or not 0 <= lr_end_factor <= 1:
        raise ValueError("Invalid num_warmup_steps or lr_end_factor")
    if name == "constant" and (num_warmup_steps or lr_end_factor):
        raise ValueError("A constant schedule takes no warmup or end factor")

    def factor(step):
        if name == "constant":
            return 1.0
        if step < num_warmup_steps:
            return step / num_warmup_steps
        progress = min(
            1.0, (step - num_warmup_steps) / max(1, num_training_steps - num_warmup_steps)
        )
        decay = 1 - progress if name == "linear" else 0.5 * (1 + math.cos(math.pi * progress))
        return lr_end_factor + (1 - lr_end_factor) * decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
