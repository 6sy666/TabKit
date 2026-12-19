"""Ordered transforms and rejection filters for generated, unencoded tasks."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import batched
from random import Random
from typing import Protocol

import torch

from ..task import TabTask


class PriorStep(Protocol):
    """Return a new task or reject the current group by returning None."""

    def __call__(self, table: TabTask, *, generator: torch.Generator) -> TabTask | None: ...


@dataclass(frozen=True)
class _MaskFeatures:
    probability: float

    def __post_init__(self):
        if not 0 <= self.probability <= 1:
            raise ValueError("mask_features requires probability in [0, 1]")

    def __call__(self, table, *, generator):
        def mask(x):
            missing = torch.rand(x.shape, generator=generator) < self.probability
            return x.masked_fill(missing, torch.nan)

        return replace(table, x_context=mask(table.x_context), x_query=mask(table.x_query))


def _select_columns(table, indices):
    categorical = table.categorical_columns
    if categorical is not None:
        old = set(categorical)
        categorical = tuple(i for i, col in enumerate(indices.tolist()) if col in old)
    return replace(
        table, x_context=table.x_context[:, indices], x_query=table.x_query[:, indices],
        categorical_columns=categorical,
    )


class _ShuffleColumns:
    def __call__(self, table, *, generator):
        order = torch.randperm(table.x_context.shape[1], generator=generator)
        return _select_columns(table, order)


def varying_columns(support):
    """Treat NaN as a distinct value and all-missing columns as constant."""
    return (support != support[:1]).any(dim=0) & ~support.isnan().all(dim=0)


class _DropConstant:
    def __call__(self, table, *, generator):
        indices = varying_columns(table.x_context).nonzero().flatten()
        return _select_columns(table, indices) if indices.numel() else None


@dataclass(frozen=True)
class _MinFeatures:
    count: int

    def __post_init__(self):
        if type(self.count) is not int or self.count < 1:
            raise ValueError("min_features requires a positive integer count")

    def __call__(self, table, *, generator):
        return table if table.x_context.shape[1] >= self.count else None


_FACTORIES = {
    "drop_constant": _DropConstant,
    "mask_features": _MaskFeatures,
    "shuffle_columns": _ShuffleColumns,
    "min_features": _MinFeatures,
}


def list_prior_steps() -> tuple[str, ...]:
    return tuple(sorted(_FACTORIES))


def register_prior_step(name: str, factory: Callable[..., PriorStep]) -> None:
    """Register a factory for an iterator-local transform or filter."""
    if not isinstance(name, str) or not name or name.strip() != name:
        raise ValueError("Expected a nonempty step name without surrounding whitespace")
    if name in _FACTORIES:
        raise ValueError(f"Prior step {name!r} is already registered")
    if not callable(factory):
        raise TypeError("A prior step factory must be callable")
    _FACTORIES[name] = factory


def build_steps(steps):
    for spec in steps:
        if isinstance(spec, str):
            name, options = spec, {}
        elif isinstance(spec, dict):
            options = spec.copy()
            name = options.pop("name", None)
        else:
            raise TypeError("Expected a prior step name or a dict with a name")
        if not isinstance(name, str) or name not in _FACTORIES:
            raise ValueError(f"Unknown prior step {name!r}. Choose from {list_prior_steps()}")
        step = _FACTORIES[name](**options)
        if not callable(step):
            raise TypeError(f"Prior step {name!r} must be callable")
        yield name, step


def apply_steps(tasks, steps, *, seed, group_size, max_attempts):
    # Step draws never advance the underlying generator or another step's RNG.
    rng = Random(f"steps:{seed}")
    pipeline = [
        (name, step, torch.Generator().manual_seed(rng.getrandbits(63)))
        for name, step in build_steps(steps)
    ]
    rejected = 0
    for group in batched(tasks, group_size):
        accepted = []
        for table in group:
            for name, step, generator in pipeline:
                table = step(table, generator=generator)
                if table is None:
                    break
                if not isinstance(table, TabTask):
                    raise TypeError(f"Prior step {name!r} must return a TabTask or None")
            if table is None:
                rejected += 1
                if rejected >= max_attempts:
                    raise RuntimeError(
                        f"Rejected {rejected} consecutive groups. Last rejecting step: {name!r}"
                    )
                break
            accepted.append(table)
        else:
            rejected = 0
            yield from accepted
