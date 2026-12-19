# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kumo sampling adapted from NVIDIA structured-data-models 5560e8ab8.

TabKit yields unpadded episodes with local RNG streams instead of resetting
process-wide seeds. Support normalization and rejection tests follow Kumo.
"""

from bisect import bisect_left
from collections.abc import Iterator

import numpy as np
import torch
from sdm import Stype, Task
from sdm.prior import UniformInt, should_drop
from sdm.prior.tabular.transform._table import (
    categorical_mask,
    category_values,
    feature_order,
)
from torch.utils.data import get_worker_info

from ..task import TabTask
from ._base import bounds
from .kumo import KumoPrior
from .steps import varying_columns

COLUMN_BUCKETS = (*range(8, 97, 8), 100)

MAX_COLUMNS_LADDER = (
    (10_240, None),
    (20_000, 80),
    (30_000, 60),
    (40_000, 40),
    (50_000, 30),
    (60_000, 20),
    (65_000, 15),
    (None, 10),
)


def tasks(config: KumoPrior, prior) -> Iterator[TabTask]:
    generator = torch.Generator().manual_seed(config.worker_seed)
    trivial_rng = np.random.default_rng(config.worker_seed + 0x7E1)
    layouts = _layouts(config, prior.schema_sampler, generator)
    for num_rows, split, num_classes, column_sampler in layouts:
        for _ in range(config.group_size):
            x, y, categorical = _sample_dataset(
                prior, config, column_sampler, num_classes, num_rows, split, generator, trivial_rng
            )
            cat_columns = tuple(categorical.nonzero().flatten().tolist())
            yield TabTask(x[:split], y[:split], x[split:], cat_columns, y[split:])


def _sample_dataset(
    prior,
    config: KumoPrior,
    column_sampler: UniformInt,
    num_classes: int | None,
    num_rows: int,
    train_size: int,
    generator: torch.Generator,
    trivial_rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample features, targets, and a categorical mask."""
    num_columns = column_sampler.sample(generator=generator)
    for attempt in range(100):
        schema = prior.schema_sampler.sample(
            num_columns=num_columns,
            num_classes=num_classes,
            generator=generator,
        )
        sample = prior.sample(
            num_rows=num_rows,
            schema=schema,
            generator=generator,
        )
        if sample is None:
            continue
        x, y = sample
        features, categorical = _features(x)
        if y.categorical.size(-1):
            target = y.categorical.code.squeeze(-1).long()
            aligned = _match_classes(features, target, train_size, generator)
            if aligned is None:
                continue
            features, target = aligned
        else:
            target = y.numerical.squeeze(-1)
            if (
                target.std(correction=0) < 1e-8
                or target[:train_size].std(correction=0) <= config.min_regression_train_std
            ):
                continue
        keep = varying_columns(features[:train_size])
        features, categorical = features[:, keep], categorical[keep]
        if features.size(-1) == 0:
            continue
        # Check only the first five attempts to bound probe fits.
        if attempt < 5 and _reject(config, features, target, trivial_rng):
            continue
        return features, target, categorical
    raise RuntimeError(f"No valid dataset after 100 attempts (rows={num_rows}, split={train_size})")


def _layouts(config, schema_sampler, generator):
    """Sample the shared layout and class budget once per group."""
    columns = schema_sampler.num_columns
    classes = schema_sampler.num_classes
    min_fraction, max_fraction = bounds(config.support_fraction)
    worker = get_worker_info()
    worker_id = worker.id if worker else 0
    rng = np.random.default_rng([config.seed, worker_id])
    column_buckets = [w for w in COLUMN_BUCKETS if columns.low <= w < columns.high]
    column_buckets.append(columns.high)
    while True:
        low, high = bounds(config.num_rows)
        if config.replay_small:
            probability = rng.random()
            if probability < 0.05:
                low = high = min(int(rng.integers(200, 1000)), high)
            elif probability < 0.3:
                low, high = min(1000, high), min(10_000, high)
        if low == high:
            num_rows = low
        else:
            num_rows = int(np.exp(rng.uniform(np.log(low), np.log(high))))
        max_columns = columns.high
        for limit, cap in MAX_COLUMNS_LADDER:
            if limit is None or num_rows <= limit:
                if cap is not None:
                    max_columns = min(max_columns, cap)
                break
        max_columns = max(columns.low, max_columns)
        fraction = torch.rand((), generator=generator, dtype=torch.float64).item()
        fraction = min_fraction + fraction * (max_fraction - min_fraction)
        split = min(max(int(num_rows * fraction), 1), num_rows - 1)
        num_classes = classes.sample(generator=generator) if classes is not None else None
        column_draw = int(rng.integers(columns.low, max_columns + 1))
        bucket = bisect_left(column_buckets, column_draw)
        max_column_width = min(column_buckets[bucket], max_columns)
        column_sampler = UniformInt(
            low=column_buckets[bucket - 1] + 1 if bucket else columns.low,
            high=max_column_width,
        )
        yield num_rows, split, num_classes, column_sampler


def _features(x):
    if not x.active_stypes <= {Stype.numerical, Stype.categorical}:
        raise ValueError("Training features must be numerical or categorical")
    features = torch.cat(
        (x.numerical, category_values(x.categorical, x.numerical.dtype)), dim=-1
    )
    return features[..., feature_order(x)], categorical_mask(x)


def _match_classes(features, target, split, generator):
    """Try the original order and up to ten shuffles for equal class coverage."""
    for attempt in range(11):
        order = torch.randperm(len(target), generator=generator) if attempt else slice(None)
        candidate = target[order]
        context, query = candidate[:split].unique(), candidate[split:].unique()
        if len(context) >= 2 and torch.equal(context, query):
            return features[order], candidate.unique(return_inverse=True)[1]
    return None


def _reject(config, features, target, rng):
    keep_trivial = config.keep_trivial_prob > 0.0 and (
        config.keep_trivial_prob >= 1.0 or rng.random() < config.keep_trivial_prob
    )
    if config.task == "regression" and config.prior_options.get("y_heavy_tail_prob", 0.2) > 0:
        target = _robust_probe_target(target)
    return should_drop(
        x=features, y=target, task_type=Task(config.task),
        drop_trivial=not keep_trivial, drop_unlearnable=True,
    )


def _robust_probe_target(y: torch.Tensor) -> torch.Tensor:
    centered = y - y.median()
    mad = 1.4826 * centered.abs().median()
    std = y.std(correction=0)
    scale = torch.where(mad > 0, mad, torch.where(std > 0, std, torch.ones_like(std)))
    return (centered / scale).clamp(-4.0, 4.0)
