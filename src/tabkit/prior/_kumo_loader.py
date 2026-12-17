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

from ..batch import TableEpisode
from ._base import bounds
from ._kumo_recipe import make_prior
from .kumo import KumoPrior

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


def episodes(config: KumoPrior) -> Iterator[TableEpisode]:
    prior = make_prior(Task(config.task), **config.prior_options)
    columns = UniformInt(*bounds(config.num_columns))
    prior.schema_sampler.num_columns = columns
    if config.num_classes is not None:
        prior.schema_sampler.num_classes = UniformInt(*bounds(config.num_classes))
    min_fraction, max_fraction = bounds(config.support_fraction)
    worker = get_worker_info()
    worker_id = worker.id if worker else 0
    seed = config.seed + worker_id
    rng = np.random.default_rng([config.seed, worker_id])
    generator = torch.Generator().manual_seed(seed)
    trivial_rng = np.random.default_rng(seed + 0x7E1)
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
        classes = prior.schema_sampler.num_classes
        num_classes = classes.sample(generator=generator) if classes is not None else None
        column_draw = int(rng.integers(columns.low, max_columns + 1))
        bucket = bisect_left(column_buckets, column_draw)
        max_column_width = min(column_buckets[bucket], max_columns)
        column_sampler = UniformInt(
            low=column_buckets[bucket - 1] + 1 if bucket else columns.low,
            high=max_column_width,
        )
        for _ in range(config.group_size):
            x, y, categorical = _sample_dataset(
                prior, config, column_sampler, num_classes, num_rows, split, generator, trivial_rng
            )
            x = _standardize_features(x, split)
            if config.impute_missing:
                x = x.nan_to_num(nan=0.0)
            labels = ()
            if y.is_floating_point():
                context = y[:split]
                scale = context.std(correction=0)
                y = (y - context.mean()) / torch.where(scale < 1e-8, 1.0, scale)
            else:
                labels = tuple(range(int(y[:split].max()) + 1))
            yield TableEpisode(x, y[:split], categorical, y[split:], labels)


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
        if not x.active_stypes <= {Stype.numerical, Stype.categorical}:
            raise ValueError("Training features must be numerical or categorical")
        features = torch.cat(
            (
                x.numerical,
                category_values(x.categorical, x.numerical.dtype),
            ),
            dim=-1,
        )[..., feature_order(x)]
        categorical = categorical_mask(x)
        if y.categorical.size(-1):
            target = y.categorical.code.squeeze(-1).long()
            # Both splits must contain the same classes.
            candidate = target
            for permutation in range(11):
                if permutation:
                    order = torch.randperm(num_rows, generator=generator)
                    candidate = target[order]
                context = candidate[:train_size].unique()
                query = candidate[train_size:].unique()
                if len(context) >= 2 and torch.equal(context, query):
                    if permutation:
                        features, target = features[order], candidate
                    break
            else:
                continue
            target = target.unique(return_inverse=True)[1]
            task_type = Task.classification
        else:
            target = y.numerical.squeeze(-1)
            task_type = Task.regression
            if (
                target.std(correction=0) < 1e-8
                or target[:train_size].std(correction=0) <= config.min_regression_train_std
            ):
                continue
        # NaN is a distinct value; entirely missing columns are constant.
        keep = (features[:train_size] != features[:1]).any(dim=0)
        keep &= ~features[:train_size].isnan().all(dim=0)
        features, categorical = features[:, keep], categorical[keep]
        if features.size(-1) == 0:
            continue
        # Check only the first five attempts to bound probe fits.
        if attempt < 5:
            keep_trivial = config.keep_trivial_prob > 0.0 and (
                config.keep_trivial_prob >= 1.0 or trivial_rng.random() < config.keep_trivial_prob
            )
            if should_drop(
                x=features,
                y=(
                    _robust_probe_target(target)
                    if task_type == Task.regression
                    and config.prior_options.get("y_heavy_tail_prob", 0.2) > 0
                    else target
                ),
                task_type=task_type,
                drop_trivial=not keep_trivial,
                drop_unlearnable=True,
            ):
                continue
        return features, target, categorical
    raise RuntimeError(f"No valid dataset after 100 attempts (rows={num_rows}, split={train_size})")


def _standardize_features(x: torch.Tensor, train_size: int) -> torch.Tensor:
    values = x.double()
    context = values[..., :train_size, :]
    context = context.masked_fill(~context.isfinite(), torch.nan)
    mean = context.nanmean(dim=-2, keepdim=True).nan_to_num(nan=0.0)
    var = (context - mean).square().nanmean(dim=-2, keepdim=True)
    scale = var.nan_to_num(nan=0.0).sqrt() + 1e-6
    return ((values - mean) / scale).clamp(-100.0, 100.0).to(x.dtype)


def _robust_probe_target(y: torch.Tensor) -> torch.Tensor:
    centered = y - y.median()
    mad = 1.4826 * centered.abs().median()
    std = y.std(correction=0)
    scale = torch.where(mad > 0, mad, torch.where(std > 0, std, torch.ones_like(std)))
    return (centered / scale).clamp(-4.0, 4.0)
