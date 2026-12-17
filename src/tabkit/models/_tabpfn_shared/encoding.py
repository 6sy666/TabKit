# Adapted from Prior Labs TabPFN e1a3550 for TabKit. See LICENSE and NOTICE.
# Copyright (c) Prior Labs GmbH 2026.
"""Shape, missing-value and regression-grid conventions shared by the two generations."""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import torch

TaskType = Literal["multiclass", "regression"]
ECDF_CONTEXT_KEY = "ecdf_buckets"


def prepare_targets(y, num_train, batch_size, task_type):
    """Impute support targets once per encoding stage, returning [batch, rows]."""
    if num_train == 0:
        raise ValueError("No training rows available for target embedding.")
    labels = y.view(num_train, 1 if y.ndim == 1 else batch_size, -1)
    return (
        _impute_target_nan_and_inf(labels, task_type, num_train)
        .squeeze(-1)
        .transpose(0, 1)
    )


def embed_targets(encoder, labels, task_type):
    if task_type == "multiclass":
        return encoder(labels)
    # A 2D projection avoids eager Triton BMM and its C compiler requirement.
    projected = encoder(labels.reshape(-1, 1))
    return projected.reshape(*labels.shape, projected.shape[-1])


def _impute_nan_and_inf_with_mean(
    x: torch.Tensor,
    num_train_rows: int,
    scaler_cache: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Impute the nan and inf with the mean of the feature.

    Returns:
        A tuple of (imputed tensor, is_finite mask).
    """
    is_finite = torch.isfinite(x)
    if num_train_rows == 0 and scaler_cache is None:
        logging.warning("No training rows or scaler cache provided, imputing with 0.")
    if scaler_cache is not None:
        feature_means = scaler_cache["mean"]
    else:
        x_train = torch.where(is_finite[:num_train_rows], x[:num_train_rows], torch.nan)
        feature_means = torch.nan_to_num(torch.nanmean(x_train, dim=0), 0)
    return torch.where(is_finite, x, feature_means.unsqueeze(0).expand_as(x)), is_finite


def _impute_target_nan_and_inf(
    y_NB1: torch.Tensor,
    task_type: TaskType,
    num_train_rows: int,
) -> torch.Tensor:
    # The class imputation for is performed for backwards compatibility.
    # We impute the mean and then do a ceil() operation.
    # Only apply ceil() to imputed positions to preserve differentiability for
    # original values (e.g. during prompt tuning).
    y_NB1, is_finite = _impute_nan_and_inf_with_mean(y_NB1, num_train_rows)
    if task_type == "regression":
        return y_NB1
    return torch.where(is_finite, y_NB1, y_NB1.ceil())


_NAN_INDICATOR = -2.0


_INFINITY_INDICATOR = 2.0


_NEG_INFINITY_INDICATOR = 4.0


def _generate_nan_and_inf_indicator(x: torch.Tensor) -> torch.Tensor:
    """Generate NaN/Inf indicator features (matches TabPFN v2.5)."""
    return (
        torch.isnan(x) * _NAN_INDICATOR
        + torch.isposinf(x) * _INFINITY_INDICATOR
        + torch.isneginf(x) * _NEG_INFINITY_INDICATOR
    ).to(x.dtype)


def _spline_based_regression_borders(num_buckets: int) -> torch.Tensor:
    """Generate hardcoded regression bin borders based on the v2.5 checkpoint.

    Note: Borders are num_buckets + 1!


    Returns:
        An array of shape (num_buckets + 1,) containing the bucket borders.
    """
    border_reference_points = [
        (0, -128),
        (5, -16.9),
        (20, -13),
        (100, -9.9),
        (200, -8.47),
        (500, -6.48),
        (1000, -4.40),
    ]
    # The original model had 5000 buckets.
    border_reference_points = (
        border_reference_points
        + [(2500, 0)]
        + [(5000 - x, -y) for x, y in border_reference_points[::-1]]
    )
    x_scale = num_buckets / 5000
    xp = np.array([x for x, _ in border_reference_points]) * x_scale
    yp = np.array([y for _, y in border_reference_points])
    return torch.tensor(
        np.interp(x=np.arange(num_buckets + 1), xp=xp, fp=yp), dtype=torch.float32
    )
