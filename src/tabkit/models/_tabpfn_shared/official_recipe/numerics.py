# Copyright (c) Prior Labs GmbH 2026. Adapted from TabPFN; see NOTICE.
from __future__ import annotations

from collections.abc import Iterable
from itertools import chain, repeat
from typing import Literal, TypeVar

import numpy as np
import torch


def columnwise_nanmean_nanstd(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and standard deviation over dimension 0, ignoring NaNs.

    Equal to `torch_nanmean` and `torch_nanstd` up to rounding. Each column's values
    depend only on that column, whichever other columns `x` holds: its sums run in
    an order set by the number of rows alone.

    Args:
        x: The input tensor.

    Returns:
        The mean and the standard deviation (with N-1 correction) of each column.
    """
    nan_mask = torch.isnan(x)
    num_valid = (~nan_mask).sum(dim=0).to(x.dtype)
    mean = _pairwise_sum(torch.where(nan_mask, 0, x)) / num_valid.clamp(min=1.0)
    sq_diff = _pairwise_sum((x - mean).square_().masked_fill_(nan_mask, 0))
    variance = sq_diff / (num_valid - 1).clamp(min=1.0)
    return mean, torch.sqrt(variance)


def _pairwise_sum(x: torch.Tensor) -> torch.Tensor:
    """Sum over dimension 0 by a pairwise tree of elementwise additions.

    Each column's sum reads only that column, in an order set by `x.shape[0]`.
    """
    leftovers = []
    while x.shape[0] > 1:
        if x.shape[0] % 2:
            leftovers.append(x[-1])
            x = x[:-1]
        half = x.shape[0] // 2
        x = x[:half] + x[half:]
    total = x.sum(dim=0)
    for leftover in leftovers:
        total = total + leftover
    return total


class TorchSoftClipOutliers:
    """Softly clip outliers from PyTorch tensors based on standard deviation.

    Values outside the range [mean - n_sigma * std, mean + n_sigma * std] are
    softly clamped using a logarithmic function.

    The outlier detection is performed twice:
    1. First pass: Compute mean and std, identify outliers
    2. Second pass: Recompute mean and std excluding first-pass outliers
    """

    def __init__(self, n_sigma: float = 4.0) -> None:
        """Init.

        Args:
            n_sigma: Number of standard deviations to use for outlier threshold.
                Values outside [mean - n_sigma * std, mean + n_sigma * std] are
                considered outliers.
        """
        super().__init__()
        self.n_sigma = n_sigma

    def fit(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute the outlier bounds based on the training data.

        Uses a two-pass approach:
        1. First compute initial bounds based on mean and std
        2. Mask outliers with NaN and recompute bounds for more robust statistics

        Args:
            x: Input tensor with shape [T, ...] where T is the number of rows.

        Returns:
            Cache dictionary with the cache for the transform step.
                - "lower": Lower bound for each feature.
                - "upper": Upper bound for each feature.
        """
        if x.shape[0] <= 1:
            lower = torch.full(x.shape[1:], -torch.inf, dtype=x.dtype, device=x.device)
            upper = torch.full(x.shape[1:], torch.inf, dtype=x.dtype, device=x.device)
            return {"lower": lower, "upper": upper}

        # First pass: compute initial statistics
        data_mean, data_std = columnwise_nanmean_nanstd(x)
        cut_off = data_std * self.n_sigma
        lower_initial = data_mean - cut_off
        upper_initial = data_mean + cut_off

        # Create a clean copy with outliers masked as NaN
        outlier_mask = torch.logical_or(x > upper_initial, x < lower_initial)
        data_clean = torch.where(outlier_mask, torch.nan, x)
        del outlier_mask

        # Second pass: recompute statistics without outliers
        data_mean, data_std = columnwise_nanmean_nanstd(data_clean)
        cut_off = data_std * self.n_sigma
        lower = data_mean - cut_off
        upper = data_mean + cut_off

        return {"lower": lower, "upper": upper}

    def transform(
        self,
        x: torch.Tensor,
        fitted_cache: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Apply softly clipping outliers using the fitted bounds.

        Values below the lower bound are softly clamped using:
            max(-log(1 + |x|) + lower, x)
        Values above the upper bound are softly clamped using:
            min(log(1 + |x|) + upper, x)

        Args:
            x: Input tensor to transform.
            fitted_cache: Cache returned by fit.

        Returns:
            Tensor with outliers softly clamped.
        """
        if "lower" not in fitted_cache or "upper" not in fitted_cache:
            raise ValueError("Invalid fitted cache. Must contain 'lower' and 'upper'.")

        lower = fitted_cache["lower"]
        upper = fitted_cache["upper"]

        clamped_lower = torch.maximum(-torch.log(1 + torch.abs(x)) + lower, x)
        return torch.minimum(
            torch.log(1 + torch.abs(clamped_lower)) + upper, clamped_lower
        )

    def __call__(
        self,
        x: torch.Tensor,
        num_train_rows: int | None = None,
    ) -> torch.Tensor:
        """Apply softly clipping outliers with optional train/test splitting.

        This is a convenience method similar to `fit_transform` but with
        train/test split handled automatically and no state being kept.
        This can be used in the forward pass of the model during training.

        Args:
            x: Input tensor of shape [T, ...] where T is the number of rows.
            num_train_rows: Position to split train and test data. If provided,
                bounds are computed only from x[:num_train_rows]. If None,
                bounds are computed from all data.

        Returns:
            Tensor with outliers softly clamped.
        """
        if num_train_rows is not None and num_train_rows > 0:
            fit_data = x[:num_train_rows]
        else:
            fit_data = x

        fitted_cache = self.fit(fit_data)
        return self.transform(x, fitted_cache=fitted_cache)


CLASS_SHUFFLE_OVERESTIMATE_FACTOR = 3


T = TypeVar("T")


def _balance(x: Iterable[T], n: int) -> list[T]:
    """Take a list of elements and make a new list where each appears `n` times.

    E.g. balance([1, 2, 3], 2) -> [1, 1, 2, 2, 3, 3]
    """
    return list(chain.from_iterable(repeat(elem, n) for elem in x))


def _generate_class_permutations(
    *,
    num_estimators: int,
    class_shift_method: Literal["rotate", "shuffle"] | None,
    n_classes: int,
    rng: np.random.Generator,
) -> list[np.ndarray] | list[None]:
    """Generate per-estimator permutations of class indices for an ensemble.

    Parameters
    ----------
    num_estimators:
        Number of ensemble members for which to generate permutations.
    class_shift_method:
        Strategy used to generate permutations of the class indices:
        * ``"rotate"`` - draw random circular shifts of ``np.arange(n_classes)``
          and sample from those shifts for each estimator.
        * ``"shuffle"`` - create random permutations of ``range(n_classes)``,
          deduplicate them, and balance their usage across estimators.
        * ``None`` - disable class permutation and return ``None`` entries.
    n_classes:
        Total number of distinct classes.
    rng:
        Numpy random generator used for reproducible permutations.

    Returns:
    -------
    list[np.ndarray] | list[None]
        A list of permutations (or ``None`` entries) with length ``num_estimators``.
    """
    if class_shift_method == "rotate":
        arange = np.arange(0, n_classes)
        shifts = rng.permutation(n_classes).tolist()
        class_permutations = [np.roll(arange, s) for s in shifts]
        return [class_permutations[c] for c in rng.choice(n_classes, num_estimators)]

    if class_shift_method == "shuffle":
        noise = rng.random(
            (num_estimators * CLASS_SHUFFLE_OVERESTIMATE_FACTOR, n_classes)
        )
        shufflings = np.argsort(noise, axis=1)
        uniqs = np.unique(shufflings, axis=0)
        balance_count = num_estimators // len(uniqs)
        class_permutations = _balance(uniqs, balance_count)
        rand_count = num_estimators % len(uniqs)
        if rand_count > 0:
            class_permutations += [
                uniqs[i] for i in rng.choice(len(uniqs), size=rand_count)
            ]
        return class_permutations

    if class_shift_method is None:
        return [None] * num_estimators  # type: ignore[return-value]

    raise ValueError(f"Unknown {class_shift_method=}")


def _draw_balanced_from_pool(
    pool: list[int],
    size: int,
    pool_size: int,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    """Draw ``size`` slot indices via round-robin from a refillable pool.

    When the pool is exhausted it is refilled with ``range(pool_size)`` minus
    any slots already drawn for the current estimator (to avoid duplicates).
    If every slot has already been drawn (``size > pool_size``), duplicates are
    unavoidable and the pool is refilled with the full range instead.

    Returns:
        (drawn_slots, remaining_pool) so the caller can carry the pool across
        estimators for balanced coverage.
    """
    slots: list[int] = []
    remaining = size

    while remaining > 0:
        if len(pool) == 0:
            already_selected = set(slots)
            available = [i for i in range(pool_size) if i not in already_selected]
            if not available:
                available = list(range(pool_size))
            rng.shuffle(available)
            pool = available

        take = min(remaining, len(pool))
        slots.extend(pool[:take])
        pool = pool[take:]
        remaining -= take

    return slots, pool


def _subsample_features_balanced(
    subsample_sizes: list[int],
    n_total_features: int,
    rng: np.random.Generator,
) -> list[np.ndarray | None]:
    """Balanced round-robin sampling from a shared shuffled pool.

    Features are globally shuffled once so that consecutive pool positions
    correspond to unrelated original features. This prevents the round-robin
    from systematically grouping neighboring columns (which may be correlated)
    into the same estimator. Each feature appears approximately the same number
    of times across all estimators.
    """
    # Global shuffle: slot i -> original feature index shuffled_order[i].
    shuffled_order = rng.permutation(n_total_features)
    subsample_feature_indices: list[np.ndarray | None] = []
    pool: list[int] = []

    for size in subsample_sizes:
        if size >= n_total_features:
            subsample_feature_indices.append(None)
            continue

        slots, pool = _draw_balanced_from_pool(pool, size, n_total_features, rng)
        original_indices = shuffled_order[np.array(slots)]
        subsample_feature_indices.append(np.sort(original_indices))

    return subsample_feature_indices
