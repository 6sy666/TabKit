# TabH2O inference code from the Apache-2.0 h2ofm 0.43.1 release.
# Copyright 2026 H2O.ai, Inc.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from tabicl v2.1.1 (BSD-3-Clause); modified by H2O.ai.

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.multiclass import check_classification_targets

from ...callbacks import observe_members
from ...postprocessing import mean_array_members, numpy_classification_probabilities
from ...preprocessing.ensemble import member_arrays
from ...processing_config import PostprocessingConfig
from ...table_tensor import TableTensor
from .checkpoint import load_checkpoint, locate_checkpoint
from .validation import positive_int, select_quantile, uint32
from .layers.config import TabH2OConfig
from .layers.model import TabH2OModel
from .features import NORM_METHODS, Member, column_kinds, encode, ensemble, informative, normalize

DEFAULT_QUANTILES = tuple(i / 10 for i in range(1, 10))
GROUP_CELLS = 1 << 23
AMP_MIN_ROWS = 1024
AMP_MIN_FEATURES = 60


@dataclass(frozen=True)
class Classification:
    """Class probabilities of the test rows, as CPU NumPy arrays.

    ``probabilities`` is shaped (n_test, n_classes) with rows summing to one;
    its columns follow ``classes``, the sorted distinct training labels.
    """

    probabilities: np.ndarray
    classes: np.ndarray

    @property
    def labels(self) -> np.ndarray:
        """The most probable class of each test row, shaped (n_test,)."""
        return self.classes[self.probabilities.argmax(axis=1)]


@dataclass(frozen=True)
class Regression:
    """Predictive distributions of the test rows, as CPU NumPy arrays.

    ``mean`` and ``median`` are shaped (n_test,); ``quantiles`` is shaped
    (n_test, levels), its last axis following ``quantile_levels`` in the
    order they were requested.
    """

    mean: np.ndarray
    median: np.ndarray
    quantiles: np.ndarray
    quantile_levels: tuple[float, ...]

    def quantile(self, level: float) -> np.ndarray:
        """The prediction at one requested quantile level, shaped (n_test,).
        Raises KeyError for a level that was not requested."""
        return select_quantile(self.quantiles, self.quantile_levels, level)


def _frame(X, name: str) -> pd.DataFrame | TableTensor:
    if not isinstance(X, (pd.DataFrame, TableTensor)):
        if isinstance(X, torch.Tensor):
            X = X.detach().cpu().numpy()
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"{name} must be 2D (rows, features) or a DataFrame")
        X = pd.DataFrame(X)
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"{name} must have at least one row and one column")
    if isinstance(X, pd.DataFrame) and not X.columns.is_unique:
        raise ValueError(f"{name} has duplicate column names")
    return X


def _features(X_train, X_test):
    X_train, X_test = _frame(X_train, "X_train"), _frame(X_test, "X_test")
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("X_test must have the columns of X_train, in the same order")
    train_kinds, test_kinds = column_kinds(X_train), column_kinds(X_test)
    unsupported = [c for c in X_train.columns if None in (train_kinds[c], test_kinds[c])]
    if unsupported:
        raise TypeError(
            f"Columns {unsupported} are neither numeric nor categorical; convert "
            "dates and other types to numbers or strings first"
        )
    changed = [c for c in X_train.columns if train_kinds[c] != test_kinds[c]]
    if changed:
        raise TypeError(f"Columns {changed} change between numeric and categorical")
    return X_train, X_test


def _targets(y, n_rows: int) -> np.ndarray:
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != n_rows:
        raise ValueError(
            f"y_train must be 1D with one value per row of X_train ({n_rows})"
        )
    if pd.isna(y).any():
        raise ValueError("y_train must not contain missing values")
    return y


class TabH2O:
    """A loaded TabH2O checkpoint.

    Construct with :meth:`from_pretrained` and reuse the instance; nothing is
    cached globally. :meth:`classify` and :meth:`regress` take the training
    rows as context and predict the test rows in one call; no weights are
    trained.
    """

    def __init__(self, model: TabH2OModel, *, recipe=None):
        self._model = model
        self.methods = recipe.norm_methods if recipe is not None else NORM_METHODS
        self.pool = (recipe and recipe.postprocessing) or PostprocessingConfig()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        *,
        device: str | torch.device = "auto",
        revision: str | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> TabH2O:
        """Load a checkpoint: a directory with config.json and model.safetensors.

        ``pretrained_model_name_or_path`` is that directory, the
        model.safetensors file inside it, or a Hugging Face model ID such as
        ``"h2oai/tabh2o-v1.1"``. A path that exists locally takes precedence
        over a model ID. From the Hub only config.json and model.safetensors
        are fetched, into the Hugging Face cache; ``revision``, ``token``,
        ``cache_dir`` and ``local_files_only`` apply to that download only.
        config.json defines the architecture; every weight must match it.
        Pickles and remote code are never loaded. 'auto' selects CUDA when
        available, otherwise CPU. Weights are float32; on CUDA, tables with
        at least 1024 training rows or 60 features run in float16 autocast.
        """
        path = locate_checkpoint(
            pretrained_model_name_or_path,
            revision=revision,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        return cls(load_checkpoint(path, TabH2OConfig, TabH2OModel, device))

    @property
    def config(self) -> TabH2OConfig:
        """The checkpoint's validated config.json."""
        return self._model.config

    @property
    def device(self) -> torch.device:
        return self._model.device

    def classify(
        self,
        X_train,
        y_train,
        X_test,
        *,
        n_estimators: int = 8,
        softmax_temperature: float = 1.0,
        random_state: int = 42,
    ) -> Classification:
        """Predict class probabilities for the rows of ``X_test``.

        ``X_train`` and ``X_test`` are DataFrames with the same columns, or 2D
        arrays (rows, features). Numeric columns may contain NaN for missing
        values; string, object, categorical and boolean columns are
        categorical. ``y_train`` holds one label per training row, of any
        sortable type. ``n_estimators`` members (at most two per feature)
        alternate between no normalization and Yeo-Johnson; each pair shares
        a feature order, and every member flips its own feature signs. Their
        logits are averaged and turned into probabilities with
        ``softmax_temperature``. Above
        ``config.max_classes`` classes, members average log-probabilities
        from a class hierarchy instead and the temperature has no effect.
        ``random_state`` (0 to 2**32 - 1) draws the feature orders and sign
        flips; the same random_state and inputs give the same predictions.
        """
        X_train, X_test = _features(X_train, X_test)
        y = _targets(y_train, len(X_train))
        if (
            isinstance(softmax_temperature, bool)
            or not isinstance(softmax_temperature, Real)
            or not 0 < softmax_temperature < math.inf
        ):
            raise ValueError("softmax_temperature must be a positive number")
        check_classification_targets(y)
        encoder = LabelEncoder()
        codes = encoder.fit_transform(y).astype(np.float32)
        n_classes = len(encoder.classes_)
        outputs = self._run(
            X_train, X_test, codes, n_classes, n_estimators, random_state
        )
        scores = np.stack([s[:, ::-1] if m.flipped else s for m, s in outputs])
        temperature = softmax_temperature if n_classes <= self.config.max_classes else 1.0
        probabilities = numpy_classification_probabilities(
            scores, replace(self.pool, temperature=temperature)
        )
        return Classification(probabilities, encoder.classes_)

    def regress(
        self,
        X_train,
        y_train,
        X_test,
        *,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILES,
        n_estimators: int = 8,
        random_state: int = 42,
    ) -> Regression:
        """Predict the target distribution for the rows of ``X_test``.

        Features, ``n_estimators`` and ``random_state`` are given as for
        :meth:`classify`; ``y_train`` holds finite real targets. Each member
        predicts ``config.num_quantiles`` quantiles; ``mean`` averages them,
        ``median`` and ``quantiles`` interpolate them at the requested
        ``quantile_levels``, which must be distinct and within the predicted
        levels (0.001 to 0.999 for 999 quantiles). The members' statistics
        are averaged.
        """
        X_train, X_test = _features(X_train, X_test)
        y = _targets(y_train, len(X_train))
        if y.dtype.kind not in "iuf":
            raise ValueError("y_train must contain real numbers")
        with np.errstate(over="ignore"):
            y = y.astype(np.float32)
        if not np.isfinite(y).all():
            raise ValueError("y_train must be finite float32 values")
        levels = self._levels(quantile_levels)
        scaler = StandardScaler().set_output(transform="default")
        scaled = scaler.fit_transform(y.reshape(-1, 1)).ravel()
        grid = torch.linspace(0, 1, self.config.num_quantiles + 2)[1:-1].numpy()
        wanted = np.array([*levels, 0.5])
        stats = []
        outputs = self._run(X_train, X_test, scaled, None, n_estimators, random_state)
        for member, quantiles in outputs:
            quantiles = np.sort(quantiles, axis=-1)
            at = _interpolate(quantiles, grid, 1 - wanted if member.flipped else wanted)
            sign = -1 if member.flipped else 1
            stats.append(sign * np.column_stack([quantiles.mean(axis=-1), at]))
        stats = np.stack(stats)
        stats = scaler.inverse_transform(stats.reshape(-1, 1)).reshape(stats.shape)
        observe_members(stats[..., 0], "mean")
        if self.pool.trim_fraction or self.pool.member_reducer is not None:
            stats = mean_array_members(
                stats, self.pool.trim_fraction, reducer=self.pool.member_reducer, kind=None
            )
        else:
            stats = stats.mean(axis=0)
        return Regression(stats[:, 0], stats[:, -1], stats[:, 1:-1], levels)

    def _levels(self, quantile_levels) -> tuple[float, ...]:
        levels = tuple(float(q) for q in quantile_levels)
        n = self.config.num_quantiles
        low, high = 1 / (n + 1), n / (n + 1)
        if not levels or not all(low <= q <= high for q in levels):
            raise ValueError(
                f"quantile_levels must be non-empty and within [{low:g}, {high:g}], "
                f"got {list(levels)}"
            )
        if len(set(levels)) != len(levels):
            raise ValueError("quantile_levels must not contain duplicates")
        return levels

    def _run(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y: np.ndarray,
        n_classes: int | None,
        n_estimators: int,
        random_state: int,
    ) -> Iterator[tuple[Member, np.ndarray]]:
        """Each member with its model output for the test rows."""
        n_estimators = positive_int(n_estimators, "n_estimators")
        seed = uint32(random_state, "random_state")
        train, test = encode(X_train, X_test)
        keep = informative(train)
        if not keep.any():
            raise ValueError("X_train has no column with more than one distinct value")
        train, test = train[:, keep], test[:, keep]
        members = ensemble(train.shape[1], n_estimators, seed, self.methods)
        views = {
            norm: np.concatenate(normalize(train, test, norm)).astype(np.float32)
            for norm in dict.fromkeys(m.norm for m in members)
        }
        amp = _autocast(self.device, *X_train.shape)
        cells = (len(train) + len(test)) * train.shape[1]
        per_call = max(1, GROUP_CELLS // cells)
        for start in range(0, len(members), per_call):
            group = members[start : start + per_call]
            X, _, _ = member_arrays(
                tuple(views[m.norm] for m in group), [m.order for m in group]
            )
            X *= np.stack([m.signs for m in group])[:, None]
            Y = np.stack([_flip(y, n_classes) if m.flipped else y for m in group])
            with torch.inference_mode():
                out = self._model(
                    torch.from_numpy(X).to(self.device),
                    torch.from_numpy(Y).to(self.device),
                    n_classes,
                    amp,
                )
            yield from zip(group, out.cpu().numpy())


def _autocast(device: torch.device, n_rows: int, n_features: int) -> bool:
    """Float16 autocast on CUDA, except for tables with fewer than
    AMP_MIN_ROWS training rows and fewer than AMP_MIN_FEATURES columns."""
    small = n_rows < AMP_MIN_ROWS and n_features < AMP_MIN_FEATURES
    return device.type == "cuda" and not small


def _flip(y: np.ndarray, n_classes: int | None) -> np.ndarray:
    """Reversed class order, or negated targets for regression."""
    return -y if n_classes is None else (n_classes - 1) - y


def _interpolate(quantiles: np.ndarray, grid: np.ndarray, levels) -> np.ndarray:
    """Linear interpolation of (rows, len(grid)) quantiles at levels within
    the grid, as (rows, levels)."""
    levels = np.asarray(levels, dtype=np.float32)
    index = np.clip(np.searchsorted(grid, levels, side="right") - 1, 0, len(grid) - 2)
    low, high = quantiles[:, index], quantiles[:, index + 1]
    t = (levels - grid[index]) / (grid[index + 1] - grid[index])
    return np.where(levels >= grid[-1], quantiles[:, -1:], low + t * (high - low))
