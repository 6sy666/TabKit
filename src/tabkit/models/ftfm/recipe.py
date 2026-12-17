"""Table encoding, member views, and label coding for the FTFM-1 release."""

# Adapted from Prof. Dr. Josif Grabocka's Apache-2.0 FTFM ensemble and
# estimator at 7e5e237daa26ef20f0faec1650d000b04de5122e. See LICENSE-FTFM.

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from random import Random

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OrdinalEncoder, PowerTransformer

from ...preprocessing.columns import ordinal_values
from ...preprocessing.power import apply_power
from ...table_tensor import TableTensor


class TableEncoder:
    """Fit ordinal codes and missingness indicators on support rows only."""

    def __init__(self, frame, categorical):
        self.datetimes = (
            tuple(name for name, kind in frame.types.items() if kind == "datetime")
            if isinstance(frame, TableTensor)
            else tuple(
                name
                for name, dtype in frame.dtypes.items()
                if pd.api.types.is_datetime64_any_dtype(dtype)
            )
        )
        self.categorical = tuple(
            name for name in frame.columns if name in categorical and name not in self.datetimes
        )
        self.numeric = tuple(name for name in frame.columns if name not in self.categorical)
        self.ordinal = OrdinalEncoder(
            dtype=np.int64, handle_unknown="use_encoded_value",
            unknown_value=-1, encoded_missing_value=-1,
        ) if self.categorical else None
        if self.ordinal is not None:
            self.ordinal.fit(self._categories(frame))

        raw = self._raw(frame)
        # The first filter observes NaNs as distinct values, as in upstream torch.unique.
        kept = np.flatnonzero((raw != raw[:1]).any(axis=0))
        self.initial = kept if kept.size else np.array([0])
        initial = raw[:, self.initial]
        self.indicators = np.flatnonzero(np.isnan(initial).any(axis=0))
        with_indicators = self._augment(initial)
        varying = np.array([np.unique(col[np.isfinite(col)]).size > 1 for col in with_indicators.T])
        varying[self.indicators] = True
        varying[initial.shape[1]:] = True
        kept = np.flatnonzero(varying)
        self.kept = kept if kept.size else np.array([0])
        cat = np.r_[self.initial < len(self.categorical), np.zeros(len(self.indicators), dtype=bool)]
        self.category_mask = cat[self.kept]
        self.exempt = self.category_mask | (self.kept >= initial.shape[1])

    def _categories(self, frame):
        if isinstance(frame, TableTensor):
            return frame.host_array(self.categorical)
        values = frame.loc[:, list(self.categorical)].astype(object)
        return values.mask(values.isna(), np.nan)

    def _raw(self, frame):
        if isinstance(frame, TableTensor) and not self.datetimes:
            values = frame.host_array(self.numeric).astype(np.float32, copy=False)
        else:
            numeric = frame.to_pandas() if isinstance(frame, TableTensor) else frame
            numeric = numeric.loc[:, list(self.numeric)].copy()
            for name in self.datetimes:
                values = numeric[name]
                stamps = values.astype("int64").astype("float64")
                numeric[name] = stamps.mask(values.isna(), np.nan)
            values = numeric.to_numpy(dtype=np.float32, na_value=np.nan)
        if self.ordinal is not None:
            values = np.column_stack((self.ordinal.transform(self._categories(frame)), values))
        return values.astype(np.float32, copy=False)

    def _augment(self, values):
        return np.column_stack((values, np.isnan(values[:, self.indicators])))

    def transform(self, frame):
        return self._augment(self._raw(frame)[:, self.initial])[:, self.kept].astype(np.float64)

    def transform_tensor(self, frame):
        vocabs = {} if self.ordinal is None else {
            name: pd.Index(labels).dropna()
            for name, labels in zip(self.categorical, self.ordinal.categories_, strict=True)
        }
        x = ordinal_values(frame, self.numeric, vocabs).float()[:, self.initial]
        return torch.cat((x, x[:, self.indicators].isnan()), dim=1)[:, self.kept].double()


def _latin_square(width, rng):
    remaining = list(range(width))
    removed = []
    while len(remaining) > 1:
        value = rng.choice(remaining)
        remaining.remove(value)
        removed.append(value)
    square = [remaining]
    for value in reversed(removed):
        square.append(square[0].copy())
        for index, row in enumerate(square):
            row.insert(index, value)
    rng.shuffle(square)
    square = list(zip(*square, strict=True))
    rng.shuffle(square)
    return square


def view_specs(width, classes, count, seed):
    if count == 1:
        return [(tuple(range(width)), tuple(range(classes)), "none")]
    rng = Random(seed)
    if width <= 4000:
        features = _latin_square(width, rng)
    else:
        features = [rng.sample(range(width), width) for _ in range(count)]
    labels = list(range(classes))
    permutations = [labels[-i:] + labels[:-i] for i in range(classes)]
    configs = list(product(features, permutations))
    Random(seed).shuffle(configs)
    buckets = defaultdict(list)
    for columns, order in configs:
        buckets[tuple(order)].append(columns)
    interleaved = [
        (group[index], labels)
        for index in range(max(map(len, buckets.values())))
        for labels, group in buckets.items()
        if index < len(group)
    ]
    views = [(columns, order, norm) for columns, order in interleaved for norm in ("none", "power")]
    return [views[i % len(views)] for i in range(count)]


@dataclass
class PowerView:
    columns: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    low: np.ndarray
    high: np.ndarray
    transformer: PowerTransformer

    @classmethod
    def fit(cls, support, exempt):
        varying = np.array([np.unique(col[np.isfinite(col)]).size > 1 for col in support.T])
        columns = np.flatnonzero(varying & ~exempt)
        if not columns.size:
            return None
        numeric = support[:, columns]
        mean = np.nanmean(numeric, axis=0, keepdims=True)
        scale = np.nanstd(numeric, axis=0, keepdims=True) + 1e-6
        scaled = np.clip((numeric - mean) / scale, -100, 100)
        transformer = PowerTransformer(method="yeo-johnson", standardize=True).fit(scaled)
        return cls(columns, mean, scale, np.nanmin(scaled, axis=0), np.nanmax(scaled, axis=0), transformer)

    def apply(self, values):
        if isinstance(values, torch.Tensor):
            # Use the fitted Yeo-Johnson curve within the training range, then
            # the same smooth tails as the NumPy view. Missing cells stay missing.
            x = values[:, self.columns]
            missing = x.isnan()
            scaled = ((x.masked_fill(missing, 0) - x.new_tensor(self.mean)) / x.new_tensor(self.scale))
            scaled = scaled.clamp(-100, 100)
            low, high = x.new_tensor(self.low), x.new_tensor(self.high)
            bounded = scaled.clamp(low, high)
            span = torch.where(high > low, high - low, 1)
            scaler = self.transformer._scaler
            z = apply_power(
                bounded, x.new_tensor(self.transformer.lambdas_),
                x.new_tensor(scaler.mean_), x.new_tensor(scaler.scale_),
            )
            out = values.clone()
            out[:, self.columns] = (z + 0.5 * ((scaled - bounded) / span).tanh()).masked_fill(missing, torch.nan)
            return out
        scaled = np.clip((values[:, self.columns] - self.mean) / self.scale, -100, 100)
        span = np.where(self.high > self.low, self.high - self.low, 1.0)
        below = np.minimum(scaled - self.low, 0.0) / span
        above = np.maximum(scaled - self.high, 0.0) / span
        outside = np.nan_to_num(below + above, nan=0.0)
        clamped = np.clip(scaled, self.low, self.high)
        try:
            normalized = self.transformer.transform(clamped if outside.any() else scaled)
        except ValueError:
            normalized = self.transformer.transform(clamped)
        if outside.any():
            normalized += 0.5 * np.tanh(outside)
        out = values.copy()
        out[:, self.columns] = normalized
        return out


@dataclass
class MemberView:
    columns: tuple
    label_order: np.ndarray
    power: PowerView | None
    code_maps: tuple
    flips: np.ndarray

    @classmethod
    def fit(cls, spec, support, encoder, seed, index):
        columns, labels, norm = spec
        maps = []
        flips = np.empty(0, dtype=np.int64)
        if index:
            categories = np.random.default_rng([seed, 0xC0DE, index])
            for col in np.flatnonzero(encoder.category_mask):
                codes = np.unique(support[:, col])
                codes = codes[np.isfinite(codes) & (codes >= 0)]
                if codes.size >= 2:
                    maps.append((col, codes, categories.permutation(codes)))
            numeric = np.flatnonzero(~encoder.exempt)
            signs = np.random.default_rng([seed, 0x51F7, index])
            flips = numeric[signs.random(numeric.size) < 0.5]
        power = PowerView.fit(support, encoder.exempt) if norm == "power" else None
        return cls(tuple(columns), np.array(labels), power, tuple(maps), flips)

    def transform(self, values):
        if isinstance(values, torch.Tensor):
            out = self.power.apply(values) if self.power is not None else values.clone()
            out = out.masked_fill(out.isinf(), torch.nan)
            for col, codes, target in self.code_maps:
                labels, mapped = out.new_tensor(codes), out.new_tensor(target)
                column = out[:, col].contiguous()
                pos = torch.searchsorted(labels, column).clamp_max(len(codes) - 1)
                out[:, col] = torch.where(labels[pos] == column, mapped[pos], column)
            out[:, self.flips] *= -1
            return out[:, self.columns].float().contiguous()
        out = self.power.apply(values) if self.power is not None else values.copy()
        out[np.isinf(out)] = np.nan
        for col, codes, target in self.code_maps:
            values = out[:, col]
            pos = np.clip(np.searchsorted(codes, values), 0, codes.size - 1)
            hit = np.isfinite(values) & (codes[pos] == values)
            values[hit] = target[pos[hit]]
        out[:, self.flips] *= -1.0
        return np.ascontiguousarray(out[:, self.columns], dtype=np.float32)


def make_codebook(classes, capacity, redundancy=4, seed=0):
    """Build the balanced, separating codebook used by FTFM above its head width."""
    rng = np.random.default_rng(seed)
    words = max(2, max(1, redundancy) * int(np.ceil(np.log(classes) / np.log(capacity))))

    def balanced():
        word = np.empty(classes, dtype=np.int64)
        word[rng.permutation(classes)] = np.arange(classes) % capacity
        return word

    book = np.stack([balanced() for _ in range(words)])
    for _ in range(200):
        same = (book[:, :, None] == book[:, None, :]).all(axis=0)
        pairs = np.argwhere(np.triu(same, k=1))
        if not pairs.size:
            return book
        left, right = pairs[0]
        word = balanced()
        while word[left] == word[right]:
            word = balanced()
        book[int(rng.integers(words))] = word
    raise RuntimeError(f"FTFM could not separate {classes} classes in {words} codewords")
