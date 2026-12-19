"""Fold-local feature transforms on named tables, before native member views."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
import torch

from ..processors import Dispatch, Sequential, build_processor
from ..tab_tensor import TabTensor, vocabulary_index
from ..task import TabSchema
from .columns import category_counts, column_series
from .numerical import finite_stats, fit_column_transform, transform_columns


def _numeric_columns(frame, updates):
    if isinstance(frame, TabTensor):
        return frame.with_numeric_columns(updates)
    if not updates:
        return frame
    columns = {name: frame[name] for name in frame.columns}
    columns.update(updates)
    return pd.DataFrame(columns, index=frame.index, copy=False)


def _select(frame, columns):
    if isinstance(frame, TabTensor):
        return frame.select_columns(columns)
    return frame.loc[:, list(columns)]


def _expanded_columns(columns, expansions):
    generated = [name for block in expansions.values() for name in block]
    if len(set(generated)) != len(generated) or set(generated).intersection(columns):
        raise ValueError("Generated feature names collide with existing names")
    return tuple(out for name in columns for out in expansions.get(name, (name,)))


def _numeric_values(frame, names):
    if isinstance(frame, TabTensor):
        return frame.numeric_values(names, dtype=torch.float64)
    block = frame.loc[:, list(names)].to_numpy(dtype=np.float64, na_value=np.nan)
    # Reordering columns in pandas can produce a reversed view that PyTorch cannot wrap.
    if not block.flags.writeable or any(stride < 0 for stride in block.strides):
        block = block.copy()
    return torch.as_tensor(block)


def _numerical_names(frame):
    schema, _ = TabSchema.fit(frame, preserve_tensor=True)
    return tuple(c for c in schema.columns if c not in schema.categorical)


def _numeric_blocks(frame):
    """Fit column-wise steps in bounded blocks, keeping tensors on their device."""
    names = _numerical_names(frame)
    width = min(64, max(1, (1 << 20) // max(1, len(frame))))
    for start in range(0, len(names), width):
        block = names[start : start + width]
        yield block, _numeric_values(frame, block)


class _SelectColumns:
    def __init__(self, columns):
        if not isinstance(columns, (list, tuple)) or not columns or len(set(columns)) != len(columns):
            raise ValueError("select requires a nonempty list of distinct columns")
        self.keep = tuple(columns)

    def fit(self, frame):
        if set(self.keep) - set(frame.columns):
            raise ValueError("select requires existing support columns")

    def transform(self, frame):
        return _select(frame, self.keep)


class _DropConstant:
    def fit(self, frame):
        if isinstance(frame, TabTensor):
            self.keep = frame.varying_columns() or frame.columns[:1]
            return
        self.keep = tuple(
            name for name in frame.columns if column_series(frame, name).nunique(dropna=False) > 1
        ) or tuple(frame.columns[:1])

    def transform(self, frame):
        return _select(frame, self.keep)


class _NumericImputer:
    def __init__(self, strategy):
        self.strategy = strategy

    def fit(self, frame):
        self.fill = {}
        if isinstance(frame, TabTensor):
            for block, x in _numeric_blocks(frame):
                if self.strategy == "median":
                    values = torch.nanquantile(x, 0.5, dim=0)
                else:
                    values = torch.nanmean(x, dim=0)
                values = values.masked_fill(x.isnan().all(dim=0), 0.0)
                self.fill.update(zip(block, values.unbind(), strict=True))
            return
        for name in _numerical_names(frame):
            column = column_series(frame, name)
            value = getattr(column, self.strategy)() if column.notna().any() else 0.0
            self.fill[name] = float(value)

    def transform(self, frame):
        if isinstance(frame, TabTensor):
            names = frame.numeric_null_columns(self.fill)
            if not names:
                return frame
            x = frame.numeric_values(names, dtype=torch.float64)
            scalars = [self.fill[name] for name in names]
            fill = (
                torch.stack(scalars).to(x) if torch.is_tensor(scalars[0]) else x.new_tensor(scalars)
            )
            values = torch.where(x.isnan(), fill, x)
            return frame.with_numeric_columns(dict(zip(names, values.unbind(1), strict=True)))
        updates = {}
        for name, fill in self.fill.items():
            column = column_series(frame, name)
            if column.isna().any():
                values = column.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
                values[np.isnan(values)] = float(fill)
                updates[name] = values
        return _numeric_columns(frame, updates)


class _ScaleNumerical:
    """Change numerical columns only, without selecting a different member encoder."""

    def __init__(self, method):
        self.method = method

    def fit(self, frame):
        self.blocks = tuple(
            (names, fit_column_transform(values, self.method))
            for names, values in _numeric_blocks(frame)
        )

    def transform(self, frame):
        updates = {}
        for names, state in self.blocks:
            z = transform_columns(_numeric_values(frame, names), self.method, state)
            block = z.unbind(1) if isinstance(frame, TabTensor) else z.detach().numpy().T
            updates.update(zip(names, block, strict=True))
        return _numeric_columns(frame, updates)


class _Calendar:
    """Expand typed datetimes only. Never guess a string format or an epoch unit."""

    parts = ("year", "month", "day", "dayofweek")

    def fit(self, frame):
        if isinstance(frame, TabTensor):
            dates = [name for name, kind in frame.types.items() if kind == "datetime"]
        else:
            dates = [name for name, dt in frame.dtypes.items() if pd.api.types.is_datetime64_any_dtype(dt)]
        self.names = {name: tuple(f"{name}__{part}" for part in self.parts) for name in dates}
        self.output_columns = _expanded_columns(frame.columns, self.names)

    def transform(self, frame):
        if not self.names:
            return frame
        updates = {}
        for name, expanded in self.names.items():
            dates = column_series(frame, name)
            if not pd.api.types.is_datetime64_any_dtype(dates.dtype):
                raise ValueError(f"calendar expects a datetime column for {name!r}")
            for part, out in zip(self.parts, expanded, strict=True):
                values = getattr(dates.dt, "day_of_week" if part == "dayofweek" else part)
                updates[out] = values.to_numpy(dtype=np.float64, na_value=np.nan)
        return _select(_numeric_columns(frame, updates), self.output_columns)


class _PCA:
    """Project numerical features using only the centered support matrix."""

    def __init__(self, n_components=None):
        if n_components is not None and (type(n_components) is not int or n_components < 1):
            raise ValueError("pca n_components must be a positive integer")
        self.n_components = n_components

    @torch.no_grad()
    def fit(self, frame):
        self.numeric = _numerical_names(frame)
        limit = min(len(frame), len(self.numeric))
        k = self.n_components or limit
        if not 1 <= k <= limit:
            raise ValueError("pca needs at least n_components support rows and numerical columns")
        self.names = tuple(f"pca__{i}" for i in range(k))
        if set(self.names).intersection(frame.columns):
            raise ValueError("Generated PCA column names collide with existing names")
        self.keep = tuple(c for c in frame.columns if c not in self.numeric) + self.names
        x = _numeric_values(frame, self.numeric)
        self.mean = finite_stats(x)[0]
        _, _, vt = torch.linalg.svd(self._center(x), full_matrices=False)
        components = vt[:k]
        # Fix the arbitrary sign of each singular vector and retain only k rows.
        pivot = components.abs().argmax(1, keepdim=True)
        self.components = components * components.gather(1, pivot).sign()

    def _center(self, x):
        return torch.where(x.isfinite(), x - self.mean.to(x), 0.0)

    def transform(self, frame):
        x = self._center(_numeric_values(frame, self.numeric))
        projected = x @ self.components.to(x).T
        values = projected.unbind(1) if isinstance(frame, TabTensor) else projected.numpy().T
        return _select(_numeric_columns(frame, dict(zip(self.names, values, strict=True))), self.keep)


class _CategoryEncoder:
    def __init__(self, method):
        self.method = method

    def fit(self, frame):
        schema, _ = TabSchema.fit(frame, preserve_tensor=True)
        self.levels = {}
        self.frequencies = {}
        self.names = {}
        for name in schema.categorical:
            levels, counts = (
                frame.category_histogram(name) if isinstance(frame, TabTensor)
                else category_counts(frame, name)
            )
            self.levels[name] = levels
            if self.method == "frequency":
                if isinstance(counts, torch.Tensor):
                    weights = counts.double() / len(frame)
                    self.frequencies[name] = torch.cat((weights, weights.new_zeros(1)))
                else:
                    self.frequencies[name] = np.append(counts / len(frame), 0.0)
            if self.method == "one_hot":
                # Keep one zero indicator for a completely missing column.
                self.names[name] = [f"{name}__{i}" for i in range(max(1, len(levels)))]
        self.output_columns = _expanded_columns(schema.columns, self.names)

    def transform(self, frame):
        updates = {}
        for name, levels in self.levels.items():
            tensor = isinstance(frame, TabTensor)
            codes = (
                frame.category_codes(name, levels) if tensor
                else vocabulary_index(levels).get_indexer(frame[name])
            )
            if self.method == "ordinal":
                updates[name] = codes.long() if tensor else codes.astype(np.int64, copy=False)
            elif self.method == "frequency":
                lookup = self.frequencies[name]
                if tensor:
                    lookup = torch.as_tensor(lookup, device=frame.device)
                elif isinstance(lookup, torch.Tensor):
                    lookup = lookup.cpu().numpy()
                updates[name] = lookup[codes]
            else:
                for i, column in enumerate(self.names[name]):
                    indicator = codes == i
                    updates[column] = indicator.float() if tensor else indicator.astype(np.float32)
        result = _numeric_columns(frame, updates)
        return _select(result, self.output_columns) if self.names else result


_BUILTINS = {
    "select": _SelectColumns,
    "calendar": _Calendar,
    "pca": _PCA,
    "drop_constant": _DropConstant,
    **{
        name: partial(_ScaleNumerical, name)
        for name in ("standardize", "robust", "rank_gaussian", "power")
    },
    "impute_mean": partial(_NumericImputer, "mean"),
    "impute_median": partial(_NumericImputer, "median"),
    **{name: partial(_CategoryEncoder, name) for name in ("ordinal", "frequency", "one_hot")},
}


@dataclass(frozen=True)
class _FeatureFactory:
    build: Callable
    tensor_input: bool


_FACTORIES = {name: _FeatureFactory(factory, True) for name, factory in _BUILTINS.items()}


def _is_dispatch(step):
    return isinstance(step, dict) and "name" not in step


def _step_name(step):
    return step["name"] if isinstance(step, dict) else step


def feature_steps(value):
    """Normalize named processors, keyword options and column branches."""
    if value is None:
        return ()
    if isinstance(value, Sequential):
        value = value.steps
    steps = value if isinstance(value, (list, tuple)) else (value,)
    result = []
    for step in steps:
        if isinstance(step, Sequential):
            result.extend(feature_steps(step))
            continue
        if isinstance(step, Dispatch):
            step = vars(step)
        if _is_dispatch(step):
            if not step or step.keys() - {"numerical", "categorical"}:
                raise ValueError("Dispatch expects numerical and/or categorical steps")
            step = {k: feature_steps(step.get(k)) for k in ("numerical", "categorical")}
        else:
            name = _step_name(step)
            if not isinstance(name, str) or name not in _FACTORIES:
                raise ValueError(f"Unknown feature_transform {name!r}. Register it before use.")
            if isinstance(step, dict):
                # Keep recipes independent of the caller and portable across JSON round trips.
                step = json.loads(json.dumps(step, allow_nan=False))
        result.append(step)
    return tuple(result)


def tensor_feature_steps(names):
    """Check each registered processor once, including nested branches."""
    def supports_tensor(step):
        if _is_dispatch(step):
            return all(supports_tensor(item) for branch in step.values() for item in branch)
        return _FACTORIES[_step_name(step)].tensor_input

    return all(supports_tensor(step) for step in feature_steps(names))


def feature_transforms():
    return tuple(sorted(_FACTORIES))


def register_feature_transform(name, factory, *, tensor_input=False):
    """Register a fresh fit/transform processor. Opt in to handle TabTensor as well as DataFrame."""
    if type(tensor_input) is not bool:
        raise TypeError("tensor_input must be a boolean")
    if not isinstance(name, str) or not name or name != name.strip():
        raise ValueError("A feature transform needs a nonempty, stripped name")
    if name in _FACTORIES:
        raise ValueError(f"Feature transform {name!r} is already registered")
    if not callable(factory):
        raise TypeError("A feature transform factory must be callable")
    _FACTORIES[name] = _FeatureFactory(factory, tensor_input)


class _ColumnBranches:
    def fit_transform(self, frame, spec):
        schema, _ = TabSchema.fit(frame, preserve_tensor=True)
        categorical = set(schema.categorical)
        self.columns = schema.columns
        self.branches = []
        parts = []
        for kind, steps in spec.items():
            names = tuple(c for c in self.columns if (c in categorical) == (kind == "categorical"))
            if names:
                result, fitted = fit_features(_select(frame, names), steps)
                self.branches.append((names, fitted))
                parts.append(result)
        return self._join(frame, parts)

    def transform(self, frame):
        parts = []
        for names, fitted in self.branches:
            block = _select(frame, names)
            parts.append(fitted.transform(block) if fitted else block)
        return self._join(frame, parts)

    def _join(self, frame, parts):
        result = (
            TabTensor.concat_columns(parts)
            if isinstance(frame, TabTensor)
            else pd.concat(parts, axis=1, verify_integrity=True)
        )
        # Preserve input order for unchanged names. Append new columns in branch order.
        names = dict.fromkeys(result.columns)
        ordered = [name for name in self.columns if name in names]
        return _select(result, dict.fromkeys([*ordered, *names]))


@dataclass(frozen=True)
class FittedFeatures:
    steps: tuple
    columns: tuple

    def transform(self, frame):
        for step, processor in self.steps:
            frame = _apply(step, processor, frame)
        if tuple(frame.columns) != self.columns:
            raise ValueError(
                "Feature transforms must return the same columns at fit and predict"
            )
        return frame


def _apply(step, processor, frame):
    if _is_dispatch(step):
        return processor.transform(frame)
    name = _step_name(step)
    result = processor.transform(frame if name in _BUILTINS else frame.copy())
    expected = TabTensor if isinstance(frame, TabTensor) else pd.DataFrame
    if not isinstance(result, expected) or not result.index.equals(frame.index):
        raise ValueError(
            f"feature_transform {name!r} must return a {expected.__name__} preserving row order and index"
        )
    if isinstance(frame, TabTensor) and result.device != frame.device:
        raise ValueError(f"feature_transform {name!r} must preserve the table device")
    if not result.shape[1] or len(set(result.columns)) != result.shape[1]:
        raise ValueError(
            f"feature_transform {name!r} must return nonempty, unique columns"
        )
    return result


def fit_features(frame, names):
    if not names:
        return frame, None
    steps = []
    for step in feature_steps(names):
        if _is_dispatch(step):
            processor = _ColumnBranches()
            frame = processor.fit_transform(frame, step)
        else:
            name = _step_name(step)
            factory = _FACTORIES[name].build
            if isinstance(step, dict):
                factory = partial(factory, **{k: v for k, v in step.items() if k != "name"})
            processor = build_processor(factory, "feature", name)
            processor.fit(frame if name in _BUILTINS else frame.copy())
            frame = _apply(step, processor, frame)
        steps.append((step, processor))
    return frame, FittedFeatures(tuple(steps), tuple(frame.columns))
