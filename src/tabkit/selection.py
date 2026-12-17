"""Select support rows by position, before fitting any table transforms."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .table_tensor import TableTensor


class ContextSelector(Protocol):
    """Return distinct row positions in the order to present to the model."""

    def __call__(
        self, X: "pd.DataFrame | TableTensor", y, *, task: str, seed: int
    ) -> list[int] | tuple[int, ...] | np.ndarray: ...


def _size(value):
    if type(value) is not int or value < 1:
        raise ValueError("Context size must be a positive integer")


def _positions(values, rows=None):
    indices = np.asarray(values)
    if (
        indices.ndim != 1
        or not indices.size
        or indices.dtype.kind not in "iu"
        or indices.min() < 0
        or (rows is not None and indices.max() >= rows)
    ):
        raise ValueError("Expected nonempty, in-bounds integer context positions")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Context positions must be distinct")
    return indices.astype(np.intp, copy=True)


@dataclass(frozen=True)
class IndexContext:
    """Fixed positional indices relative to the current fit, independent of index labels."""

    indices: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "indices", tuple(_positions(self.indices).tolist()))

    def __call__(self, X, y, *, task, seed):
        return self.indices


@dataclass(frozen=True)
class RandomContext:
    """Sample without replacement, retaining the input order."""

    size: int
    seed: int | None = None

    def __post_init__(self):
        _size(self.size)
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError("Context seed must be a nonnegative integer")

    def __call__(self, X, y, *, task, seed):
        if self.size >= len(X):
            return np.arange(len(X))
        rng = np.random.default_rng(seed if self.seed is None else self.seed)
        return np.sort(rng.choice(len(X), self.size, replace=False))


def stratified_indices(y, size, rng, *, require_all=False):
    """Proportional allocation with one slot per class when the budget permits."""
    labels, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    if require_all and size < len(labels):
        raise ValueError("Context size must cover all classes")
    quota = counts.astype(float) * size / len(y)
    take = np.floor(quota).astype(int)
    if size >= len(labels):
        take = np.maximum(take, 1)
    excess = take.sum() - size
    for i in np.argsort(-take):
        if excess <= 0:
            break
        change = min(excess, take[i] - 1)
        take[i] -= change
        excess -= change
    for i in np.argsort(-(quota - take))[: size - take.sum()]:
        take[i] += 1
    # One stable grouping avoids scanning a large table once per class.
    groups = np.split(np.argsort(inverse.ravel(), kind="stable"), counts.cumsum()[:-1])
    return np.concatenate(
        [
            rng.choice(group, size=n, replace=False)
            for group, n in zip(groups, take, strict=True)
            if n
        ]
    )


@dataclass(frozen=True)
class StratifiedContext(RandomContext):
    """Select a classification context with coverage of every training class."""

    def __call__(self, X, y, *, task, seed):
        if task != "classification":
            raise ValueError("StratifiedContext requires classification labels")
        if self.size >= len(X):
            return np.arange(len(X))
        rng = np.random.default_rng(seed if self.seed is None else self.seed)
        return np.sort(stratified_indices(y, self.size, rng, require_all=True))


@dataclass(frozen=True)
class RecentContext:
    """Select the last rows of an ordered table or order stably by a time column."""

    size: int
    time_column: str | None = None

    def __post_init__(self):
        _size(self.size)

    def __call__(self, X, y, *, task, seed):
        if self.time_column is None:
            return np.arange(max(0, len(X) - self.size), len(X))
        from .preprocessing.columns import column_series

        if self.time_column not in X.columns:
            raise ValueError(f"Unknown time column {self.time_column!r}")
        times = column_series(X, self.time_column)
        if times.isna().any():
            raise ValueError("Time column contains missing values")
        return np.argsort(times.to_numpy(), kind="stable")[-self.size :]


_SELECTORS = {
    "indices": IndexContext,
    "random": RandomContext,
    "stratified": StratifiedContext,
    "recent": RecentContext,
}


def resolve_selector(value):
    if isinstance(value, dict):
        options = value.copy()
        kind = options.pop("kind", None)
        if kind not in _SELECTORS:
            raise ValueError(f"Unknown context selector {kind!r}")
        return _SELECTORS[kind](**options)
    if not callable(value):
        raise TypeError(
            "context_selector must be a callable or a selector configuration"
        )
    return value


def selector_config(value):
    """Keep built-in policies JSON compatible. Custom code stays local to the caller."""
    selector = resolve_selector(value)
    for name, cls in _SELECTORS.items():
        if type(selector) is cls:
            return {"kind": name, **asdict(selector)}
    return selector


def select_context(selector, frame, y, *, task, seed, family=False):
    values = selector(frame, y, task=task, seed=seed)
    if family and values is None:
        return frame, y, None
    positions = _positions(values, len(frame))
    x = getattr(frame, "iloc", frame)[positions]
    if not family and len(positions) < len(frame):
        # Slicing preserves category dictionaries, including labels only seen
        # on the rows left out. A new user-selected support fits its own.
        if isinstance(x, pd.DataFrame):
            x = x.copy(deep=False)
            for name in x.select_dtypes(include="category"):
                x[name] = x[name].cat.remove_unused_categories()
        else:
            x = x.remove_unused_categories()
    targets = y.iloc[positions] if hasattr(y, "iloc") else np.asarray(y)[positions]
    return x, targets, positions


class QueryContextSelector(Protocol):
    """Choose one ordered list of support positions per aligned query row."""

    def __call__(
        self, X: "pd.DataFrame | TableTensor", y, X_query: "pd.DataFrame | TableTensor",
        *, task: str, seed: int,
    ) -> Iterable[list[int] | tuple[int, ...] | np.ndarray]: ...


@dataclass(frozen=True)
class NearestContext:
    """Euclidean neighbors on finite numerical columns, scaled on the support only."""

    size: int
    batch_size: int = 128

    def __post_init__(self):
        _size(self.size)
        _size(self.batch_size)

    def __call__(self, X, y, X_query, *, task, seed):
        import torch

        from .table_tensor import TableTensor

        def matrix(table):
            if isinstance(table, TableTensor):
                values = table.numeric_values(table.columns, dtype=torch.float64)
            else:
                if not all(pd.api.types.is_numeric_dtype(dt) for dt in table.dtypes):
                    raise ValueError("NearestContext needs numerical columns")
                values = torch.from_numpy(table.to_numpy(dtype=float, copy=True, na_value=np.nan))
            if not values.isfinite().all():
                raise ValueError("NearestContext needs finite numerical inputs")
            return values

        with torch.no_grad():
            x = matrix(X)
            q = matrix(X_query).to(x)
            std, center = torch.std_mean(x, dim=0, correction=0)
            scale = std.masked_fill(std == 0, 1)
            support = (x - center) / scale
            query = (q - center) / scale
        for block in query.split(self.batch_size):
            distances = torch.cdist(
                block, support, compute_mode="donot_use_mm_for_euclid_dist"
            )
            # Break ties by fit position and keep the original support order
            # so identical neighborhoods can share one fitted context.
            positions = distances.argsort(dim=1, stable=True)[:, :self.size]
            yield from positions.sort(dim=1).values.tolist()


def predict_with_context(model, episode, selector, *, return_indices):
    """Fit one short-lived context per distinct support, preserving query order."""
    from sklearn.base import clone

    from .table_tensor import TableTensor
    from .task import ClassificationPrediction, TableSchema, context_labels, regression_targets

    if model.options.get("context_selector") is not None:
        raise ValueError("Use either a fit-time selector or a query-dependent selector")
    schema, support = TableSchema.fit(
        episode.x_context, episode.categorical_columns, preserve_tensor=True
    )
    query = schema.align(episode.x_query, preserve_tensor=True)
    if not len(query):
        raise ValueError("Provide at least one query")
    if isinstance(selector, NearestContext) and schema.categorical:
        raise ValueError("NearestContext needs numerical columns")
    classification = model.task == "classification"
    validate = context_labels if classification else regression_targets
    labels = validate(episode.y_context, len(support))
    selections = selector(
        support, labels, query, task=model.task, seed=model.options.get("seed", 0)
    )
    groups = {}
    for i, selection in enumerate(selections):
        if i >= len(query):
            raise ValueError("Expected one context per query row")
        rows = tuple(_positions(selection, len(support)).tolist())
        groups.setdefault(rows, []).append(i)
    if sum(map(len, groups.values())) != len(query):
        raise ValueError("Expected one context per query row")

    if classification:
        classes = np.unique(labels)
        values = np.zeros((len(query), len(classes)))
    else:
        values = np.empty(len(query))
    positions = [None] * len(query) if return_indices else None
    for rows, ids in groups.items():
        if return_indices:
            for i in ids:
                positions[i] = rows
        if classification:
            selected = np.unique(labels[list(rows)])
            if len(selected) == 1:
                values[ids, np.searchsorted(classes, selected[0])] = 1
                continue
        if schema.named:
            part = query[ids] if isinstance(query, TableTensor) else query.iloc[ids]
        else:
            part = (
                episode.x_query[ids] if isinstance(query, TableTensor) else query.iloc[ids].to_numpy()
            )
        local = clone(model).set_params(context_selector=IndexContext(rows))
        with local.prepare_context(
            episode.x_context, episode.y_context, categorical_columns=episode.categorical_columns
        ) as context:
            if classification:
                values[ids] = context.predict(part).probabilities
            else:
                values[ids] = context.predict_point(part)
    result = ClassificationPrediction(values, classes) if classification else values
    return (result, tuple(positions)) if return_indices else result
