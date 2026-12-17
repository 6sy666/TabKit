"""Training episodes. Fit all encodings on context rows and group equal shapes."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .table_tensor import TableTensor
from .task import TableSchema, classification_labels, context_labels, regression_targets


@dataclass(frozen=True)
class TableEpisode:
    """One encoded task. x contains support followed by query rows.

    categorical is a boolean feature mask. For classification, classes maps
    integer IDs to labels. For regression, use an empty tuple and standardize
    both targets using only support statistics.
    """

    x: torch.Tensor
    y_context: torch.Tensor
    categorical: torch.Tensor
    y_query: torch.Tensor | None
    classes: tuple

    @property
    def query_rows(self):
        return len(self.x) - len(self.y_context)


@dataclass(frozen=True)
class TabularBatch:
    task: str
    episodes: tuple[TableEpisode, ...]

    @classmethod
    def from_tasks(cls, tasks, *, task="classification"):
        if task not in ("classification", "regression"):
            raise ValueError(f"Unknown task {task!r}")
        episodes = tuple(_encode(t, task) for t in tasks)
        if not episodes:
            raise ValueError("Expected at least one table task")
        return cls(task, episodes)

    def groups(self):
        groups = defaultdict(list)
        for i, e in enumerate(self.episodes):
            groups[(e.x.shape, len(e.y_context), len(e.classes))].append(i)
        return groups.values()


def _tensor_episode(context, query, schema):
    """Apply the episode's support-only imputation and categorical coding on device."""
    names = [name for name in schema.columns if name not in schema.categorical]
    device = context.device
    x = torch.empty(
        (len(context) + len(query), len(schema.columns)),
        dtype=torch.float32,
        device=device,
    )
    if names:
        train = context.numeric_values(names, dtype=torch.float64)
        test = query.numeric_values(names, dtype=torch.float64).to(device)
        valid = train.masked_fill(~train.isfinite(), torch.nan)
        median = torch.nanquantile(valid, 0.5, dim=0).nan_to_num()
        both = torch.cat((train, test))
        x[:, [schema.columns.index(name) for name in names]] = torch.where(
            both.isfinite(), both, median
        ).float()
    for name in schema.categorical:
        vocab = context.category_levels(name, observed=True)
        codes = torch.cat(
            (
                context.category_codes(name, vocab),
                query.category_codes(name, vocab).to(device),
            )
        )
        x[:, schema.columns.index(name)] = codes
    return x


def _episode_features(context, query, schema):
    if isinstance(context, TableTensor) and isinstance(query, TableTensor):
        if all(
            kind == "numerical" or col in schema.categorical
            for table in (context, query)
            for col, kind in table.types.items()
        ):
            return _tensor_episode(context, query, schema)
    if isinstance(context, TableTensor):
        context = context.to_pandas()
    if isinstance(query, TableTensor):
        query = query.to_pandas()
    cols = []
    for col in schema.columns:
        both = pd.concat([context[col], query[col]], ignore_index=True)
        if col in schema.categorical:
            vocab = pd.Index(pd.unique(context[col].dropna()))
            vals = vocab.get_indexer(both)
        else:
            vals = both.to_numpy(dtype=float, na_value=np.nan, copy=True)
            valid = np.isfinite(vals[: len(context)])
            fill = np.median(vals[: len(context)][valid]) if valid.any() else 0.0
            vals[~np.isfinite(vals)] = fill
        cols.append(vals)
    return torch.as_tensor(np.column_stack(cols), dtype=torch.float32)


def _encode(task, kind):
    x, q = task.x_context, task.x_query
    # The sklearn interface detaches ordinary tensor inputs. An episode is
    # a PyTorch forward, so retain gradients through both halves of the table.
    if any(isinstance(t, torch.Tensor) and t.is_floating_point() for t in (x, q)) and all(
        isinstance(t, torch.Tensor) or (isinstance(t, np.ndarray) and t.dtype.kind in "iuf")
        for t in (x, q)
    ):
        x, q = (TableTensor.from_tensor(torch.as_tensor(t)) for t in (x, q))
    schema, context = TableSchema.fit(x, task.categorical_columns, preserve_tensor=True)
    query = schema.align(q, preserve_tensor=True)
    if not len(query):
        raise ValueError("Expected query rows")
    x = _episode_features(context, query, schema)
    mask = torch.tensor(
        [col in schema.categorical for col in schema.columns], device=x.device
    )
    target = None
    classes = ()
    if kind == "classification":
        labels, codes = np.unique(
            context_labels(task.y_context, len(context)), return_inverse=True
        )
        classes = tuple(labels)
        y = torch.from_numpy(codes)
        if task.y_query is not None:
            q = classification_labels(task.y_query, len(query))
            codes = pd.Index(labels).get_indexer(q)
            if (codes < 0).any():
                raise ValueError("Query labels include a class absent from the context")
            target = torch.from_numpy(codes)
    elif isinstance(task.y_context, torch.Tensor) and task.y_context.requires_grad:
        values = task.y_context
        if values.shape == (len(context), 1):
            values = values[:, 0]
        if (values.shape != (len(context),) or not values.is_floating_point()
                or not values.isfinite().all()):
            raise ValueError("Expected one finite regression target per row")
        values = values.to(device=x.device, dtype=torch.float64)
        center = values.mean()
        std = values.std(correction=0)
        scale = torch.where(std > 0, std, torch.ones_like(std))
        y = ((values - center) / scale).float()
        if task.y_query is not None:
            q = torch.as_tensor(regression_targets(task.y_query, len(query)), device=values.device)
            target = ((q - center) / scale).float()
    else:
        values = regression_targets(task.y_context, len(context))
        center, scale = values.mean(), values.std() or 1.0
        y = torch.as_tensor((values - center) / scale, dtype=torch.float32)
        if task.y_query is not None:
            q = regression_targets(task.y_query, len(query))
            target = torch.as_tensor((q - center) / scale, dtype=torch.float32)
    return TableEpisode(
        x,
        y.to(x.device),
        mask,
        None if target is None else target.to(x.device),
        classes,
    )
