"""Training episodes. Fit all encodings on context rows and group equal shapes."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .tab_tensor import TabTensor
from .task import TabSchema, classification_labels, context_labels, regression_targets


@dataclass(frozen=True)
class TabEpisode:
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

    def to(self, device, *, non_blocking=False):
        """Move values, labels and the feature mask together without breaking autograd."""

        def move(value):
            return value.to(device=device, non_blocking=non_blocking)

        return TabEpisode(
            move(self.x), move(self.y_context), move(self.categorical),
            None if self.y_query is None else move(self.y_query), self.classes,
        )


@dataclass(frozen=True)
class TabBatch:
    task: str
    episodes: tuple[TabEpisode, ...]

    @classmethod
    def from_tasks(cls, tasks, *, task="classification"):
        if task not in ("classification", "regression"):
            raise ValueError(f"Unknown task {task!r}")
        episodes = tuple(_encode(t, task) for t in tasks)
        if not episodes:
            raise ValueError("Expected at least one table task")
        return cls(task, episodes)

    @classmethod
    def from_tensors(cls, x, y_context, *, y_query=None, categorical_mask=None, task="classification"):
        """Wrap encoded [batch, rows, columns] or [rows, columns] without fitting transforms.

        Use contiguous class IDs starting at zero, or regression targets already in
        model units. Query rows follow support rows. The batch axis is optional.
        """
        if task not in ("classification", "regression"):
            raise ValueError(f"Unknown task {task!r}")
        if x.ndim == 2:
            x, y_context = x.unsqueeze(0), y_context.unsqueeze(0)
            if y_query is not None:
                y_query = y_query.unsqueeze(0)
        if x.ndim != 3 or min(x.shape) < 1 or not x.is_floating_point():
            raise ValueError("Expected floating features [batch, rows, columns]")
        batch, rows, columns = x.shape
        if y_context.ndim != 2 or len(y_context) != batch or not 0 < y_context.size(1) < rows:
            raise ValueError("Expected y_context [batch, support rows] and at least one query")
        if y_query is not None and y_query.shape != (batch, rows - y_context.size(1)):
            raise ValueError("Expected y_query [batch, query rows]")
        if categorical_mask is None:
            categorical_mask = torch.zeros(columns, dtype=torch.bool, device=x.device)
        if (
            categorical_mask.shape not in ((columns,), (batch, columns))
            or categorical_mask.dtype != torch.bool
        ):
            raise ValueError("Expected a boolean categorical_mask [columns] or [batch, columns]")
        masks = categorical_mask.to(x.device).expand(batch, columns)
        classification = task == "classification"
        for labels in (y_context, y_query):
            if labels is None:
                continue
            if classification and labels.dtype not in (torch.int32, torch.int64):
                raise ValueError("Encoded class IDs must be int32 or int64")
            if not classification and (not labels.is_floating_point() or not labels.isfinite().all()):
                raise ValueError("Expected finite floating regression targets")
        y_context = y_context.to(device=x.device, dtype=torch.long if classification else None)
        if y_query is not None:
            y_query = y_query.to(device=x.device, dtype=torch.long if classification else None)
        counts = [0] * batch
        if classification:
            # Validate all vocabularies together. Only their sizes are needed on the host.
            ordered = y_context.sort(dim=1).values
            last = ordered[:, -1]
            valid = (ordered[:, 0] == 0) & (last >= 1) & (ordered.diff(dim=1) <= 1).all(dim=1)
            if not valid.all():
                raise ValueError(
                    "Support class IDs must be contiguous from zero with at least two classes"
                )
            if y_query is not None and ((y_query < 0) | (y_query > last[:, None])).any():
                raise ValueError("Query labels include a class absent from the context")
            counts = (last + 1).tolist()
        episodes = tuple(
            TabEpisode(
                x[i], y_context[i], masks[i], None if y_query is None else y_query[i], tuple(range(n))
            )
            for i, n in enumerate(counts)
        )
        return cls(task, episodes)

    def to(self, device, *, non_blocking=False):
        """Move all episodes to one device while retaining class order and dtypes."""
        episodes = tuple(e.to(device, non_blocking=non_blocking) for e in self.episodes)
        return TabBatch(self.task, episodes)

    def groups(self):
        groups = defaultdict(list)
        for i, e in enumerate(self.episodes):
            groups[(e.x.device, e.x.shape, len(e.y_context), len(e.classes))].append(i)
        return groups.values()


def _tensor_episode(context, query, schema):
    """Apply the episode's support-only imputation and categorical coding on device."""
    positions = {name: i for i, name in enumerate(schema.columns)}
    categorical = set(schema.categorical)
    names = [name for name in schema.columns if name not in categorical]
    device = context.device
    if categorical:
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
        numeric = torch.where(both.isfinite(), both, median).float()
        if not categorical:
            return numeric
        x[:, [positions[name] for name in names]] = numeric
    for name in schema.categorical:
        x[:, positions[name]] = context.episode_codes(name, query)
    return x


def _episode_features(context, query, schema):
    # Preserve the device and computation graph of a typed half of a mixed task.
    if isinstance(context, TabTensor) and isinstance(query, pd.DataFrame):
        query = TabTensor.from_pandas(query, device=context.device)
    elif isinstance(query, TabTensor) and isinstance(context, pd.DataFrame):
        context = TabTensor.from_pandas(context, device=query.device)
    if isinstance(context, TabTensor) and isinstance(query, TabTensor):
        if all(
            kind == "numerical" or col in schema.categorical
            for table in (context, query)
            for col, kind in table.types.items()
        ):
            return _tensor_episode(context, query, schema)
    if isinstance(context, TabTensor):
        context = context.to_pandas()
    if isinstance(query, TabTensor):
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


def tensor_targets(values, rows, kind):
    """Validate one column without copying the targets off device or detaching regression."""
    if values.shape == (rows, 1):
        values = values[:, 0]
    if (
        values.shape != (rows,) or values.is_complex()
        or (values.is_floating_point() and not values.isfinite().all())
    ):
        raise ValueError(f"Expected one finite {kind} target per row")
    return values


def _classification_targets(task, rows, queries, device):
    if isinstance(task.y_context, torch.Tensor) and (
        task.y_query is None or isinstance(task.y_query, torch.Tensor)
    ):
        support = tensor_targets(task.y_context, rows, "classification").detach().to(device)
        if not support.is_floating_point():
            support = support.long()
        labels, codes = torch.unique(support, sorted=True, return_inverse=True)
        if len(labels) < 2:
            raise ValueError("Classification requires at least two context classes, got one class")
        target = None
        if task.y_query is not None:
            query = tensor_targets(task.y_query, queries, "classification").detach().to(device)
            if not query.is_floating_point():
                query = query.long()
            target = torch.searchsorted(labels, query.contiguous()).clamp_max_(len(labels) - 1)
            if (labels[target] != query).any():
                raise ValueError("Query labels include a class absent from the context")
        return codes, target, tuple(labels.tolist())

    labels, codes = np.unique(context_labels(task.y_context, rows), return_inverse=True)
    target = None
    if task.y_query is not None:
        query = classification_labels(task.y_query, queries)
        ids = pd.Index(labels).get_indexer(query)
        if (ids < 0).any():
            raise ValueError("Query labels include a class absent from the context")
        target = torch.as_tensor(ids, device=device)
    return torch.as_tensor(codes, device=device), target, tuple(labels)


def _regression_targets(task, rows, queries, device):
    def values(data, count):
        if isinstance(data, torch.Tensor):
            return tensor_targets(data, count, "regression").to(device=device, dtype=torch.float64)
        return torch.as_tensor(regression_targets(data, count), device=device)

    support = values(task.y_context, rows)
    center = support.mean()
    std = support.std(correction=0)
    scale = torch.where(std > 0, std, torch.ones_like(std))
    target = None
    if task.y_query is not None:
        target = ((values(task.y_query, queries) - center) / scale).float()
    return ((support - center) / scale).float(), target, ()


def _encode(task, kind):
    x, q = task.x_context, task.x_query
    # The sklearn interface detaches ordinary tensor inputs. An episode is
    # a PyTorch forward, so retain gradients through both halves of the table.
    if any(isinstance(t, torch.Tensor) for t in (x, q)) and all(
        isinstance(t, torch.Tensor) or (isinstance(t, np.ndarray) and t.dtype.kind in "iufb")
        for t in (x, q)
    ):
        boolean = x.dtype in (torch.bool, np.dtype("bool"))
        x, q = (TabTensor.from_tensor(torch.as_tensor(t)) for t in (x, q))
        if task.categorical_columns is None and boolean:
            x = x.with_categorical_columns(x.columns)
    schema, context = TabSchema.fit(x, task.categorical_columns, preserve_tensor=True)
    query = schema.align(q, preserve_tensor=True)
    if not len(query):
        raise ValueError("Expected query rows")
    x = _episode_features(context, query, schema)
    categorical = set(schema.categorical)
    mask = torch.tensor([col in categorical for col in schema.columns], device=x.device)
    encode = _classification_targets if kind == "classification" else _regression_targets
    y, target, classes = encode(task, len(context), len(query), x.device)
    return TabEpisode(x, y, mask, target, classes)
