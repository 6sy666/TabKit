"""Support-fitted input processing shared by synthetic and real table tasks."""

from dataclasses import dataclass, replace
from math import isfinite

import numpy as np
import pandas as pd
import torch

from .batch import TabBatch, TabEpisode, tensor_targets
from .preprocessing.features import feature_steps
from .preprocessing.numerical import finite_stats, std_from_variance
from .preprocessing.targets import TensorTarget, tensor_target_steps
from .processing_config import PreprocessingConfig
from .processing_io import PROCESSOR_FILE, ProcessingPolicy
from .processors import Sequential
from .tab_tensor import TabTensor
from .task import (
    TabSchema,
    TabTask,
    context_labels,
    query_label_ids,
    regression_targets,
)


@dataclass(frozen=True, kw_only=True)
class TabProcessor(ProcessingPolicy):
    """An unfitted, reusable policy. Each call fits independent support statistics.

    feature_steps uses the estimator's registered support transforms. For synthetic
    numeric tensors, categorical_encoding="preserve" retains the generator's
    categorical values and mask. missing="zero" fills after scaling.
    """

    config_filename = PROCESSOR_FILE
    feature_steps: tuple = ()
    categorical_encoding: str = "ordinal"
    feature_scaling: str = "none"
    missing: str = "median"
    clip: float | None = None
    standardize_targets: bool = True
    target_transform: str | tuple[str, ...] | Sequential | None = None
    target_min_scale: float = 0.0
    preprocessing: PreprocessingConfig | dict | None = None
    seed: int = 0

    def __post_init__(self):
        object.__setattr__(self, "feature_steps", feature_steps(self.feature_steps))
        object.__setattr__(self, "target_transform", tensor_target_steps(self.target_transform))
        if isinstance(self.preprocessing, dict):
            object.__setattr__(self, "preprocessing", PreprocessingConfig(**self.preprocessing))
        if self.preprocessing is not None and not isinstance(
            self.preprocessing, PreprocessingConfig
        ):
            raise TypeError("preprocessing must be a PreprocessingConfig or dict")
        if self.categorical_encoding not in ("ordinal", "preserve"):
            raise ValueError("categorical_encoding must be 'ordinal' or 'preserve'")
        if self.feature_scaling not in ("none", "standard", "sample", "nan_standard"):
            raise ValueError("Unknown feature_scaling policy")
        if self.missing not in ("median", "zero", "preserve"):
            raise ValueError("missing must be 'median', 'zero' or 'preserve'")
        if type(self.standardize_targets) is not bool:
            raise TypeError("standardize_targets must be a boolean")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.clip is not None and (not isfinite(self.clip) or self.clip <= 0):
            raise ValueError("clip must be finite and positive")
        if not isfinite(self.target_min_scale) or self.target_min_scale < 0:
            raise ValueError("target_min_scale must be finite and nonnegative")

    def _numeric(self, values, split):
        if self.missing == "median":
            support = values[:split]
            valid = support.masked_fill(~support.isfinite(), torch.nan)
            median = torch.nanquantile(valid, 0.5, dim=0).nan_to_num()
            values = torch.where(values.isfinite(), values, median)
        if self.feature_scaling != "none":
            dtype = values.dtype
            if self.feature_scaling == "nan_standard":
                values = values.double()
            support = values[:split]
            correction = int(self.feature_scaling == "sample" and split > 1)
            valid = values.isfinite()
            if support.device.type == "cpu" and valid[:split].all():
                scale, mean = torch.std_mean(support, dim=0, correction=correction)
            else:
                mean, var, _ = finite_stats(support, correction=correction, keepdim=False)
                scale = std_from_variance(var)
            if self.feature_scaling == "nan_standard":
                scale = scale + 1e-6
            elif self.feature_scaling == "sample":
                scale = scale.clamp_min(1e-6)
            else:
                scale = scale.masked_fill(scale < 1e-6, 1)
            scaled = (values.masked_fill(~valid, 0) - mean) / scale
            values = torch.where(valid, scaled, values).to(dtype)
        if self.missing == "zero":
            values = torch.where(values.isfinite(), values, 0.0)
        if self.clip is not None:
            values = values.clamp(-self.clip, self.clip)
        return values

    def encode(self, table: TabTask, *, task="classification") -> TabEpisode:
        """Encode one task, preserving its support/query boundary and class vocabulary."""
        if task not in ("classification", "regression"):
            raise ValueError(f"Unknown task {task!r}")
        if not isinstance(table, TabTask):
            raise TypeError("TabProcessor.encode expects a TabTask")
        if self.target_transform and task != "regression":
            raise ValueError("target_transform requires a regression task")
        episode = _encode(table, task, self)
        if self.preprocessing is None:
            return episode
        (x,) = feature_views(episode, self.preprocessing, 1, seed=self.seed)
        return replace(episode, x=x)

    def __call__(self, tasks, *, task="classification") -> TabBatch:
        """Collate a single raw task or an iterable of raw tasks."""
        if isinstance(tasks, TabTask):
            tasks = (tasks,)
        episodes = tuple(self.encode(t, task=task) for t in tasks)
        if not episodes:
            raise ValueError("Expected at least one table task")
        return TabBatch(task, episodes)


def feature_views(episode, config, count, *, seed):
    """Fit numerical views once on support rows and preserve categorical columns."""
    from .preprocessing import NumericalViews

    x = episode.x
    numeric = ~episode.categorical
    values = x[:, numeric].double() if config is not None else None
    if values is None or not values.size(1):
        for _ in range(count):
            yield x
        return
    # Only consume the augmentation RNG when an implicit view actually needs a seed.
    if isinstance(seed, np.random.Generator):
        seed = int(seed.integers(2**31))
    views = NumericalViews(config, count, seed=seed)
    for transformed in views.fit(values[: len(episode.y_context)]).transform(values):
        features = x.clone()
        features[:, numeric] = transformed.to(x)
        yield features


def _tensor_episode(context, query, schema, processor):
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
        both = torch.cat((train, test))
        numeric = processor._numeric(both, len(context)).float()
        if not categorical:
            return numeric
        x[:, [positions[name] for name in names]] = numeric
    for name in schema.categorical:
        x[:, positions[name]] = context.episode_codes(name, query)
    return x


def _episode_features(context, query, schema, processor):
    if isinstance(context, TabTensor) and isinstance(query, TabTensor):
        # Independent dictionaries can assign different IDs to the same label.
        if (
            processor.categorical_encoding == "preserve"
            and not context.has_category_vocabulary
            and not query.has_category_vocabulary
        ):
            left, _ = context.dense()
            right, _ = query.dense()
            return processor._numeric(torch.cat((left, right.to(left))), len(context))
        if all(
            kind == "numerical" or col in schema.categorical
            for table in (context, query)
            for col, kind in table.types.items()
        ):
            return _tensor_episode(context, query, schema, processor)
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
        cols.append(vals)
    values = torch.as_tensor(np.column_stack(cols), dtype=torch.float64)
    numeric = [i for i, name in enumerate(schema.columns) if name not in schema.categorical]
    if numeric:
        values[:, numeric] = processor._numeric(values[:, numeric], len(context))
    return values.float()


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
        ids = query_label_ids(task.y_query, queries, labels)
        target = torch.as_tensor(ids, device=device)
    return torch.as_tensor(codes, device=device), target, tuple(labels)


def _regression_targets(task, rows, queries, device, processor):
    def values(data, count):
        if isinstance(data, torch.Tensor):
            return tensor_targets(data, count, "regression").to(device=device, dtype=torch.float64)
        return torch.as_tensor(regression_targets(data, count), device=device)

    support = values(task.y_context, rows)
    target = None if task.y_query is None else values(task.y_query, queries)
    fitted = None
    if processor.target_transform:
        support, fitted = TensorTarget.fit_transform(support, processor.target_transform)
        if target is not None:
            target = fitted.transform(target)
    if processor.standardize_targets:
        center, std = support.mean(), support.std(correction=0)
        scale = torch.where((std > 0) & (std >= processor.target_min_scale), std, 1.0)
        support = (support - center) / scale
        if target is not None:
            target = (target - center) / scale
    else:
        center, scale = support.new_zeros(()), support.new_ones(())
    return support.float(), None if target is None else target.float(), (center, scale), fitted


def _features(task, processor):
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
    # Preserve the device and computation graph of a typed half of a mixed task.
    if isinstance(context, TabTensor) and isinstance(query, pd.DataFrame):
        query = TabTensor.from_pandas(query, device=context.device)
    elif isinstance(query, TabTensor) and isinstance(context, pd.DataFrame):
        context = TabTensor.from_pandas(context, device=query.device)
    if processor.feature_steps:
        from .preprocessing.features import fit_features

        if isinstance(context, TabTensor):
            context = context.with_categorical_columns(schema.categorical)
            query = query.with_categorical_columns(schema.categorical)
        elif task.categorical_columns is not None:
            context = context.astype({c: "category" for c in schema.categorical})
            query = query.astype({c: "category" for c in schema.categorical})
        context, fitted = fit_features(context, processor.feature_steps)
        query = fitted.transform(query)
        schema, context = TabSchema.fit(context, preserve_tensor=True)
    x = _episode_features(context, query, schema, processor)
    categorical = set(schema.categorical)
    mask = torch.tensor([col in categorical for col in schema.columns], device=x.device)
    return x, mask


def _encode(task, kind, processor):
    rows, queries = len(task.x_context), len(task.x_query)
    if (
        processor.categorical_encoding == "preserve"
        and not processor.feature_steps
        and isinstance(task.x_context, torch.Tensor)
        and isinstance(task.x_query, torch.Tensor)
    ):
        # Synthetic generators already assigned numerical values to categories.
        # Keep those values, including NaN, instead of factorizing them a second time.
        a, b = task.x_context, task.x_query
        if (
            a.ndim != 2
            or b.ndim != 2
            or a.size(1) != b.size(1)
            or not min(rows, queries, a.size(1))
        ):
            raise ValueError("Expected nonempty support and query tensors with matching columns")
        columns = () if task.categorical_columns is None else tuple(task.categorical_columns)
        if not set(columns).issubset(range(a.size(1))):
            raise ValueError("Unknown categorical column")
        mask = torch.zeros(a.size(1), device=a.device, dtype=torch.bool)
        if columns:
            mask[list(columns)] = True
        x = torch.cat((a, b.to(a.device))).float()
        x = processor._numeric(x, rows)
    else:
        x, mask = _features(task, processor)
    if kind == "classification":
        y, target, classes = _classification_targets(task, rows, queries, x.device)
        return TabEpisode(x, y, mask, target, classes)
    y, target, stats, fitted = _regression_targets(task, rows, queries, x.device, processor)
    return TabEpisode(x, y, mask, target, (), stats, fitted)
