"""Composable, named table and target steps. Fitted state stays out of recipes."""

from dataclasses import dataclass
from typing import Protocol

import pandas as pd
import torch

from .tab_tensor import TabTensor
from .task import TabSchema


class Processor(Protocol):
    """A fresh instance is fitted on each support set. Queries only call transform."""

    def fit(self, values): ...

    def transform(self, values): ...


def checked_tensor_result(values, result, name):
    """Keep a user-defined score transform on the same device and graph."""
    if (
        not isinstance(result, torch.Tensor) or result.shape != values.shape
        or result.device != values.device or not result.is_floating_point()
    ):
        raise ValueError(f"{name} must return a floating tensor of the same shape and device")
    if torch.is_grad_enabled() and values.requires_grad and not result.requires_grad:
        raise ValueError(f"{name} detached the prediction from the gradient graph")
    if not torch.isfinite(result).all():
        raise ValueError(f"{name} returned non-finite values")
    return result


def build_processor(factory, stage, name) -> Processor:
    processor = factory()
    methods = ("fit", "transform")
    if stage == "target":
        methods += ("inverse_transform",)
    for method in methods:
        if not callable(getattr(processor, method, None)):
            raise TypeError(f"{stage}_transform {name!r} must implement {method}()")
    return processor


class Sequential:
    """An ordered pipeline of registered names. Fit a table or a regression target."""

    def __init__(self, *steps):
        self.steps = steps

    def fit_transform(self, values):
        from .preprocessing.features import fit_features
        from .preprocessing.targets import TensorTarget, fit_target

        if isinstance(values, (pd.DataFrame, TabTensor)):
            schema, table = TabSchema.fit(values, preserve_tensor=True)
            n = table.support_rows if isinstance(table, TabTensor) else None
            if n is not None and n < len(table):
                if n == 0:
                    raise ValueError("At least one support row is required")
                _, fitted = fit_features(table[:n], self.steps)
                result = fitted.transform(table) if fitted else table
            else:
                result, fitted = fit_features(table, self.steps)
        elif isinstance(values, torch.Tensor):
            from .batch import tensor_targets

            schema = None
            values = tensor_targets(values, len(values), "regression")
            result, fitted = TensorTarget.fit_transform(values, self.steps)
        else:
            schema = None
            result, fitted = fit_target(values, len(values), self.steps)
        self.schema_, self.fitted_ = schema, fitted
        return result

    def fit(self, values):
        self.fit_transform(values)
        return self

    def transform(self, values):
        if self.schema_ is not None:
            values = self.schema_.align(values, preserve_tensor=True)
        return self.fitted_.transform(values) if self.fitted_ else values

    def inverse_transform(self, values):
        """Undo regression target steps in reverse order."""
        if self.schema_ is not None:
            raise ValueError("Only regression target pipelines can be inverted")
        return self.fitted_.inverse_transform(values)


@dataclass(frozen=True, kw_only=True)
class Dispatch:
    """Select columns by support-table type. Omitted branches pass through unchanged."""

    numerical: str | dict | tuple | Sequential = ()
    categorical: str | dict | tuple | Sequential = ()


class Choice(tuple):
    """Cycle through named alternatives in declaration order, one per member."""

    def __new__(cls, *names):
        if len(names) == 1 and not isinstance(names[0], str):
            names = tuple(names[0])
        if not names or not all(isinstance(name, str) and name for name in names):
            raise ValueError("Choice needs one or more transform names")
        return super().__new__(cls, names)

    def for_member(self, index):
        return self[index % len(self)]
