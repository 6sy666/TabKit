"""Reversible, support-fitted target transforms for tabular regression."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..modeling_outputs import TabModelOutput
from ..processors import Sequential, build_processor, checked_tensor_result
from ..task import RegressionPrediction, context_labels, regression_targets
from .numerical import standardization


def support_targets(y, rows, task, device):
    """Encode context labels once for families using sorted IDs and float32 regression."""
    if isinstance(y, torch.Tensor):
        from ..batch import tensor_targets

        labels = tensor_targets(y, rows, task).to(device)
        if task == "regression":
            return None, labels.float()
        classes, codes = torch.unique(labels, sorted=True, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("Classification requires at least two context classes, got one class")
        return np.asarray(classes.tolist()), codes
    if task == "regression":
        return None, torch.as_tensor(regression_targets(y, rows), dtype=torch.float32, device=device)
    classes, codes = np.unique(context_labels(y, rows), return_inverse=True)
    return classes, torch.as_tensor(codes, device=device)


class StandardizedTarget(nn.Module):
    """The native tensor recipe used by Kumo, Seldon and SDM-style TabFM."""

    def __init__(self, labels: torch.Tensor, *, sign=None):
        super().__init__()
        mean, scale = standardization(labels, dim=0, keepdim=False)
        self.register_buffer("mean", mean)
        # A member's +/-1 sign is its own inverse.
        self.register_buffer("scale", scale if sign is None else scale * sign)

    def forward(self, labels):
        return (labels - self.mean) / self.scale

    def inverse_transform(self, scores):
        return scores * self.scale + self.mean


_BUILTINS = ("identity", "standard", "log1p", "asinh")
_CUSTOM_TARGETS = {}


def tensor_target_steps(names):
    """Normalize the reversible transforms supported on a tensor episode."""
    if isinstance(names, Sequential):
        names = names.steps
    names = (names,) if isinstance(names, str) else tuple(names or ())
    validate_target_transform(names)
    if set(names) - set(_BUILTINS):
        raise ValueError("Custom NumPy target transforms require an estimator")
    return names


@dataclass(frozen=True)
class TensorTarget:
    """A support-fitted tensor pipeline. Only standardization needs fitted state."""

    names: tuple[str, ...]
    stats: tuple[tuple[torch.Tensor, ...], ...]

    @classmethod
    def fit_transform(cls, values, names):
        names = tensor_target_steps(names)
        if values.dtype not in (torch.float32, torch.float64):
            values = values.float()
        stats = []
        for name in names:
            state = standardization(values, dim=0, keepdim=False) if name == "standard" else ()
            stats.append(state)
            values = cls._forward(values, name, state)
        return values, cls(names, tuple(stats))

    @staticmethod
    def _forward(values, name, stats):
        if name == "log1p":
            if (values <= -1).any():
                raise ValueError("target_transform 'log1p' requires targets greater than -1")
            return values.log1p()
        if name == "asinh":
            return values.asinh()
        if name == "standard":
            center, scale = stats
            return (values - center.to(values)) / scale.to(values)
        return values

    def transform(self, values):
        if values.dtype not in (torch.float32, torch.float64):
            values = values.float()
        for name, stats in zip(self.names, self.stats, strict=True):
            values = self._forward(values, name, stats)
        return values

    def inverse_transform(self, values):
        for name, stats in zip(reversed(self.names), reversed(self.stats), strict=True):
            if name == "standard":
                center, scale = stats
                values = values * scale.to(values) + center.to(values)
            elif name == "asinh":
                values = values.sinh()
            elif name == "log1p":
                values = values.expm1()
        return values

    def to(self, device, *, non_blocking=False):
        return replace(self, stats=tuple(
            tuple(x.to(device, non_blocking=non_blocking) for x in pair) for pair in self.stats
        ))


def target_transforms():
    """Names available for the estimator's optional regression target stage."""
    return (*_BUILTINS, *_CUSTOM_TARGETS)


def register_target_transform(name, factory):
    """Register a zero-argument factory for an increasing, invertible column transform.

    Each fit creates a fresh object with fit, transform and inverse_transform
    methods following the scikit-learn convention for a single [rows, 1] column.
    Optionally implement inverse_tensor(column) for differentiable predictions.
    """
    if not isinstance(name, str) or not name or name != name.strip():
        raise ValueError("A target transform needs a nonempty, stripped name")
    if name in target_transforms():
        raise ValueError(f"Target transform {name!r} is already registered")
    if not callable(factory):
        raise TypeError("A target transform factory must be callable")
    _CUSTOM_TARGETS[name] = factory


def validate_target_transform(name, task=None):
    if name is None:
        return
    if isinstance(name, (tuple, list)):
        for step in name:
            validate_target_transform(step, task)
        return
    if not isinstance(name, str) or name not in target_transforms():
        raise ValueError(
            f"Unknown target_transform {name!r}. Expected one of {target_transforms()}"
        )
    if task == "classification":
        raise ValueError("target_transform requires a regression estimator")


def _new_transform(name):
    if name in _CUSTOM_TARGETS:
        return build_processor(_CUSTOM_TARGETS[name], "target", name)

    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    if name == "standard":
        return StandardScaler()
    forward, inverse = {
        "log1p": (np.log1p, np.expm1),
        "asinh": (np.arcsinh, np.sinh),
    }[name]
    return FunctionTransformer(forward, inverse_func=inverse, check_inverse=False)


@dataclass(frozen=True)
class FittedTarget:
    """An outer scale for one support set, independent of the network and its members."""

    name: str | tuple[str, ...]
    transformer: object | None

    def _apply(self, values, method):
        # Preserve the shape of point predictions and arbitrary quantile grids.
        if self.transformer is None:
            return values
        if isinstance(self.name, tuple):
            steps = (
                self.transformer
                if method == "transform"
                else reversed(self.transformer)
            )
            for step in steps:
                values = getattr(step, method)(values)
            return values
        values = np.asarray(values)
        if not values.size:
            return values
        column = values.astype(np.float64, copy=True).reshape(-1, 1)
        with np.errstate(invalid="ignore", over="ignore"):
            result = np.asarray(getattr(self.transformer, method)(column))
        if result.shape != column.shape or not np.issubdtype(result.dtype, np.floating):
            raise ValueError(
                f"target_transform {self.name!r} {method} must return a floating column of shape {column.shape}"
            )
        if not np.isfinite(result).all():
            raise ValueError(
                f"target_transform {self.name!r} {method} returned non-finite values"
            )
        return result.reshape(values.shape)

    def transform(self, values):
        return self._apply(values, "transform")

    def inverse_transform(self, values):
        return self._apply(values, "inverse_transform")

    def inverse_tensor(self, values):
        """Undo the fitted target steps without crossing NumPy during prediction."""
        if self.transformer is None:
            return values
        if isinstance(self.name, tuple):
            for step in reversed(self.transformer):
                values = step.inverse_tensor(values)
            return values
        values = values.double()
        if self.name == "standard":
            return values * float(self.transformer.scale_[0]) + float(self.transformer.mean_[0])
        if self.name == "log1p":
            return values.expm1()
        if self.name == "asinh":
            return values.sinh()
        inverse = getattr(self.transformer, "inverse_tensor", None)
        if not callable(inverse):
            raise NotImplementedError(f"Target transform {self.name!r} has no tensor inverse")
        column = values.reshape(-1, 1)
        result = checked_tensor_result(column, inverse(column.clone()), f"target_transform {self.name!r}")
        return result.reshape(values.shape)

    def decode(self, prediction):
        if self.transformer is None:
            return prediction
        if isinstance(prediction, TabModelOutput):
            return replace(prediction, scores=self.inverse_tensor(prediction.scores))
        if isinstance(prediction, RegressionPrediction):
            return RegressionPrediction(
                self.inverse_transform(prediction.mean),
                self.inverse_transform(prediction.quantiles),
                prediction.levels,
            )
        return self.inverse_transform(prediction)


def preserve_target_metadata(values, original):
    """Some families use the label name in the network's input."""
    if isinstance(original, pd.Series):
        return pd.Series(values, index=original.index, name=original.name)
    return values


def fit_target(y, rows, name):
    """Return transformed support labels and the inverse needed by every query batch."""
    validate_target_transform(name)
    if name is None:
        return y, None
    if isinstance(name, (tuple, list)):
        steps = []
        for step in name:
            y, fitted = fit_target(y, rows, step)
            steps.append(fitted)
        return y, FittedTarget(tuple(name), tuple(steps))
    if name == "identity":
        return y, FittedTarget(name, None)
    values = regression_targets(y, rows)
    if name == "log1p" and (values <= -1).any():
        raise ValueError("target_transform 'log1p' requires targets greater than -1")
    fitted = FittedTarget(name, _new_transform(name))
    fitted.transformer.fit(values.copy().reshape(-1, 1))
    encoded = fitted.transform(values)
    if name in _CUSTOM_TARGETS:
        order = values.argsort()
        if (np.diff(encoded[order]) < 0).any():
            raise ValueError(
                f"target_transform {name!r} must be increasing to preserve quantile levels"
            )
        if not np.allclose(
            fitted.inverse_transform(encoded), values, rtol=1e-5, atol=1e-6
        ):
            raise ValueError(
                f"target_transform {name!r} must invert its training values"
            )
    return preserve_target_metadata(encoded, y), fitted
