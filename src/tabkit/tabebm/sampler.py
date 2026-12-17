#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
# SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit from https://github.com/PriorLabs/tabpfn-extensions
# See THIRD_PARTY_LICENSES.md#prediction-extensions for the revision and modifications.
"""Class-conditional energy sampling on numerical tables."""

from numbers import Integral, Real

import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.utils.multiclass import check_classification_targets



def _scalar(value, name, *, positive=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not 0 <= value <= np.finfo(np.float32).max
        or (positive and not value)
    ):
        raise ValueError(f"Invalid {name}.")
    return float(value)


def _corners(width, distance, rng):
    # One coordinate has only two distinct corners. In higher dimensions
    # construct two antipodal pairs without an unbounded rejection loop.
    first = rng.choice([-distance, distance], width)
    if width == 1:
        return np.stack([first, -first])
    other = first.copy()
    other[rng.choice(width, size=width // 2, replace=False)] *= -1
    return np.stack([first, -first, other, -other])


def _logits(model, query):
    # A custom adapter may supply raw [rows, 2] scores directly.
    direct = getattr(model, "predict_logits_tensor", None)
    if callable(direct):
        return direct(query)
    raise TypeError("TabEBM requires predict_logits_tensor(query) with differentiable binary logits.")


class TabEBM:
    """Generate numerical rows per original label using a cloned classifier.

    Use a model with a differentiable native logit path or implement
    predict_logits_tensor(query) returning unnormalized binary logits.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    @staticmethod
    def compute_energy(logits):
        """Compute negative log-sum-exp of the two raw logits per row."""
        if (
            not isinstance(logits, torch.Tensor)
            or not logits.is_floating_point()
            or logits.ndim != 2
            or logits.shape[1] != 2
            or not torch.isfinite(logits).all()
        ):
            raise ValueError(
                "Expected finite floating binary logits of shape (rows, 2)."
            )
        return -torch.logsumexp(logits, dim=1)

    def generate(
        self,
        X,
        y,
        num_samples,
        *,
        starting_point_noise_std=0.01,
        sgld_step_size=0.1,
        sgld_noise_std=0.01,
        sgld_steps=20,
        distance_negative_class=5,
        seed=42,
    ):
        """Return a dictionary mapping each training label to num_samples rows."""
        for name, v, minimum in (
            ("num_samples", num_samples, 1),
            ("sgld_steps", sgld_steps, 1),
            ("seed", seed, 0),
        ):
            if isinstance(v, bool) or not isinstance(v, Integral) or v < minimum:
                raise ValueError(f"Invalid {name}.")
        start = _scalar(starting_point_noise_std, "starting_point_noise_std")
        step = _scalar(sgld_step_size, "sgld_step_size", positive=True)
        noise = _scalar(sgld_noise_std, "sgld_noise_std")
        distance = _scalar(
            distance_negative_class, "distance_negative_class", positive=True
        )
        if (
            isinstance(X, pd.DataFrame)
            and isinstance(y, pd.Series)
            and not X.index.equals(y.index)
        ):
            raise ValueError("Target index must match X.")
        X = np.asarray(X)
        if (
            X.ndim != 2
            or not all(X.shape)
            or X.dtype.kind not in "iuf"
            or not np.isfinite(X).all()
        ):
            raise ValueError("Expected a finite numerical table.")
        original = np.asarray(y, dtype=object)
        if original.shape != (len(X),) or pd.isna(original).any():
            raise ValueError("Provide one non-missing label per row.")
        # Do not silently merge labels such as integer 1 and string "1".
        y = np.asarray(y)
        if not np.array_equal(original, y.astype(object)):
            raise ValueError("Label coercion would change class identities.")
        check_classification_targets(y)
        if torch.is_inference_mode_enabled():
            raise RuntimeError("TabEBM needs gradients outside torch.inference_mode().")
        rng = np.random.default_rng(seed)
        X = X.astype(np.float64)
        center, scale = X.mean(0), X.std(0)
        if not np.isfinite(center).all() or not np.isfinite(scale).all():
            raise ValueError("Cannot standardize this table.")
        # A rounded mean can give a constant decimal column nonzero variance.
        constant = X.min(axis=0) == X.max(axis=0)
        center[constant] = X[0, constant]
        scale[constant] = 0
        z = (X - center) / np.where(scale > 0, scale, 1)
        labels, ids = np.unique(y, return_inverse=True)
        result = {}
        for i, label in enumerate(labels):
            real = z[ids == i]
            neg = _corners(z.shape[1], distance, rng)
            context = np.vstack([real, neg]).astype(np.float32)
            targets = np.repeat([0, 1], [len(real), len(neg)])
            model = clone(self.estimator).fit(context, targets)
            if not np.array_equal(getattr(model, "classes_", None), [0, 1]):
                raise ValueError("Expected a binary classifier with classes 0 and 1.")
            initial = real[rng.integers(len(real), size=num_samples)]
            q = torch.tensor(
                initial + start * rng.normal(size=initial.shape), dtype=torch.float32
            )
            for _ in range(sgld_steps):
                with torch.enable_grad():
                    q = q.detach().requires_grad_()
                    energy = self.compute_energy(_logits(model, q))
                    if len(energy) != num_samples or not energy.requires_grad:
                        raise ValueError(
                            "Expected one differentiable energy per query."
                        )
                    (grad,) = torch.autograd.grad(energy.sum(), q, allow_unused=True)
                if grad is None:
                    raise ValueError("Energy must be connected to the query tensor.")
                if not torch.isfinite(grad).all():
                    raise ValueError("Non-finite query gradient.")
                q = (
                    q.detach()
                    - step * grad
                    + noise
                    * torch.from_numpy(rng.standard_normal(q.shape, dtype=np.float32))
                )
                if not torch.isfinite(q).all():
                    raise ValueError("Non-finite sample. Reduce the step or noise.")
            samples = q.numpy() * scale + center
            if not np.isfinite(samples).all():
                raise ValueError("Non-finite generated rows.")
            result[label] = samples
        return result
