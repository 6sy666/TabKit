# Copyright 2026 H2O.ai, Inc.
# SPDX-License-Identifier: Apache-2.0

import math
from numbers import Integral, Real

import numpy as np


def config_fields(data, model_type: str, label: str, names: list[str]) -> dict:
    """A parsed config.json without ``model_type``, once the type matches and
    the remaining keys are exactly ``names``."""
    if not isinstance(data, dict):
        raise ValueError("config.json must contain a JSON object")
    data = dict(data)
    found = data.pop("model_type", None)
    if found != model_type:
        raise ValueError(f"Not a {label} config: model_type={found!r}")
    unknown = sorted(set(data) - set(names))
    if unknown:
        raise ValueError(
            f"Unsupported config.json fields: {unknown}. This checkpoint may "
            "need a newer h2ofm; upgrade with `pip install -U h2ofm`."
        )
    missing = [name for name in names if name not in data]
    if missing:
        raise ValueError(f"config.json is missing fields: {missing}")
    return data


def positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def uint32(value, name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not 0 <= value < 2**32
    ):
        raise ValueError(f"{name} must be an integer from 0 to 2**32 - 1")
    return int(value)


def select_quantile(
    quantiles: np.ndarray, quantile_levels: tuple[float, ...], level: float
) -> np.ndarray:
    """The slice of ``quantiles`` (levels on the last axis) at one requested
    level. Raises KeyError for a level that was not requested."""
    if isinstance(level, bool) or not isinstance(level, Real):
        raise TypeError(
            f"quantile level must be a number, e.g. quantile(0.9); got {level!r}"
        )
    for index, requested in enumerate(quantile_levels):
        if math.isclose(requested, level, rel_tol=0.0, abs_tol=1e-9):
            return quantiles[..., index]
    raise KeyError(
        f"quantile level {level} was not requested; available: {list(quantile_levels)}"
    )
