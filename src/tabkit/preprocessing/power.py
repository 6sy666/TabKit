# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batched Yeo–Johnson parameter fitting and transformation."""

import math

import torch
from torch import Tensor

from .numerical import constant_features, finite_stats, scale_values, standardization

# Keep GPU execution batched; adaptive per-column stopping would resynchronize.
# For float32 overflow-safe bounds, 44 golden steps reaches ~1.48e-8.
_YEOJOHNSON_OPTIMIZATION_STEPS = 44


def yeo_johnson_transform(
    inp: Tensor,
    lambdas: Tensor,
    *,
    magnitude_log: Tensor | None = None,
    positive: Tensor | None = None,
    exponents: Tensor | None = None,
    out: Tensor | None = None,
) -> Tensor:
    eps = torch.finfo(inp.dtype).eps
    two_minus_lambda = 2 - lambdas
    if torch.is_grad_enabled() and inp.requires_grad:
        # No out= buffers in a saved graph. Keep the unit slope at zero and
        # evaluate the logarithmic limit without a division by zero.
        pos = inp >= 0
        log = torch.where(pos, inp, -inp).log1p()
        exponent = torch.where(pos, lambdas, two_minus_lambda)
        linear = exponent.abs() < eps
        safe = exponent.masked_fill(linear, 1)
        value = torch.where(linear, log, (safe * log).expm1() / safe)
        return torch.where(pos, value, -value)
    if magnitude_log is None:
        magnitude_log = inp.abs().log1p_()
    if positive is None:
        positive = inp >= 0
    exponents = torch.where(positive, lambdas, two_minus_lambda, out=exponents)
    out = torch.mul(exponents, magnitude_log, out=out)
    out.expm1_().div_(exponents)
    zero_exponent = torch.where(
        positive, lambdas.abs() < eps, two_minus_lambda.abs() < eps
    )
    torch.where(zero_exponent, magnitude_log, out, out=out)
    return out.copysign_(inp)


def _yeojohnson_bounds(inp: Tensor) -> tuple[Tensor, Tensor]:
    missing = inp.isnan()
    max_abs = inp.abs().nan_to_num_(nan=0.0).amax(dim=-2, keepdim=True)
    log1p_max_x = (20 * max_abs).log1p()
    log1p_max_x = torch.where(
        max_abs == 0,
        torch.ones_like(log1p_max_x),
        log1p_max_x,
    )
    finfo = torch.finfo(inp.dtype)
    log_eps = math.log(finfo.eps)
    log_tiny_float = (math.log(finfo.tiny) - log_eps) / 2
    log_max_float = (math.log(finfo.max) + log_eps) / 2

    lower_bound = log_tiny_float / log1p_max_x
    upper_bound = log_max_float / log1p_max_x
    positive_lower = lower_bound
    positive_upper = upper_bound

    negative = inp < 0
    all_negative = (negative | missing).all(dim=-2, keepdim=True)
    any_negative = negative.any(dim=-2, keepdim=True)

    mixed_lower = torch.maximum(2 - positive_upper, positive_lower)
    mixed_upper = torch.minimum(2 - mixed_lower, positive_upper)
    lower_bound = torch.where(any_negative, mixed_lower, positive_lower)
    upper_bound = torch.where(any_negative, mixed_upper, positive_upper)

    negative_lower = 2 - positive_upper
    negative_upper = 2 - positive_lower
    lower_bound = torch.where(all_negative, negative_lower, lower_bound)
    upper_bound = torch.where(all_negative, negative_upper, upper_bound)

    zero = max_abs == 0
    return (
        torch.where(zero, torch.ones_like(lower_bound), lower_bound),
        torch.where(zero, torch.ones_like(upper_bound), upper_bound),
    )


def _yeojohnson_log_likelihood(
    inp: Tensor,
    lambdas: Tensor,
    magnitude_log: Tensor,
    positive: Tensor,
    log_jacobian: Tensor,
    count: Tensor,
    exponents: Tensor,
    transformed: Tensor,
) -> Tensor:
    transformed = yeo_johnson_transform(
        inp=inp,
        lambdas=lambdas,
        magnitude_log=magnitude_log,
        positive=positive,
        exponents=exponents,
        out=transformed,
    )
    mean = transformed.nansum(dim=-2, keepdim=True).div_(count)
    variance = transformed.sub_(mean).square_().nansum(dim=-2, keepdim=True)
    variance /= count
    tiny = torch.finfo(inp.dtype).tiny
    valid = variance.isfinite() & (variance >= tiny)
    loglike = variance.log_().mul_(-count / 2)
    loglike.add_((lambdas - 1) * log_jacobian)
    return loglike.masked_fill_(~valid, -math.inf)


def _optimize_lambdas(
    inp: Tensor,
    constant_features: Tensor,
    *,
    count: Tensor,
    search_dtype=None,
) -> Tensor:
    left, right = _yeojohnson_bounds(inp)
    left = left.masked_fill(constant_features, 1.0)
    right = right.masked_fill(constant_features, 1.0)
    # SciPy bounds the search using the input dtype, even when the likelihood
    # is evaluated in double precision. This matters for skewed, sparse columns.
    dtype = inp.dtype
    if search_dtype is not None:
        inp = inp.to(search_dtype)
        left, right = left.to(search_dtype), right.to(search_dtype)

    # Reuse full-table workspaces throughout the golden-section search.
    magnitude_log = inp.abs().log1p_()
    positive = inp >= 0
    log_jacobian = magnitude_log.copysign(inp).nansum(dim=-2, keepdim=True)
    exponents = torch.empty_like(inp)
    transformed = torch.empty_like(inp)

    invphi = (math.sqrt(5) - 1) / 2
    span = (right - left).mul_(invphi)
    c = right - span
    d = left + span
    fc = _yeojohnson_log_likelihood(
        inp=inp,
        lambdas=c,
        magnitude_log=magnitude_log,
        positive=positive,
        log_jacobian=log_jacobian,
        count=count,
        exponents=exponents,
        transformed=transformed,
    )
    fd = _yeojohnson_log_likelihood(
        inp=inp,
        lambdas=d,
        magnitude_log=magnitude_log,
        positive=positive,
        log_jacobian=log_jacobian,
        count=count,
        exponents=exponents,
        transformed=transformed,
    )
    c_next = torch.empty_like(c)
    d_next = torch.empty_like(d)
    new_point = torch.empty_like(c)
    choose_right = torch.empty_like(c, dtype=torch.bool)

    for _ in range(_YEOJOHNSON_OPTIMIZATION_STEPS):
        choose_right = torch.lt(fc, fd, out=choose_right)
        # Keep the search fully vectorized: each feature independently
        # chooses its next interval without per-column Python branching.
        left = torch.where(choose_right, c, left, out=left)
        right = torch.where(choose_right, right, d, out=right)
        span = torch.sub(right, left, out=span).mul_(invphi)
        c_next = torch.sub(right, span, out=c_next)
        c_next = torch.where(choose_right, d, c_next, out=c_next)
        d_next = torch.add(left, span, out=d_next)
        d_next = torch.where(choose_right, d_next, c, out=d_next)
        new_point = torch.where(choose_right, d_next, c_next, out=new_point)
        new_score = _yeojohnson_log_likelihood(
            inp=inp,
            lambdas=new_point,
            magnitude_log=magnitude_log,
            positive=positive,
            log_jacobian=log_jacobian,
            count=count,
            exponents=exponents,
            transformed=transformed,
        )
        fc = torch.where(choose_right, new_score, fc, out=fc)
        fd = torch.where(choose_right, fd, new_score, out=fd)
        fc, fd = fd, fc
        c, c_next = c_next, c
        d, d_next = d_next, d

    lambdas = (left + right).div_(2)
    return lambdas.masked_fill_(constant_features, 1.0).to(dtype)


def fit_power_lambdas(x, *, search_dtype=None):
    """Fit per-column exponents on a finite or NaN-masked support table."""
    mean, var, count = finite_stats(x if search_dtype is None else x.to(search_dtype))
    return _optimize_lambdas(
        x, constant_features(var, mean, count), count=count.clamp_min(1),
        search_dtype=search_dtype,
    )


def _fit_power(x, standardize):
    x = x.masked_fill(~x.isfinite(), torch.nan)
    # The discrete search chooses a fixed exponent. Differentiate the resulting
    # transform and its support statistics, keeping search buffers out of autograd.
    lambdas = fit_power_lambdas(x.detach())
    transformed = None
    if standardize:
        if x.requires_grad and torch.is_grad_enabled():
            missing = x.isnan()
            transformed = yeo_johnson_transform(x.masked_fill(missing, 0), lambdas)
            transformed = transformed.masked_fill(missing, torch.nan)
        else:
            transformed = yeo_johnson_transform(x, lambdas)
        mean, scale = standardization(transformed)
    else:
        mean, scale = torch.zeros_like(lambdas), torch.ones_like(lambdas)
    return (lambdas, mean, scale), transformed


def fit_power(x, *, standardize=True):
    return _fit_power(x, standardize)[0]


def fit_transform_power(x):
    """Reuse the transformed support when the recipe also needs its fitted values."""
    state, transformed = _fit_power(x, True)
    return state, _scale_power(transformed, state[1], state[2])


def apply_power(x, lambdas, mean, scale):
    return _scale_power(yeo_johnson_transform(x, lambdas), mean, scale)


def _scale_power(transformed, mean, scale):
    out = scale_values(transformed, mean, scale)
    bound = torch.finfo(out.dtype).max
    return out.clamp_(-bound, bound)
