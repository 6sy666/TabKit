# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Context-fitted numerical transforms. Leading dimensions are independent tables."""

import math

import torch

DEFAULT_NUMERICAL_TRANSFORMS = ("identity", "power", "robust", "rank_gaussian")
_RANK_BATCH_CELLS = 1 << 20


def finite_stats(x, *, dim=-2, correction=0, keepdim=True):
    finite = x.isfinite()
    count = finite.sum(dim, keepdim=True)
    observed = x.masked_fill(~finite, torch.nan)
    mean = observed.nansum(dim, keepdim=True) / count.clamp_min(1)
    centered = observed - mean
    if torch.is_grad_enabled() and x.requires_grad:
        # A zero upstream gradient still multiplies NaN in the square's backward pass.
        centered = centered.masked_fill(~finite, 0)
    var = centered.square().nansum(dim, keepdim=True) / (
        count - correction
    ).clamp_min(1)
    if keepdim:
        return mean, var, count
    return mean.squeeze(dim), var.squeeze(dim), count.squeeze(dim)


def constant_features(var, mean, count):
    eps = torch.finfo(var.dtype).eps
    return var <= count * eps * var + (count * mean * eps) ** 2


def std_from_variance(var):
    """Use a zero subgradient for a constant or entirely missing column."""
    if torch.is_grad_enabled() and var.requires_grad:
        zero = var == 0
        return var.masked_fill(zero, 1).sqrt().masked_fill(zero, 0)
    return var.sqrt()


def scale_values(x, center, scale):
    """Keep missing cells out of the backward pass through a fitted denominator."""
    if torch.is_grad_enabled() and x.requires_grad:
        missing = x.isnan() | scale.isnan()
        values = (x - center).masked_fill(missing, 0) / scale.masked_fill(scale.isnan(), 1)
        return values.masked_fill(missing, torch.nan)
    return (x - center) / scale


def standardization(x, *, eps=0.0, dim=-2, keepdim=True):
    mean, var, count = finite_stats(x, dim=dim, keepdim=keepdim)
    scale = std_from_variance(var)
    if eps:
        return mean, scale + eps
    return mean, scale.masked_fill(constant_features(var, mean, count), 1)


def robust_scaling(x, quantile_range=(25.0, 75.0)):
    """Median and interquantile range, ignoring missing or infinite context values."""
    dtype = torch.promote_types(x.dtype, torch.float32)
    observed = x.to(dtype).masked_fill(~x.isfinite(), torch.nan)
    low, high = quantile_range
    q = observed.new_tensor([low / 100, 0.5, high / 100])
    lower, median, upper = torch.nanquantile(observed, q, dim=-2, keepdim=True)
    return median.to(x.dtype), torch.where(lower == upper, 1, upper - lower).to(x.dtype)


def soft_clip(x, bound):
    if torch.is_grad_enabled() and x.requires_grad:
        # The signed expression also has the correct unit derivative at zero.
        finite = x.isfinite()
        value = x.masked_fill(~finite, 0)
        clipped = value / (1 + (value / bound).square()).sqrt()
        return torch.where(finite, clipped, x.clamp(-bound, bound))
    unit = x.div(bound).abs()
    root = unit.square().add_(1).sqrt_()
    magnitude = (unit / root).masked_fill_(~root.isfinite(), 1.0)
    return torch.where(x.isnan(), x, magnitude.mul_(bound).mul_(x.sign()))


def normal_quantile(p):
    if p.device.type == "mps":
        return (2 * p - 1).erfinv() * math.sqrt(2.0)
    return torch.special.ndtri(p)


def rank_gaussian_knots(columns, max_knots):
    """Fit empirical mid-rank grids to [..., rows], padding each with its final knot."""
    if max_knots is not None and max_knots < 2:
        raise ValueError("max_knots must be at least 2")
    rows = columns.size(-1)
    finite = columns.isfinite()
    count = finite.sum(-1, keepdim=True)
    values = columns.masked_fill(~finite, torch.inf).sort(-1).values.contiguous()
    left = torch.searchsorted(values, values)
    right = torch.searchsorted(values, values, right=True)
    probabilities = (left + right).to(values.dtype) / (2 * count.clamp_min(1))
    probabilities.clamp_(max=1 - torch.finfo(values.dtype).eps)
    last = (count - 1).clamp_min(0)
    indices = torch.arange(rows, device=columns.device)
    if max_knots is None or rows <= max_knots:
        positions = indices.minimum(last)
    else:
        distinct = (left == indices).cumsum(-1) - 1
        num_distinct = distinct.gather(-1, last) + 1
        steps = torch.arange(max_knots, device=columns.device)
        firsts = torch.searchsorted(
            distinct, steps.minimum(num_distinct - 1).contiguous()
        )
        lower = normal_quantile(probabilities[..., :1])
        upper = normal_quantile(probabilities.gather(-1, last))
        target = torch.special.ndtr(
            lower.lerp(upper, steps.to(values.dtype) / (max_knots - 1))
        )
        above = torch.searchsorted(probabilities, target).minimum(last)
        below = (above - 1).clamp_min(0)
        closer = (
            target - probabilities.gather(-1, below)
            < probabilities.gather(-1, above) - target
        )
        spaced = torch.where(closer, below, above)
        spaced[..., :1] = 0
        spaced[..., -1:] = last
        positions = torch.where(num_distinct <= max_knots, firsts, spaced)
    return (
        values.gather(-1, positions).masked_fill_(count == 0, torch.nan),
        probabilities.gather(-1, positions).masked_fill_(count == 0, torch.nan),
    )


def rank_probabilities(x, values, probabilities, *, right_ties=False):
    """Interpolate ranks, optionally using the last tied minimum as in np.interp."""
    if values.size(-1) == 0:
        return torch.full_like(x, torch.nan)
    above = torch.searchsorted(values, x.contiguous(), right=True).clamp_max(
        values.size(-1) - 1
    )
    below = (above - 1).clamp_min(0)
    x0, x1 = values.gather(-1, below), values.gather(-1, above)
    p0, p1 = probabilities.gather(-1, below), probabilities.gather(-1, above)
    delta = x1 - x0
    # Duplicate knots have zero slope. Mask before division to avoid 0/0
    # contaminating the gradient of a discarded interpolation branch.
    if x.requires_grad:
        delta = delta.masked_fill(x1 == x0, 1)
    weight = torch.where(x1 != x0, (x - x0) / delta, 0).clamp_(0, 1)
    p = torch.lerp(p0, p1, weight)
    below = x < values[..., :1] if right_ties else x <= values[..., :1]
    p = torch.where(below, probabilities[..., :1], p)
    return torch.where(x >= values[..., -1:], probabilities[..., -1:], p)


def rank_gaussian(x, values, probabilities):
    normal = normal_quantile(rank_probabilities(x, values, probabilities))
    if normal.requires_grad:  # ndtri backward uses its output.
        return normal.masked_fill(x.isnan(), torch.nan)
    return normal.masked_fill_(x.isnan(), torch.nan)


def fit_rank_gaussian(x, max_knots, *, column_batch_size=None):
    """Fit columns together, keeping each column's own empirical distribution."""
    dtype = torch.promote_types(x.dtype, torch.float32)
    # Each cell needs several sorting, search and interpolation temporaries.
    # Bound intermediate tensors even for a wide table on CPU.
    if column_batch_size is None:
        column_batch_size = max(1, _RANK_BATCH_CELLS // max(x[..., :1].numel(), 1))
    if x.size(-1) <= column_batch_size:
        return rank_gaussian_knots(x.to(dtype).mT, max_knots)
    grids = (
        rank_gaussian_knots(chunk.to(dtype).mT, max_knots)
        for chunk in x.split(column_batch_size, -1)
    )
    values, probabilities = zip(*grids, strict=True)
    return torch.cat(values, -2), torch.cat(probabilities, -2)


def apply_rank_gaussian(x, values, probabilities, *, row_batch_size=None):
    """Interpolate all columns of each query batch against the fitted grids."""
    if row_batch_size is None:
        row_batch_size = max(1, _RANK_BATCH_CELLS // max(x[..., :1, :].numel(), 1))
    if x.size(-2) == 0:
        return x.clone()
    out = torch.empty_like(x)
    for start in range(0, x.size(-2), row_batch_size):
        batch = slice(start, start + row_batch_size)
        columns = x[..., batch, :].mT.to(values.dtype)
        out[..., batch, :] = rank_gaussian(columns, values, probabilities).mT
    return out


def fit_column_transform(x, method):
    """Fit one transform, with no implicit clipping, imputation or extra scaling."""
    if method == "standardize":
        return standardization(x)
    if method == "robust":
        return robust_scaling(x)
    if method == "rank_gaussian":
        return fit_rank_gaussian(x, max_knots=8192)
    if method == "power":
        from .power import fit_power

        return fit_power(x)
    raise ValueError(f"Unknown column transform {method!r}")


def transform_columns(x, method, state):
    """Apply fitted statistics to a numerical block on its current device."""
    params = tuple(v.to(x.device) for v in state)
    original = x
    if x.requires_grad and torch.is_grad_enabled():
        x = x.masked_fill(~x.isfinite(), 0)
    if method == "rank_gaussian":
        z = apply_rank_gaussian(x, *params)
    elif method == "power":
        from .power import apply_power

        z = apply_power(x, *params)
    else:
        center, scale = params
        z = (x - center) / scale
    return torch.where(original.isfinite(), z, original)


def sigma_bounds(x, threshold):
    """Refit the clipping interval on observations inside the first interval."""
    mean, var, _ = finite_stats(x, correction=1)
    radius = threshold * std_from_variance(var).clamp_min(1e-6)
    outside = (x < mean - radius) | (x > mean + radius)
    trimmed_mean, trimmed_var, kept = finite_stats(
        x.masked_fill(outside, torch.nan), correction=1
    )
    center = torch.where(kept > 0, trimmed_mean, mean)
    radius = torch.where(
        kept > 0, threshold * std_from_variance(trimmed_var).clamp_min(1e-6), radius
    )
    return center - radius, center + radius


def sigma_clip(x, lower, upper, *, out=None):
    log_abs = x.abs().log1p_()
    if out is None:
        return x.clamp(lower - log_abs, upper + log_abs)
    # A chunked inference caller supplies its destination to bound temporary memory.
    log_abs = log_abs.to(out.dtype)
    torch.sub(lower, log_abs, out=out)
    torch.maximum(out, x, out=out)
    return torch.minimum(out, log_abs.add_(upper), out=out)
