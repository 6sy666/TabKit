# Copyright (c) Prior Labs GmbH 2026. See LICENSE and NOTICE.
# Shared by the TabPFN feature and target pipelines, adapted from e1a3550 and 977c5c6b.
"""Safe scaling and Yeo-Johnson transforms for TabPFN."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import optimize
from sklearn.base import TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PowerTransformer, StandardScaler
from typing_extensions import override


# Yeo-Johnson overflow handling adapted from https://github.com/scipy/scipy/pull/18852
# via TabPFN. See LICENSE-scipy.txt for the BSD 3-Clause terms.
def _yeojohnson_transform(x: np.ndarray, lmbda: float) -> np.ndarray:
    """Returns `x` transformed by the Yeo-Johnson power transform with given
    parameter `lmbda`.
    """
    dtype = x.dtype if np.issubdtype(x.dtype, np.floating) else np.float64
    out = np.zeros_like(x, dtype=dtype)
    pos = x >= 0  # binary mask

    # when x >= 0
    if abs(lmbda) < np.spacing(1.0):
        out[pos] = np.log1p(x[pos])
    else:  # lmbda != 0
        # more stable version of: ((x + 1) ** lmbda - 1) / lmbda
        out[pos] = np.expm1(lmbda * np.log1p(x[pos])) / lmbda

    # when x < 0
    if abs(lmbda - 2) > np.spacing(1.0):
        out[~pos] = -np.expm1((2 - lmbda) * np.log1p(-x[~pos])) / (2 - lmbda)
    else:  # lmbda == 2
        out[~pos] = -np.log1p(-x[~pos])

    return out


def _yeojohnson_llf(lmb: float, data: np.ndarray) -> np.ndarray:
    r"""The yeojohnson log-likelihood function."""
    data = np.asarray(data)
    n_samples = data.shape[0]

    if n_samples == 0:
        return np.nan  # type: ignore

    trans = _yeojohnson_transform(data, lmb)
    trans_var = trans.var(axis=0)
    loglike = np.empty_like(trans_var)

    # Avoid RuntimeWarning raised by np.log when the variance is too low
    tiny_variance = trans_var < np.finfo(trans_var.dtype).tiny
    loglike[tiny_variance] = np.inf

    loglike[~tiny_variance] = -n_samples / 2 * np.log(trans_var[~tiny_variance])
    loglike[~tiny_variance] += (lmb - 1) * (np.sign(data) * np.log1p(np.abs(data))).sum(
        axis=0
    )
    return loglike


def _yeojohnson_normmax(
    x: np.ndarray,
    *,
    log_likelihood: Callable[[float, np.ndarray], np.ndarray] = _yeojohnson_llf,
) -> float:
    """Find the bounded maximum likelihood estimate of the power parameter."""

    def _neg_llf(lmbda: float, data: np.ndarray) -> np.ndarray:
        llf = log_likelihood(lmbda, data)
        # reject likelihoods that are inf which are likely due to small
        # variance in the transformed space
        llf[np.isinf(llf)] = -np.inf
        return -llf

    with np.errstate(invalid="ignore"):
        if not np.all(np.isfinite(x)):
            raise ValueError("Yeo-Johnson input must be finite.")
        if np.all(x == 0):
            return 1.0
        x = np.asarray(x)
        dtype = x.dtype if np.issubdtype(x.dtype, np.floating) else np.float64
        # Allow values up to 20 times the maximum observed value to be safely
        # transformed without over- or underflow.
        log1p_max_x = np.log1p(20 * np.max(np.abs(x)))
        # Use half of floating point's exponent range to allow safe computation
        # of the variance of the transformed data.
        log_eps = np.log(np.finfo(dtype).eps)
        log_tiny_float = (np.log(np.finfo(dtype).tiny) - log_eps) / 2
        log_max_float = (np.log(np.finfo(dtype).max) + log_eps) / 2
        # Compute the bounds by approximating the inverse of the Yeo-Johnson
        # transform on the smallest and largest floating point exponents, given
        # the largest data we expect to observe. See [1] for further details.
        # [1] https://github.com/scipy/scipy/pull/18852#issuecomment-1630286174
        lb = log_tiny_float / log1p_max_x
        ub = log_max_float / log1p_max_x
        # Convert the bounds if all or some of the data is negative.
        if np.all(x < 0):
            lb, ub = 2 - ub, 2 - lb
        elif np.any(x < 0):
            lb, ub = max(2 - ub, lb), min(2 - lb, ub)
        # Match `optimize.brent`'s tolerance.
        tol_brent = 1.48e-08
        return optimize.fminbound(_neg_llf, lb, ub, args=(x,), xtol=tol_brent)  # type: ignore


def _yeojohnson_inverse_transform(x: np.ndarray, lmbda: float) -> np.ndarray:
    """Return inverse-transformed input x following Yeo-Johnson inverse
    transform with parameter lambda.
    """
    dtype = x.dtype if np.issubdtype(x.dtype, np.floating) else np.float64
    x_inv = np.zeros_like(x, dtype=dtype)
    pos = x >= 0

    # Clip expm1 arguments to prevent overflow in the output dtype.
    # Leave a small margin below log(max): expm1's float64 round-trip on the
    # clipped value can land a few ULPs over dtype's max, which then overflows
    # when cast back into x_inv (dtype). Nudge the bound down to absorb that.
    log_max = np.log(np.finfo(dtype).max)
    max_arg = log_max - 4 * np.spacing(log_max)

    # when x >= 0
    if abs(lmbda) < np.spacing(1.0):
        x_inv[pos] = np.expm1(np.clip(x[pos], -max_arg, max_arg))
    else:  # lmbda != 0
        # more stable version of: (x * lmbda + 1) ** (1 / lmbda) - 1
        x_inv[pos] = np.expm1(
            np.clip(np.log1p(x[pos] * lmbda) / lmbda, -max_arg, max_arg)
        )

    # when x < 0
    if abs(lmbda - 2) > np.spacing(1.0):
        # more stable version of: 1 - (-(2 - lmbda) * x + 1) ** (1 / (2 - lmbda))
        x_inv[~pos] = -np.expm1(
            np.clip(np.log1p(-(2 - lmbda) * x[~pos]) / (2 - lmbda), -max_arg, max_arg)
        )
    else:  # lmbda == 2
        x_inv[~pos] = -np.expm1(np.clip(-x[~pos], -max_arg, max_arg))

    return x_inv


def _is_constant_feature(var: float, mean: float, n_samples: int) -> bool:
    """Near-zero variance test of sklearn's ``_is_constant_feature``."""
    eps = np.finfo(np.float64).eps
    return var <= n_samples * eps * var + (n_samples * mean * eps) ** 2


class SafePowerTransformer(PowerTransformer):
    """Use the same bounded power search for feature and target columns."""

    @override
    def _yeo_johnson_optimize(self, x: np.ndarray) -> float:
        observed = x[~np.isnan(x)]
        if not observed.size:
            return np.nan
        # On constant columns the search would optimize rounding noise.
        if _is_constant_feature(observed.var(), observed.mean(), observed.size):
            return 1.0
        return _yeojohnson_normmax(observed)

    @override
    def _yeo_johnson_transform(self, x: np.ndarray, lmbda: float) -> np.ndarray:
        return _yeojohnson_transform(x, lmbda)

    @override
    def _yeo_johnson_inverse_transform(self, x: np.ndarray, lmbda: float) -> np.ndarray:
        return _yeojohnson_inverse_transform(x, lmbda)


def make_scaler_safe(name: str, scaler: TransformerMixin) -> Pipeline:
    """Replace infinities and impute missing values before and after scaling."""
    return Pipeline(
        [*_make_finite_steps("pre"), (name, scaler), *_make_finite_steps("post")]
    )


def wrap_with_safe_standard_scaler(transformer: TransformerMixin) -> Pipeline:
    """Standardize transformed columns while retaining the fitted pipeline layout."""
    return Pipeline(
        [
            ("input_transformer", transformer),
            ("standard", make_scaler_safe("standard", StandardScaler())),
        ]
    )


class _NoInverseImputer(SimpleImputer):
    """SimpleImputer that returns input unchanged on `inverse_transform`."""

    @override
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        return X


def _identity(x: np.ndarray) -> np.ndarray:
    """Return input unchanged. Used as a no-op inverse for FunctionTransformer."""
    return x


def _replace_inf_with_nan(x: np.ndarray) -> np.ndarray:
    """Replace +inf and -inf with NaN, leaving existing NaN values unchanged."""
    return np.nan_to_num(x, nan=np.nan, neginf=np.nan, posinf=np.nan)


def _make_finite_steps(suffix: str) -> list[tuple[str, TransformerMixin]]:
    return [
        (
            f"inf_to_nan_{suffix}",
            FunctionTransformer(
                func=_replace_inf_with_nan,
                inverse_func=_identity,
                check_inverse=False,
            ),
        ),
        (
            f"nan_impute_{suffix}",
            _NoInverseImputer(
                missing_values=np.nan,
                strategy="mean",
                # keep empty features so inverse_transform dimensions are consistent
                keep_empty_features=True,
            ),
        ),
    ]
