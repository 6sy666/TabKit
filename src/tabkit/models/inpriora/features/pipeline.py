"""Feature normalization pipelines."""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
from sklearn.preprocessing import PowerTransformer
from sklearn.utils.validation import check_is_fitted

from ....preprocessing.power import apply_power, yeo_johnson_transform
from ....preprocessing.sklearn import (
    BatchedYeoJohnson,
    StandardizedArrayView,
    CustomStandardScaler as _StandardScaler,
    OutlierRemover as _OutlierRemover,
    UniqueFeatureFilter as _UniqueFeatureFilter,
    yeo_johnson_array,
)
from .validation import check_features

_YEOJOHNSON_XTOL = 1.48e-8
_YEOJOHNSON_INV_GOLD = 0.3819660112501089


def _observed_moments(X, *, ddof: int = 0):
    X = np.asarray(X, dtype=np.float64)
    observed = ~np.isnan(X)
    counts = observed.sum(axis=0)
    values = np.where(observed, X, 0.0)
    magnitude = np.max(np.abs(values), axis=0)
    magnitude = np.where(magnitude > 0, magnitude, 1.0)
    values = values / magnitude
    means = values.sum(axis=0) / np.maximum(counts, 1)
    residual = np.where(observed, values - means, 0.0)
    scales = (
        np.sqrt((residual * residual).sum(axis=0) / np.maximum(counts - ddof, 1))
        * magnitude
    )
    scales = np.where((counts > ddof) & (scales > 0), scales, 1.0)
    return means * magnitude, scales


class UniqueFeatureFilter(_UniqueFeatureFilter):
    # Missingness is itself an input signal, even for an otherwise constant column.
    allow_nan = True


class OutlierRemover(_OutlierRemover):
    allow_nan = True

    @staticmethod
    def _moments(X):
        return _observed_moments(X, ddof=1)


class CustomStandardScaler(_StandardScaler):
    allow_nan = True

    def _moments(self, X):
        mean, scale = _observed_moments(X)
        return mean, np.maximum(scale, self.epsilon)


FEATURE_NORMALIZERS = ("none", "power")


def _yeojohnson_lambdas_block_torch(X):
    """Inpriora uses observed extrema and a relative convergence test.

    Keep the release's likelihood and tie-breaking. The sign mask, logarithms
    and full-size workspaces are invariant throughout the search.
    """
    device = X.device
    observed = ~X.isnan()
    # Keep the original column strides. They affect the reduction order in
    # the likelihood, especially for sparse columns near a flat maximum.
    X = torch.where(observed, X, 0.0)
    n = observed.sum(dim=0).to(X.dtype)
    positive = X >= 0
    magnitude_log = X.abs().log1p_()
    logpos = torch.where(positive, magnitude_log, 0.0).sum(0)
    logneg = torch.where(positive, 0.0, magnitude_log).sum(0)
    log_jacobian = logpos - logneg
    exponents = torch.empty_like(X)
    transformed = torch.empty_like(X)

    def likelihood(lmbda):
        y = yeo_johnson_transform(
            X, lmbda, magnitude_log=magnitude_log, positive=positive,
            exponents=exponents, out=transformed,
        )
        mean = y.sum(dim=0) / n
        variance = (y * y).sum(dim=0) / n - mean * mean
        log_sigma = variance.clamp_min(torch.finfo(X.dtype).tiny).log()
        llf = -(n / 2) * log_sigma + (lmbda - 1.0) * log_jacobian
        return llf.masked_fill(~llf.isfinite(), -torch.inf)

    abs_max = torch.where(
        observed,
        X.abs(),
        torch.zeros((), dtype=X.dtype, device=X.device),
    ).amax(dim=0)
    finfo = torch.finfo(X.dtype)
    log_eps = -torch.log(torch.tensor(finfo.eps, dtype=X.dtype, device=device))
    log_tiny = (
        torch.log(torch.tensor(finfo.tiny, dtype=X.dtype, device=device)) - log_eps
    ) / 2
    log_max = (
        torch.log(torch.tensor(finfo.max, dtype=X.dtype, device=device)) + log_eps
    ) / 2
    log1p_max_x = torch.log1p(abs_max)
    lower = log_tiny / log1p_max_x
    upper = log_max / log1p_max_x
    all_neg = torch.all(observed & (X < 0), dim=0)
    any_neg = torch.any(observed & (X < 0), dim=0)
    lower = torch.where(
        all_neg, 2 - upper, torch.where(any_neg, torch.maximum(2 - upper, lower), lower)
    )
    upper = torch.where(
        all_neg, 2 - lower, torch.where(any_neg, torch.minimum(2 - lower, upper), upper)
    )

    a = lower.clone()
    b = upper.clone()
    xlo = a + _YEOJOHNSON_INV_GOLD * (b - a)
    xhi = b - _YEOJOHNSON_INV_GOLD * (b - a)
    flo = likelihood(xlo)
    fhi = likelihood(xhi)
    for _ in range(200):
        if bool(torch.all(b - a <= _YEOJOHNSON_XTOL * (1.0 + a.abs() + b.abs()) / 2)):
            break
        take_right = flo <= fhi
        new_a = torch.where(take_right, xlo, a)
        new_b = torch.where(take_right, b, xhi)
        kept_x = torch.where(take_right, xhi, xlo)
        kept_f = torch.where(take_right, fhi, flo)
        span = new_b - new_a
        candidate = torch.where(
            take_right,
            new_b - _YEOJOHNSON_INV_GOLD * span,
            new_a + _YEOJOHNSON_INV_GOLD * span,
        )
        f_candidate = likelihood(candidate)
        xlo = torch.where(take_right, kept_x, candidate)
        flo = torch.where(take_right, kept_f, f_candidate)
        xhi = torch.where(take_right, candidate, kept_x)
        fhi = torch.where(take_right, f_candidate, kept_f)
        a, b = new_a, new_b
    return torch.where(flo > fhi, xlo, xhi)


class FeaturePipeline(StandardizedArrayView):
    """Scale, normalize, and clip a feature matrix."""

    allow_nan = True
    scaler_class = CustomStandardScaler

    def __init__(
        self,
        normalization_method: str = "none",
        outlier_threshold: float = 4.0,
        random_state: Optional[int] = 0,
        yeojohnson_device: Optional[str] = None,
    ) -> None:
        self.normalization_method = normalization_method
        self.outlier_threshold = outlier_threshold
        self.random_state = random_state
        self.yeojohnson_device = yeojohnson_device

    def _fit_scaled(self, X_scaled, dtype):
        self.output_dtype_ = dtype if np.issubdtype(dtype, np.floating) else np.dtype(np.float64)
        if self.normalization_method not in FEATURE_NORMALIZERS:
            raise ValueError(
                f"Unsupported normalization method {self.normalization_method!r}."
            )

        self._torch_power_mask = np.zeros(self.n_features_in_, dtype=bool)
        self.normalization_lower_ = np.full(self.n_features_in_, self.standard_scaler_.clip_min, dtype=float)
        self.normalization_upper_ = np.full(self.n_features_in_, self.standard_scaler_.clip_max, dtype=float)
        self._torch_lambdas = np.full(self.n_features_in_, np.nan)
        self._torch_power_mean = np.zeros(self.n_features_in_)
        self._torch_power_scale = np.ones(self.n_features_in_)
        if self.normalization_method == "power":
            # Ignore NaNs and leave columns with fewer than two distinct observations alone.
            active = np.fmin.reduce(X_scaled, axis=0) < np.fmax.reduce(X_scaled, axis=0)
            self._torch_power_mask = active
            if active.any():
                X_scaled = self._fit_power(X_scaled, active)

        self.outlier_remover_ = OutlierRemover(threshold=self.outlier_threshold)
        self.X_transformed_ = self.outlier_remover_.fit_transform(X_scaled).astype(
            self.output_dtype_, copy=False
        )

    def _fit_power(self, X, active):
        values = X if active.all() else X[:, active]
        fitted = None
        if self.yeojohnson_device:
            try:
                batched = BatchedYeoJohnson(self.yeojohnson_device)
                # Keep the release's column groups and convergence criterion.
                # Only nonconstant columns take part in the final scaling.
                powers = batched.fit_lambdas(
                    X, solver=_yeojohnson_lambdas_block_torch, block_cells=24_000_000
                )
                normalized = batched.fit_transform(values, lambdas=powers[active])
                fitted = batched.lambdas_, batched.scaler_
            except (RuntimeError, TypeError, ValueError):
                # Preserve the CPU fallback for unsupported devices.
                pass
        if fitted is None:
            processor = PowerTransformer(method="yeo-johnson", standardize=True)
            normalized = processor.fit_transform(values)
            fitted = processor.lambdas_, processor._scaler

        powers, scaler = fitted
        self._torch_lambdas[active] = powers
        self._torch_power_mean[active] = scaler.mean_
        self._torch_power_scale[active] = scaler.scale_
        # The release fits before limiting the range for safe extrapolation.
        limit = np.log(np.finfo(np.float64).max) / 4
        lower = -np.expm1(np.minimum(
            np.log1p(-self.standard_scaler_.clip_min), limit / np.maximum(2 - powers, 1)
        ))
        upper = np.expm1(np.minimum(
            np.log1p(self.standard_scaler_.clip_max), limit / np.maximum(powers, 1)
        ))
        self.normalization_lower_[active] = lower
        self.normalization_upper_[active] = upper
        if np.any((values < lower) | (values > upper)):
            normalized = self._apply_power(np.clip(values, lower, upper))
        if active.all():
            return normalized
        result = X.copy(order="K")
        result[:, active] = normalized
        return result

    def _apply_power(self, values):
        active = self._torch_power_mask
        out = yeo_johnson_array(values, self._torch_lambdas[active])
        out -= self._torch_power_mean[active]
        out /= self._torch_power_scale[active]
        return out

    def _normalize(self, X):
        active = self._torch_power_mask
        if active.any():
            values = np.clip(
                X[:, active], self.normalization_lower_[active], self.normalization_upper_[active]
            )
            X[:, active] = self._apply_power(values)
        return X

    def _use_torch_transform(self) -> bool:
        if self.yeojohnson_device is None or not torch.cuda.is_available():
            return False
        if os.environ.get("INPRIORA_TORCH_PREPROCESS", "1").lower() in (
            "0",
            "false",
            "no",
            "off",
        ):
            return False
        return torch.device(self.yeojohnson_device).type == "cuda"

    def transform_tensor(self, value):
        """Replay fitted statistics and retain missing cells as input signals."""
        value = value.double()
        missing = value.isnan()
        if value.requires_grad:
            value = value.masked_fill(missing, 0)
        stats = [
            self.standard_scaler_.mean_, self.standard_scaler_.scale_,
            self.outlier_remover_.lower_bounds_, self.outlier_remover_.upper_bounds_,
        ]
        power = self._torch_power_mask.any()
        if power:
            stats.extend((
                self.normalization_lower_, self.normalization_upper_, self._torch_lambdas,
                self._torch_power_mean, self._torch_power_scale,
            ))
        # One small host-to-device transfer, scoped to this request.
        mean, scale, out_lower, out_upper, *params = torch.as_tensor(
            np.stack(stats), device=value.device
        ).unbind()
        transformed = ((value - mean) / scale).clamp_(
            self.standard_scaler_.clip_min, self.standard_scaler_.clip_max
        )
        if power:
            lower, upper, lambdas, power_mean, power_scale = params
            transformed = transformed.clamp_(lower, upper)
            normalized = apply_power(transformed, lambdas.nan_to_num(nan=1), power_mean, power_scale)
            transformed = torch.where(lambdas.isnan(), transformed, normalized)

        transformed = torch.maximum(
            -torch.log1p(transformed.abs()) + out_lower,
            transformed,
        )
        transformed = torch.minimum(
            torch.log1p(transformed.abs()) + out_upper,
            transformed,
        )
        return transformed.masked_fill(missing, torch.nan) if value.requires_grad else transformed

    def transform(self, X):
        check_is_fitted(self, "X_transformed_")
        X = check_features(X)
        if self._use_torch_transform():
            values = torch.as_tensor(X, device=self.yeojohnson_device)
            return self.transform_tensor(values).cpu().numpy().astype(self.output_dtype_, copy=False)
        X = self.standard_scaler_.transform(X)
        X = self._normalize(X)
        X = self.outlier_remover_.transform(X)
        return X.astype(self.output_dtype_, copy=False)
