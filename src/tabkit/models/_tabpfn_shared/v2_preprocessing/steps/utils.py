# Adapted from Prior Labs TabPFN e1a3550 for TabKit.
#  Copyright (c) Prior Labs GmbH 2026.

"""Utility functions for preprocessing steps."""

from __future__ import annotations

from sklearn.base import TransformerMixin
from sklearn.preprocessing import FunctionTransformer

# Preserve the module paths used by fitted pipelines saved before extraction.
from ...scaling import (
    _NoInverseImputer as _NoInverseImputer,
    _identity as _identity,
    _replace_inf_with_nan as _replace_inf_with_nan,
    make_scaler_safe as make_scaler_safe,
    wrap_with_safe_standard_scaler as wrap_with_safe_standard_scaler,
)


def is_identity_transformer(transformer: str | TransformerMixin) -> bool:
    """Only skip a plain passthrough. Validation or a subclass may change the input."""
    if isinstance(transformer, str):
        return transformer == "passthrough"
    return (
        type(transformer) is FunctionTransformer
        and transformer.func is None
        and not transformer.validate
    )
