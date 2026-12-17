"""Compatibility imports for the previous interpretability API."""

from ..explain import (
    get_shapiq_explainer,
    shapiq_to_shap_explanation,
)

__all__ = ["get_shapiq_explainer", "shapiq_to_shap_explanation"]
