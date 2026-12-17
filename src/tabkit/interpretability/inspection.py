"""Compatibility imports for the previous interpretability API."""

from ..explain import (
    FeatureSelectionResult,
    feature_selection,
    partial_dependence_plots,
)

__all__ = ["FeatureSelectionResult", "feature_selection", "partial_dependence_plots"]
