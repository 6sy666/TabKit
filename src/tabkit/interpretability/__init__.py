"""Compatibility imports for the previous interpretability API."""

from ..explain import (
    FeatureSelectionResult,
    class_vote,
    feature_selection,
    get_decoder_readout,
    get_shapiq_explainer,
    partial_dependence_plots,
    plot_decoder_readout,
    shapiq_to_shap_explanation,
)

__all__ = [
    "FeatureSelectionResult",
    "class_vote",
    "feature_selection",
    "get_decoder_readout",
    "get_shapiq_explainer",
    "partial_dependence_plots",
    "plot_decoder_readout",
    "shapiq_to_shap_explanation",
]
