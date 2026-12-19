"""Inspect predictions and select features without loading plotting dependencies."""

from .context import context_influence
from .decoder import class_vote, get_decoder_readout, plot_decoder_readout
from .inspection import grouped_permutation_importance
from .partial_dependence import partial_dependence_plots
from .selection import FeatureSelectionResult, feature_selection
from .shapley import get_shapiq_explainer, shapiq_to_shap_explanation

__all__ = [
    "FeatureSelectionResult",
    "class_vote",
    "context_influence",
    "feature_selection",
    "get_decoder_readout",
    "get_shapiq_explainer",
    "grouped_permutation_importance",
    "partial_dependence_plots",
    "plot_decoder_readout",
    "shapiq_to_shap_explanation",
]
