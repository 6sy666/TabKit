"""Combine fitted tabular estimators across model families."""

from .adaptive import AdaptivePrediction
from .disagreement import ClassificationDisagreement, RegressionDisagreement
from .fitted import FittedClassifierEnsemble, FittedRegressorEnsemble
from .mixture import mix_distributions
from .weights import EnsembleWeights, learn_ensemble_weights

__all__ = [
    "AdaptivePrediction",
    "ClassificationDisagreement",
    "EnsembleWeights",
    "FittedClassifierEnsemble",
    "FittedRegressorEnsemble",
    "RegressionDisagreement",
    "learn_ensemble_weights",
    "mix_distributions",
]
