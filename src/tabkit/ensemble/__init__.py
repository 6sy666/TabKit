"""Combine fitted tabular estimators across model families."""

from .adaptive import AdaptivePrediction
from .disagreement import ClassificationDisagreement, RegressionDisagreement
from .enhancement import ConfidenceReuse, EnhancedClassifier, match_class_prior
from .fitted import FittedClassifierEnsemble, FittedRegressorEnsemble
from .mixture import mix_distributions
from .weights import EnsembleWeights, learn_ensemble_weights

__all__ = [
    "AdaptivePrediction",
    "ClassificationDisagreement",
    "ConfidenceReuse",
    "EnhancedClassifier",
    "EnsembleWeights",
    "FittedClassifierEnsemble",
    "FittedRegressorEnsemble",
    "RegressionDisagreement",
    "learn_ensemble_weights",
    "match_class_prior",
    "mix_distributions",
]
