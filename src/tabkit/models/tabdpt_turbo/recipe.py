"""Published table recipe for TabDPT 1.2."""

from .._tabdpt_shared.ensemble import StackedTabDPTRecipe
from .ensemble.classification import TabDPTClassifier
from .ensemble.regression import TabDPTRegressor


def make_recipe(config, network, **options):
    estimator = TabDPTClassifier if config.task == "classification" else TabDPTRegressor
    return StackedTabDPTRecipe(estimator, config, network, **options)
