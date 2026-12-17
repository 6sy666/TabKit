"""Published table recipe for TabDPT 1.3."""

from .._tabdpt_shared.ensemble import StackedTabDPTRecipe
from .ensemble.classification import TabDPTClassifier
from .ensemble.regression import TabDPTRegressor
from .processing_tabdpt_v1_3 import distribution_statistics


class DistributionRecipe(StackedTabDPTRecipe):
    def predict_distribution(self, frame, levels):
        full = self.estimator.predict(self.encode(frame), output_type="full", **self.predict_options)
        return distribution_statistics(full, levels)


def make_recipe(config, network, **options):
    if config.task == "classification":
        return StackedTabDPTRecipe(TabDPTClassifier, config, network, **options)
    return DistributionRecipe(TabDPTRegressor, config, network, **options)
