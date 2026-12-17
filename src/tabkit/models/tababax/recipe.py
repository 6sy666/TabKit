"""Bind the released TabAbax table recipe to the native model's weights."""

from ...task import RegressionPrediction
from .ensemble import TabAbaxClassifier, TabAbaxRegressor


class _LocalWeights:
    def _load_model(self):
        self.model_path_ = None
        self.model_ = self.network
        self.model_config_ = self.network_config

    def move_with_owner(self, device):
        self.device = str(device)
        self.device_ = device
        self._build_inference_config()
        self._move_cache_to_device()


class Classifier(_LocalWeights, TabAbaxClassifier):
    pass


class Regressor(_LocalWeights, TabAbaxRegressor):
    def predict_distribution(self, frame, levels):
        result = self.predict(
            frame, output_type=["mean", "quantiles"], alphas=list(levels)
        )
        return RegressionPrediction(result["mean"], result["quantiles"], levels)
