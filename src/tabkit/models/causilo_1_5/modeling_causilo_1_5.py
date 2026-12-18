"""Causilo 1.5 interleaved column/row network and ECDF-conditioned prediction."""

from contextlib import nullcontext

from ...modeling_outputs import FeatureSite
from ...modeling_utils import _track_input_grad
from ...nn._backends import fused_kernels
from .._causilo.modeling import CausiloTaskHead
from .configuration_causilo_1_5 import Causilo15Config
from .execution.precision import supports_bf16
from .execution.runner import ModelRunner
from .nn.layers.feedforward import FeedForward
from .nn.model import Model
from .nn.model_config import ModelConfig
from .processing_causilo_1_5 import Causilo15Context


def _refresh_projections(head, incompatible_keys=None):
    """Rebuild derived buffers after moving or replacing the network weights."""
    bf16 = supports_bf16(head.device)
    for layer in head.network.modules():
        if isinstance(layer, FeedForward):
            if not bf16:
                layer._output_weight_bf16 = layer._output_bias_bf16 = None
            elif not layer.has_current_bf16_output():
                layer.prepare_bf16_output()


class Causilo15Backbone(CausiloTaskHead):
    row_embedding_site = ("network.prediction.head", 0)
    feature_embedding_site = FeatureSite("network.columns.layers.-1", columns_first=True)
    icl_layer_path = "network.prediction.layers"
    classification_output = "logits"
    class_capacity = 10
    regression_output = "quantiles"
    version = "1.5"
    config_class = Causilo15Config
    table_type = Causilo15Context

    def __init__(self, config):
        super().__init__(config)
        classes = 10 if config.task == "classification" else 0
        dimensions = ModelConfig(**(config.network or {"max_classes": classes}))
        if dimensions.max_classes != classes:
            raise ValueError(
                "Causilo 1.5 task is inconsistent with its prediction head"
            )
        self.network = Model(dimensions)
        self._configure_prediction_attention()
        self.register_load_state_dict_post_hook(_refresh_projections)

    def _apply(self, fn, recurse=True):
        model = super()._apply(fn, recurse)
        _refresh_projections(self)
        return model

    def train(self, mode=True):
        if self.training and not mode:
            _refresh_projections(self)
        return super().train(mode)

    def forward(self, x, y_context):
        # Direct PyTorch calls can bypass forward_tables.
        with fused_kernels(self.config.fused_backend), _track_input_grad() if self.training else nullcontext():
            return ModelRunner(self.network, self.device).predict(
                x.float(), y_context.float(), num_classes=self.network.config.max_classes
            )


class Causilo15ForTabClassification(Causilo15Backbone):
    task = "classification"


class Causilo15ForTabRegression(Causilo15Backbone):
    task = "regression"
