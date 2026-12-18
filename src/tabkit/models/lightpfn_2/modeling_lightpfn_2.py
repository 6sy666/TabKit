"""Task heads for the LightPFN 2 hub-and-spoke release."""

from ...nn.attention import ICLRowAttention
from .._lightpfn_shared.classification import configure_class_pooling
from .._lightpfn_shared.modeling import LightPFNFamilyBackbone
from .checkpoint import weights
from .layers.network import LightPFN
from .configuration_lightpfn_2 import NETWORK_DEFAULTS, LightPFN2Config


class LightPFN2Backbone(LightPFNFamilyBackbone):
    config_class = LightPFN2Config

    @staticmethod
    def build_network(config):
        values = NETWORK_DEFAULTS.copy()
        values.update(config.network)
        values.setdefault(
            "head", "quantiles" if config.task == "regression" else "classification"
        )
        if (values["head"] == "classification") != (config.task == "classification"):
            raise ValueError("LightPFN-2 checkpoint and requested task disagree")
        model = LightPFN(weights.config(values))
        model.fused_backend = config.fused_backend
        policy = ICLRowAttention.from_config(config)
        if policy.dispatch is not None:
            if model.icl.mode not in ("hybrid_ha", "dense", "anchor"):
                raise ValueError("LightPFN-2 attention selection requires softmax ICL blocks")
            model.icl.row_attention = policy
        return model

    def _build_backend(self, options):
        from .processing_lightpfn_2 import Classifier, Regressor

        options.setdefault("n_threads", None)
        cls = Classifier if self.config.task == "classification" else Regressor
        backend = cls(model=self.network, **options)
        if self.task == "classification":
            configure_class_pooling(backend, self.config.postprocessing)
        else:
            backend.member_policy = self.config.postprocessing
        backend.member_batch_limit = self.config.estimator_batch_size
        return backend

    def _cache_state(self, state, *, stream_from_cpu):
        from .processing_lightpfn_2 import FittedGroups

        return FittedGroups(state, stream_from_cpu=stream_from_cpu)


class LightPFN2ForTabClassification(LightPFN2Backbone):
    attention_readouts = {"decoder": "network.decoder"}
    row_embedding_site = ("network.decoder", 2)
    classification_output = "logits"
    class_capacity = 10
    task = "classification"


class LightPFN2ForTabRegression(LightPFN2Backbone):
    row_embedding_site = ("network.reg.head", 0)
    regression_output = "quantiles"
    task = "regression"
