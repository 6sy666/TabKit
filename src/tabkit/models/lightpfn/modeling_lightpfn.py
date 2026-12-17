"""LightPFN task heads using the vendored Apache-2.0 LightPFN 1.5.1 source."""

from ...nn._backends import configure_operators
from ...nn.attention import ICLRowAttention
from .._lightpfn_shared.modeling import LightPFNFamilyBackbone
from .checkpoint import weights
from .device import resolve_device
from .layers.network import LightPFN
from .configuration_lightpfn import LightPFNConfig


class LightPFNBackbone(LightPFNFamilyBackbone):
    config_class = LightPFNConfig
    # Build a missing half-precision view lazily after restore.
    restore_fp16 = False

    @staticmethod
    def build_network(config):
        values = (
            {"head": "quantiles"}
            if not config.network and config.task == "regression"
            else {}
        )
        values.update(config.network)
        network = LightPFN(weights.config(values))
        configure_operators(network, config)
        attention = ICLRowAttention.from_config(config)
        network.icl.kv_cache_dtype = attention.storage
        for block in network.icl.blocks:
            block.attn.dispatch_heads = attention.dispatch
        if (network.reg is not None) != (config.task == "regression"):
            raise ValueError("LightPFN weights and requested task disagree")
        return network

    def _build_backend(self, options):
        from .processing_lightpfn import Classifier, Regressor

        options["device"] = resolve_device(options["device"])
        limit = options.pop("estimator_batch_size", self.config.estimator_batch_size)
        if limit == "auto":
            limit = None
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("member_batch_size must be a positive integer or 'auto'")
        if self.config.task == "classification":
            return Classifier(self, options, limit)
        if limit is not None and limit < options["n_estimators"]:
            raise ValueError(
                "LightPFN regression encodes its target transforms in one member group"
            )
        backend = Regressor(model=self.network, **options)
        backend.member_policy = self.config.postprocessing
        return backend

    def _cache_state(self, state, *, stream_from_cpu):
        from .processing_lightpfn import LightPFNMemberCache

        if self.task == "classification" and state.model.backend_.coded:
            return None
        return LightPFNMemberCache(self, state, stream_from_cpu=stream_from_cpu)


class LightPFNForTabularClassification(LightPFNBackbone):
    attention_readouts = {"decoder": "network.decoder"}
    row_embedding_site = ("network.decoder", 2)
    classification_output = "logits"
    class_capacity = 10
    task = "classification"


class LightPFNForTabularRegression(LightPFNBackbone):
    row_embedding_site = ("network.reg.head", 0)
    regression_output = "quantiles"
    task = "regression"
