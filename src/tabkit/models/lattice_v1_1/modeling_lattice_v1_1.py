"""Lattice 1.1 uses the interleaved encoder with typed cells and gated depth mixing."""

import torch

from ...context import PreparedContext
from ...modeling_utils import OptionalCacheMixin
from ...nn._backends import with_fused_kernels
from ...nn.embeddings import mixed_radix_digits
from ...nn.readout import dense_class_probabilities
from ..kumo.modeling_kumo import InterleavedHeadMixin, KumoModel, KumoNetwork
from .configuration_lattice_v1_1 import Lattice11Config
from .layers import LatticeICL, LatticeRows


class Lattice11Network(KumoNetwork):
    row_encoder_class = LatticeRows
    icl_predictor_class = LatticeICL
    fused_backend = "torch"

    @with_fused_kernels
    def query_embeddings(self, *args, **kwargs):
        return super().query_embeddings(*args, **kwargs)

    @with_fused_kernels
    def many_class_logits(self, x, y, mask, classes):
        digits = torch.stack([digit for digit, _ in mixed_radix_digits(y, classes, 10)])
        labels = self.row_embedding.y_emb(digits).mean(0)
        rows = self.row_embedding(x, y, mask, label_embeddings=labels)

        def predict(x, y, width):
            logits = self.head(self.icl_block(x, y))
            return (logits[..., :width].float() / 0.9).softmax(-1)

        probs = dense_class_probabilities(
            self.row_project(rows), y, num_classes=classes, max_classes=10, predict=predict
        )
        return (probs + 1e-6).log()


def _network_key(key):
    if key.startswith("icl_block.head."):
        return key.removeprefix("icl_block.")
    key = key.replace(".attn.query_scaling.", ".attn.sdpa.query_scaling.")
    for projection in ("up", "gate", "down"):
        key = key.replace(f".mlp.1.{projection}_lin.", f".mlp.1.w_{projection}.")
    return key


class Lattice11Backbone(KumoModel):
    config_class = Lattice11Config
    network_class = Lattice11Network

    @classmethod
    def from_native_checkpoint(cls, path, *, size=None, **options):
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        meta = raw.get("config", {})
        if raw.get("model_impl") != "lattice_v1_1" or meta.get("lattice_version") != "1.1":
            raise ValueError("Expected a Lattice 1.1 checkpoint")
        task = getattr(cls, "task", meta["task"])
        if task != meta["task"] or size is not None and size != meta["model_size"]:
            raise ValueError("Lattice 1.1 checkpoint does not match the requested size or task")
        config = cls.config_class(size=meta["model_size"], task=task, **options)
        weights = {_network_key(k): v for k, v in raw["state_dict"].items()}
        return cls._from_network_state(config, weights, assign=True)


class _Lattice11Head(InterleavedHeadMixin, OptionalCacheMixin, Lattice11Backbone):
    @staticmethod
    def _cache_content(requested):
        if requested not in ("auto", "kv"):
            raise ValueError("Lattice 1.1 stores projected KV")
        return "kv"

    @torch.no_grad()
    def prepare_context(
        self, x, y, *, categorical_columns=None, cache=True, stream_from_cpu=False,
        cache_content="auto",
    ):
        from .processing_lattice_v1_1 import Lattice11Context, shared_context

        self._cache_content(cache_content)
        factory = Lattice11Context if self.config.preprocessing is None else shared_context
        state = factory(self, x, y, categorical_columns, cache, stream_from_cpu)
        kind = "kv" if state.cache is not None else "support"
        return PreparedContext(state, kind=kind, rows=len(x), owner=self)


class Lattice11ForTabClassification(_Lattice11Head):
    task = "classification"


class Lattice11ForTabRegression(_Lattice11Head):
    task = "regression"
