"""Lattice 1.1 uses the interleaved encoder with typed cells and gated depth mixing."""

import torch

from ...context import PreparedContext
from ...modeling_utils import OptionalCacheMixin, categorical_mask_for
from ...nn._backends import with_fused_kernels
from ...nn.embeddings import mixed_radix_digits
from .._member_icl import MaskedSupportMixin
from ..kumo.modeling_kumo import KumoModel, KumoNetwork
from .configuration_lattice_v1_1 import Lattice11Config
from .layers import LatticeICL, LatticeRows


def hierarchical_logits(icl, rows, labels, classes):
    """Use the same group order, node temperature and log smoothing as 1.0."""

    def predict(context, query, y, k):
        groups = min((k + 9) // 10, 10)
        size, extra = divmod(k, groups)
        bounds = [i * size + min(i, extra) for i in range(groups + 1)]
        if groups == 1:
            targets = y
            width = k
        else:
            targets = torch.bucketize(y.contiguous(), y.new_tensor(bounds[1:-1]), right=True)
            width = groups

        logits = icl(torch.cat((context, query), dim=1), targets)
        probs = (logits[..., :width].float() / 0.9).softmax(-1)
        if groups == 1:
            return probs

        # Class permutations give different support counts in each member.
        children = []
        for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
            members = []
            for r, q, labels_i, mask in zip(context, query, y, targets == i):
                local = predict(r[mask][None], q[None], (labels_i[mask] - lo)[None], hi - lo)
                members.append(local)
            children.append(probs[..., i : i + 1] * torch.cat(members))
        return torch.cat(children, dim=-1)

    n = labels.size(1)
    return (predict(rows[:, :n], rows[:, n:], labels, classes) + 1e-6).log()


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

        def predict(x, y):
            return self.head(self.icl_block(x, y))

        return hierarchical_logits(predict, self.row_project(rows), y, classes)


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


class _Lattice11Head(MaskedSupportMixin, OptionalCacheMixin, Lattice11Backbone):
    explicit_query_layers = True
    row_embedding_site = ("network.head", 0)
    icl_layer_path = "network.icl_block.layers"
    attention_readouts = {"last_icl": icl_layer_path + ".-1.attn.sdpa"}
    classification_output = "logits"
    class_capacity = 10
    regression_output = "quantiles"
    supports_member_cache = True

    def forward(self, x, y, categorical_mask=None):
        return self.network(x, y, categorical_mask_for(x, categorical_mask))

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
