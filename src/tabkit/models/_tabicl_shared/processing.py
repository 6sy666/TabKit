"""Adapt TabICL network caches to shared member storage."""

from ...nn.kv_cache import LayerInputCache
from ...task import DEFAULT_QUANTILES
from .._quantile_icl import QuantileICLContext
from .inference import stage_config


def _cache_tree(cache):
    def pairs(block):
        return {i: kv.as_tuple() for i, kv in block.kv.items()}

    return dict(
        column_attention=pairs(cache.col_cache),
        row_attention={}
        if isinstance(cache.icl_cache, LayerInputCache)
        else pairs(cache.icl_cache),
        layer_inputs=cache.icl_cache.kv
        if isinstance(cache.icl_cache, LayerInputCache)
        else None,
        row_representation=cache.row_repr,
        train_shape=tuple(cache.train_shape),
        num_classes=cache.num_classes,
    )


def _as_cache(tree):
    from ...nn.kv_cache import KVCache, KVCacheEntry
    from .layers.kv_cache import TabICLCache

    def block(name):
        return KVCache({i: KVCacheEntry(*pair) for i, pair in tree[name].items()})

    return TabICLCache(
        col_cache=block("column_attention"),
        icl_cache=LayerInputCache(tree["layer_inputs"])
        if tree.get("layer_inputs") is not None
        else block("row_attention"),
        row_repr=tree["row_representation"],
        train_shape=tree["train_shape"],
        num_classes=tree["num_classes"],
    )


class TabICLContext(QuantileICLContext):
    stage_config = staticmethod(stage_config)
    pack_cache = staticmethod(_cache_tree)
    unpack_cache = staticmethod(_as_cache)

    def predict_point(self, x):
        return self.statistics(x, "mean")

    def predict(self, x, *, levels=DEFAULT_QUANTILES, output_type=None, alphas=None):
        if output_type is not None:
            return self.statistics(x, output_type, alphas)
        return super().predict(x, levels=levels)
