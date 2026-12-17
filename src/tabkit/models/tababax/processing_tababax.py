"""Cache both column passes and the ICL layers of the released TabAbax network."""

from functools import partial

from ...context import CacheBlock
from ...nn.kv_cache import KVCache, KVCacheEntry
from ...postprocessing import quantile_statistics
from .._quantile_icl import QuantileICLContext, stage_config
from .layers import InferenceConfig


class TabAbaxContext(QuantileICLContext):
    stage_config = staticmethod(partial(stage_config, InferenceConfig))

    def _cached_forward(self, x, y, caches, **options):
        net, stage = self.network, self.stage
        storing = y is not None
        mode = dict(store_cache=storing, use_cache=not storing)
        rows = net.encode_rows(
            x,
            y,
            stage,
            column_cache=caches[0],
            second_cache=caches[1],
            store_cache=storing,
        )
        return net.icl_predictor.forward_with_cache(
            rows,
            icl_cache=caches[2],
            y_train=y,
            num_classes=0 if self.classes is None else len(self.classes),
            mgr_config=stage.ICL_CONFIG,
            **mode,
            **options,
        )

    def encode_cache(self, xs, ys, shuffles, cache):
        blocks = [KVCache() for _ in range(3)]
        self._cached_forward(self.tensor(xs), self.tensor(ys), blocks)
        return [
            {i: (entry.key, entry.value) for i, entry in block.kv.items()}
            for block in blocks
        ]

    def cached_output(self, xs, shuffles, tree, options):
        blocks = [
            KVCache({i: KVCacheEntry(*pair) for i, pair in block.items()})
            for block in tree
        ]
        if self.classes is not None:
            return self._cached_forward(self.tensor(xs), None, blocks, **options)
        raw = self._cached_forward(self.tensor(xs), None, blocks)
        return quantile_statistics(
            self.network.quantile_dist(raw),
            options["output_type"],
            options.get("alphas"),
        )

    def cache_blocks(self):
        for members, tree in zip(
            self.groups, self.cache.resident_batches(), strict=True
        ):
            for name, block in zip(
                ("column_attention", "second_column_attention", "icl_attention"),
                tree,
                strict=True,
            ):
                for layer, pair in block.items():
                    yield CacheBlock(name, pair, members, layer)
