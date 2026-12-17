"""TabICL v1 encodes scalar columns independently, pools cells into rows with
RoPE attention, then predicts each query from the labeled support rows.
"""

import numpy as np
import torch

from .._tabicl_shared.processing import TabICLContext
from .._tabicl_shared.modeling import TabICLFamilyBackbone, TabICLTaskHeadMixin
from .configuration_tabicl import TabICLConfig


class TabICLV1Context(TabICLContext):
    def query_columns(self, xs, shuffles):
        # The v1 release gathers each member from the first shuffled member in the batch.
        # Reproduce that gather before the cached column encoder on both train and query rows.
        encoder = self.network.col_embedder
        if encoder.sdm_numerics or len(xs) == 1:
            return xs
        stack = torch.stack if isinstance(xs, torch.Tensor) else np.stack
        return stack([xs[0][:, encoder.map_feature_shuffle(shuffles[0], order)]
                      for order in shuffles])

    def encode_cache(self, xs, ys, shuffles, cache):
        return super().encode_cache(self.query_columns(xs, shuffles), ys, shuffles, cache)


class TabICLBackbone(TabICLFamilyBackbone):
    config_class = TabICLConfig


class TabICLForTabularClassification(TabICLTaskHeadMixin, TabICLBackbone):
    task = "classification"
    context_class = TabICLV1Context
