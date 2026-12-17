"""TabAbax two-pass column-row network and task heads.

The vendored inference recipe comes from tababax-research/TabAbax at
1de24dd94ab40dc7671543c5c1575f7c8b908be0. See the accompanying NOTICE.
"""

import torch

from ...modeling_outputs import FeatureSite
from ...context import PreparedContext
from .._released_table import ReleasedTableBackbone
from .configuration_tababax import TabAbaxConfig


class TabAbaxBackbone(ReleasedTableBackbone):
    tensor_query_requires = {}
    feature_embedding_site = FeatureSite("network.col_embedder", prefix_tokens=True)
    row_embedding_site = ("network.icl_predictor.decoder", 0)
    icl_layer_path = "network.icl_predictor.tf_icl.blocks"

    config_class = TabAbaxConfig
    supports_member_cache = True

    @staticmethod
    def read_checkpoint(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        return state["config"], state["state_dict"]

    @staticmethod
    def build_network(config):
        from .layers.model import TabAbax

        values = {"max_classes": 0} if config.task == "regression" else {}
        values.update(config.network)
        network = TabAbax(**values)
        if (network.max_classes == 0) != (config.task == "regression"):
            raise ValueError("TabAbax weights and requested task disagree")
        return network

    def forward(self, x, y):
        from .layers import InferenceConfig

        config = InferenceConfig()
        config.update_from_dict(
            {
                name: {"device": x.device}
                for name in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")
            }
        )
        return self.network(x, y, inference_config=config)

    def table_backend(self, **options):
        from .recipe import Classifier, Regressor

        options.setdefault("n_estimators", self.config.num_estimators)
        options.setdefault("random_state", self.config.seed)
        options.setdefault("device", self.device)
        cls = Classifier if self.config.task == "classification" else Regressor
        if self.task == "classification" and self.config.postprocessing is not None:
            options["softmax_temperature"] = self.config.postprocessing.temperature
            options["average_logits"] = self.config.postprocessing.average_logits
        estimator = cls(**options)
        estimator.network = self.network
        estimator.network_config = self.config.network
        return estimator

    def _common_context(
        self, x, y, categorical_columns, *, cache, stream_from_cpu=False, **options
    ):
        from .processing_tababax import TabAbaxContext

        state = TabAbaxContext(
            self,
            x,
            y,
            categorical_columns,
            cache=cache,
            stream_from_cpu=stream_from_cpu,
            **options,
        )
        return PreparedContext(state, kind=state.kind, rows=len(x), owner=self)

    def prepare_support(self, x, y, *, categorical_columns=None, **options):
        output = self.config.postprocessing
        if self.config.preprocessing is not None or (
            output is not None and (output.member_reducer is not None or output.trim_fraction)
        ):
            # Keep the native view schedule and use the same aligned reduction as refit.
            recipe = options.pop("recipe", None)
            if recipe not in (None, "official"):
                raise ValueError(f"Unknown TabAbax recipe {recipe!r}")
            return self._common_context(x, y, categorical_columns, cache=False, **options)
        return super().prepare_support(
            x, y, categorical_columns=categorical_columns, **options
        )

    def prepare_context(
        self,
        x,
        y,
        *,
        categorical_columns=None,
        stream_from_cpu=False,
        recipe=None,
        **options,
    ):
        if recipe not in (None, "official"):
            raise ValueError(f"Unknown TabAbax recipe {recipe!r}")
        return self._common_context(
            x,
            y,
            categorical_columns,
            cache=True,
            stream_from_cpu=stream_from_cpu,
            **options,
        )


class TabAbaxForTabularClassification(TabAbaxBackbone):
    task = "classification"
    classification_output = "logits"


class TabAbaxForTabularRegression(TabAbaxBackbone):
    task = "regression"
    regression_output = "quantiles"
