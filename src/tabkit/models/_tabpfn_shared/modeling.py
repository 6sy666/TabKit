"""Shared table layout, task heads and context construction for TabPFN."""

from ...configuration import resolve_view_recipe
from ...context import PreparedContext
from ...modeling_utils import SupportSetPredictionMixin, TabFoundationModel
from .processing import TabPFNContext


class TabPFNBackbone(TabFoundationModel):
    """TabPFN networks use rows before batch in their native tensor API."""

    supports_input_grad = True

    def _forward_tables(self, x, y_context, categorical_mask):
        output = self(x.transpose(0, 1), y_context.transpose(0, 1))
        return output.transpose(0, 1)


class TabPFNV3Backbone(TabPFNBackbone):
    """TabPFN-3 and 3.5 expose decoder-free embeddings in the same layout."""

    attention_readouts = {"last_icl": "network.icl_blocks.-1.icl_attention"}

    def __init__(self, config):
        super().__init__(config)
        self.network = self.build_network(config.network_config())
        for block in self.network.icl_blocks:
            block.icl_attention.configure_dispatch(config)

    @property
    def task_type(self):
        return "regression" if self.config.task == "regression" else "multiclass"

    def forward(self, x, y):
        return self.network.query_embeddings(x, y, self.task_type)


class TabPFNTaskMixin(SupportSetPredictionMixin):
    tensor_query_requires = {"preprocessing": {"backend": "torch"}}
    row_embedding_site = ("network.output_norm", None)
    icl_layer_path = "network.icl_blocks"
    classification_output = "logits"
    regression_output = "bucket_logits"

    supports_member_cache = True
    default_table_recipe = "common"

    def _table_recipe(self, recipe):
        default = (
            "common"
            if self.config.preprocessing is not None
            else self.default_table_recipe
        )
        return resolve_view_recipe(
            recipe, self.config.member_transforms, default=default
        )

    def output_borders(self, device):
        return self.context_borders

    @property
    def context_class_limit(self):
        return self.network.max_num_classes

    @property
    def context_borders(self):
        return self.network.regression_borders

    def forward(self, x, y):
        return self.network(x, y, self.task_type)

    def prepare_support(self, x, y, *, categorical_columns=None, recipe=None):
        return self._prepare_table(x, y, categorical_columns, recipe)

    def prepare_exclusive_support(self, x, y, *, categorical_columns=None, recipe=None):
        return self._prepare_table(x, y, categorical_columns, recipe, exclusive=True)

    def prepare_context(
        self, x, y, *, categorical_columns=None, stream_from_cpu=False, recipe=None
    ):
        return self._prepare_table(
            x,
            y,
            categorical_columns,
            recipe,
            cache_mode="kv",
            stream_from_cpu=stream_from_cpu,
        )

    def _prepare_table(
        self,
        x,
        y,
        categorical_columns,
        recipe,
        *,
        exclusive=False,
        cache_mode=None,
        stream_from_cpu=False,
    ):
        recipe = self._table_recipe(recipe)
        kind = cache_mode or "support"
        if recipe == "official":
            from .official import OfficialContext

            state = OfficialContext.fit(
                self,
                x,
                y,
                categorical_columns,
                exclusive=exclusive,
                cache_mode=cache_mode,
                stream_from_cpu=stream_from_cpu,
            )
            if cache_mode and state.estimator.member_caches is None:
                kind = "support"
        elif recipe == "common":
            state = TabPFNContext(
                self,
                x,
                y,
                categorical_columns,
                cached=cache_mode is not None,
                cache_mode=cache_mode or "kv",
                stream_from_cpu=stream_from_cpu,
            )
        else:
            raise ValueError(f"Unknown table recipe {recipe!r}")
        return PreparedContext(state, kind=kind, rows=len(x), owner=self)
