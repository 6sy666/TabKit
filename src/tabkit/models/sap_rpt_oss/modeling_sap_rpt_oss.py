"""Local SAP-RPT-OSS target-column backbone and task heads."""

import torch

from .._table_views import with_table_views
from ...modeling_utils import SupportSetPredictionMixin, TabFoundationModel
from .configuration_sap_rpt_oss import SAPRPTOSSConfig


class SAPRPTOSSBackbone(TabFoundationModel):
    """Target-column embeddings for a tokenized support/query table."""

    config_class = SAPRPTOSSConfig
    supports_dense_tables = False
    supports_training = False

    def __init__(self, config):
        super().__init__(config)
        from .constants import ModelSize
        from .layers.torch_model import RPT

        self.network = RPT(ModelSize[config.size])

    def forward(self, data):
        hidden = self.network.encode(data, self.config.task == "regression")
        return hidden[data["target"] <= -99]

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        return cls.from_native_checkpoint_on_device(path, device="cpu", **options)

    @classmethod
    def from_native_checkpoint_on_device(cls, path, *, device, **options):
        if cls is not SAPRPTOSSBackbone:
            options.setdefault("task", cls.task)
        model = cls(cls.config_class(**options))
        device = torch.device(device)
        dtype = torch.float32
        if device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        model = model.to(device=device, dtype=dtype)
        model.network.load_weights(path, torch.device("cpu"))
        return model.eval()


class _SAPRPTTaskHead(SupportSetPredictionMixin, SAPRPTOSSBackbone):
    def forward(self, data):
        return self.network(data, self.task == "regression")

    @with_table_views
    def prepare_support(self, x, y, *, categorical_columns=None, recipe="official", query_chunk_size=None):
        from .processing_sap_rpt_oss import prepare_support

        return prepare_support(self, x, y, categorical_columns, recipe, query_chunk_size)

    supports_member_cache = True

    @with_table_views
    def prepare_context(self, x, y, *, categorical_columns=None, recipe="official",
                        query_chunk_size=None, stream_from_cpu=False):
        from .processing_sap_rpt_oss import prepare_support

        fitted = prepare_support(self, x, y, categorical_columns, recipe, query_chunk_size)
        fitted.kind = fitted._state.build_cache(stream_from_cpu)
        return fitted


class SAPRPTOSSForClassification(_SAPRPTTaskHead):
    task = "classification"


class SAPRPTOSSForRegression(_SAPRPTTaskHead):
    task = "regression"
