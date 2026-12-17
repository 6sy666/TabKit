from ...estimator import NativeTableModel


class OrionMSPModel(NativeTableModel):
    model_name = "OrionMSP"
    extra = "orionmsp"
    tasks = ("classification",)
    config_keys = ("use_amp",)
    context_keys = ("norm_methods", "inference_config")
