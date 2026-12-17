from ...estimator import NativeTableModel


class TabSwiftModel(NativeTableModel):
    model_name = "TabSwift"
    extra = "tabswift"
    config_keys = ("use_amp",)
    context_keys = ("norm_methods", "inference_config")
