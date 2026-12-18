from ...estimator import NativeTabEstimator


class TabSwiftModel(NativeTabEstimator):
    model_name = "TabSwift"
    extra = "tabswift"
    config_keys = ("use_amp",)
    context_keys = ("norm_methods", "inference_config")
