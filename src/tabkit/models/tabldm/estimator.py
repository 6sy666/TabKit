from ...estimator import NativeTabEstimator


class TabLDMModel(NativeTabEstimator):
    model_name = "Xiaomi-TabLDM"
    extra = "tabldm"
    supports_distribution = True
    context_keys = ("use_amp", "inference_config", "norm_methods")
