from ...estimator import NativeTabEstimator


class OrionMSPModel(NativeTabEstimator):
    model_name = "OrionMSP"
    extra = "orionmsp"
    tasks = ("classification",)
    config_keys = ("use_amp",)
    context_keys = ("norm_methods", "inference_config")
