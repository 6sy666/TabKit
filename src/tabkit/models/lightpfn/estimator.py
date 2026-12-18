from ...estimator import NativeTabEstimator


class LightPFNModel(NativeTabEstimator):
    model_name = "LightPFN"
    extra = "lightpfn"
    supports_distribution = True
    context_keys = ("max_context", "log_skew")
