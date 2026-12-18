from ...estimator import NativeTabEstimator


class TabAbaxModel(NativeTabEstimator):
    model_name = "TabAbax"
    extra = "tababax"
    supports_distribution = True
    context_keys = ("norm_methods", "feat_shuffle_method", "outlier_threshold")
