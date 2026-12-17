from ...estimator import NativeTableModel


class TabAbaxModel(NativeTableModel):
    model_name = "TabAbax"
    extra = "tababax"
    supports_distribution = True
    context_keys = ("norm_methods", "feat_shuffle_method", "outlier_threshold")
