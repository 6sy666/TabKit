from ...estimator import NativeTableModel


class LightPFN2Model(NativeTableModel):
    model_name = "LightPFN-2"
    extra = "lightpfn"
    supports_distribution = True
    context_keys = ("max_context", "log_skew", "max_features", "multiclass")
