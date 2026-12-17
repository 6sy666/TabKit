from ...estimator import NativeTableModel


class LightPFNModel(NativeTableModel):
    model_name = "LightPFN"
    extra = "lightpfn"
    supports_distribution = True
    context_keys = ("max_context", "log_skew")
