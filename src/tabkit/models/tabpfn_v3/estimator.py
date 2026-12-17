from .._tabpfn_shared.estimator import NativeTabPFNEstimator


class TabPFN3Model(NativeTabPFNEstimator):
    model_name = "TabPFN-3"
    version = "v3"
    extra = "tabpfn-3"
