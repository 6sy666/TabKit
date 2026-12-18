from ...estimator import NativeTabEstimator


class TabH2OModel(NativeTabEstimator):
    model_name = "TabH2O"
    extra = "tabh2o"
    requirements = ("Authorized h2oai/tabh2o-v1.1 checkpoint or local model_path",)
    supports_distribution = True
