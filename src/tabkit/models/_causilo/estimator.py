"""Table options common to both Causilo releases."""

from ...estimator import NativeTabEstimator


class CausiloEstimator(NativeTabEstimator):
    extra = "causilo"
    supports_distribution = True
    option_aliases = {"use_kv_cache": "cache_context"}
    context_keys = ("retain_preprocessing", "max_context")

    def __init__(self, *, mode=None, **options):
        if mode is not None:
            if (
                mode not in ("light", "default")
                or {"n_estimators", "num_estimators"} & options.keys()
            ):
                raise ValueError("Select light/default mode or specify n_estimators")
            if mode == "light":
                options["num_estimators"] = 1
        super().__init__(**options)
