"""Table options for the native TabPFN v2 and v3 ensembles."""

from ...estimator import NativeTabEstimator
from ...processing_config import PreprocessingConfig


class NativeTabPFNEstimator(NativeTabEstimator):
    supports_distribution = True
    requirements = ("Prior Labs license acceptance for automatic weight downloads",)

    def __init__(self, **options):
        if "fit_mode" in options:
            mode = options.pop("fit_mode")
            if (
                mode not in ("fit_preprocessors", "fit_with_cache")
                or "cache_context" in options
            ):
                raise ValueError("Choose a fit mode or cache_context")
            options["cache_context"] = mode == "fit_with_cache"
        if (
            self.version.startswith("v2")
            and options.get("inference_precision") is not None
        ):
            options["inference_precision"] = str(
                options["inference_precision"]
            ).removeprefix("torch.")
        if options.get("recipe") == "common" and options.get("preprocessing") is None:
            options["preprocessing"] = PreprocessingConfig(transforms=("identity",))
        super().__init__(**options)
