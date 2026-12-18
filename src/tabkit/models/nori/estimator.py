import json
from pathlib import Path

from ...estimator import NativeTabEstimator


class NoriModel(NativeTabEstimator):
    model_name = "Nori"
    extra = "nori"
    tasks = ("regression",)
    supports_distribution = True
    size = "6m"
    config_keys = ("inference_members", "memory_policy", "augmentations")

    def __init__(self, *, inference_config=None, **options):
        if isinstance(inference_config, (str, Path)):
            inference_config = json.loads(
                Path(inference_config).read_text(encoding="utf-8")
            )
        if inference_config is not None:
            options["inference_members"] = inference_config
            if "n_estimators" not in options:
                options.setdefault("num_estimators", len(inference_config))
        super().__init__(**options)


class Nori30MModel(NoriModel):
    model_name = "Nori-30M"
    size = "30m"
