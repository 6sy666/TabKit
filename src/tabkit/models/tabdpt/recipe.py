"""Bind the released TabDPT v1.1 table recipe to the library's fitted network."""

import torch

from .._tabdpt_shared.ensemble import FittedTabDPTRecipe
from .._tabdpt_shared.utils import flash_context
from .ensemble import TabDPTClassifier, TabDPTRegressor


class _ReleasedRecipe(FittedTabDPTRecipe):
    """Translate library options into the upstream predict-time hyperparameters."""

    estimator_class = None

    def __init__(self, **options):
        self.n_ensembles = int(options.pop("n_estimators", 8))
        self.seed = int(options.pop("random_state", 0))
        self.context_size = options.pop("context_size", 2048)
        self.temperature = float(options.pop("temperature", 0.8))
        self.permute_classes = bool(options.pop("permute_classes", True))
        self.flash_enabled = options.pop("use_flash", False)
        self.inf_batch_size = options.pop("inf_batch_size", None)
        device = options.pop("device", "cpu")
        options.pop("recipe", None)
        kwargs = dict(
            normalizer=options.pop("normalizer", "standard"),
            missing_indicators=options.pop("missing_indicators", False),
            clip_sigma=options.pop("clip_sigma", 4.0),
            feature_reduction=options.pop("feature_reduction", "pca"),
            faiss_metric=options.pop("faiss_metric", "l2"),
            device=str(device),
            use_flash=False,
            compile=False,
            verbose=False,
        )
        if self.inf_batch_size is not None:
            kwargs["inf_batch_size"] = int(self.inf_batch_size)
        kwargs["model"] = options.pop("model")
        self.estimator = self.estimator_class(**kwargs)

    @property
    def use_flash(self):
        return self.flash_enabled and torch.device(self.estimator.device).type == "cuda"


class Classifier(_ReleasedRecipe):
    estimator_class = TabDPTClassifier

    @flash_context
    def predict_proba(self, frame):
        return self.estimator.ensemble_predict_proba(
            self.encode(frame),
            n_ensembles=self.n_ensembles,
            temperature=self.temperature,
            context_size=self.context_size,
            permute_classes=self.permute_classes,
            seed=self.seed,
        )


class Regressor(_ReleasedRecipe):
    estimator_class = TabDPTRegressor

    @flash_context
    def predict(self, frame):
        return self.estimator.predict(
            self.encode(frame),
            n_ensembles=self.n_ensembles,
            context_size=self.context_size,
            seed=self.seed,
        )
