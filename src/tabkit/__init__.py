"""PyTorch models and table inference for tabular foundation models."""

from importlib.metadata import PackageNotFoundError, version

from ._imports import lazy_exports
from .models.registry import EXPORTS as _MODEL_EXPORTS

try:
    __version__ = version("tabkit")
except PackageNotFoundError:
    __version__ = "0+unknown"


_MODULES = {
    "plugins": ("list_plugins", "load_plugin", "register_variant"),
    "auto": (
        "AutoConfig",
        "AutoModel",
        "AutoModelForTabularClassification",
        "AutoModelForTabularRegression",
        "register_family",
        "register_family_variant",
    ),
    "inference.recipe": ("InferenceRecipe",),
    "prepared_query": ("PreparedQuery",),
    "inference.profiles": ("resolve_inference_profile", "register_inference_profile"),
    "compilation": ("CompileConfig",),
    "callbacks": ("inference_callback", "InferenceEvent", "MemberOutput"),
    "diagnostics": ("record_inference",),
    "distributions": ("PredictiveDistribution",),
    "ensemble": ("mix_distributions",),
    "conditional": ("ConditionalTable",),
    "multioutput": ("MultiOutputRegressor",),
    "weights": ("Checkpoint", "HubWeights"),
    "batch": ("TabularBatch", "TableEpisode"),
    "trainer": ("Trainer", "TrainResult"),
    "trainer_callback": ("TrainerCallback", "TrainerControl", "TrainerState", "EarlyStoppingCallback"),
    "trainer_runtime": ("distributed_training",),
    "pretraining": ("PretrainingRecipe",),
    "training_args": ("TrainingArguments",),
    "trainer_optimizer": ("list_optimizers", "register_optimizer"),
    "optimization": ("MuonAdamW", "get_scheduler"),
    "prior": (
        "AutoPrior", "GaussianPrior", "KumoPrior", "OnlinePrior", "PriorConfig",
        "TabICLV2Prior", "list_priors", "register_prior",
    ),
    "training": ("FineTuneResult", "training_batches"),
    "table_tensor": ("TableTensor",),
    "selection": (
        "QueryContextSelector", "NearestContext",
        "ContextSelector", "IndexContext", "RandomContext", "StratifiedContext", "RecentContext",
    ),
    "catalog": ("list_models", "model_info", "register_model"),
    "processors": ("Processor", "Sequential", "Dispatch", "Choice"),
    "preprocessing.features": ("register_feature_transform", "feature_transforms"),
    "preprocessing": (
        "NumericalViews",
        "register_numerical_transform",
        "numerical_transforms",
        "register_target_transform",
        "target_transforms",
    ),
    "processing_config": (
        "PreprocessingConfig",
        "PostprocessingConfig",
        "ProcessingRecipe",
    ),
    "postprocessing": (
        "member_reducers",
        "output_transforms",
        "register_member_reducer",
        "register_output_transform",
    ),
    "configuration": ("EstimatorConfig", "PFNConfig", "ProcessingPFNConfig", "NumericalICLConfig"),
    "context": (
        "CacheBlock",
        "CacheInfo",
        "CacheTensorInfo",
        "ManagedCache",
        "MemberBatchContext",
        "PreparedContext",
    ),
    "estimator": ("NativeTableModel", "TableModel"),
    "batching": ("BatchMemory", "BatchPlan", "ServingBatchSizing"),
    "inference": ("InferencePreset", "inference_preset", "load_inference_head"),
    "member_cache": ("MemberBatchCache", "record_member_transfers"),
    "modeling_outputs": ("OutputMetadata", "TabularModelOutput"),
    "modeling_utils": ("TabFoundationModel",),
    "models._numerical_support": ("NumericalICLModel", "CachedNumericalICLModel"),
    "models.registry": ("AttentionSite",),
    "nn.attention": (
        "attention_backend_info",
        "attention_backends",
        "register_attention_backend",
    ),
    "nn.kv_cache": (
        "FP8PerHeadTensor",
        "QuantizedProjection",
        "kv_cache_formats",
        "register_kv_cache_format",
    ),
    "nn.rmsnorm": ("register_rmsnorm_backend", "rmsnorm_backends"),
    "task": ("ClassificationPrediction", "RegressionPrediction", "TabularTask"),
}
_targets = {name: f".{module}" for module, names in _MODULES.items() for name in names}
_targets.update({name: f".models.{module}" for name, module in _MODEL_EXPORTS.items()})
__all__, __getattr__, __dir__ = lazy_exports(globals(), _targets)
__all__.append("__version__")
