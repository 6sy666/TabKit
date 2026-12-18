from ...estimator import NativeTabEstimator


class TabICLModel(NativeTabEstimator):
    model_name = "TabICL"
    extra = "tabicl"
    tasks = ("classification",)
    context_keys = (
        "use_amp",
        "use_fa3",
        "inference_config",
        "norm_methods",
        "use_temp_offload",
    )

    def __init__(self, **options):
        # V1 can also store final row embeddings and recompute the ICL stack.
        requested = options.get("kv_cache")
        if requested:
            context = dict(options.get("context_options", {}))
            context["require_cache"] = True
            if isinstance(requested, str):
                if "cache_mode" in options or "cache" in context:
                    raise ValueError("Choose only one cache representation")
                context["cache"] = requested
                options["cache_mode"] = None
                options["kv_cache"] = True
            options["context_options"] = context
        super().__init__(**options)
