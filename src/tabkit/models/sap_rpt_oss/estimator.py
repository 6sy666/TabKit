from ...estimator import NativeTabEstimator


class SAPRPTOSSModel(NativeTabEstimator):
    model_name = "SAP-RPT-OSS"
    extra = "sap-rpt-oss"
    requirements = (
        "Authorized SAP/sap-rpt-1-oss checkpoint and the all-MiniLM-L6-v2 encoder",
    )
    config_keys = (
        "label_seed",
        "auto_bagging",
        "max_context_size",
        "drop_constant_columns",
        "text_encoder_path",
    )
    context_keys = ("query_chunk_size",)
    option_aliases = {"test_chunk_size": "query_chunk_size"}

    def __init__(self, *, bagging=None, **options):
        if bagging == "auto":
            options["auto_bagging"] = True
        elif bagging is not None:
            options.setdefault("num_estimators", bagging)
        if options.get("random_state") is not None:
            options.setdefault("label_seed", options["random_state"])
        if options.get("text_encoder_path") is not None:
            options["text_encoder_path"] = str(options["text_encoder_path"])
        super().__init__(**options)
