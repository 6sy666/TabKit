from ...estimator import NativeTableModel


class TabFMModel(NativeTableModel):
    model_name = "TabFM"
    extra = "tabfm"

    def __init__(self, **options):
        if options.get("recipe") == "common":
            options.setdefault("forward_numerics", "sdm")
        super().__init__(**options)
