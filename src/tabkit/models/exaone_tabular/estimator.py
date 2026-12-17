from ...estimator import NativeTableModel


class EXAONETabularModel(NativeTableModel):
    model_name = "EXAONE-Tabular"
    extra = "exaone-tabular"
    option_aliases = {"ensemble_count": "num_estimators"}
