from ...estimator import NativeTableModel


class FTFMModel(NativeTableModel):
    model_name = "FTFM"
    extra = "ftfm"
    tasks = ("classification",)
    option_aliases = {"predict_batch_size": "query_chunk_size"}
