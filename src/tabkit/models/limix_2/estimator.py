from ...estimator import NativeTableModel


class LimiX2Model(NativeTableModel):
    model_name = "LimiX-2-1016"
    extra = "limix-2"
    context_keys = ("preprocess_num_jobs",)
