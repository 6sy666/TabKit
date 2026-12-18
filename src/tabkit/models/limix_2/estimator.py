from ...estimator import NativeTabEstimator


class LimiX2Model(NativeTabEstimator):
    model_name = "LimiX-2-1016"
    extra = "limix-2"
    context_keys = ("preprocess_num_jobs",)
