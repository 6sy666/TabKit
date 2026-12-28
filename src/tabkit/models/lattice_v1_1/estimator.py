from ...estimator import NativeTabEstimator


class Lattice11Model(NativeTabEstimator):
    model_name = "Lattice-1.1"
    extra = "lattice"
    size = "small"


class Lattice11TinyModel(Lattice11Model):
    model_name = "Lattice-1.1-tiny"
    size = "tiny"
