"""Generation-specific bindings for the shared LightPFN loader."""

from .._lightpfn_shared.weights import LightPFNWeights
from .layers.network import Config, LightPFN

weights = LightPFNWeights(__package__, Config, LightPFN)
