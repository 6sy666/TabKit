"""Published checkpoints and execution settings for TabAbax."""

from ...inference import InferencePreset
from ...weights import Checkpoint

REPO = "tababax-ai/TabAbax"
REVISION = "039e4f239d06a4d631e38c15bc23ef195ed8cf79"

checkpoint = Checkpoint(
    {"classification": "tababax-classifier.ckpt", "regression": "tababax-regressor.ckpt"},
    REPO,
    REVISION,
)


def preset():
    return InferencePreset(
        tensor_input=True,
        checkpoint=checkpoint,
        num_estimators=8,
        cache_devices=("device", "cpu", "cpu_members"),
    )
