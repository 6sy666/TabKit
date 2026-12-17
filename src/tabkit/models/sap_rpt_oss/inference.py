"""Fixed SAP and MiniLM release identifiers used by the official recipe."""

from ...inference import InferencePreset
from ...weights import release_file


REPO = "SAP/sap-rpt-1-oss"
REVISION = "bc2c99cc541eeac9d1e10ae79da192d38b9fb27b"
FILENAME = "2025-11-04_sap-rpt-one-oss.pt"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def checkpoint(task, source=None):
    if task not in ("classification", "regression"):
        raise ValueError("SAP-RPT-OSS supports classification and regression")
    return release_file(None if source == FILENAME else source, REPO, FILENAME, REVISION)


def preset():
    return InferencePreset(checkpoint=checkpoint, num_estimators=8, cache_devices=("device", "cpu", "cpu_members"))
