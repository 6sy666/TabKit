"""Decode task network metadata and tensors from TabDPT checkpoints."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


def read_checkpoint(path, filename, defaults):
    path = Path(path)
    if path.is_dir():
        saved = path / "model.safetensors"
        path = saved if saved.is_file() else path / filename
    if path.suffix != ".safetensors":
        state = torch.load(path, map_location="cpu", weights_only=True)
        return state["config"], state["state_dict"]

    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if "cfg" in metadata:
            config = {"cfg": json.loads(metadata["cfg"])}
        elif "config" in metadata:
            config = json.loads(metadata["config"]).get("network") or {"cfg": defaults}
        else:
            config = {"cfg": defaults}
        # The release wraps compiled tensors; the library prefixes saved head tensors.
        state = {
            key.replace("_orig_mod.", "")
            .replace("model.", "")
            .removeprefix("network."): handle.get_tensor(key)
            for key in handle.keys()
        }
    return config, state
