# Copyright 2026 H2O.ai, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"
_MAX_CONFIG_BYTES = 1 << 20
_REPO_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*")


def is_repo_id(model_path: str | Path) -> bool:
    """True for a Hugging Face model ID of the form ``owner/name``."""
    return isinstance(model_path, str) and _REPO_ID.fullmatch(model_path) is not None


def download_checkpoint(
    repo_id: str,
    *,
    revision: str | None = None,
    token: str | bool | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> Path:
    """Fetch only config.json and model.safetensors; return the snapshot directory."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    try:
        path = snapshot_download(
            repo_id,
            revision=revision,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            allow_patterns=[CONFIG_NAME, WEIGHTS_NAME],
        )
    except GatedRepoError:
        raise
    except RepositoryNotFoundError as error:
        raise FileNotFoundError(
            f"{repo_id!r} is neither a local checkpoint nor an accessible "
            "Hugging Face repo"
        ) from error
    return Path(path)


def locate_checkpoint(model_path: str | Path, **hub_options) -> Path:
    """Resolve a local path or Hub ID, preferring existing local paths."""
    if not is_repo_id(model_path) or Path(model_path).expanduser().exists():
        return Path(model_path)
    return download_checkpoint(model_path, **hub_options)


def resolve_checkpoint(model_path: str | Path) -> tuple[Path, Path]:
    """Require and return the paired config.json and model.safetensors paths."""
    path = Path(model_path).expanduser()
    if path.is_file():
        if path.name != WEIGHTS_NAME:
            raise ValueError(
                f"Expected a checkpoint directory or its {WEIGHTS_NAME!r} file, "
                f"got {path.name!r}; pickle and renamed weights are not supported"
            )
        path = path.parent
    elif not path.is_dir():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    config, weights = path / CONFIG_NAME, path / WEIGHTS_NAME
    missing = [p.name for p in (config, weights) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Checkpoint {path} must contain {CONFIG_NAME} and {WEIGHTS_NAME}; "
            f"missing {', '.join(missing)}"
        )
    return config, weights


def _read_json(path: Path) -> object:
    if path.stat().st_size > _MAX_CONFIG_BYTES:
        raise ValueError(f"{path} is too large to be a model config")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error


def resolve_device(device: str | torch.device) -> torch.device:
    if str(device) == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    target = torch.device(device)
    if target.type not in {"cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', 'cuda' or 'cuda:N'")
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available; use device='cpu'")
    return target


def load_checkpoint(
    model_path: str | Path,
    config_type: type,
    model_type: Callable[..., nn.Module],
    device: str | torch.device,
) -> nn.Module:
    """Load a local checkpoint: ``config_type.from_dict`` validates its
    config.json, then its weights load into ``model_type(config)``."""
    config_path, weights_path = resolve_checkpoint(model_path)
    config = config_type.from_dict(_read_json(config_path))
    with safe_open(weights_path, framework="pt", device="cpu") as weights:
        shapes = {
            key: tuple(weights.get_slice(key).get_shape()) for key in weights.keys()
        }
        return build_model(
            lambda: model_type(config), shapes, weights.get_tensor, device, CONFIG_NAME
        )


def build_model(
    make: Callable[[], nn.Module],
    shapes: Mapping[str, tuple[int, ...]],
    read: Callable[[str], torch.Tensor],
    device: str | torch.device,
    source: str,
) -> nn.Module:
    """Check every weight name and shape against the model ``make`` builds,
    then load copies as float32 on ``device``, in eval mode without gradients.

    Copies never alias the source tensors and get the allocator's alignment:
    tensors read from a safetensors file are views at arbitrary offsets, and
    CPU matrix kernels round differently for unaligned operands.
    """
    target = resolve_device(device)
    with torch.device("meta"):
        model = make()
    expected = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    missing = sorted(expected.keys() - shapes.keys())
    extra = sorted(shapes.keys() - expected.keys())
    mismatched = sorted(
        key
        for key, shape in shapes.items()
        if key in expected and shape != expected[key]
    )
    if missing or extra or mismatched:
        raise ValueError(
            f"Weights do not match {source}: missing={missing}, "
            f"unexpected={extra}, wrong_shape={mismatched}"
        )
    state = {}
    for key in expected:
        tensor = read(key)
        if not tensor.is_floating_point():
            raise ValueError(f"Weight {key!r} must have a floating-point dtype")
        state[key] = tensor.to(device=target, dtype=torch.float32, copy=True)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False)
