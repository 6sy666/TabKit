"""Resume from an optimizer boundary with a replayable table source."""

import json
import random
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.distributed as dist

from .trainer_callback import TrainerState


def rng_state(device):
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (kind, keys.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def _hook_signature(hook):
    """Compare portable policies on resume without pickling callables or model weights."""
    from .batch import TabDataCollator
    from .decoding import TabOutputDecoder
    from .losses import TabLoss
    from .processing import TabProcessor

    if hook is None:
        return None
    if isinstance(hook, TabDataCollator):
        return (hook.task, _hook_signature(hook.processing_class))
    if isinstance(hook, (TabProcessor, TabOutputDecoder)):
        return json.loads(json.dumps(asdict(hook), allow_nan=False))
    if isinstance(hook, TabLoss):
        grid = hook.grid
        if callable(grid):
            grid = _hook_signature(grid)
        elif grid is not None:
            grid = torch.as_tensor(grid).tolist()
        objective = hook.objective
        return (_hook_signature(objective) if callable(objective) else objective, grid)
    return getattr(hook, "__qualname__", type(hook).__qualname__)


def _signature(trainer):
    from .configuration import TabConfig
    from .processing_io import inference_payload

    args = trainer.args
    config = getattr(trainer.model, "config", None)
    recipe = inference_payload(trainer.inference_recipe)
    return {
        "task": trainer.model.task,
        "architecture": (
            asdict(config.to_architecture_config()) if isinstance(config, TabConfig) else None
        ),
        "processing_class": _hook_signature(trainer.processing_class),
        "data_collator": _hook_signature(trainer.data_collator),
        "torch_compile_backend": args.torch_compile_backend if args.torch_compile else None,
        "gradient_checkpointing": args.gradient_checkpointing or None,
        "compute_loss_func": _hook_signature(trainer.compute_loss_func),
        "output_decoder": _hook_signature(trainer.output_decoder),
        "inference_recipe": json.loads(recipe) if recipe is not None else None,
        "world_size": trainer.runtime.world_size,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "fp16": args.fp16,
        "bf16": args.bf16,
        "optimizer": type(trainer.optimizer).__qualname__,
        "scheduler": type(trainer.lr_scheduler).__qualname__,
        "lr_scheduler_type": args.lr_scheduler_type,
        "schedule_steps": args.max_steps if args.lr_scheduler_type != "constant" else None,
        "warmup_steps": args.get_warmup_steps(args.max_steps or 0),
        "lr_end_factor": args.lr_end_factor,
        "greater_is_better": trainer.greater_is_better,
        "selection_metric": trainer.selection_metric,
        "load_best_model_at_end": args.load_best_model_at_end,
    }


def _callbacks(trainer):
    counts = {}
    for callback in trainer.callbacks:
        name = type(callback).__qualname__
        index = counts.get(name, 0)
        counts[name] = index + 1
        yield f"{name}.{index}", callback


def save_checkpoint(trainer):
    runtime = trainer.runtime
    progress = (trainer.epoch_rng, rng_state(runtime.device))
    states = [progress]
    directory = Path(trainer.args.output_dir) / f"checkpoint-{trainer.state.global_step}"
    if runtime.world_size > 1:
        states = [None] * runtime.world_size
        dist.gather_object(progress, states if runtime.rank == 0 else None, dst=0)
    if runtime.rank == 0:
        payload = {
            "signature": _signature(trainer),
            "model": trainer.model.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "scheduler": trainer.lr_scheduler.state_dict(),
            "scaler": runtime.scaler.state_dict(),
            "progress": asdict(trainer.state),
            "best_weights": trainer.best_weights,
            "rng": states,
            "callbacks": {key: cb.state_dict() for key, cb in _callbacks(trainer)},
        }
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=directory, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            torch.save(payload, path)
            path.replace(directory / "trainer.pt")
        finally:
            path.unlink(missing_ok=True)
    return directory


def load_checkpoint(trainer, directory):
    data = torch.load(Path(directory) / "trainer.pt", map_location="cpu", weights_only=True)
    for key, value in _signature(trainer).items():
        if key == "architecture" and key not in data["signature"]:
            continue
        if (
            key == "selection_metric" and key not in data["signature"]
            and trainer.args.metric_for_best_model is None
        ):
            continue
        if data["signature"].get(key) != value:
            raise ValueError(f"Checkpoint requires the original {key}")
    trainer.state = TrainerState(**data["progress"])
    if trainer.args.max_steps is not None and trainer.state.global_step > trainer.args.max_steps:
        raise ValueError("Checkpoint step exceeds max_steps")
    if trainer.args.max_steps is None and trainer.state.epoch > trainer.args.epochs:
        raise ValueError("Checkpoint epoch exceeds epochs")
    trainer.model.load_state_dict(data["model"])
    trainer.optimizer.load_state_dict(data["optimizer"])
    trainer.lr_scheduler.load_state_dict(data["scheduler"])
    trainer.runtime.scaler.load_state_dict(data["scaler"])
    trainer.best_weights = data["best_weights"]
    for key, callback in _callbacks(trainer):
        if key in data["callbacks"]:
            callback.load_state_dict(data["callbacks"][key])
    trainer.epoch_rng, current = data["rng"][trainer.runtime.rank]
    restore_rng(current, trainer.runtime.device)
    return current
