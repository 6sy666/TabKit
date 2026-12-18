"""Model-independent, portable recipes for training on synthetic tables."""

import json
from dataclasses import asdict, dataclass, replace
from itertools import islice
from pathlib import Path

from .prior import AutoPrior, PriorConfig
from .processing import TabProcessor
from .training_args import TrainingArguments


@dataclass(frozen=True, kw_only=True)
class PretrainingRecipe:
    """Fix the task stream, initialization seed, validation set and update budget."""

    prior: PriorConfig
    training: TrainingArguments
    processor: TabProcessor | None = None
    seed: int = 42
    validation_tables: int = 8
    world_size: int = 1
    eval_seed: int = 11
    eval_suite: str = "local"
    early_stopping_patience: int | None = None

    def __post_init__(self):
        if self.processor is not None:
            if not isinstance(self.processor, TabProcessor):
                raise TypeError("processor must be a TabProcessor")
            # Persist the actual stream representation alongside the processor.
            options = {**self.prior.options, "raw": True}
            object.__setattr__(self, "prior", PriorConfig(self.prior.name, options))
        if self.training.max_steps is None:
            raise ValueError("Pretraining recipes require max_steps")
        for key in ("world_size", "validation_tables", "early_stopping_patience"):
            value = getattr(self, key)
            if key == "early_stopping_patience" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")

    @property
    def tables_per_step(self):
        return (
            self.world_size * self.training.batch_size * self.training.gradient_accumulation_steps
        )

    def for_world_size(self, world_size):
        """Adjust the per-device microbatch while preserving tables per update."""
        if world_size < 1:
            raise ValueError("world_size must be positive")
        batch, remainder = divmod(
            self.tables_per_step, world_size * self.training.gradient_accumulation_steps
        )
        if remainder:
            raise ValueError("Recipe batch cannot be split evenly across this world_size")
        return replace(
            self, world_size=world_size, training=replace(self.training, batch_size=batch)
        )

    def for_model(self, model):
        """Resolve the input policy once, honoring an explicitly supplied processor."""
        source = AutoPrior.from_config(self.prior)
        if source.task != model.task:
            raise ValueError("Prior and model tasks differ")
        if self.processor is not None:
            return self
        processor = source.default_processor()
        if processor.missing == "preserve" and not model.supports_missing_values:
            processor = replace(processor, missing="zero")
        return replace(self, processor=processor)

    def datasets(self):
        train = AutoPrior.from_config(self.prior)
        validation = replace(train, seed=train.seed + 1)
        return train, list(islice(validation, self.validation_tables))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        if self.processor is None:
            data.pop("processor")
        for key in (
            "output_dir", "trackio_config", "push_to_hub",
            "hub_model_id", "hub_private_repo", "hub_revision",
        ):
            data["training"].pop(key)
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["training"].get("push_to_hub"):
            raise ValueError("Enable push_to_hub in the training script, outside a shared recipe")
        data["prior"] = PriorConfig(**data["prior"])
        if data.get("processor") is not None:
            data["processor"] = TabProcessor(**data["processor"])
        data["training"] = TrainingArguments(**data["training"])
        return cls(**data)


def train_stages(
    model, recipes, *, output_dir, resume_from_checkpoint=None,
    compute_metrics=None, compute_loss_func=None, output_decoder=None,
):
    """Train one head through ordered recipes with a fresh optimizer per stage.

    Only weights cross stage boundaries. Each stage owns its update budget,
    validation stream, checkpoints and portable export. Resume takes a
    stage-N/checkpoint-K directory from this run.
    """
    import random

    import numpy as np
    import torch
    import torch.distributed as dist

    from .decoding import TabOutputDecoder
    from .trainer import Trainer
    from .trainer_callback import EarlyStoppingCallback

    world = dist.get_world_size() if dist.is_initialized() else 1
    stages = [recipe.for_world_size(world).for_model(model) for recipe in recipes]
    if not stages:
        raise ValueError("Provide at least one pretraining recipe")
    root = Path(output_dir)
    directories = [root / f"stage-{i + 1}" for i in range(len(stages))]
    start = 0
    if resume_from_checkpoint is not None:
        parent = Path(resume_from_checkpoint).resolve().parent
        try:
            start = [path.resolve() for path in directories].index(parent)
        except ValueError as exc:
            raise ValueError("Resume from a stage-N/checkpoint-K under output_dir") from exc
        previous = PretrainingRecipe.load(parent / "recipe.json")
        stage = stages[start]
        if replace(previous, training=stage.training) != stage:
            raise ValueError("Resume requires the same stage recipe and prior")
    if output_decoder is None:
        output_decoder = TabOutputDecoder()
    results = []
    for i in range(start, len(stages)):
        stage, path = stages[i], directories[i]
        random.seed(stage.seed)
        np.random.seed(stage.seed % (2**32))
        torch.manual_seed(stage.seed)
        source, validation = stage.datasets()
        callbacks = []
        if stage.early_stopping_patience is not None:
            callbacks.append(EarlyStoppingCallback(stage.early_stopping_patience))
        trainer = Trainer(
            model, replace(stage.training, output_dir=path),
            train_dataset=source, eval_dataset=validation, processing_class=stage.processor,
            compute_metrics=compute_metrics, compute_loss_func=compute_loss_func,
            output_decoder=output_decoder, callbacks=callbacks,
        )
        if trainer.is_world_process_zero() and resume_from_checkpoint is None:
            stage.save(path / "recipe.json")
        results.append(trainer.train(resume_from_checkpoint=resume_from_checkpoint))
        trainer.save_model()
        model.processing_class = stage.processor
        model.output_decoder = output_decoder
        resume_from_checkpoint = None
    return tuple(results)
