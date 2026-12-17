"""Settings shared by training on table streams and on finite datasets."""

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from .trainer_optimizer import list_optimizers


@dataclass(frozen=True, kw_only=True)
class TrainingArguments:
    """Use epochs for finite data or max_steps for a fixed update budget.

    batch_size counts independent tasks per device and microbatch. Leave it at one for
    sources that already emit TabularBatch objects. optim="muon_adamw"
    applies Kumo's parameter split. Scheduling is independent of the
    optimizer. Set max_steps to use the linear or cosine schedule.
    """

    epochs: int = 1
    max_steps: int | None = None
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    bf16: bool = False
    fp16: bool = False
    output_dir: str | Path = "results/training"
    save_steps: int | None = None
    logging_steps: int = 1
    optim: str = "adamw"
    optim_args: dict = field(default_factory=dict)
    learning_rate: float = 1e-5
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    weight_decay: float = 0.01
    lr_scheduler_type: str = "constant"
    warmup_ratio: float = 0.0
    warmup_steps: int | float = 0
    lr_end_factor: float = 0.0
    max_grad_norm: float = 1.0
    eval_steps: int | None = None
    load_best_model_at_end: bool = False

    def __post_init__(self):
        if self.bf16 and self.fp16:
            raise ValueError("Choose only one of bf16 and fp16")
        for key in (
            "epochs",
            "batch_size",
            "gradient_accumulation_steps",
            "logging_steps",
            "max_steps",
            "eval_steps",
            "save_steps",
        ):
            value = getattr(self, key)
            if value is None and key in ("max_steps", "eval_steps", "save_steps"):
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("learning_rate", "max_grad_norm", "adam_epsilon"):
            value = getattr(self, key)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be positive and finite")
        if self.optim not in list_optimizers():
            raise ValueError(f"Unknown optim {self.optim!r}. Choose from {list_optimizers()}")
        if not isinstance(self.optim_args, dict):
            raise TypeError("optim_args must be a dictionary of optimizer keyword arguments")
        if self.optim_args.keys() & {"params", "model", "lr", "weight_decay"}:
            raise ValueError(
                "Use learning_rate and weight_decay directly. Trainer supplies the parameters"
            )
        if not 0 <= self.adam_beta1 < 1 or not 0 <= self.adam_beta2 < 1:
            raise ValueError("adam_beta1 and adam_beta2 must be in [0, 1)")
        if not isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative and finite")
        if self.lr_scheduler_type not in ("constant", "linear", "cosine"):
            raise ValueError("lr_scheduler_type must be 'constant', 'linear' or 'cosine'")
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("warmup_ratio must be in [0, 1)")
        if self.warmup_steps and self.warmup_ratio:
            raise ValueError("Supply only one of warmup_steps and warmup_ratio")
        if not (
            type(self.warmup_steps) is int
            and self.warmup_steps >= 0
            or type(self.warmup_steps) is float
            and 0 <= self.warmup_steps < 1
        ):
            raise ValueError("warmup_steps must be a nonnegative integer or a fraction in [0, 1)")
        if not 0 <= self.lr_end_factor <= 1:
            raise ValueError("lr_end_factor must be in [0, 1]")
        if self.lr_scheduler_type != "constant" and self.max_steps is None:
            raise ValueError(f"Set max_steps for a {self.lr_scheduler_type} schedule")
        if self.lr_scheduler_type == "constant" and (
            self.warmup_ratio or self.warmup_steps or self.lr_end_factor
        ):
            raise ValueError("Warmup and lr_end_factor require a linear or cosine schedule")

    def get_warmup_steps(self, num_training_steps: int) -> int:
        """Use Kumo's rounding convention for fractional warmup."""
        if self.warmup_steps >= 1:
            return int(self.warmup_steps)
        return round((self.warmup_steps or self.warmup_ratio) * num_training_steps)
