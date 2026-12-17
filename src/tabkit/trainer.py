"""One optimization loop for task heads, independent of the source of tables."""

import logging
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import batched
from math import isfinite
from time import perf_counter

import torch

from . import trainer_optimizer
from .batch import TableEpisode, TabularBatch
from .optimization import get_scheduler
from .task import TabularTask
from .training_args import TrainingArguments

logger = logging.getLogger(__name__)

Dataset = Iterable[TabularTask | TableEpisode | TabularBatch]


@dataclass(frozen=True)
class TrainResult:
    """Epoch losses weighted by query count and validation scores at recorded steps."""

    train_loss: tuple[float, ...]
    steps: int
    validation: tuple[float, ...]
    validation_steps: tuple[int, ...]
    best_step: int | None
    best_epoch: int | None


class Trainer:
    """Train a TabKit task head on table tasks, encoded episodes or prepared batches.

    train_dataset can also be a factory called with the zero-based epoch.
    Provide a finite, repeatable eval_dataset for mean query loss, or an
    eval_fn(model) for a custom metric. A fixed update budget overrides epochs.
    eval_metrics(model, step) adds measurements without changing selection.
    log_fn(metrics, step=step) receives one record per update, including
    validation at step zero when configured. Use optimizer= for a prepared
    instance, optimizers=(optimizer, scheduler) for a pair, or
    optimizer_cls_and_kwargs=(builder, kwargs) for lazy construction.
    """

    def __init__(
        self,
        model,
        args: TrainingArguments | None = None,
        *,
        train_dataset: Dataset | Callable[[int], Dataset],
        eval_dataset: Dataset | None = None,
        eval_fn: Callable | None = None,
        greater_is_better: bool = False,
        optimizer: torch.optim.Optimizer | None = None,
        optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None]
        | None = None,
        optimizer_cls_and_kwargs: tuple[Callable, dict] | None = None,
        log_fn: Callable | None = None,
        eval_metrics: Callable | None = None,
    ):
        self.model = model
        self.args = args or TrainingArguments()
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.eval_fn = eval_fn
        self.greater_is_better = greater_is_better
        supplied = sum(
            item is not None for item in (optimizer, optimizers, optimizer_cls_and_kwargs)
        )
        if supplied > 1:
            raise ValueError(
                "Supply only one of optimizer, optimizers and optimizer_cls_and_kwargs"
            )
        if supplied and self.args.optim != "adamw":
            raise ValueError("Choose either a custom optimizer or a named optim")
        self.optimizer, self.lr_scheduler = (
            optimizers if optimizers is not None else (optimizer, None)
        )
        if self.lr_scheduler is not None and self.lr_scheduler.optimizer is not self.optimizer:
            raise ValueError("The supplied scheduler must be bound to the supplied optimizer")
        self.optimizer_cls_and_kwargs = optimizer_cls_and_kwargs
        self.log_fn = log_fn
        self.eval_metrics = eval_metrics
        if eval_fn is not None and eval_dataset is not None:
            raise ValueError("Supply either eval_dataset or eval_fn")
        if eval_dataset is not None and (
            isinstance(eval_dataset, Iterator) or getattr(eval_dataset, "is_infinite", False)
        ):
            raise ValueError("Use a finite, repeatable eval_dataset, e.g. a list of held-out tasks")
        if self.args.max_steps is None and getattr(train_dataset, "is_infinite", False):
            raise ValueError("Set max_steps for an infinite training stream")
        if eval_fn is None and eval_dataset is None:
            if eval_metrics is not None:
                raise ValueError("Additional metrics require eval_dataset or eval_fn")
            if self.args.load_best_model_at_end:
                raise ValueError("Restoring the best weights requires validation data")

    @property
    def optimizers(self):
        """Expose individual optimizer branches for inspection by existing callers."""
        if self.optimizer is None:
            return ()
        return getattr(self.optimizer, "optimizers", (self.optimizer,))

    @staticmethod
    def get_optimizer_cls_and_kwargs(args, model=None):
        """Return the registered optimizer class or factory and its keyword arguments."""
        return trainer_optimizer.get_optimizer_cls_and_kwargs(args, model)

    def get_decay_parameter_names(self, model):
        """Override to change which standard optimizer parameters receive decay."""
        return trainer_optimizer.decay_parameter_names(model)

    def create_optimizer(self, model=None):
        """Construct an optimizer once, after device placement and freezing."""
        if self.optimizer is None:
            model = self.model if model is None else model
            builder, kwargs = self.optimizer_cls_and_kwargs or self.get_optimizer_cls_and_kwargs(
                self.args, model
            )
            self.optimizer = trainer_optimizer.build_optimizer(
                model, builder, kwargs, self.get_decay_parameter_names
            )
        return self.optimizer

    def create_scheduler(self, num_training_steps, optimizer=None):
        """Keep a supplied scheduler or create one over all parameter groups."""
        if self.lr_scheduler is None:
            self.lr_scheduler = get_scheduler(
                self.args.lr_scheduler_type,
                self.create_optimizer() if optimizer is None else optimizer,
                num_training_steps=num_training_steps,
                num_warmup_steps=self.args.get_warmup_steps(num_training_steps or 0),
                lr_end_factor=self.args.lr_end_factor,
            )
        return self.lr_scheduler

    def create_optimizer_and_scheduler(self, num_training_steps):
        self.create_optimizer()
        self.create_scheduler(num_training_steps)

    def _batches(self, dataset: Dataset) -> Iterator[TabularBatch]:
        for group in batched(dataset, self.args.batch_size):
            if not all(isinstance(item, type(group[0])) for item in group):
                raise TypeError("Each batch must use one representation for all tables")
            first = group[0]
            if isinstance(first, TabularBatch):
                if self.args.batch_size != 1:
                    raise ValueError("Leave batch_size=1 for preassembled TabularBatch inputs")
                yield first
            elif isinstance(first, TableEpisode):
                if any(bool(ep.classes) != (self.model.task == "classification") for ep in group):
                    raise ValueError("Episode task differs from model task")
                yield TabularBatch(self.model.task, group)
            elif isinstance(first, TabularTask):
                yield TabularBatch.from_tasks(group, task=self.model.task)
            else:
                raise TypeError("Expected TabularTask, TableEpisode or TabularBatch")

    def compute_loss(self, batch: TabularBatch) -> torch.Tensor:
        """Override for a custom objective. The default is the mean over query rows."""
        return self.model.batch_loss(batch)

    @torch.no_grad()
    def evaluate(self) -> float:
        training = self.model.training
        self.model.eval()
        try:
            if self.eval_fn is not None:
                score = float(self.eval_fn(self.model))
            else:
                if self.eval_dataset is None:
                    raise ValueError("Provide eval_dataset or eval_fn for evaluation")
                total, rows = 0.0, 0
                for batch in self._batches(self.eval_dataset):
                    count = sum(e.query_rows for e in batch.episodes)
                    total += self.compute_loss(batch).item() * count
                    rows += count
                if not rows:
                    raise ValueError("Empty evaluation dataset")
                score = total / rows
            if not isfinite(score):
                raise FloatingPointError("Non-finite validation score")
            return score
        finally:
            self.model.train(training)

    @torch.enable_grad()
    def train(self) -> TrainResult:
        model, args = self.model, self.args
        if not getattr(model, "supports_training", False) or getattr(model, "task", None) not in (
            "classification",
            "regression",
        ):
            raise ValueError("Training requires a supported classification or regression head")
        params = [p for p in model.parameters() if p.requires_grad]
        if not params or torch.is_inference_mode_enabled():
            raise ValueError("Training requires trainable parameters outside inference mode")
        # Do not initialize AdamW moments in a checkpoint's inference dtype.
        if any(p.dtype in (torch.float16, torch.bfloat16) for p in params):
            model.float()
            params = [p for p in model.parameters() if p.requires_grad]
        self.create_optimizer_and_scheduler(args.max_steps)
        metric_schedule = isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
        has_eval = self.eval_dataset is not None or self.eval_fn is not None
        if metric_schedule and not has_eval:
            raise ValueError("ReduceLROnPlateau requires evaluation data or eval_fn")

        losses, validation, validation_steps = [], [], []
        epoch = steps = tables = 0
        train_seconds = 0.0
        metrics = {}
        best_epoch = best_step = best_score = best_weights = None

        def report():
            nonlocal metrics
            if self.log_fn is not None and metrics:
                self.log_fn(metrics, step=steps)
            metrics = {}

        def validate():
            nonlocal best_epoch, best_step, best_score, best_weights
            score = self.evaluate()
            if steps and metric_schedule:
                self.lr_scheduler.step(score)
            logger.info("step %d | validation %.5f", steps, score)
            metrics["eval/score" if self.eval_fn else "eval/loss"] = score
            if self.eval_metrics is not None:
                training = model.training
                model.eval()
                try:
                    with torch.no_grad():
                        metrics.update(self.eval_metrics(model, steps))
                finally:
                    model.train(training)
            validation.append(score)
            validation_steps.append(steps)
            if best_score is None or (
                score > best_score if self.greater_is_better else score < best_score
            ):
                best_epoch, best_step, best_score = epoch, steps, score
                if args.load_best_model_at_end:
                    best_weights = {
                        k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                    }

        model.invalidate_contexts()
        try:
            if has_eval:
                validate()
                report()
            while True:
                dataset = self.train_dataset
                if callable(dataset):
                    dataset = dataset(epoch)
                epoch += 1
                model.train()
                total, rows = 0.0, 0
                for batch in self._batches(dataset):
                    if metrics:
                        report()
                    start = perf_counter()
                    self.optimizer.zero_grad(set_to_none=True)
                    loss = self.compute_loss(batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite training loss")
                    loss.backward()
                    # Check the global norm before any parameter update.
                    norm = torch.nn.utils.clip_grad_norm_(
                        params, args.max_grad_norm, error_if_nonfinite=True
                    )
                    if self.log_fn is not None:
                        lr = float(self.optimizer.param_groups[0]["lr"])
                    self.optimizer.step()
                    if not metric_schedule:
                        self.lr_scheduler.step()
                    steps += 1
                    count = sum(e.query_rows for e in batch.episodes)
                    value = loss.detach().item()
                    total += value * count
                    tables += len(batch.episodes)
                    if self.log_fn is not None:
                        train_seconds += perf_counter() - start
                        metrics = {
                            "train/loss": value,
                            "train/learning_rate": lr,
                            "train/grad_norm": norm.item(),
                            "train/tables": tables,
                            "train/seconds": train_seconds,
                        }
                    rows += count
                    if has_eval and args.eval_steps and steps % args.eval_steps == 0:
                        validate()
                    # Keep the last update until epoch-end validation can join
                    # the same record. Scheduled checks can be logged immediately.
                    if not has_eval or validation_steps[-1] == steps:
                        report()
                    if steps == args.max_steps:
                        break
                if not rows:
                    raise ValueError(
                        "Empty or exhausted train_dataset. Supply a repeatable source or epoch factory"
                    )
                losses.append(total / rows)
                finished = (
                    steps == args.max_steps if args.max_steps is not None else epoch == args.epochs
                )
                if (
                    has_eval
                    and (args.eval_steps is None or finished)
                    and validation_steps[-1] != steps
                ):
                    validate()
                report()
                if finished:
                    break
            if best_weights is not None and best_step != steps:
                model.load_state_dict(best_weights)
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            model.eval()
        return TrainResult(
            tuple(losses), steps, tuple(validation), tuple(validation_steps), best_step, best_epoch
        )
