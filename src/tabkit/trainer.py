"""One optimization loop for task heads, independent of the source of tables."""

import logging
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import batched, chain, islice
from math import isfinite
from time import perf_counter

import torch

from . import trainer_optimizer
from .batch import TableEpisode, TabularBatch
from .optimization import get_scheduler
from .task import TabularTask
from .trainer_callback import (
    EvaluationCallback,
    LoggingCallback,
    TrainerCallback,
    TrainerControl,
    TrainerState,
)
from .trainer_checkpoint import load_checkpoint, restore_rng, rng_state, save_checkpoint
from .trainer_runtime import TrainingRuntime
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
        callbacks: Iterable[TrainerCallback] = (),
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
        self.state = TrainerState()
        self.callbacks = []
        if eval_metrics is not None:
            self.callbacks.append(EvaluationCallback(eval_metrics))
        self.callbacks.extend(callbacks)
        if log_fn is not None:
            self.callbacks.append(LoggingCallback(log_fn))
        self.has_eval = eval_dataset is not None or eval_fn is not None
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

    def _event(self, event, **kwargs):
        if self.runtime.rank == 0:
            for callback in self.callbacks:
                getattr(callback, event)(
                    self.args, self.state, self.control, model=self.model, **kwargs
                )
        if event in self.sync_events:
            self.control = self.runtime.broadcast(self.control)

    @torch.no_grad()
    def _validate(self, metrics):
        model, state = self.model, self.state
        step = state.global_step
        training = model.training
        model.eval()
        try:
            score = self.runtime.broadcast(self.evaluate() if self.runtime.rank == 0 else None)
            if step and self.metric_schedule:
                self.lr_scheduler.step(score)
            if self.runtime.rank == 0:
                logger.info("step %d | validation %.5f", step, score)
            metrics["eval/score" if self.eval_fn else "eval/loss"] = score
            state.validation.append(score)
            state.validation_steps.append(step)
            best = state.best_score
            if best is None or (score > best if self.greater_is_better else score < best):
                state.best_epoch, state.best_step, state.best_score = state.epoch, step, score
                if self.args.load_best_model_at_end:
                    self.best_weights = {
                        k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                    }
            self._event(
                "on_evaluate",
                score=score,
                metrics=metrics,
                greater_is_better=self.greater_is_better,
            )
        finally:
            model.train(training)

    def _report(self, metrics):
        if self.control.should_evaluate:
            self._validate(metrics)
        if self.control.should_log:
            self._event("on_log", metrics=metrics)
        if self.control.should_save:
            path = save_checkpoint(self)
            self._event("on_save", checkpoint=path)

    def _epoch_batches(self, resume_rng):
        state, runtime = self.state, self.runtime
        if resume_rng is None:
            state.epoch += 1
            state.batches_seen = state.epoch_rows = 0
            state.epoch_loss_sum = 0.0
            self.epoch_rng = rng_state(runtime.device)
        else:
            restore_rng(self.epoch_rng, runtime.device)
        dataset = self.train_dataset
        if callable(dataset):
            dataset = dataset(state.epoch - 1)
        batches, stride = runtime.stream(dataset, self._batches)
        if resume_rng is not None:
            skipped = sum(1 for _ in islice(batches, state.batches_seen))
            if skipped != state.batches_seen:
                raise ValueError("Cannot replay train_dataset up to the saved batch")
            restore_rng(resume_rng, runtime.device)
        return batches, stride

    def _train_epoch(self, resume_rng):
        state, args = self.state, self.args
        self.model.train()
        batches, stride = self._epoch_batches(resume_rng)
        last_epoch = args.max_steps is None and state.epoch == args.epochs
        pending = None
        while state.global_step != args.max_steps:
            source = batches if pending is None else chain((pending,), batches)
            window, consumed = self.runtime.window(source, stride)
            pending = None
            if not window:
                break
            state.batches_seen += consumed
            start = perf_counter()
            lr = float(self.optimizer.param_groups[0]["lr"])
            result = self.runtime.update(window, self.optimizer)
            if result is None:
                # A scaled FP16 gradient overflow consumed data but did not update the model.
                continue
            if not self.metric_schedule:
                self.lr_scheduler.step()
            total, rows, tables, norm = result
            state.global_step += 1
            step = state.global_step
            state.epoch_loss_sum += total
            state.epoch_rows += rows
            state.tables += tables
            state.query_rows += rows
            state.train_seconds += perf_counter() - start
            metrics = {
                "train/loss": total / rows,
                "train/learning_rate": lr,
                "train/grad_norm": norm,
                "train/tables": state.tables,
                "train/query_rows": state.query_rows,
                "train/seconds": state.train_seconds,
            }
            scheduled = self.has_eval and bool(args.eval_steps and step % args.eval_steps == 0)
            self.control = TrainerControl(
                should_log=step % args.logging_steps == 0 or scheduled,
                should_evaluate=scheduled,
                should_save=bool(args.save_steps and step % args.save_steps == 0),
                should_training_stop=step == args.max_steps,
            )
            self._event("on_step_end", metrics=metrics)
            finished = self.control.should_training_stop or step == args.max_steps
            # Probe only if an epoch-end check may need to join this log.
            # Never pull the next table beyond a fixed optimizer budget.
            if (
                self.has_eval
                and not finished
                and not scheduled
                and (args.eval_steps is None or last_epoch)
            ):
                pending = next(batches, None)
                if pending is None:
                    self.control.should_evaluate = True
            if finished and self.has_eval:
                self.control.should_evaluate = True
            if self.control.should_evaluate:
                self.control.should_log = True
            self._report(metrics)
            if self.control.should_training_stop:
                break
        if not state.epoch_rows:
            raise ValueError(
                "Empty or exhausted train_dataset. Supply a repeatable source or epoch factory"
            )
        state.train_loss.append(state.epoch_loss_sum / state.epoch_rows)
        return (
            self.control.should_training_stop or state.global_step == args.max_steps or last_epoch
        )

    @torch.enable_grad()
    def train(self, resume_from_checkpoint=None) -> TrainResult:
        """Train or continue from a checkpoint directory using the same replayable source."""
        model, args = self.model, self.args
        if not getattr(model, "supports_training", False) or getattr(model, "task", None) not in (
            "classification",
            "regression",
        ):
            raise ValueError("Training requires a supported classification or regression head")
        params = [p for p in model.parameters() if p.requires_grad]
        if not params or torch.is_inference_mode_enabled():
            raise ValueError("Training requires trainable parameters outside inference mode")
        if any(p.dtype in (torch.float16, torch.bfloat16) for p in params):
            model.float()
        self.runtime = TrainingRuntime(model, args, self.compute_loss)
        self.create_optimizer_and_scheduler(args.max_steps)
        self.metric_schedule = isinstance(
            self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
        )
        if self.metric_schedule and not self.has_eval:
            raise ValueError("ReduceLROnPlateau requires evaluation data or eval_fn")
        # Only synchronize controls for events handled by user callbacks.
        events = {
            name
            for name in vars(TrainerCallback)
            if name.startswith("on_")
            for cb in self.callbacks
            if not isinstance(cb, (LoggingCallback, EvaluationCallback))
            and getattr(type(cb), name) is not getattr(TrainerCallback, name)
        }
        self.sync_events = self.runtime.broadcast(events) if self.runtime.world_size > 1 else set()
        self.state, self.control = TrainerState(), TrainerControl()
        self.best_weights = None
        self.epoch_rng = None
        model.invalidate_contexts()
        try:
            resume_rng = None
            if resume_from_checkpoint is not None:
                resume_rng = load_checkpoint(self, resume_from_checkpoint)
            self._event("on_train_begin", has_eval=self.has_eval)
            if self.has_eval and resume_rng is None:
                self.control.should_evaluate = self.control.should_log = True
                self._report({})
            if self.state.epoch == 0:
                resume_rng = None
            while not self.control.should_training_stop:
                if self._train_epoch(resume_rng):
                    break
                resume_rng = None
            state = self.state
            if self.best_weights is not None and state.best_step != state.global_step:
                model.load_state_dict(self.best_weights)
            self._event("on_train_end")
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            model.eval()
        return TrainResult(
            tuple(state.train_loss),
            state.global_step,
            tuple(state.validation),
            tuple(state.validation_steps),
            state.best_step,
            state.best_epoch,
        )
