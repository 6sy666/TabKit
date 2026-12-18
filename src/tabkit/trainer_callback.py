"""Trainer events, update scheduling and validation-based stopping."""

from dataclasses import dataclass, field
from math import isfinite


@dataclass
class TrainerState:
    """Training progress. Epoch is one-based during training and zero at initialization."""

    global_step: int = 0
    epoch: int = 0
    batches_seen: int = 0
    tables: int = 0
    query_rows: int = 0
    train_seconds: float = 0.0
    epoch_loss_sum: float = 0.0
    epoch_rows: int = 0
    train_loss: list[float] = field(default_factory=list)
    validation: list[float] = field(default_factory=list)
    validation_steps: list[int] = field(default_factory=list)
    log_history: list[dict] = field(default_factory=list)
    best_score: float | None = None
    best_step: int | None = None
    best_epoch: int | None = None


@dataclass
class TrainerControl:
    """Callbacks may change the actions for the current update in place."""

    should_log: bool = False
    should_evaluate: bool = False
    should_save: bool = False
    should_training_stop: bool = False


class TrainerCallback:
    """Events run on the main process. Treat args, state and model as read-only."""

    def on_train_begin(self, args, state, control, **kwargs):
        pass

    def on_step_end(self, args, state, control, **kwargs):
        pass

    def on_evaluate(self, args, state, control, *, score, metrics, **kwargs):
        pass

    def on_log(self, args, state, control, *, metrics, **kwargs):
        pass

    def on_save(self, args, state, control, *, checkpoint, **kwargs):
        pass

    def on_train_end(self, args, state, control, **kwargs):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        pass


class EarlyStoppingCallback(TrainerCallback):
    """Stop after patience consecutive checks without an improvement beyond threshold."""

    def __init__(self, patience=3, threshold=0.0):
        if type(patience) is not int or patience < 1:
            raise ValueError("patience must be a positive integer")
        if not isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        self.patience = patience
        self.threshold = threshold
        self.best = None
        self.wait = 0

    def on_train_begin(self, args, state, control, *, has_eval, **kwargs):
        if not has_eval:
            raise ValueError("Early stopping requires validation data or eval_fn")
        if not state.global_step:
            self.best, self.wait = None, 0

    def on_evaluate(self, args, state, control, *, score, greater_is_better, **kwargs):
        value = score if greater_is_better else -score
        if self.best is None or value > self.best + self.threshold:
            self.best, self.wait = value, 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                control.should_training_stop = True

    def state_dict(self):
        return {"best": self.best, "wait": self.wait}

    def load_state_dict(self, state):
        self.best, self.wait = state["best"], state["wait"]


class LoggingCallback(TrainerCallback):
    def __init__(self, log_fn):
        self.log_fn = log_fn

    def on_log(self, args, state, control, *, metrics, **kwargs):
        self.log_fn(metrics, step=state.global_step)


class EvaluationCallback(TrainerCallback):
    def __init__(self, eval_metrics):
        self.eval_metrics = eval_metrics

    def on_evaluate(self, args, state, control, *, metrics, model, **kwargs):
        metrics.update(self.eval_metrics(model, state.global_step))
