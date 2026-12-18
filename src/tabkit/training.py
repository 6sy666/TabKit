"""Fine-tune native task heads on disjoint support/query episodes."""

from dataclasses import dataclass, replace
from math import ceil

import numpy as np
import torch

from .batch import TabBatch, tensor_targets
from .tab_tensor import TabTensor
from .task import (
    TabSchema,
    TabTask,
    classification_labels,
    context_labels,
    regression_targets,
)


@dataclass(frozen=True)
class FineTuneResult:
    """Validation includes the pretrained baseline at epoch zero, if requested."""

    train_loss: tuple[float, ...]
    steps: int
    metric: str | None
    validation: tuple[float, ...]
    best_epoch: int | None


def _splits(labels, task, max_rows, query_fraction, rng):
    """Shuffle each epoch and reserve one support example per class.

    Rare classes may have only one row. Reuse their support example across
    chunks rather than leaking that label or dropping the whole chunk.
    """
    order = rng.permutation(len(labels))
    if task == "classification":
        if isinstance(labels, torch.Tensor):
            shuffled = labels[torch.as_tensor(order, device=labels.device)]
            levels, codes = torch.unique(shuffled, sorted=True, return_inverse=True)
            if len(levels) < 2:
                raise ValueError("Classification requires at least two context classes")
            first = codes.new_full((len(levels),), len(labels))
            first.scatter_reduce_(
                0, codes, torch.arange(len(labels), device=codes.device), reduce="amin"
            )
            # The seeded split generator only needs one anchor position per class.
            first = first.tolist()
        else:
            _, first = np.unique(labels[order], return_index=True)
        anchors = order[first]
        order = np.delete(order, first)
    else:
        anchors = order[:2]
        order = order[2:]
    capacity = max_rows - len(anchors)
    if capacity < 1 or not len(order):
        raise ValueError("Need room for support rows and at least one disjoint query")
    for chunk in np.array_split(order, ceil(len(order) / capacity)):
        size = min(len(chunk), max(1, round((len(chunk) + len(anchors)) * query_fraction)))
        yield rng.permutation(np.concatenate((anchors, chunk[size:]))), chunk[:size]


def _views(episode, count, preprocessing, rng):
    from .preprocessing import NumericalViews

    # Fit on support rows only. Permute target IDs consistently on both sides.
    x, y, target = episode.x, episode.y_context, episode.y_query
    numeric = ~episode.categorical
    values = x[:, numeric].double()
    if values.size(1):
        views = NumericalViews(preprocessing, count, seed=int(rng.integers(2**31)))
        transformed = views.fit(values[: len(y)]).transform(values)
    else:
        transformed = (None,) * count
    for view in transformed:
        features = x.clone()
        if view is not None:
            features[:, numeric] = view.to(x)
        order = torch.as_tensor(rng.permutation(x.size(1)), device=x.device)
        classes = episode.classes
        support, query = y, target
        if classes:
            perm = rng.permutation(len(classes))
            ids = torch.as_tensor(perm, device=x.device)
            support, query = ids[y], ids[target]
            classes = tuple(classes[j] for j in perm.argsort())
        yield replace(
            episode,
            x=features[:, order],
            categorical=episode.categorical[order],
            y_context=support,
            y_query=query,
            classes=classes,
        )


def training_batches(
    X,
    y,
    *,
    task,
    categorical_columns=None,
    max_rows=512,
    query_fraction=0.2,
    num_estimators=1,
    preprocessing=None,
    seed=0,
):
    """Yield one epoch of independently augmented, labeled table batches.

    Each step uses at most max_rows per member, including support and query.
    The same seed reproduces the same partitions, columns and class permutations.
    """
    from .processing_config import PreprocessingConfig

    if task not in ("classification", "regression"):
        raise ValueError("Expected classification or regression")
    if type(max_rows) is not int or max_rows < 3 or not 0 < query_fraction < 1:
        raise ValueError("Require max_rows >= 3 and 0 < query_fraction < 1")
    if type(num_estimators) is not int or num_estimators < 1:
        raise ValueError("num_estimators must be a positive integer")
    if preprocessing is None:
        preprocessing = PreprocessingConfig(transforms=("identity",))
    elif isinstance(preprocessing, dict):
        preprocessing = PreprocessingConfig(**preprocessing)
    elif not isinstance(preprocessing, PreprocessingConfig):
        raise TypeError("preprocessing must be a PreprocessingConfig or dict")
    if isinstance(X, torch.Tensor):
        X = TabTensor.from_tensor(
            X, categorical_columns=range(X.size(1)) if X.ndim == 2 and X.dtype == torch.bool else ()
        )
    schema, frame = TabSchema.fit(X, categorical_columns, preserve_tensor=True)
    if isinstance(y, torch.Tensor):
        labels = tensor_targets(y, len(frame), task)
    else:
        validate = context_labels if task == "classification" else regression_targets
        labels = validate(y, len(frame))
    rows = getattr(frame, "iloc", frame)
    rng = np.random.default_rng(seed)
    for support, query in _splits(labels, task, max_rows, query_fraction, rng):
        table = TabTask(
            rows[support], labels[support], rows[query], schema.categorical, labels[query]
        )
        (episode,) = TabBatch.from_tasks([table], task=task).episodes
        yield TabBatch(task, tuple(_views(episode, num_estimators, preprocessing, rng)))


@torch.no_grad()
def _evaluate(head, X, y, categorical, validation):
    """Score against a fresh training context using the ordinary table recipe."""
    query, labels = validation
    prediction = head.eval().predict(TabTask(X, y, query, categorical))
    if head.task == "classification":
        predicted = prediction.labels
        expected = classification_labels(labels, len(predicted))
        return float(np.mean(predicted == expected))
    point = prediction if isinstance(prediction, np.ndarray) else prediction.mean
    expected = regression_targets(labels, len(point))
    return float(np.sqrt(np.mean((point - expected) ** 2)))


class FineTuningMixin:
    """Training uses a joint forward without the estimator's frozen weights or cache."""

    supports_training = True

    @torch.enable_grad()
    def finetune(
        self,
        X,
        y,
        *,
        epochs=1,
        lr=1e-5,
        optim="adamw",
        max_rows=512,
        query_fraction=0.2,
        num_estimators=1,
        preprocessing=None,
        categorical_columns=None,
        validation_data=None,
        seed=0,
        log_fn=None,
        training_args=None,
        callbacks=(),
        resume_from_checkpoint=None,
    ) -> FineTuneResult:
        """Update trainable parameters with a registered optimizer (default AdamW).

        By default validation_data=(X_val, y_val) restores the best weights.
        Supplying training_args replaces the short-form optimization and
        model selection defaults. Use
        training_batches and batch_loss directly for custom training loops.
        """
        from .trainer import Trainer
        from .training_args import TrainingArguments

        def batches(epoch):
            return training_batches(
                X, y, task=self.task, categorical_columns=categorical_columns,
                max_rows=max_rows, query_fraction=query_fraction,
                num_estimators=num_estimators, preprocessing=preprocessing, seed=seed + epoch,
            )

        metric = None
        if validation_data is not None:
            metric = "accuracy" if self.task == "classification" else "rmse"

        def evaluate(head):
            return _evaluate(head, X, y, categorical_columns, validation_data)

        if training_args is not None and (epochs != 1 or lr != 1e-5 or optim != "adamw"):
            raise ValueError("Use training_args or epochs, lr and optim")
        result = Trainer(
            self,
            training_args or TrainingArguments(
                epochs=epochs, learning_rate=lr, optim=optim,
                load_best_model_at_end=validation_data is not None,
            ),
            train_dataset=batches,
            eval_fn=evaluate if validation_data is not None else None,
            greater_is_better=metric == "accuracy",
            log_fn=log_fn,
            callbacks=callbacks,
        ).train(resume_from_checkpoint=resume_from_checkpoint)
        return FineTuneResult(
            result.train_loss, result.steps, metric, result.validation, result.best_epoch
        )

    def batch_loss(self, batch, *, return_outputs=False):
        """Mean per query row, optionally returning the same forward's episode scores."""
        if getattr(self, "task", None) != batch.task:
            raise ValueError("batch_loss requires a matching task head")
        if any(e.y_query is None for e in batch.episodes):
            raise ValueError("Training requires y_query for every episode")
        losses = []
        outputs = self.forward_batch(batch)
        for episode, result in zip(batch.episodes, outputs, strict=True):
            # Accumulate losses in at least FP32, including under autocast.
            if result.dtype in (torch.float16, torch.bfloat16):
                result = result.float()
            target = episode.y_query.to(result.device)
            if batch.task == "classification":
                count = len(episode.classes)
                if count > result.size(-1):
                    raise ValueError("Class count exceeds the native head width")
                loss = torch.nn.functional.cross_entropy(
                    result[:, :count], target, reduction="none"
                )
            else:
                loss = self._regression_loss(result, target.to(result))
            losses.append(loss)
        mean = torch.cat(losses).mean()
        return (mean, outputs) if return_outputs else mean

    def _regression_loss(self, scores, target):
        """One loss per row using the same grid exposed by forward_tables."""
        if self.regression_output == "mean":
            return (scores.reshape_as(target) - target).square()
        if self.regression_output == "quantiles":
            levels = self.output_levels(scores.size(-1), scores.device).to(scores)
            error = target[:, None] - scores
            return torch.maximum(levels * error, (levels - 1) * error).mean(-1)
        if self.regression_output == "bucket_logits":
            borders = self.output_borders(scores.device)
            if borders is None or borders.shape != (scores.size(-1) + 1,):
                raise ValueError("Expected one more bucket border than regression logits")
            bins = torch.bucketize(target.contiguous(), borders[1:-1].to(scores))
            return torch.nn.functional.cross_entropy(scores, bins, reduction="none")
        raise NotImplementedError(f"Missing regression loss for {self.regression_output!r}")
