"""Fine-tune native task heads on disjoint support/query episodes."""

from dataclasses import dataclass, replace
from math import ceil, isfinite

import numpy as np
import torch

from .batch import TabularBatch
from .task import (
    TableSchema,
    TabularTask,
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
    schema, frame = TableSchema.fit(X, categorical_columns, preserve_tensor=True)
    labels = (context_labels if task == "classification" else regression_targets)(y, len(frame))
    rows = getattr(frame, "iloc", frame)
    rng = np.random.default_rng(seed)
    for support, query in _splits(labels, task, max_rows, query_fraction, rng):
        table = TabularTask(
            rows[support], labels[support], rows[query], schema.categorical, labels[query]
        )
        (episode,) = TabularBatch.from_tasks([table], task=task).episodes
        yield TabularBatch(task, tuple(_views(episode, num_estimators, preprocessing, rng)))


@torch.no_grad()
def _evaluate(head, X, y, categorical, validation):
    """Score against a fresh training context using the ordinary table recipe."""
    query, labels = validation
    prediction = head.eval().predict(TabularTask(X, y, query, categorical))
    if head.task == "classification":
        predicted = prediction.labels
        expected = classification_labels(labels, len(predicted))
        return float(np.mean(predicted == expected))
    expected = regression_targets(labels, len(prediction.mean))
    return float(np.sqrt(np.mean((prediction.mean - expected) ** 2)))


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
        max_rows=512,
        query_fraction=0.2,
        num_estimators=1,
        preprocessing=None,
        categorical_columns=None,
        validation_data=None,
        seed=0,
    ) -> FineTuneResult:
        """Update trainable parameters in place with AdamW and return the history.

        Passing validation_data=(X_val, y_val) restores the best weights,
        including the original model if no epoch improves on it. Use
        training_batches and batch_loss directly for custom training loops.
        """
        if not self.supports_training or getattr(self, "task", None) not in (
            "classification",
            "regression",
        ):
            raise ValueError("Fine-tuning requires a supported classification or regression head")
        if type(epochs) is not int or epochs < 1 or not isfinite(lr) or lr <= 0:
            raise ValueError("epochs must be a positive integer and lr must be positive and finite")
        params = [p for p in self.parameters() if p.requires_grad]
        if not params or torch.is_inference_mode_enabled():
            raise ValueError(
                "Load a trainable task head with from_native_checkpoint or from_pretrained"
            )
        # AdamW moments must not inherit a release's FP16 inference dtype.
        if any(p.dtype in (torch.float16, torch.bfloat16) for p in params):
            self.float()
            params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr)
        metric = None
        losses, validation = [], []
        steps = 0
        best_epoch = best_weights = None

        def validate(epoch):
            nonlocal best_epoch, best_weights
            score = _evaluate(self, X, y, categorical_columns, validation_data)
            if not isfinite(score):
                raise FloatingPointError("Non-finite validation score")
            validation.append(score)
            if best_epoch is None or (
                score > validation[best_epoch]
                if metric == "accuracy"
                else score < validation[best_epoch]
            ):
                best_epoch = epoch
                best_weights = {
                    k: v.detach().to("cpu", copy=True) for k, v in self.state_dict().items()
                }

        self.invalidate_contexts()
        try:
            if validation_data is not None:
                metric = "accuracy" if self.task == "classification" else "rmse"
                validate(0)
            for epoch in range(epochs):
                self.train()
                total, rows = 0.0, 0
                for batch in training_batches(
                    X,
                    y,
                    task=self.task,
                    categorical_columns=categorical_columns,
                    max_rows=max_rows,
                    query_fraction=query_fraction,
                    num_estimators=num_estimators,
                    preprocessing=preprocessing,
                    seed=seed + epoch,
                ):
                    optimizer.zero_grad(set_to_none=True)
                    loss = self.batch_loss(batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite training loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    steps += 1
                    count = sum(e.query_rows for e in batch.episodes)
                    total += loss.detach().item() * count
                    rows += count
                losses.append(total / rows)
                if validation_data is not None:
                    validate(epoch + 1)
            if best_weights is not None and best_epoch != epochs:
                self.load_state_dict(best_weights)
        finally:
            optimizer.zero_grad(set_to_none=True)
            self.eval()
        return FineTuneResult(tuple(losses), steps, metric, tuple(validation), best_epoch)

    def batch_loss(self, batch):
        """Mean per query row; query targets are never passed to the network."""
        if getattr(self, "task", None) != batch.task:
            raise ValueError("batch_loss requires a matching task head")
        if any(e.y_query is None for e in batch.episodes):
            raise ValueError("Training requires y_query for every episode")
        losses = []
        for episode, result in zip(batch.episodes, self.forward_batch(batch), strict=True):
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
        return torch.cat(losses).mean()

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
