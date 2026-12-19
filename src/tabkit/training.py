"""Fine-tune native task heads on disjoint support/query episodes."""

from dataclasses import dataclass, replace
from math import ceil

import numpy as np
import torch

from .batch import TabBatch, tensor_targets
from .losses import compute_batch_loss
from .processing_io import USE_SAVED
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


def _augment(episode, features, rng):
    """Permute columns and label IDs consistently across support and query rows."""
    order = torch.as_tensor(rng.permutation(features.size(1)), device=features.device)
    classes = episode.classes
    support, query = episode.y_context, episode.y_query
    if classes:
        perm = rng.permutation(len(classes))
        ids = torch.as_tensor(perm, device=features.device)
        support, query = ids[support], ids[query]
        classes = tuple(classes[j] for j in perm.argsort())
    return replace(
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
    processing_class=None,
    seed=0,
):
    """Yield one epoch of independently augmented, labeled table batches.

    Each step uses at most max_rows per member, including support and query.
    The same seed reproduces the same partitions, columns and class permutations.
    """
    from .processing import TabProcessor, feature_views
    from .processing_config import PreprocessingConfig

    if task not in ("classification", "regression"):
        raise ValueError("Expected classification or regression")
    if type(max_rows) is not int or max_rows < 3 or not 0 < query_fraction < 1:
        raise ValueError("Require max_rows >= 3 and 0 < query_fraction < 1")
    if type(num_estimators) is not int or num_estimators < 1:
        raise ValueError("num_estimators must be a positive integer")
    rng = np.random.default_rng(seed)
    view_seed = rng
    if isinstance(processing_class, TabProcessor) and processing_class.preprocessing is not None:
        if preprocessing is not None:
            raise ValueError("Specify preprocessing only once")
        # Fit the complete member schedule together after encoding the table.
        preprocessing = processing_class.preprocessing
        view_seed = processing_class.seed
        processing_class = replace(processing_class, preprocessing=None)
    elif preprocessing is None and processing_class is None:
        preprocessing = PreprocessingConfig(transforms=("identity",))
    elif isinstance(preprocessing, dict):
        preprocessing = PreprocessingConfig(**preprocessing)
    elif preprocessing is not None and not isinstance(preprocessing, PreprocessingConfig):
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
    for support, query in _splits(labels, task, max_rows, query_fraction, rng):
        table = TabTask(
            rows[support], labels[support], rows[query], schema.categorical, labels[query]
        )
        (episode,) = TabBatch.from_tasks(
            [table], task=task, processing_class=processing_class
        ).episodes
        views = feature_views(episode, preprocessing, num_estimators, seed=view_seed)
        yield TabBatch(task, tuple(_augment(episode, x, rng) for x in views))


@torch.no_grad()
def _evaluate(head, X, y, categorical, validation, processing_class, output_decoder, inference_recipe):
    """Validate with the explicit training processor or the fitted table recipe."""
    query, labels = validation
    table = TabTask(X, y, query, categorical)
    head.eval()
    if inference_recipe is not None:
        from .trainer_evaluation import estimator_prediction

        scores, classes = estimator_prediction(head, inference_recipe, table)
        prediction = np.asarray(classes)[scores.argmax(-1)] if classes else scores
    elif processing_class is not None or output_decoder is not None:
        from .decoding import TabOutputDecoder

        decoder = output_decoder or TabOutputDecoder()
        if head.task == "regression" and isinstance(decoder, TabOutputDecoder):
            decoder = replace(decoder, original_units=True)
        output = head.forward_episode(table, processing_class=processing_class, output_decoder=decoder)
        scores = output.scores.float().cpu().numpy()
        prediction = output.classes[scores.argmax(-1)] if head.task == "classification" else scores
    else:
        prediction = head.predict(table)
    if head.task == "classification":
        predicted = prediction if isinstance(prediction, np.ndarray) else prediction.labels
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
        processing_class=USE_SAVED,
        output_decoder=USE_SAVED,
        inference_recipe=USE_SAVED,
        compute_loss_func=None,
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

        if processing_class is USE_SAVED:
            processing_class = self.processing_class
        if output_decoder is USE_SAVED:
            output_decoder = self.output_decoder

        def batches(epoch):
            return training_batches(
                X, y, task=self.task, categorical_columns=categorical_columns,
                max_rows=max_rows, query_fraction=query_fraction,
                num_estimators=num_estimators, preprocessing=preprocessing,
                processing_class=processing_class, seed=seed + epoch,
            )

        metric = None
        if validation_data is not None:
            metric = "accuracy" if self.task == "classification" else "rmse"

        def evaluate(head):
            return _evaluate(
                head, X, y, categorical_columns, validation_data, processing_class, output_decoder,
                trainer.inference_recipe,
            )

        if training_args is not None and (epochs != 1 or lr != 1e-5 or optim != "adamw"):
            raise ValueError("Use training_args or epochs, lr and optim")
        trainer = Trainer(
            self,
            training_args or TrainingArguments(
                epochs=epochs, learning_rate=lr, optim=optim,
                load_best_model_at_end=validation_data is not None,
            ),
            train_dataset=batches,
            processing_class=processing_class,
            compute_loss_func=compute_loss_func,
            output_decoder=output_decoder,
            inference_recipe=inference_recipe,
            eval_fn=evaluate if validation_data is not None else None,
            greater_is_better=metric == "accuracy",
            log_fn=log_fn,
            callbacks=callbacks,
        )
        result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        self.processing_class = processing_class
        self.output_decoder = output_decoder
        self.inference_recipe = trainer.inference_recipe
        return FineTuneResult(
            result.train_loss, result.steps, metric, result.validation, result.best_epoch
        )

    def batch_loss(self, batch, *, return_outputs=False, compute_loss_func=None):
        """Mean per query row, optionally returning the same forward's episode scores."""
        loss, outputs = compute_batch_loss(self, batch, compute_loss_func)
        return (loss, outputs) if return_outputs else loss
