"""Evaluation on independent tables with different query counts and vocabularies."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import torch

from .modeling_outputs import table_output
from .task import TabTask, query_label_ids, regression_targets


@dataclass(frozen=True)
class EvalPrediction:
    """Detached CPU tensors in dataset order, one per table. Unpack as scores, labels."""

    predictions: tuple[torch.Tensor, ...]
    label_ids: tuple[torch.Tensor, ...] | None
    classes: tuple[tuple, ...]
    kind: str

    def __iter__(self):
        yield self.predictions
        yield self.label_ids


@dataclass(frozen=True)
class PredictionOutput(EvalPrediction):
    """Predictions and optional query labels with dataset-level scalar metrics."""

    metrics: dict[str, float]

    def __iter__(self):
        yield self.predictions
        yield self.label_ids
        yield self.metrics


def scalar_metrics(values):
    """Keep tensors and NumPy scalar types out of logs and trainer checkpoints."""
    if not isinstance(values, Mapping):
        raise TypeError("Expected a mapping of metric names to scalar values")
    result = {}
    for name, value in values.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Metric names must be non-empty strings")
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            value = value.detach().item()
        if not isinstance(value, Real):
            raise TypeError(f"Metric {name!r} must be a real scalar")
        if not isfinite(value):
            raise FloatingPointError(f"Non-finite metric {name!r}")
        result[name] = int(value) if isinstance(value, int) else float(value)
    return result


def estimator_prediction(head, recipe, table):
    """Use the regular estimator fit and prediction path with an isolated weight snapshot."""
    estimator = recipe.build().set_params(device=next(head.parameters()).device)
    estimator._fit_table(
        table.x_context, table.y_context, table.categorical_columns,
        temporary=False, source_head=head,
    )
    if head.task == "classification":
        return estimator.predict_proba(table.x_query), tuple(estimator.classes_)
    return estimator.predict(table.x_query), ()


def _estimator_step(trainer, table):
    values, classes = estimator_prediction(trainer.model, trainer.inference_recipe, table)
    output = torch.as_tensor(values)
    if table.y_query is None:
        return output, classes, None, None
    if trainer.model.task == "classification":
        target = torch.as_tensor(query_label_ids(table.y_query, len(output), classes))
        correct = output.gather(1, target[:, None]).double()
        loss = -correct.clamp_min(torch.finfo(torch.float64).eps).log().mean()
    else:
        target = torch.as_tensor(regression_targets(table.y_query, len(output)))
        loss = (output.double() - target).square().mean()
    return output, classes, target, loss


def prediction_loop(trainer, dataset, prefix, *, predict):
    """Stream loss-only evaluation. Collect scores only for prediction or metrics."""
    if getattr(dataset, "is_infinite", False):
        raise ValueError("Use a finite dataset for evaluation or prediction")
    collect = predict or trainer.compute_metrics is not None
    scores, targets, classes = [], [], []
    estimator = trainer.inference_recipe is not None
    if estimator:
        kind = "probabilities" if trainer.model.task == "classification" else "mean"
    else:
        kind = getattr(trainer.model, f"{trainer.model.task}_output", "scores")
    decoder = trainer.output_decoder
    labeled = None
    total, rows = 0.0, 0
    items = dataset if estimator else trainer._batches(dataset)
    for item in items:
        if estimator and not isinstance(item, TabTask):
            raise TypeError("inference_recipe requires raw TabTask inputs for evaluation and prediction")
        count = 0
        episodes = (item,) if estimator else item.episodes
        for episode in episodes:
            if labeled is None:
                labeled = episode.y_query is not None
            if (episode.y_query is not None) != labeled or (not predict and not labeled):
                raise ValueError("Supply y_query for every episode or omit it for all in predict()")
            size = len(episode.x_query) if estimator else episode.query_rows
            if size < 1:
                raise ValueError("Expected query rows")
            count += size
        if not count:
            raise ValueError("Empty evaluation batch")
        rows += count
        if estimator:
            output, vocab, target, loss = _estimator_step(trainer, item)
            if collect:
                scores.append(output)
                classes.append(vocab)
                if labeled:
                    targets.append(target)
        elif collect:
            loss, outputs = trainer.prediction_step(item)
            for episode, output in zip(item.episodes, outputs, strict=True):
                target = episode.y_query
                if decoder is not None:
                    raw = table_output(trainer.model, output, None)
                    decoded = raw._decode_episode(decoder, episode)
                    output, kind = decoded.scores, decoded.kind
                    if labeled:
                        target = decoder.decode_target(episode)
                elif episode.classes:
                    if output.size(-1) < len(episode.classes):
                        raise ValueError("Class count exceeds the native head width")
                    output = output[:, :len(episode.classes)]
                scores.append(output.detach().cpu())
                classes.append(episode.classes)
                if labeled:
                    targets.append(target.detach().to("cpu", copy=True))
        else:
            loss = trainer.compute_loss(item)
        if labeled:
            total = total + loss.detach().double() * count
    if not rows:
        raise ValueError("Empty evaluation dataset")
    metrics = {f"{prefix}/loss": total.item() / rows} if labeled else {}
    result = EvalPrediction(tuple(scores), tuple(targets) if labeled else None, tuple(classes), kind)
    if labeled and trainer.compute_metrics is not None:
        for name, value in scalar_metrics(trainer.compute_metrics(result)).items():
            key = name if name.startswith(f"{prefix}/") else f"{prefix}/{name}"
            if key in metrics:
                raise ValueError(f"Duplicate metric {key!r}")
            metrics[key] = value
    return PredictionOutput(
        result.predictions, result.label_ids, result.classes, result.kind, scalar_metrics(metrics)
    )
