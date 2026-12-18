"""Query-weighted objectives for raw single-member outputs."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class TabLoss:
    """A per-row objective over a tuple of score tensors and a TabBatch.

    A callable objective receives (scores, target) for one table and returns
    one value per query. A custom Trainer.compute_loss_func can instead work
    on the entire batch and return a scalar directly.
    """

    objective: str | Callable
    grid: Sequence[float] | torch.Tensor | Callable | None = None

    def __post_init__(self):
        if not callable(self.objective) and self.objective not in (
            "cross_entropy",
            "mse",
            "pinball",
            "bucket_cross_entropy",
        ):
            raise ValueError(f"Unknown loss {self.objective!r}")

    @classmethod
    def for_model(cls, model):
        if model.task == "classification":
            return cls("cross_entropy")
        # Some released heads, e.g. TabPFNv2, train with their full distribution.
        if hasattr(model, "_regression_loss"):
            return cls(model._regression_loss)
        if model.regression_output == "mean":
            return cls("mse")
        if model.regression_output == "quantiles":
            return cls("pinball", model.output_levels)
        if model.regression_output == "bucket_logits":
            return cls("bucket_cross_entropy", model.output_borders)
        raise ValueError(f"Specify a loss for {model.regression_output!r}")

    def _rows(self, scores, target, classes):
        if scores.dtype in (torch.float16, torch.bfloat16):
            scores = scores.float()
        if classes:
            if scores.ndim != 2 or scores.size(-1) < len(classes):
                raise ValueError("Class count exceeds the native head width")
            scores = scores[:, : len(classes)]
            target = target.to(scores.device)
        else:
            target = target.to(scores)
        if callable(self.objective):
            return self.objective(scores, target)
        if self.objective == "cross_entropy":
            if not classes:
                raise ValueError("cross_entropy requires classification labels")
            return F.cross_entropy(scores, target, reduction="none")
        if classes:
            raise ValueError(f"{self.objective} requires regression targets")
        if self.objective == "mse":
            if scores.numel() != target.numel():
                raise ValueError("mse requires one prediction per query row")
            return (scores.reshape_as(target) - target).square()
        if scores.ndim != 2 or scores.size(0) != target.numel() or not scores.size(1):
            raise ValueError("Expected distribution scores [query rows, outputs]")
        width = scores.size(-1)
        grid = self.grid
        if self.objective == "pinball":
            if grid is None:
                grid = torch.arange(1, width + 1, device=scores.device) / (width + 1)
            elif callable(grid):
                grid = grid(width, scores.device)
            levels = torch.as_tensor(grid, device=scores.device, dtype=scores.dtype)
            if levels.shape != (width,):
                raise ValueError("Expected one level per quantile")
            error = target[:, None] - scores
            return torch.maximum(levels * error, (levels - 1) * error).mean(-1)
        if callable(grid):
            grid = grid(scores.device)
        if grid is None:
            raise ValueError("Expected one more bucket border than regression logits")
        borders = torch.as_tensor(grid, device=scores.device, dtype=scores.dtype)
        if borders.shape != (width + 1,):
            raise ValueError("Expected one more bucket border than regression logits")
        bins = torch.bucketize(target.contiguous(), borders[1:-1])
        return F.cross_entropy(scores, bins, reduction="none")

    def __call__(self, outputs, batch):
        losses = []
        for scores, episode in zip(outputs, batch.episodes, strict=True):
            if episode.y_query is None:
                raise ValueError("Loss requires y_query for every episode")
            loss = self._rows(scores, episode.y_query, episode.classes)
            if not isinstance(loss, torch.Tensor) or loss.shape != (episode.query_rows,):
                raise ValueError("Expected one loss per query row")
            losses.append(loss)
        return torch.cat(losses).mean()


def compute_batch_loss(model, batch, compute_loss_func=None):
    """Share a single raw forward between an independent objective and evaluation."""
    if getattr(model, "task", None) != batch.task:
        raise ValueError("batch_loss requires a matching task head")
    if any(e.y_query is None for e in batch.episodes):
        raise ValueError("Training requires y_query for every episode")
    outputs = model.forward_batch(batch)
    objective = TabLoss.for_model(model) if compute_loss_func is None else compute_loss_func
    mean = objective(outputs, batch)
    if not isinstance(mean, torch.Tensor) or mean.ndim != 0 or not mean.is_floating_point():
        raise ValueError("compute_loss_func must return a scalar floating tensor")
    return mean, outputs
