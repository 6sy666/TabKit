"""Differentiable decoding of single-table task heads and aligned ensembles."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from .modeling_outputs import OutputMetadata, TabModelOutput
from .postprocessing import (
    bar_statistics,
    classification_probabilities,
    mean_members,
    normalize_member_probabilities,
    transform_prediction,
    validate_output_transform,
)
from .processing_config import PostprocessingConfig
from .processing_io import DECODER_FILE, ProcessingPolicy


def _point_estimate(output):
    scores, meta = output.scores, output.metadata
    if output.kind == "mean":
        if scores.ndim == 1:
            return scores
        if scores.ndim == 2 and scores.size(-1) == 1:
            return scores[:, 0]
    if scores.ndim != 2:
        raise ValueError("Expected scores for one table with a leading query axis")
    if output.kind == "quantiles":
        if meta is None or meta.levels is None:
            return scores.mean(-1)
        levels = torch.as_tensor(meta.levels, device=scores.device)
        if levels.shape != (scores.size(-1),):
            raise ValueError("Expected one level per quantile")
        # Integrate the linearly interpolated quantile function with constant tails.
        return (
            scores[:, 0] * levels[0]
            + torch.trapezoid(scores, levels, dim=-1)
            + scores[:, -1] * (1 - levels[-1])
        )
    if output.kind == "bucket_logits":
        if meta is None or meta.borders is None:
            raise ValueError("Bucket logits require model borders")
        borders = torch.as_tensor(meta.borders, device=scores.device)
        if borders.shape != (scores.size(-1) + 1,):
            raise ValueError("Expected one more border than buckets")
        return bar_statistics(scores, borders, ())[:, 0]
    raise ValueError(f"Cannot decode {output.kind!r} as a point estimate")


@dataclass(frozen=True, kw_only=True)
class TabOutputDecoder(ProcessingPolicy):
    """Convert raw episode scores to probabilities or means, optionally in original units."""

    config_filename = DECODER_FILE
    original_units: bool = True
    temperature: float = 1.0
    average_logits: bool = False
    member_reducer: str | None = None
    trim_fraction: float = 0.0
    output_steps: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.original_units) is not bool:
            raise TypeError("original_units must be a boolean")
        self._policy()
        steps = self.output_steps
        steps = (steps,) if isinstance(steps, str) else tuple(steps)
        validate_output_transform(steps)
        object.__setattr__(self, "output_steps", steps)

    def _policy(self):
        return PostprocessingConfig(
            average_logits=self.average_logits,
            temperature=self.temperature,
            member_reducer=self.member_reducer,
            trim_fraction=self.trim_fraction,
        )

    def _restore(self, values, episode, *, defer_target=False):
        if self.original_units and episode is not None and episode.target_stats is not None:
            center, scale = episode.target_stats
            if values.dtype in (torch.float16, torch.bfloat16):
                values = values.float()
            values = values * scale.to(values) + center.to(values)
            if episode.target_transform is not None and not defer_target:
                values = episode.target_transform.inverse_transform(values)
        return values

    def decode_target(self, episode):
        """Match evaluation labels to predictions. Classification labels remain IDs."""
        if episode.classes or episode.y_query is None:
            return episode.y_query
        return self._restore(episode.y_query, episode)

    def _decode(self, output, episode, *, keep_logits=False, defer_target=False):
        if output.kind in ("logits", "probabilities"):
            scores, classes = output.scores, output.classes
            if episode is not None:
                if not episode.classes:
                    raise ValueError("Expected a classification episode")
                classes = np.asarray(episode.classes)
                if output.classes is not None and not np.array_equal(classes, output.classes):
                    raise ValueError("Output and episode class orders differ")
            if scores.ndim != 2:
                raise ValueError("Expected class scores [query rows, classes]")
            if classes is not None:
                if scores.size(-1) < len(classes):
                    raise ValueError("Class count exceeds the native head width")
                scores = scores[:, : len(classes)]
            if output.kind == "logits":
                if keep_logits:
                    return replace(output, scores=scores, classes=classes)
                probabilities = (scores / self.temperature).softmax(-1)
            else:
                probabilities = normalize_member_probabilities(scores)
            return replace(output, scores=probabilities, kind="probabilities", classes=classes)

        if episode is not None and episode.classes:
            raise ValueError("Expected a regression episode")
        point = _point_estimate(output)
        space = "model" if output.metadata is None else output.metadata.target_space
        if (
            space == "model"
            and self.original_units
            and episode is not None
            and episode.target_stats is not None
        ):
            point = self._restore(point, episode, defer_target=defer_target)
            space = "transformed" if defer_target and episode.target_transform else "original"
        return replace(output, scores=point, kind="mean", metadata=OutputMetadata(space))

    def __call__(self, output: TabModelOutput, episode=None) -> TabModelOutput:
        return transform_prediction(self._decode(output, episode), self.output_steps)

    def pool(self, outputs, episodes=None) -> TabModelOutput:
        """Decode each member, align labels to the first member, then transform once."""
        outputs = tuple(outputs)
        if not outputs:
            raise ValueError("Expected at least one member")
        episodes = (None,) * len(outputs) if episodes is None else tuple(episodes)
        keep_logits = all(o.kind == "logits" for o in outputs) and not self.trim_fraction
        members = [
            self._decode(o, e, keep_logits=keep_logits, defer_target=True)
            for o, e in zip(outputs, episodes, strict=True)
        ]
        first = members[0]
        values = []
        for member in members:
            if (
                member.kind != first.kind
                or member.metadata != first.metadata
                or member.scores.shape != first.scores.shape
            ):
                raise ValueError("Members must share output kind, target space and shape")
            scores = member.scores
            if not np.array_equal(member.classes, first.classes):
                if first.classes is None or member.classes is None:
                    raise ValueError("Members must share a class vocabulary")
                index = {label: i for i, label in enumerate(member.classes)}
                if set(first.classes) != index.keys():
                    raise ValueError("Members must share a class vocabulary")
                scores = scores[:, [index[label] for label in first.classes]]
            values.append(scores)
        kind = first.kind
        if kind == "logits":
            scores = classification_probabilities(torch.stack(values), self._policy())
            kind = "probabilities"
        else:
            scores = mean_members(
                torch.stack(values), self.trim_fraction, reducer=self.member_reducer, kind=kind
            )
            if kind == "probabilities":
                scores = normalize_member_probabilities(scores)
        # As in table inference, pool before undoing a nonlinear outer transform.
        if (
            kind == "mean" and first.metadata.target_space == "transformed"
            and episodes[0] is not None and episodes[0].target_transform is not None
        ):
            target = episodes[0].target_transform
            if any(e is None or e.target_transform != target for e in episodes[1:]):
                raise ValueError("Members must share the same fitted target transform")
            scores = target.inverse_transform(scores)
            first = replace(first, metadata=OutputMetadata("original"))
        output = TabModelOutput(scores, kind, metadata=first.metadata, classes=first.classes)
        return transform_prediction(output, self.output_steps)
