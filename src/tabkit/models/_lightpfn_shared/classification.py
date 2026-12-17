"""Pool LightPFN members without changing their fitted views or query groups."""

import numpy as np
import torch

from ...callbacks import member_block
from ...postprocessing import classification_probabilities


class LightPFNClassPooling:
    default_aggregation = "geometric"
    temperature = 1.0

    def _average_logits(self):
        return getattr(self, "aggregation", self.default_aggregation) == "geometric"

    member_policy = None

    def _class_accumulator(self, x):
        if self.member_policy is not None:
            # Only arbitrary reducers need all member scores at once.
            return {}
        return np.zeros((len(x), len(self.classes_)))

    def _accumulate_logits(self, acc, logits, row_slice=None):
        scores = logits.float()
        if self.member_policy is not None:
            start = 0 if row_slice is None else row_slice.start
            acc.setdefault(start, []).append(scores.cpu())
            return
        if self.temperature != 1:
            scores = scores / self.temperature
        values = torch.log_softmax(scores, -1) if self._average_logits() else torch.softmax(scores, -1)
        target = acc if row_slice is None else acc[row_slice]
        # Both generations accumulate in float64, one member at a time.
        host = values.cpu().numpy()
        member_block(host, "log_probabilities" if self._average_logits() else "probabilities", rows=row_slice)
        for value in host:
            target += value

    def _finalize_proba(self, acc, n_members):
        if self.member_policy is not None:
            scores = torch.cat([torch.cat(acc[start]) for start in sorted(acc)], dim=1)
            if len(scores) != n_members:
                raise ValueError("LightPFN member groups did not cover every query row")
            return classification_probabilities(scores, self.member_policy).numpy()
        if self._average_logits():
            scores = acc / n_members
            acc = np.exp(scores - scores.max(axis=1, keepdims=True))
        return acc / acc.sum(axis=1, keepdims=True)


def configure_class_pooling(estimator, policy):
    estimator.member_policy = policy if policy and policy.member_reducer is not None else None
    if policy is not None:
        estimator.temperature = policy.temperature
        estimator.aggregation = "geometric" if policy.average_logits else "arithmetic"
