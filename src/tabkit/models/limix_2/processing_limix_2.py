"""Distribution decoding for the second-generation LimiX common recipe."""

import torch

from .._numerical_support import CachedNumericalSupport, prepare_family_support


class LimiX2Support(CachedNumericalSupport):
    def encode_group(self, support, labels):
        # LimiX requires a query token even when recording support projections.
        return super().encode_group(torch.cat((support, support[:, :1]), dim=1), labels)

    def _restore_statistics(self, stats, *, tensor=False):
        # Keep the release's NumPy precision when undoing target normalization.
        values = stats.double() if tensor else stats.cpu().numpy()
        return values * self.scale + self.center


def prepare_support(head, x, y, categorical_columns):
    return prepare_family_support(head, x, y, categorical_columns, LimiX2Support)
