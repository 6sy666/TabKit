# Copyright (c) 2026 the LG AI Research. All rights reserved. See LICENSE.
# Adapted from EXAONE-Tabular 4e9b5fb, _inference/ensemble.py and data/pipeline.py.
"""Independently seeded, balanced ensembles with probability-level group averaging."""

from dataclasses import replace

import torch

from ...postprocessing import pool_member_scores
from ...preprocessing.numerical import DEFAULT_NUMERICAL_TRANSFORMS
from ...preprocessing.transforms import NumericalViews
from ...processing_config import PostprocessingConfig
from ...task import TabSchema
from ..kumo.groups import GroupedContext, GroupedRecipe
from ..kumo.recipe import KumoRecipe


class BalancedRecipe(KumoRecipe):
    @staticmethod
    def fit_views(values, preprocessing, size, seed):
        if tuple(preprocessing.transforms) != DEFAULT_NUMERICAL_TRANSFORMS:
            return KumoRecipe.fit_views(values, preprocessing, size, seed)
        choices = replace(preprocessing, transforms=("power", "identity", "robust"))
        views = NumericalViews(choices, 3, seed=seed).fit(values)
        quarter = size // 4
        views.view_ids = (0,) * quarter + (1,) * quarter + (2,) * (size - 2 * quarter)
        return views

    @property
    def post(self):
        return self.postprocessing or PostprocessingConfig(quantile_tails="error")


class EXAONERecipe(GroupedRecipe):
    def __init__(self, x, y, categorical_columns, config, device):
        super().__init__()
        self.schema, frame = TabSchema.fit(x, categorical_columns)
        count = config.num_estimators
        # The released preset uses two groups. A smaller research ensemble
        # may use one group, including a single robust member for warmup.
        groups = 2 if count % 8 == 0 else 1
        for i in range(groups):
            options = replace(config, num_estimators=count // groups, seed=(config.seed + i) % 2**63)
            self.add_view(BalancedRecipe(frame, y, categorical_columns, options, device))


class EXAONEContext(GroupedContext):
    recipe_class = EXAONERecipe

    def _pool(self, outputs):
        scores = torch.stack(outputs).float()
        grouped = scores.chunk(len(self.recipe.views))
        predictions = [
            pool_member_scores(
                group, view.post, classes=view.classes,
                reference=view.members[0] if view.classes is not None else None,
            )
            for view, group in zip(self.recipe.views, grouped, strict=True)
        ]
        return torch.stack(predictions).mean(0)
