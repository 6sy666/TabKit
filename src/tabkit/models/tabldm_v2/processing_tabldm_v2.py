# Copyright (C) 2026 Xiaomi Corporation. SPDX-License-Identifier: Apache-2.0
# View construction adapted from xiaomi-research/xiaomi-tabldm (544706e),
# v2/_sklearn/{encoding,enhance}.py. See ../tabldm/LICENSE-Xiaomi.txt.
"""Inductive v2 ensemble. All view statistics come from the support table."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from ...preprocessing.columns import categorical_columns as infer_discrete
from ...preprocessing.numerical import standardization
from ...task import TabSchema
from ..kumo.groups import GroupedContext, GroupedRecipe
from ..kumo.recipe import KumoRecipe


def text_columns(frame):
    """Follow the SDK's 95% numeric parsing rule, including pandas categories."""
    columns = []
    for name, values in frame.items():
        if pd.api.types.is_numeric_dtype(values) or pd.api.types.is_datetime64_any_dtype(values):
            continue
        observed = values.dropna()
        parsed = pd.to_numeric(observed, errors="coerce")
        if len(observed) and parsed.notna().mean() < 0.95:
            columns.append(name)
    return tuple(columns)


def _keys(values):
    def key(value):
        if isinstance(value, (bool, int, float, np.number)):
            return repr(float(value))
        return str(value)

    return values.astype(object).map(key, na_action="ignore")


class TabLDMv2Recipe(KumoRecipe):
    def fit_target(self, target, size):
        # The v2 SDK fits the transform on [members, rows, 1]. Changing the
        # reduction layout can change the subsequent BF16 expert routing.
        repeated = target.view(1, -1, 1).expand(size, -1, -1).contiguous()
        mean, scale = standardization(repeated)
        self.register_buffer("centers", mean.flatten())
        self.register_buffer("scales", scale.flatten())
        return ((repeated - mean) / scale).squeeze(-1)

    def targets(self, member, target):
        if self.classes is None:
            return target[member.index] * member.offset
        return super().targets(member, target)

    def scores(self, member, output):
        if self.classes is None:
            values = output * member.offset
            values = values * self.scales[member.index] + self.centers[member.index]
            return values.sort(dim=-1).values
        return super().scores(member, output)


class MultiViewRecipe(GroupedRecipe):
    """Concatenate equal-size views before mean-logit pooling (geometric mean)."""

    def __init__(self, x, y, categorical_columns, config, device):
        super().__init__()
        self.schema, frame = TabSchema.fit(x, categorical_columns)
        text = text_columns(frame) if categorical_columns is None else self.schema.categorical
        self.vocabularies = {
            c: sorted(_keys(frame[c]).dropna().unique()) for c in text if frame[c].notna().any()
        }
        self.kept = tuple(c for c in frame if frame[c].notna().any())
        if not self.kept:
            raise ValueError("TabLDM v2 needs at least one observed feature")
        frame = self._encode(frame)
        # Keep declared/text columns authoritative on mixed tables. Inferring
        # types on a reduced matrix and looking them up by original position
        # can apply one column's cardinality to a different feature.
        self.discrete = () if self.vocabularies else infer_discrete(frame)
        self.categories = [c for c in frame if c in self.vocabularies or c in self.discrete]
        self.numeric = [c for c in frame if c not in self.categories]
        self._round_codes(frame)
        self.expand = []
        self.quantiles = None
        self.dummies = None
        self.multiclass = config.task == "classification" and len(np.unique(y)) > 2
        if self.multiclass:
            if self.numeric:
                self.quantiles = QuantileTransformer(
                    n_quantiles=min(1000, len(frame)),
                    output_distribution="normal",
                    random_state=config.seed,
                ).fit(frame[self.numeric].to_numpy(dtype=float, na_value=np.nan))
            self.expand = [
                c for c in self.vocabularies if 3 <= frame[c].nunique(dropna=False) <= 10
            ]
            if self.expand:
                self.dummies = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                self.dummies.fit(frame[self.expand].to_numpy())

        for table, columns in self._views(frame):
            self.add_view(TabLDMv2Recipe(table, y, columns, config, device))

    def _encode(self, frame):
        values = {}
        for c in self.kept:
            col = frame[c]
            if c in self.vocabularies:
                values[c] = pd.Categorical(_keys(col), categories=self.vocabularies[c]).codes
            elif pd.api.types.is_datetime64_any_dtype(col):
                dates = pd.to_datetime(col, utc=True)
                values[c] = (dates - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
            else:
                values[c] = pd.to_numeric(col, errors="coerce").astype(float)
        return pd.DataFrame(values, index=frame.index).replace([np.inf, -np.inf], np.nan)

    def _round_codes(self, frame):
        # Numerical low-cardinality columns reach the categorical tensor as
        # rounded integer codes. A missing level precedes all observed codes.
        for c in self.discrete:
            frame[c] = frame[c].round().fillna(-np.inf)

    def _tables(self, frame):
        frame = self._encode(frame)
        self._round_codes(frame)
        return self._views(frame)

    def _views(self, frame):
        yield frame, self.categories
        if not self.multiclass:
            return
        normal = frame.copy(deep=False)
        if self.quantiles is not None:
            values = frame[self.numeric].to_numpy(dtype=float, na_value=np.nan)
            normal[self.numeric] = self.quantiles.transform(values)
        yield normal, self.categories
        if self.dummies is None:
            yield frame, self.categories
        else:
            kept = frame.drop(columns=self.expand)
            mask = [i for i, c in enumerate(kept) if c in self.categories]
            encoded = pd.DataFrame(
                self.dummies.transform(frame[self.expand].to_numpy()), index=frame.index
            )
            table = pd.concat([kept, encoded], axis=1, ignore_index=True)
            yield table, mask + list(range(len(kept.columns), len(table.columns)))


class TabLDMv2Context(GroupedContext):
    recipe_class = MultiViewRecipe
