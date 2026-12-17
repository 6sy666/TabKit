"""Table encoding and fitted member state shared by the TabPFN release ensembles."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

from ....preprocessing.columns import host_numeric_blocks
from ....table_tensor import TableTensor
from ..v2_preprocessing.pipeline_interface import SharedColumnsTable
from .columns import FeatureModality, _detect_feature_modality
from .datetimes import DateTransformer
from .numerics import _subsample_features_balanced
from .text import TextTransformer


class TableEncoder:
    def __init__(self, config, categorical):
        self.config = config
        self.categorical = categorical

    def fit_transform(self, frame, *, use_float32=None):
        c = self.config
        self.dates = DateTransformer(
            categorical_indices=self.categorical, transform_dates=c["TRANSFORM_DATES"]
        )
        frame = self.dates.fit_transform(frame)
        indices = self.dates.output_indices(self.categorical)
        self.text = TextTransformer(
            categorical_indices=indices,
            transform_text=c["TRANSFORM_TEXT"],
            min_cardinality_for_text=c["MIN_CARDINALITY_FOR_TEXT"],
            n_components=c["TEXT_N_COMPONENTS"],
        )
        frame = self.text.fit_transform(frame)
        indices = set(self.text.output_indices(indices) or ())
        self.modalities = [None] * frame.shape[1]
        self.constants = {}
        self.ordinal = {}
        self.nonconstant = None
        self.dtype = np.float64
        if use_float32 is not None:
            self.nonconstant = np.zeros(frame.shape[1], dtype=bool)
            if use_float32(frame.shape, c):
                self.dtype = np.float32
        out = self._numeric(frame, fit_indices=indices)
        self.cats = [i for i, kind in enumerate(self.modalities) if kind == FeatureModality.CATEGORICAL]
        return out

    def _fit_column(self, i, col, reported):
        c = self.config
        kind = _detect_feature_modality(
            col,
            reported_categorical=reported,
            max_unique_for_category=c["MAX_UNIQUE_FOR_CATEGORICAL_FEATURES"],
            min_unique_for_numerical=c["MIN_UNIQUE_FOR_NUMERICAL_FEATURES"],
            min_cardinality_for_text=c["MIN_CARDINALITY_FOR_TEXT"],
            big_enough_n_to_infer_cat=len(col) > c["MIN_NUMBER_SAMPLES_FOR_CATEGORICAL_INFERENCE"],
        )
        self.modalities[i] = kind
        if kind == FeatureModality.CONSTANT:
            self.constants[i] = col[0]
        if kind in (FeatureModality.TEXT, FeatureModality.CATEGORICAL) or (
            kind == FeatureModality.CONSTANT and not pd.api.types.is_number(col[0])
        ):
            self.ordinal[i] = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            ).fit(self._category(col))

    @staticmethod
    def _category(col):
        # Inserting NaN into integer arrays promotes even complete IDs to
        # float64, collapsing adjacent categories above 2**53.
        if col.dtype.kind not in "biuf":
            col = np.where(pd.isna(col), np.nan, col)
        return col.reshape(-1, 1)

    @staticmethod
    def _columns(frame):
        # Keep the original numeric precision through detection. Only decode
        # a Series for columns requiring the release's pandas semantics.
        done = set()
        for positions, values in host_numeric_blocks(frame):
            yield from zip(positions, values.T, strict=True)
            done.update(positions)
        for i in range(frame.shape[1]):
            if i in done:
                continue
            if isinstance(frame, TableTensor):
                yield i, frame.series(frame.columns[i]).to_numpy()
            elif isinstance(frame, pd.DataFrame):
                yield i, frame.iloc[:, i].to_numpy()
            else:
                yield i, frame[:, i]

    def _numeric(self, frame, *, fit_indices=None):
        if frame.shape[1] != len(self.modalities):
            raise ValueError("TabPFN query width differs from the training table")
        # More than 2**24 levels would lose integer codes on a float32 cast.
        check_width = fit_indices is not None and len(frame) > 2**24 and self.dtype == np.float32
        out = np.empty(frame.shape, dtype=np.float64 if check_width else self.dtype)
        for i, col in self._columns(frame):
            if fit_indices is not None:
                self._fit_column(i, col, i in fit_indices)
            if i in self.constants:
                value = self.constants[i]
                col = np.full(len(frame), value, dtype=object if i in self.ordinal else None)
            if i in self.ordinal:
                col = self.ordinal[i].transform(self._category(col))[:, 0]
            if col.dtype.kind not in "biuf":
                col = pd.to_numeric(pd.Series(col)).to_numpy(dtype=float, na_value=np.nan)
            if not self.config["PASSTHROUGH_INF"] and np.isinf(col).any():
                raise ValueError("TabPFN features contain infinity")
            if fit_indices is not None and self.nonconstant is not None:
                # Distinct float64 input values can round to the same float32.
                values = col.astype(float, copy=False)
                self.nonconstant[i] = (values != values[:1]).any() and not np.isnan(values).all()
            out[:, i] = col
        if check_width and any(len(enc.categories_[0]) > 2**24 for enc in self.ordinal.values()):
            self.dtype = np.float64
        return out.astype(self.dtype, copy=False)

    def transform(self, frame):
        return self._numeric(self.text.transform(self.dates.transform(frame)))


@dataclass
class Member(ABC):
    seed: int
    indices: np.ndarray
    permutation: np.ndarray | None
    target: object | None
    view: dict

    @staticmethod
    def use_float32(shape, config):
        return True

    def prepare_input_feature_budget(self, x, schema, config, shift):
        """Return the maximum number of source columns assigned to this member."""
        return self.view["max_features_per_estimator"]

    @staticmethod
    def subsample_columns(widths, x, y, categorical, task, config, rng):
        return _subsample_features_balanced(widths, x.shape[1], rng)

    @abstractmethod
    def column_layout(self, x, kept, categorical, numeric):
        """Return source columns in model order and categorical columns to encode."""

    @abstractmethod
    def tensors(self, query, device, config):
        """Prepare support and query features and the support targets for one forward."""

    def fit(self, x, y, schema, *, config, shift, task):
        cats, nonconstant = schema
        retained = self.indices[nonconstant[self.indices]]
        if not len(retained):
            raise ValueError("All TabPFN features are constant")
        cat = [i for i in retained if i in cats]
        numeric = [i for i in retained if i not in cat]
        self.columns, ordinal = self.column_layout(x, retained, cat, numeric)
        self.mappings = []
        self.encoder = None
        if ordinal:
            self.encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=np.nan
            ).fit(x[:, ordinal])
            rng = np.random.default_rng(self.seed)
            self.mappings = [
                rng.permutation(len(levels)) for levels in self.encoder.categories_
            ]
        self.unchanged = not self.mappings and np.array_equal(
            self.columns, np.arange(x.shape[1])
        )
        self.x = self.transform(x)
        self.y = (
            self.permutation[y]
            if self.permutation is not None
            else self.target.fit_transform(y[:, None]).ravel()
        )
        return self

    def transform(self, x):
        if self.unchanged:
            return x
        table = SharedColumnsTable.of(x)[:, self.columns]
        n = len(self.mappings)
        if n:
            codes = self.encoder.transform(x[:, self.columns[:n]])
            for i, perm in enumerate(self.mappings):
                keep = ~np.isnan(codes[:, i])
                codes[keep, i] = perm[codes[keep, i].astype(int)]
            indices = table.sources.copy()
            indices[:n] = -1 - np.arange(n)
            table = SharedColumnsTable(x, indices, codes.astype(x.dtype, copy=False))
        return table
