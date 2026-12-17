"""Reusable, editable query inputs tied to a single fitted table."""

from dataclasses import dataclass, field, replace

import pandas as pd
import torch

from .table_tensor import TableTensor


@dataclass(frozen=True, eq=False)
class PreparedQuery:
    """A transformed table or one [rows, features] tensor per fitted member.

    Member orders index the family's encoded columns before permutation.
    Masks describe categorical inputs where the network distinguishes them.
    These are inspection copies. The fitted context owns the execution plan.
    """

    values: pd.DataFrame | TableTensor | tuple[torch.Tensor, ...]
    _binding: object = field(repr=False)
    column_orders: tuple[torch.Tensor, ...] = ()
    categorical_masks: tuple[torch.Tensor | None, ...] = ()

    @classmethod
    def _from_members(cls, members, binding):
        values, orders, masks = zip(*members, strict=True)
        return cls(
            values, binding,
            column_orders=tuple(torch.as_tensor(order, dtype=torch.long).clone() for order in orders),
            categorical_masks=tuple(None if mask is None else mask.clone() for mask in masks),
        )

    @torch.no_grad()
    def _snapshot(self):
        """Copy observer data without retaining gradients or changing the fit identity."""
        if self.stage == "table":
            return replace(self, values=self.values.copy())
        members = zip(self.values, self.column_orders, self.categorical_masks, strict=True)
        return self._from_members(
            ((x.clone(), order, mask) for x, order, mask in members), self._binding
        )

    @property
    def stage(self):
        return "members" if self.column_orders else "table"

    @property
    def requires_grad(self):
        if self.stage == "members":
            return any(x.requires_grad for x in self.values)
        return isinstance(self.values, TableTensor) and self.values.requires_grad

    def __len__(self):
        return len(self.values[0]) if self.stage == "members" else len(self.values)

    def __getitem__(self, rows):
        """Slice rows by position without losing the fit or the member layout."""
        if not isinstance(rows, slice):
            raise TypeError("Use a row slice on a prepared query")
        if self.stage == "members":
            values = tuple(x[rows] for x in self.values)
        else:
            values = getattr(self.values, "iloc", self.values)[rows]
        return replace(self, values=values)

    def with_values(self, values):
        """Substitute features without detaching gradients or changing the fitted layout."""
        if self.stage == "members":
            values = tuple(values)
            if len(values) != len(self.values) or any(
                not isinstance(x, torch.Tensor) or x.shape != old.shape
                or x.device != old.device or x.dtype != old.dtype
                for x, old in zip(values, self.values, strict=True)
            ):
                raise ValueError("Keep each member's shape, device and dtype")
        elif (
            not isinstance(values, type(self.values)) or values.shape != self.values.shape
            or tuple(values.columns) != tuple(self.values.columns)
        ):
            raise ValueError("Keep the prepared table type, shape and column order")
        return replace(self, values=values)
