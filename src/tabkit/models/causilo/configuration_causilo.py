from dataclasses import dataclass
from typing import ClassVar

from .._causilo.configuration import CausiloEnsembleConfig


@dataclass(frozen=True, kw_only=True)
class CausiloConfig(CausiloEnsembleConfig):
    model_type: ClassVar[str] = "causilo"

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        from .data.ensemble import METHOD_ORDER

        return {
            "features": {
                "transforms": ("none",) if self.num_estimators == 1 else METHOD_ORDER,
                "feature_shuffle": "affine" if self.num_estimators > 1 else "none",
            },
            "member_target": "class_permutation"
            if self.task == "classification"
            else "standard",
        }
