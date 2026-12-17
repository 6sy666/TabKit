"""Execution options for TabICLv2's fitted ensemble views."""
from ...activation_offload import MemoryEstimator
from ...batching import workspace_budget
from .._tabicl_shared.processing import TabICLContext


class TabICLV2Context(TabICLContext):
    def _can_merge_views(self):
        # The grouped column encoder reads each member independently. The
        # scalar encoder can reuse the first member's columns within a view.
        encoder = self.network.col_embedder
        if not encoder.feature_group or self.batch_size == 1:
            return False
        if self.device.type != "cuda":
            return True
        # A reference planner may budget fewer columns than the model reads.
        # Avoid merging if the full-width row encoder would split again.
        rows, columns = self.shape
        total = self.owner.config.num_estimators
        members = min(self.batch_size or total, total)
        peak_mb = MemoryEstimator.estimate_peak_mem(
            members * rows, columns + encoder.reserve_cls_tokens, "tf_row",
            in_dim=encoder.embed_dim,
        )
        return peak_mb * (1 << 20) <= workspace_budget(self.device, None)

    def recipe_options(self):
        return dict(
            merge_views=self._can_merge_views(),
            power_device=self.device if self.device.type == "cuda" else None,
        )
