"""Execution limits for the two LightPFN generations' encoded member views."""

from ...batching import ServingBatchSizing


def release_members(rows, columns, members):
    # The release may split the ensemble further by feature width or target view.
    return members


def serving_batch_sizing(head, shape, classes, device, *, joint_targets=False):
    rows, columns = shape
    cfg = head.network.cfg
    # LightPFN's dynamic GPU group estimate: cell embeddings and row/ICL scratch.
    work_per_row = 4 * columns * cfg.col_dim + 12 * cfg.icl_dim
    outputs = classes if head.task == "classification" else 999
    members = head.config.num_estimators
    return ServingBatchSizing(
        fit_per_member=max(1, rows * work_per_row),
        query_per_member_row=work_per_row,
        query_output_per_row=8 * max(1, outputs) * members,
        minimum_group_size=members if joint_targets and head.task == "regression" else 1,
    )
