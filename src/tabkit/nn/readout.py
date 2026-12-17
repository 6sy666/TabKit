import torch
from torch import nn


class MLPReadout(nn.Sequential):
    """Project row tokens to logits, quantiles or buckets with checkpoint slots 0 and 2."""

    def __init__(self, width, outputs, *, hidden=None, device=None, dtype=None):
        hidden = 2 * width if hidden is None else hidden
        super().__init__(
            nn.Linear(width, hidden, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(hidden, outputs, device=device, dtype=dtype),
        )


class GatedRowReadout(nn.Module):
    """Reduce K readout tokens to one row using learned, row-dependent weights."""

    def __init__(self, token_width, num_tokens, output_width):
        super().__init__()
        self.num_tokens = num_tokens
        self.token_width = token_width
        self.score = nn.Linear(token_width, 1, bias=False)
        self.project = nn.Linear(token_width, output_width)

    def forward(self, rows):
        tokens = rows.unflatten(-1, (self.num_tokens, self.token_width))
        weights = torch.softmax(self.score(tokens), dim=-2)
        return self.project((tokens * weights).sum(dim=-2))


def hierarchical_probabilities(rows, labels, *, num_classes, max_classes, predict):
    """Compose a wide distribution from balanced, bounded-width classification calls.

    A single table has support rows followed by queries. Each node calls
    predict(joint_rows, local_labels, width) on a batch of one. Its children
    use the same queries and only the support rows assigned to that group.
    No table-specific state is stored on the model.
    """
    if max_classes < 2:
        raise ValueError(
            "Hierarchical classification needs at least two classes per node"
        )
    return _class_probabilities(
        rows[: len(labels)],
        labels,
        rows[len(labels) :],
        num_classes,
        max_classes,
        predict,
    )


def _class_probabilities(support, targets, query, num_classes, max_classes, predict):
    classes, local = targets.unique(sorted=True, return_inverse=True)
    count = len(classes)
    joint = torch.cat((support, query)).unsqueeze(0)
    result = query.new_zeros((len(query), num_classes), dtype=torch.float32)
    if count <= max_classes:
        probabilities = predict(joint, local.unsqueeze(0), count)[0]
        result[:, classes.long()] = probabilities.to(result.dtype)
        return result

    groups = min(max_classes, (count + max_classes - 1) // max_classes)
    size, extra = divmod(count, groups)
    sizes = local.new_full((groups,), size)
    sizes[:extra] += 1
    group_ids = torch.arange(groups, device=local.device).repeat_interleave(
        sizes, output_size=count
    )[local]
    weights = predict(joint, group_ids.unsqueeze(0), groups)[0]
    del joint
    for i in range(groups):
        selected = group_ids == i
        child = _class_probabilities(
            support[selected],
            targets[selected],
            query,
            num_classes,
            max_classes,
            predict,
        )
        result += child * weights[:, i : i + 1]
    return result
