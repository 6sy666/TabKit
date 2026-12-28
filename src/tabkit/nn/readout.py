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
    classes, local = labels.unique(sorted=True, return_inverse=True)
    probabilities = dense_class_probabilities(
        rows.clone().unsqueeze(0), local.unsqueeze(0), num_classes=len(classes),
        max_classes=max_classes, predict=predict,
    )
    result = rows.new_zeros((rows.size(0) - len(labels), num_classes), dtype=torch.float32)
    result[:, classes.long()] = probabilities[0]
    return result


def dense_class_probabilities(rows, labels, *, num_classes, max_classes, predict):
    """Batch the root call for members with dense IDs covering the same vocabulary.

    Each member can have different class counts. Below the root, evaluate
    one member at a time so no padding enters a child's support.
    """
    if max_classes < 2:
        raise ValueError("Hierarchical classification needs at least two classes per node")
    if num_classes <= max_classes:
        return predict(rows, labels, num_classes).float()

    groups = min(max_classes, (num_classes + max_classes - 1) // max_classes)
    size, extra = divmod(num_classes, groups)
    bounds = [i * size + min(i, extra) for i in range(groups + 1)]
    group_ids = torch.bucketize(labels.contiguous(), labels.new_tensor(bounds[1:-1]), right=True)
    weights = predict(rows, group_ids, groups).float()
    n = labels.size(1)
    children = []
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        members = []
        for table, target, mask in zip(rows, labels, group_ids == i, strict=True):
            joint = torch.cat((table[:n][mask], table[n:]))
            child = dense_class_probabilities(
                joint.unsqueeze(0), (target[mask] - lo).unsqueeze(0),
                num_classes=hi - lo, max_classes=max_classes, predict=predict,
            )
            members.append(child)
        children.append(weights[..., i : i + 1] * torch.cat(members))
    return torch.cat(children, dim=-1)
