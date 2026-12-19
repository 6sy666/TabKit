"""Run several independently fitted recipes through a single cached network."""

from torch import nn

from ...preprocessing.ensemble import member_ranges
from .processing_kumo import KumoContext


class GroupedRecipe(nn.Module):
    def __init__(self):
        super().__init__()
        self.views = nn.ModuleList()
        self.members = []

    def add_view(self, view):
        if not view.members[0].order.numel():
            raise ValueError("No varying features remain in the support table")
        for member in view.members:
            member.view = len(self.views)
            member.index = len(self.members)
            self.members.append(member)
        self.views.append(view)
        self.classes = view.classes

    def _tables(self, frame):
        for _ in self.views:
            yield frame, None

    @property
    def post(self):
        return self.views[0].post

    def take_context(self):
        inputs = []
        for view in self.views:
            numeric, categorical, target = view.take_context()
            inputs.extend((numeric, categorical))
        return *inputs, target

    def query(self, x, *, tensor=False):
        if tensor:
            return tuple(block for view in self.views for block in view.query(x, tensor=True))
        frame = self.schema.align(x)
        return tuple(
            block
            for view, (table, _) in zip(self.views, self._tables(frame), strict=True)
            for block in view.query(table, tensor=tensor)
        )

    def targets(self, member, target):
        return self.views[member.view].targets(member, target)

    def scores(self, member, output):
        return self.views[member.view].scores(member, output)


class GroupedContext(KumoContext):
    def __init__(self, network, recipe, batch_size, **options):
        super().__init__(network, recipe, batch_size, **options)
        self.groups = tuple(member_ranges(recipe.members, batch_size, group_key=lambda m: m.view))

    @staticmethod
    def _transform_members(members, inputs):
        start = 2 * members[0].view
        return [m.features(*inputs[start:start + 2]) for m in members]
