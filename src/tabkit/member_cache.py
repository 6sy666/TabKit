"""Storage and staged CUDA transfers for read-only ensemble cache batches."""

import pickle
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from threading import Lock, local

import torch
from torch.utils._pytree import tree_flatten, tree_map_only, tree_unflatten

from ._pinned_memory import try_pinned_copies
from .nn.kv_cache import QuantizedProjection


@dataclass
class MemberTransfers:
    """Group reads and CPU-to-CUDA transfers, excluding inputs and predictions."""

    groups: int = 0
    nbytes: int = 0
    reads: int = 0
    staging_reuses: int = 0


_transfers = ContextVar("member_cache_transfers", default=None)
_request_groups = ContextVar("request_member_groups", default=None)
_pending = ContextVar("pending_member_transfer", default=None)
_streams = local()


def _transfer_stream(device):
    """Reuse the copy stream, never its buffers, across calls on this worker."""
    streams = vars(_streams).setdefault("by_device", {})
    if device not in streams:
        streams[device] = torch.cuda.Stream(device=device)
    return streams[device]


@contextmanager
def prefetch_first_group(caches, device):
    """Launch the first copy now. The consumer inserts the wait after query encoding."""
    cache = next(iter(caches or ()), None)
    if cache is None or not cache.stream_from_cpu or not cache.batches or device.type != "cuda":
        yield
        return
    compute = torch.cuda.current_stream(device)
    slots = _request_groups.get()
    saved = slots.get(cache) if slots else None
    if saved is not None and saved[0] == compute:
        yield
        return
    # Pop exactly once, even when a request uses multiple windows. A failed
    # transform must not leak a staged group into a later or nested request.
    pending = {(cache, compute): cache.batches[0].stage(compute)}
    token = _pending.set(pending)
    try:
        yield
    finally:
        pending.clear()
        _pending.reset(token)


@contextmanager
def reuse_staging_slots(caches):
    """Retain immutable groups across outer batches only if their existing slots suffice."""
    caches = tuple(c for c in (caches or ()) if c.stream_from_cpu and c.batches)
    if not caches or sum(len(c.batches) for c in caches) > 2:
        yield
        return
    slots = dict.fromkeys(caches)
    token = _request_groups.set(slots)
    try:
        yield
    finally:
        slots.clear()
        _request_groups.reset(token)


def member_transfer_snapshot():
    """Read the active recorder without resetting its whole-job counts."""
    totals = _transfers.get()
    return replace(totals) if totals is not None else None


@contextmanager
def record_member_transfers():
    totals = MemberTransfers()
    token = _transfers.set(totals)
    try:
        yield totals
    finally:
        _transfers.reset(token)


@dataclass(frozen=True)
class _TensorView:
    offset: int
    nbytes: int
    dtype: torch.dtype
    shape: torch.Size

    def unpack(self, storage):
        return (
            storage.narrow(0, self.offset, self.nbytes)
            .view(self.dtype)
            .reshape(self.shape)
        )


class _PackedBatch:
    """Independent host tensors for one member group, packed only on the GPU."""

    def __init__(self, tree):
        self._load_tree(tree)
        devices = {self._leaves[i].device for i, _ in self._fields if self._leaves[i].is_cuda}
        if devices:
            for device in devices:
                _transfer_stream(device)
            self._pin_leaves([i for i, _ in self._fields])
            if self._pinned:
                return
        for i, _ in self._fields:
            self._leaves[i] = torch.ops.aten._to_copy.default(
                self._leaves[i], device=torch.device("cpu"), pin_memory=False,
                memory_format=torch.contiguous_format,
            )

    def _pin_leaves(self, indices):
        pinned = try_pinned_copies(self._leaves[i] for i in indices)
        if pinned is not None:
            for i, tensor in zip(indices, pinned, strict=True):
                self._leaves[i] = tensor
        self._pinned = pinned is not None

    def _load_tree(self, tree):
        self._leaves, self._spec = tree_flatten(tree)
        self._pin_lock = Lock()
        # None means placement is undecided. Keep a pageable fallback across queries.
        self._pinned = None
        self._fields = []
        self.nbytes = 0
        self.payload_bytes = 0
        for i, tensor in enumerate(self._leaves):
            if isinstance(tensor, torch.Tensor):
                offset = (self.nbytes + 127) // 128 * 128
                field = _TensorView(offset, tensor.nbytes, tensor.dtype, tensor.shape)
                self._fields.append((i, field))
                self.nbytes = offset + field.nbytes
                self.payload_bytes += field.nbytes

    @classmethod
    def from_host_view(cls, tree):
        batch = cls.__new__(cls)
        batch._load_tree(tree)
        tensors = [batch._leaves[i] for i, _ in batch._fields]
        if any(not tensor.is_cpu for tensor in tensors):
            raise ValueError("Expected CPU tensors in a host cache view")
        batch._pinned = all(t.is_pinned() for t in tensors if t.numel())
        return batch

    def resident(self):
        return tree_unflatten(self._leaves, self._spec)

    def __getstate__(self):
        return {"tree": self.resident()}

    def __setstate__(self, state):
        self._load_tree(state["tree"])

    def pin(self, device):
        if self._pinned is not None:
            return
        with self._pin_lock:
            if self._pinned is not None:
                return
            with torch.cuda.device(device):
                missing = [
                    i for i, field in self._fields
                    if field.nbytes and not self._leaves[i].is_pinned()
                ]
                if not missing:
                    self._pinned = True
                    return

                self._pin_leaves(missing)

    def copy_to(self, buffer):
        leaves = self._leaves.copy()
        for i, field in self._fields:
            dest = field.unpack(buffer)
            dest.copy_(leaves[i], non_blocking=self._pinned)
            leaves[i] = dest
        return tree_unflatten(leaves, self._spec)

    def stage(self, compute, buffer=None, consumed=None):
        transfer = _transfer_stream(compute.device)
        self.pin(compute.device)
        with torch.cuda.stream(transfer):
            if consumed is not None:
                transfer.wait_event(consumed)
            if buffer is None or buffer.numel() < self.nbytes:
                buffer = torch.empty(self.nbytes, dtype=torch.uint8, device=compute.device)
            buffer.record_stream(compute)
            current = self.copy_to(buffer)
            if (totals := _transfers.get()) is not None:
                totals.groups += 1
                totals.nbytes += self.payload_bytes
            return buffer, current, transfer.record_event()


def _tensor_from_host_buffer(array, dtype):
    if not array.dtype.isnative:
        array = array.astype(array.dtype.newbyteorder("="))
    return torch.from_numpy(array).view(dtype)


class _MemberBufferPickler(pickle.Pickler):
    def __init__(self, stream, parameter_reductions=None):
        super().__init__(stream, protocol=5)
        self.host_tensors = set()
        self.parameter_reductions = parameter_reductions

    def reducer_override(self, obj):
        if self.parameter_reductions is not None:
            if reduction := self.parameter_reductions.get(id(obj)):
                return reduction
            if isinstance(obj, torch.Tensor) and obj.device.type != "cpu":
                # AutoGluon places the fitted context on the serving device upon load.
                if isinstance(obj, torch.nn.Parameter):
                    parameter = torch.nn.Parameter(
                        obj.detach().cpu(), requires_grad=obj.requires_grad
                    )
                    parameter.__dict__.update(obj.__dict__)
                    return parameter.__reduce_ex__(5)
                return obj.cpu().__reduce_ex__(5)
        if isinstance(obj, QuantizedProjection) and id(obj.data) in self.host_tensors:
            # Keep the original host leaves eligible for streaming by this pickler.
            return type(obj), (obj.data, obj.scale)
        if isinstance(obj, _PackedBatch):
            self.host_tensors.update(id(obj._leaves[i]) for i, _ in obj._fields)
        elif (
            type(obj) is torch.Tensor
            and id(obj) in self.host_tensors
            and not obj.requires_grad
        ):
            if obj.dtype == torch.float8_e4m3fn:
                tensor = obj.view(torch.uint8)
            elif obj.dtype == torch.bfloat16:
                tensor = obj.view(torch.int16)
            else:
                tensor = obj
            try:
                array = tensor.numpy()
            except (TypeError, RuntimeError):
                return (
                    NotImplemented  # Let torch serialize unsupported dtypes and views.
                )
            return _tensor_from_host_buffer, (array, obj.dtype)
        return NotImplemented


def dump_with_member_buffers(obj, stream, parameter_reductions=None):
    """Write a normal pickle, streaming host KV buffers without a temporary torch archive."""
    _MemberBufferPickler(stream, parameter_reductions).dump(obj)


def iter_member_batches(groups, *, cache=None, device, cpu_dtype=None):
    """Replay a recipe's groups in order, staging one fitted cache entry per group.

    A joint support/query forward has no fitted cache. Groups may be lazy and
    a staged entry must be consumed before requesting the next group.
    """
    if cache is None:
        return ((group, None) for group in groups)
    batches = cache.iter_on(device)
    if torch.device(device).type == "cpu" and cpu_dtype is not None:
        # A GPU fit may store half-precision projections that a CPU forward consumes in FP32.
        if torch.is_autocast_enabled("cpu"):
            cpu_dtype = torch.get_autocast_dtype("cpu")

        def for_cpu(tensor):
            if tensor.dtype in (torch.float16, torch.bfloat16):
                return tensor.to(cpu_dtype)
            return tensor

        # A codec owns the dtype of both its data and its scales.
        batches = (
            tree_map_only(torch.Tensor, for_cpu, batch,
                          is_leaf=lambda value: isinstance(value, QuantizedProjection))
            for batch in batches
        )
    return zip(groups, batches, strict=True)


def iter_group_queries(groups, queries):
    """Complete one staged member group across a bounded window before advancing.

    The input owns the group plan and the staging slots. A sequence of slices
    or prepared queries can be replayed, a one-shot iterator cannot.
    """
    if iter(queries) is queries:
        raise TypeError("Queries in a member window must be replayable")
    for members, state in groups:
        for index, query in enumerate(queries):
            yield members, state, index, query
        del state


def context_groups(caches, *, support_members=None):
    """Recover contiguous member ranges from the actual prefill batch widths."""
    if caches is None:
        if support_members is None:
            raise ValueError("An uncached forward requires the support member count")
        yield range(support_members), None
        return
    start = 0
    for state in caches:
        stop = start + state.context_shape[0]
        yield range(start, stop), state
        start = stop
        del state


def iter_member_outputs(groups, forward, *, cache=None, device, cpu_dtype=None):
    """Run each staged group and associate its outputs with the original member indices."""
    for group, state in iter_member_batches(
        groups, cache=cache, device=device, cpu_dtype=cpu_dtype
    ):
        indices = group
        if isinstance(group, slice):
            indices = range(group.start or 0, group.stop, group.step or 1)
        yield from zip(indices, forward(group, state), strict=True)
        del state


class MemberBatchCache:
    """Append a group's tensor tree during fit, consume the same groups in order.

    With stream_from_cpu, CPU retains the immutable KV. An accelerator view is
    valid for the current iteration; consume it on the current CUDA stream.
    """

    def __init__(self, *, stream_from_cpu=False):
        self.stream_from_cpu = stream_from_cpu
        self.batches = []

    def append(self, batch):
        self.batches.append(_PackedBatch(batch) if self.stream_from_cpu else batch)

    @classmethod
    def from_host_views(cls, groups):
        """Borrow read-only CPU views when the serving batch size is chosen at query time."""
        cache = cls(stream_from_cpu=True)
        cache.batches = [_PackedBatch.from_host_view(group) for group in groups]
        return cache

    def build(self, groups, encode):
        """Publish all groups together. A missing state requests support replay."""
        fitted = MemberBatchCache(stream_from_cpu=self.stream_from_cpu)
        for group in groups:
            state = encode(group)
            if state is None:
                return False
            fitted.append(state)
            del state
        self.batches = fitted.batches
        return True

    @property
    def transfer_bytes(self):
        """Unpadded payload in one complete host-to-device replay."""
        return sum(batch.payload_bytes for batch in self.batches) if self.stream_from_cpu else 0

    @property
    def largest_staging_bytes(self):
        """Size of the largest aligned GPU transfer buffer for this fitted cache."""
        if not self.stream_from_cpu:
            return 0
        return max((batch.nbytes for batch in self.batches), default=0)

    @property
    def staging_buffer_bytes(self):
        """Space for iter_on's two alternating slots; a single group uses one slot."""
        return min(len(self.batches), 2) * self.largest_staging_bytes

    def resident_batches(self):
        for batch in self.batches:
            yield batch.resident() if self.stream_from_cpu else batch

    def moved(self, device):
        """Prepare storage for a target device, keeping streamed groups on the host."""
        if self.stream_from_cpu:
            # AutoGluon restores the serving device during load. Re-pin here so
            # predict only has to stage each group on the GPU.
            if torch.device(device).type == "cuda":
                for batch in self.batches:
                    batch.pin(device)
            return self
        new = MemberBatchCache()
        new.batches = [
            tree_map_only(torch.Tensor, lambda t: t.to(device), batch)
            for batch in self.batches
        ]
        return new

    def iter_on(self, device):
        batches = self._on_device(torch.device(device))
        totals = _transfers.get()
        if totals is None:
            yield from batches
            return
        for batch in batches:
            totals.reads += 1
            yield batch
            del batch

    def _on_device(self, device):
        if not self.stream_from_cpu or device.type == "cpu":
            yield from self.resident_batches()
            return
        if device.type != "cuda":
            raise ValueError("Member-batched CPU streaming supports CUDA or CPU")
        if not self.batches:
            return

        slots = _request_groups.get()
        if slots is None or self not in slots:
            yield from self._stream_batches(device)
            return
        # Only one or two groups are admitted, so no view can be overwritten by
        # a later prefetch. Keep the views on their originating compute stream.
        stream = torch.cuda.current_stream(device)
        saved = slots[self]
        if saved is not None and saved[0] == stream:
            for group in saved[1]:
                if (totals := _transfers.get()) is not None:
                    totals.staging_reuses += 1
                yield group
            return
        slots[self] = None
        del saved
        groups = []
        for group in self._stream_batches(device):
            groups.append(group)
            if len(groups) == len(self.batches):
                slots[self] = stream, groups
            yield group

    def _stream_batches(self, device):
        from .modeling_utils import input_grad_enabled

        compute = torch.cuda.current_stream(device)
        # Alternate two device buffers. Only reuse a slot once its previous
        # consumer finishes, without blocking the CPU or the other transfer.
        # Backward may still read a group's projections after the next group
        # has run. In this case let autograd own the lifetime of each buffer.
        retain = input_grad_enabled()
        buffers = [None, None]
        consumed = [None, None]

        staged = _pending.get()
        pending = staged.pop((self, compute), None) if staged else None
        if pending is None:
            pending = self.batches[0].stage(compute)
        for index in range(len(self.batches)):
            buffers[index % 2], current, ready = pending
            compute.wait_event(ready)
            if index + 1 < len(self.batches):
                slot = (index + 1) % 2
                pending = self.batches[index + 1].stage(
                    compute, None if retain else buffers[slot], consumed[slot]
                )
            yield current
            consumed[index % 2] = compute.record_event()
