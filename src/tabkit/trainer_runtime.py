"""Device placement, mixed precision and distributed optimization of table losses."""

import inspect
import os
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import partial
from itertools import islice

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


@contextmanager
def distributed_training(device="cpu"):
    """Select the torchrun device. Only tear down a group initialized here."""
    device = torch.device(device)
    launch = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if device.type == "cuda":
        if launch:
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device.index if device.index is not None else 0)
    initialize = launch and not dist.is_initialized()
    if initialize:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        yield device
    finally:
        if initialize:
            dist.destroy_process_group()


# Keep the compiled callable off the model so evaluation, serialization and
# concurrent trainers retain the ordinary forward and state_dict names.
_training_forward = ContextVar("training_forward", default=None)


def table_forward(model):
    current = _training_forward.get()
    if current is not None and current[0] is model:
        return current[1]
    return model.forward_tables


def _prepare_loss(model, args, compute_loss):
    if not (args.torch_compile or args.gradient_checkpointing):
        return compute_loss
    if not hasattr(model, "forward_tables"):
        raise TypeError("Training compilation and checkpointing require a TabModel forward_tables")
    forward = model.forward_tables
    if args.torch_compile:
        forward = torch.compile(forward, backend=args.torch_compile_backend)
    if args.gradient_checkpointing:
        from torch.utils.checkpoint import checkpoint

        forward = partial(checkpoint, forward, use_reentrant=False)

    def loss(batch):
        token = _training_forward.set((model, forward))
        try:
            return compute_loss(batch)
        finally:
            _training_forward.reset(token)

    return loss


class _LossModule(torch.nn.Module):
    """Run the task head's batch_loss (or a Trainer override) inside DDP.forward."""

    def __init__(self, model, compute_loss):
        super().__init__()
        self.model = model
        self.compute_loss = compute_loss

    def forward(self, batch):
        return self.compute_loss(batch)


class TrainingRuntime:
    def __init__(self, model, args, compute_loss):
        self.args = args
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.device = self.params[0].device
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        if self.world_size == 1 and int(os.environ.get("WORLD_SIZE", "1")) > 1:
            raise RuntimeError("Use distributed_training(device) or initialize a process group")
        if args.fp16 and self.device.type != "cuda":
            raise ValueError("fp16 training requires CUDA")
        self.scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)
        self.loss = _prepare_loss(model, args, compute_loss)
        if self.world_size > 1:
            # PyTorch renamed broadcast_buffers to forward_sync_buffers.
            sync_key = (
                "forward_sync_buffers"
                if "forward_sync_buffers" in inspect.signature(DistributedDataParallel).parameters
                else "broadcast_buffers"
            )
            self.loss = DistributedDataParallel(
                _LossModule(model, self.loss),
                device_ids=[self.device.index] if self.device.type == "cuda" else None,
                find_unused_parameters=True,
                **{sync_key: False},
            )

    def broadcast(self, value):
        if self.world_size == 1:
            return value
        objects = [value]
        dist.broadcast_object_list(objects, src=0, device=self.device)
        return objects[0]

    def evaluate_on_main(self, evaluate, dataset):
        """Share scalar metrics or propagate validation failure before the next update."""
        if self.world_size == 1:
            return evaluate(dataset, "eval")
        result = None
        if self.rank == 0:
            try:
                result = evaluate(dataset, "eval")
            except Exception as exc:
                self.broadcast(f"{type(exc).__name__}: {exc}")
                raise
        result = self.broadcast(result)
        if isinstance(result, str):
            raise RuntimeError(f"Validation failed on rank zero: {result}")
        return result

    def stream(self, dataset, make_batches):
        # Online generators do expensive sampling locally. Other inputs are a
        # replicated, deterministic stream partitioned by global microbatch index.
        if self.world_size > 1 and hasattr(dataset, "for_rank"):
            dataset = dataset.for_rank(self.rank, self.world_size)
            return make_batches(dataset), 1
        return make_batches(dataset), self.world_size

    def window(self, batches, stride):
        group = list(islice(batches, self.args.gradient_accumulation_steps * stride))
        if not group:
            return [], 0
        local = group[self.rank :: stride] if stride > 1 else group
        weighted = [(batch, sum(e.query_rows for e in batch.episodes)) for batch in local]
        # Keep every rank in the last backward even for a short final window.
        if not weighted:
            weighted.append((group[0], 0))
        return weighted, len(group)

    def update(self, window, optimizer):
        rows = sum(count for _, count in window)
        tables = sum(len(batch.episodes) for batch, count in window if count)
        if self.world_size > 1:
            counts = torch.tensor([rows, tables], device=self.device)
            dist.all_reduce(counts)
            rows, tables = counts.tolist()
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=self.device)
        for index, (batch, count) in enumerate(window):
            defer = self.world_size > 1 and index + 1 < len(window)
            with self.loss.no_sync() if defer else nullcontext():
                with torch.autocast(
                    self.device.type,
                    enabled=self.args.fp16 or self.args.bf16,
                    dtype=torch.float16 if self.args.fp16 else torch.bfloat16,
                ):
                    loss = self.loss(batch)
                total += loss.detach().float() * count
                # DDP averages gradients across ranks. Undo that factor to
                # obtain the global mean over query rows, including short tails.
                self.scaler.scale(loss * (count * self.world_size / rows)).backward()
        if self.world_size > 1:
            dist.all_reduce(total)
        if not torch.isfinite(total):
            raise FloatingPointError("Non-finite training loss")
        self.scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(
            self.params, self.args.max_grad_norm, error_if_nonfinite=not self.args.fp16
        )
        previous = self.scaler.get_scale() if self.args.fp16 else None
        self.scaler.step(optimizer)
        self.scaler.update()
        if previous is not None and self.scaler.get_scale() < previous:
            if self.scaler.get_scale() == 0:
                raise FloatingPointError("FP16 gradient scaling underflow")
            return None
        return total.item(), rows, tables, norm.item()
