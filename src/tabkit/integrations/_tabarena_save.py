"""Save native checkpoint references alongside AutoGluon's fitted tensor state."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from filelock import FileLock

from tabkit.member_cache import MemberBatchCache, dump_with_member_buffers

try:
    from autogluon.core.models.abstract import _tensor_pickle
except ImportError:  # Earlier supported AutoGluon releases read a single pickle.
    _tensor_pickle = None


# A pickle reader stops at STOP. This trailer lets the loader choose the tensor
# read policy before unpickling, and is published atomically with the metadata.
_PINNED_MEMBERS_TRAILER = b"tabkit:pinned_members:v1\n"


def loads_pinned_members(path, model_file_name):
    if _tensor_pickle is None or "://" in str(path):
        return False
    try:
        with (Path(path) / model_file_name).open("rb") as stream:
            if stream.seek(0, os.SEEK_END) < len(_PINNED_MEMBERS_TRAILER):
                return False
            stream.seek(-len(_PINNED_MEMBERS_TRAILER), os.SEEK_END)
            return stream.read() == _PINNED_MEMBERS_TRAILER
    except FileNotFoundError:
        return False


if _tensor_pickle is not None:

    class _CheckpointTensorPickler(_tensor_pickle._TensorPickler):
        def __init__(self, stream, reductions):
            super().__init__(stream, tensor_type=torch.Tensor, token=uuid4().hex)
            self.reductions = reductions
            self.has_streamed_members = False

        def reducer_override(self, obj):
            if (
                isinstance(obj, MemberBatchCache)
                and obj.stream_from_cpu
                and any(batch.nbytes for batch in obj.batches)
            ):
                self.has_streamed_members = True
            reference = self.reductions.get(id(obj))
            if reference is not None:
                return reference
            return super().reducer_override(obj)


def save_fitted_model(model, target, reductions):
    """Stage the metadata and tensor file together before publishing either."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / target.name
        if _tensor_pickle is None:
            with staged.open("wb") as stream:
                dump_with_member_buffers(model, stream, reductions)
            os.replace(staged, target)
            return

        tensors = target.with_name(model.model_tensors_file_name)
        staged_tensors = Path(temp) / tensors.name
        with staged.open("wb") as stream:
            pickler = _CheckpointTensorPickler(stream, reductions or {})
            pickler.dump(model)
            if (
                pickler.has_streamed_members
                and pickler.tensors
                and model.device_train is not None
                and torch.device(model.device_train).type == "cuda"
            ):
                stream.write(_PINNED_MEMBERS_TRAILER)
        if pickler.tensors:
            payload = {"token": pickler.token, "tensors": pickler.tensors}
            if not _tensor_pickle._save_tensors(torch, payload, str(staged_tensors)):
                # torch.save rejects differently typed views of the same storage.
                # Inline them while keeping the frozen parameter references.
                staged_tensors.unlink(missing_ok=True)
                with staged.open("wb") as stream:
                    dump_with_member_buffers(model, stream, reductions)

        with FileLock(str(target) + ".lock"):
            if staged_tensors.exists():
                previous = Path(temp) / "previous.pt"
                if tensors.exists():
                    os.link(tensors, previous)
                os.replace(staged_tensors, tensors)
                try:
                    os.replace(staged, target)
                except OSError:
                    if previous.exists():
                        os.replace(previous, tensors)
                    else:
                        tensors.unlink()
                    raise
            else:
                os.replace(staged, target)
                tensors.unlink(missing_ok=True)
