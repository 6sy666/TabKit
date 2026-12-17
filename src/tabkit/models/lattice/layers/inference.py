# Adapted from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. BSD 3-Clause License; see NOTICE and
# src/lattice/_model/LICENSE.

from __future__ import annotations

import math
import os
from collections import OrderedDict
from typing import Any, Callable, Dict, Literal, Optional, Union

import torch
from torch import Tensor
from tqdm.auto import tqdm

from ....activation_offload import (
    ActivationManager,
    AsyncCopyManager,
    DiskTensor,
    OffloadMode,
    PinnedBufferPool,
)
from ....fit_offload import offloading_fit
from ....modeling_utils import input_grad_enabled
from ....nn.attention import flash_attn3_toggle
from ....nn.kv_cache import KVCache


class InferenceManager(ActivationManager):
    """Run a Lattice stage with automatic batching and memory recovery."""

    cache_type = KVCache

    def configure(
        self,
        min_batch_size: int = 1,
        safety_factor: float = 0.8,
        offload: Union[bool, Literal["auto", "gpu", "cpu", "disk"], OffloadMode] = "auto",
        auto_offload_threshold: float = 0.5,
        device: Optional[Union[str, torch.device]] = None,
        use_amp: bool = True,
        use_fa3: bool = True,
        verbose: bool = False,
        # Disk options
        disk_offload_dir: Optional[str] = None,
        disk_min_free_mb: float = 1024.0,
        disk_flush_mb: float = 8192.0,
        disk_cleanup: bool = True,
        disk_file_prefix: str = "",
        disk_dtype: Optional[torch.dtype] = None,
        # CPU options
        cpu_safety_factor: float = 0.85,
        disk_safety_factor: float = 0.95,
        max_pinned_memory_mb: float = 32768.0,  # 32GB
        # Async options
        use_async: bool = True,
        async_depth: int = 4,
        max_batch_cells: int = 0,
    ):
        """Configure inference parameters. Must be called before using InferenceManager.

        Parameters
        ----------
        min_batch_size : int, default=1
            Minimum batch size to try before raising an error. If OOM occurs even
            with this batch size, inference cannot proceed and an error is raised.

        safety_factor : float, default=0.8
            Factor (0-1) to multiply estimated batch size by for conservative memory
            usage. Lower values are safer but may result in more batches.

        max_batch_cells : int, default=0
            Cap on ``batch_items * seq_len`` for one sub-batch, in cells. Peak
            activation memory grows with this product, so capping it keeps the
            footprint independent of the number of columns or rows. ``0`` disables
            the cap.

        offload : Union[bool, str, OffloadMode], default="auto"
            Where to store output tensors during inference:

            - ``"gpu"`` or ``False``: Keep on GPU. Fastest but limited by VRAM.
            - ``"cpu"`` or ``True``: Offload to CPU memory. Uses pinned memory for
              faster transfers if output size <= ``max_pinned_memory_mb``.
            - ``"disk"``: Offload to memory-mapped files. Supports outputs larger than RAM.
            - ``"auto"``: Automatically choose based on available memory. Uses
              ``auto_offload_threshold`` to decide when to offload from GPU.

        auto_offload_threshold : float, default=0.5
            GPU memory threshold (0-1) for automatic offloading. Only used when
            ``offload="auto"``. If output size exceeds this fraction of available
            GPU memory, outputs are offloaded to CPU or disk.

        device : Optional[str or torch.device], default=None
            Device to use for computation. If None, defaults to CUDA if available,
            otherwise CPU.

        use_amp : bool, default=True
            Whether to use automatic mixed precision (AMP) during inference.
            AMP can significantly reduce memory usage and improve performance.

        use_fa3 : bool, default=True
            Whether to use Flash Attention 3 during inference. FA3 can improve
            performance for large sequences but may be slower for small datasets.
            Only effective when the flash_attn_interface package is installed.

        verbose : bool, default=False
            Whether to show progress bars and detailed logging information
            during inference.

        disk_offload_dir : Optional[str], default=None
            Directory for disk offloading (memory-mapped files). If None,
            disk offloading is disabled. When CPU memory is insufficient and
            ``disk_offload_dir`` is None, an error will be raised.

        disk_min_free_mb : float, default=1024.0
            Minimum free disk space (in MB) to maintain. The manager will not
            use disk offloading if it would reduce free space below this threshold.

        disk_flush_mb : float, default=8192.0
            Flush memory-mapped files to disk after writing this many MB.
            Larger values may improve performance but use more memory.

        disk_cleanup : bool, default=True
            Whether to automatically cleanup disk files when tensors are garbage
            collected. If False, files must be manually deleted.

        disk_file_prefix : str, default=""
            Prefix for disk file names. Useful for identifying files from
            different inference runs.

        disk_dtype : Optional[torch.dtype], default=None
            Override dtype for disk storage. If None, uses the input dtype.
            Can be used to save disk space by storing in lower precision.

        cpu_safety_factor : float, default=0.85
            Safety margin for CPU memory. Only this fraction of available CPU
            memory will be considered usable for offloading.

        disk_safety_factor : float, default=0.95
            Safety margin for disk space. Only this fraction of available disk
            space will be considered usable for offloading.

        max_pinned_memory_mb : float, default=32768.0
            Maximum size (in MB) for pinned CPU memory allocation. Outputs larger
            than this will use regular (non-pinned) memory which can be swapped.
            Pinned memory is faster for GPU-CPU transfers but locks physical RAM.
            Set to 0 to disable pinned memory entirely.

        use_async : bool, default=True
            Whether to use async D2H (device-to-host) copy with CUDA streams.
            Enables overlapping computation with data transfer for better throughput.

        async_depth : int, default=4
            Maximum number of pending async copies before blocking. Higher values
            can improve throughput but increase memory usage for pinned buffers.
        """
        self.min_batch_size = int(min_batch_size)
        self.safety_factor = float(safety_factor)
        self.auto_offload_threshold = float(auto_offload_threshold)
        self.use_amp = bool(use_amp)
        self.use_fa3 = bool(use_fa3)
        self.verbose = bool(verbose)

        # Disk settings
        self.disk_offload_dir = disk_offload_dir
        self.disk_min_free_mb = float(disk_min_free_mb)
        self.disk_flush_mb = float(disk_flush_mb)
        self.disk_cleanup = bool(disk_cleanup)
        self.disk_file_prefix = str(disk_file_prefix)
        self.disk_dtype = disk_dtype

        # Safety factors
        self.cpu_safety_factor = float(cpu_safety_factor)
        self.disk_safety_factor = float(disk_safety_factor)
        self.max_pinned_memory_mb = float(max_pinned_memory_mb)

        # Async settings
        self.use_async = bool(use_async)
        self.async_depth = max(1, int(async_depth))

        # Sub-batch cell budget (0 disables the cap)
        self.max_batch_cells = max(0, int(max_batch_cells))

        # Normalize offload mode
        self.offload_mode = self._normalize_offload(offload)

        # Setup device
        if device is None:
            self.exe_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.exe_device = torch.device(device)
        else:
            self.exe_device = device

        # Initialize buffer pool
        self._buffer_pool = PinnedBufferPool()

        self._is_configured = True

    def get_available_gpu_memory(self) -> float:
        """Get available GPU memory in MB.

        By default the probe counts PyTorch's cached allocator blocks as
        available (they are reused for the next allocation), so no
        synchronize/empty_cache flush is needed on every call. Set
        ``LATTICE_GPU_MEM_PROBE=flush`` for the historical behaviour.

        Returns
        -------
        float
            Available GPU memory in megabytes, or 0.0 if CUDA is not
            available or execution device is CPU.
        """
        if not torch.cuda.is_available() or self.exe_device.type != "cuda":
            return 0.0
        if os.environ.get("LATTICE_GPU_MEM_PROBE", "cached").lower() in {"flush", "empty_cache"}:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            return torch.cuda.mem_get_info(self.exe_device)[0] / (1024 * 1024)
        free = torch.cuda.mem_get_info(self.exe_device)[0]
        reserved = torch.cuda.memory_reserved(self.exe_device)
        allocated = torch.cuda.memory_allocated(self.exe_device)
        return (free + max(0, reserved - allocated)) / (1024 * 1024)

    def _run_forward(self, forward_fn: Callable[..., Optional[Tensor]], inputs: Dict[str, Any]) -> Optional[Tensor]:
        """Run the stage under the requested gradient and precision settings."""
        with torch.set_grad_enabled(input_grad_enabled()), flash_attn3_toggle(self.use_fa3):
            if self.use_amp and self.exe_device.type == "cuda":
                with torch.autocast(device_type="cuda"):
                    return forward_fn(**inputs)
            return forward_fn(**inputs)

    def _clamp_by_cells(self, batch_size: int, seq_len: int) -> int:
        """Cap a sub-batch so that ``items x seq_len`` stays within the budget.

        Peak activation of one transformer call grows with the number of
        ``items * seq_len`` cells, not with the table dimensions themselves.
        Without a cap, a wide table (columns folded into the batch) or a tall
        one (rows folded into the batch) would push a single call past the
        available memory even though the per-stage estimate looks acceptable.
        """
        if self.max_batch_cells <= 0 or seq_len <= 0:
            return batch_size
        return max(1, min(batch_size, self.max_batch_cells // seq_len))

    def __call__(
        self,
        forward_fn: Callable[..., Optional[Tensor]],
        inputs: OrderedDict[str, Any],
        auto_batch: bool = True,
        output_repeat: int = 1,
        *,
        discard_output: bool = False,
    ) -> Optional[Tensor]:
        """Execute forward pass with automatic batching and memory management.

        This method runs the provided forward function on the inputs, automatically
        handling batch splitting, memory offloading, and OOM recovery. It is the
        main entry point for running inference through the manager.

        Parameters
        ----------
        forward_fn : Callable[..., Optional[Tensor]]
            Model forward function that takes keyword arguments matching the keys
            in ``inputs`` and returns a tensor output, or None for a cache-only pass.

        inputs : OrderedDict[str, Any]
            OrderedDict of inputs where the first value must be a tensor of shape
            ``(..., seq_len, in_dim)``. The leading dimensions are treated as batch
            dimensions that may be split for memory efficiency. Non-tensor values
            are passed through unchanged.

        auto_batch : bool, default=True
            Whether to automatically split inputs into smaller batches based on
            estimated safe batch size. If False, processes all inputs at once.

        output_repeat : int, default=1
            Memory estimation multiplier for the output tensor. Use values > 1 when
            the output will be manipulated to create multiple derived outputs in
            subsequent operations (e.g. shuffled multiple times for feature ordering).

        discard_output : bool, default=False
            Skip allocating or copying tensor outputs for cache-only forwards.

        Returns
        -------
        Tensor
            Combined output tensor from all batches. The tensor will be on the
            device determined by the offload mode:

            - GPU mode: Returns GPU tensor
            - CPU mode: Returns CPU tensor (pinned or non-pinned)
            - Disk mode: Returns CPU tensor backed by memory-mapped file

        Notes
        -----
        - For CPU execution (no CUDA), batching is not supported and the forward
          function is called once with all inputs.
        - When OOM occurs, batch size is halved and inference is retried.
        - Async copy is used when ``use_async=True`` and offloading to CPU/disk.
        """

        if not self._is_configured:
            raise RuntimeError("InferenceManager must be configured before running inference. Call configure() first.")

        # Non-batched execution
        if not auto_batch or input_grad_enabled():
            out = self._run_forward(forward_fn, self._prepare_inputs(inputs))
            return None if discard_output else out

        # CPU/MPS execution: batching not supported (requires CUDA memory APIs)
        if self.exe_device.type in ("cpu", "mps"):
            out = forward_fn(**inputs)
            return None if discard_output else out

        # Extract shape/dtype info
        first_value = next(iter(inputs.values()))
        if not isinstance(first_value, torch.Tensor):
            raise ValueError("First input must be a tensor.")
        if first_value.dim() < 3:
            raise ValueError(f"First tensor input must have at least 3 dimensions, got {first_value.dim()}")

        *batch_dims, seq_len, in_dim = first_value.shape
        input_dtype = first_value.dtype
        inputs_on_cuda = first_value.is_cuda
        total_bs = math.prod(batch_dims)

        # Estimate batch size
        gpu_mem, batch_size = self.estimate_safe_batch_size(seq_len, include_inputs=not inputs_on_cuda, in_dim=in_dim)
        estimated_bs = batch_size
        batch_size = self._clamp_by_cells(batch_size, seq_len)

        if self.verbose:
            print(
                f"\nAvailable GPU memory: {gpu_mem / 1024:.2f}GB, seq_len: {seq_len}, "
                f"estimated batch size for {self.enc_name}: {estimated_bs}"
                + (
                    f" (capped to {batch_size} by max_batch_cells={self.max_batch_cells})"
                    if batch_size != estimated_bs
                    else ""
                )
            )

        # Calculate output shape
        if self.out_no_seq:
            output_shape = (*batch_dims, self.out_dim)
        else:
            output_shape = (*batch_dims, seq_len, self.out_dim)

        # Cache-only forwards populate the input KVCache and return None.
        mode = OffloadMode.GPU
        if not discard_output:
            output_mb = self._estimate_tensor_mb(tuple(output_shape), input_dtype, repeat=output_repeat)
            cpu_free = self.get_available_cpu_memory()
            disk_free = self.get_available_disk_space(self.disk_offload_dir)
            mode, reason = self._resolve_offload_mode(output_mb, gpu_mem, cpu_free, disk_free)
            if self.verbose:
                eff_disk = max(0, disk_free - self.disk_min_free_mb)
                print(
                    f"Offload decision: mode={mode.name} (reason={reason})\n"
                    f"Output size: {output_mb / 1024:.2f}GB (repeat={output_repeat}), "
                    f"CPU free: {cpu_free / 1024:.2f}GB, "
                    f"GPU free: {gpu_mem / 1024:.2f}GB, "
                    f"Disk free (effective): {eff_disk / 1024:.2f}GB @ {self.disk_offload_dir}"
                )
                if mode != OffloadMode.GPU:
                    print(
                        "Note: this stage runs off-GPU (host memory or disk). The pipeline follows the "
                        "activation's device, so later stages run there too. Shrink the test batch "
                        "(LATTICE_TEST_CHUNK_CELLS) to keep the activations on the GPU."
                    )

        # Single batch case
        if batch_size >= total_bs:
            out = self._run_forward(forward_fn, self._prepare_inputs(inputs))

            if discard_output:
                return None
            if mode == OffloadMode.GPU:
                return out
            if mode == OffloadMode.CPU:
                return out.cpu()
            # DISK
            outputs, _ = self._allocate_output_buffer(mode, tuple(out.shape), input_dtype)
            if isinstance(outputs, DiskTensor):
                outputs[...] = out.cpu()
                outputs.flush()
                return outputs.tensor
            outputs.copy_(out.cpu())
            return outputs

        # Multi-batch execution
        outputs = None
        if not discard_output and not offloading_fit():
            outputs, _ = self._allocate_output_buffer(mode, tuple(output_shape), input_dtype)

        # Setup async copy manager if using async and offloading
        async_copy: Optional[AsyncCopyManager] = None
        if self.use_async and self.exe_device.type == "cuda" and mode != OffloadMode.GPU:
            async_copy = AsyncCopyManager(
                self.exe_device,
                max_pending=self.async_depth,
                buffer_pool=self._buffer_pool,
            )

        # Track in MB for consistency with disk_flush_mb
        bytes_since_flush_mb = 0.0

        store_cache_keys = self.cache_outputs(inputs)

        # Main inference loop with OOM recovery
        while True:
            try:
                split_sizes = self.compute_split_sizes(batch_dims, batch_size)
                n_batches = self.compute_n_batches(batch_dims, split_sizes)
                batch_iterator = self.create_multidim_batches(
                    inputs, batch_dims, split_sizes, store_cache_keys
                )

                if self.verbose:
                    batch_iterator = tqdm(
                        batch_iterator, total=n_batches, desc=f"Processing {self.enc_name}", unit="batch"
                    )

                for batch_dict, indices in batch_iterator:
                    out = self._run_forward(forward_fn, batch_dict)

                    self.store_batch(inputs, batch_dict, indices, batch_dims, store_cache_keys)

                    if discard_output:
                        del out
                        del batch_dict
                        continue
                    if outputs is None:
                        outputs, _ = self._allocate_output_buffer(mode, tuple(output_shape), out.dtype)
                    if mode == OffloadMode.GPU:
                        outputs[indices] = out
                    else:
                        if async_copy is not None:
                            async_copy.submit_copy(out, outputs, indices)
                            # Check if we need to flush (async manager tracks bytes internally)
                            if isinstance(outputs, DiskTensor) and self.disk_flush_mb > 0:
                                if async_copy.get_bytes_written() >= self.disk_flush_mb:
                                    outputs.flush()
                                    async_copy.reset_bytes_counter()
                        else:
                            out_cpu = out.cpu()
                            outputs[indices] = out_cpu
                            bytes_since_flush_mb += out_cpu.numel() * out_cpu.element_size() / (1024 * 1024)

                            # Periodic flush for disk
                            if isinstance(outputs, DiskTensor) and self.disk_flush_mb > 0:
                                if bytes_since_flush_mb >= self.disk_flush_mb:
                                    outputs.flush()
                                    bytes_since_flush_mb = 0.0

                    del out
                    del batch_dict

                # Drain async copies
                if async_copy is not None:
                    async_copy.drain_all()

                # Final flush
                if isinstance(outputs, DiskTensor):
                    outputs.flush()
                    return outputs.tensor

                return outputs

            except torch.cuda.OutOfMemoryError as e:
                if async_copy is not None:
                    async_copy.clear()

                # Clear pre-allocated cache entries before retry
                for cache_key in store_cache_keys:
                    inputs[cache_key].kv.clear()
                    if hasattr(inputs[cache_key], "ecdf"):
                        inputs[cache_key].ecdf = None

                if batch_size <= self.min_batch_size:
                    raise torch.cuda.OutOfMemoryError(
                        f"Failed to execute even with minimum batch size {self.min_batch_size}. Error: {e}"
                    ) from e

                if self.verbose:
                    print(f"OOM with batch_size={batch_size}, reducing to {max(self.min_batch_size, batch_size // 2)}")

                if self.exe_device.type == "cuda":
                    torch.cuda.empty_cache()

                batch_size = max(self.min_batch_size, batch_size // 2)
