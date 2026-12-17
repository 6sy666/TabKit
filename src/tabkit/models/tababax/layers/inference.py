# This file is based on TabICL v2 and has been modified by TabAbax.
# https://github.com/soda-inria/tabicl
#
# Original copyright:
# Copyright (c) 2025, Soda team @ Inria
#
# TabAbax modifications:
# Copyright (c) 2026 TabAbax
#
# The original TabICL-derived portions remain under BSD-3-Clause.
# See NOTICE and LICENSES/BSD-3-Clause.txt.

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Callable, Dict, Literal, Optional, Tuple, Union

import torch
from torch import Tensor
from tqdm.auto import tqdm

from ....activation_offload import (
    ActivationManager,
    AsyncCopyManager,
    DiskTensor,
    MemoryEstimator,
    OffloadMode,
    PinnedBufferPool,
)
from ....modeling_utils import input_grad_enabled
from ....nn.attention import flash_attn3_toggle
from .._torch_devices import resolve_torch_device
from ....nn.kv_cache import KVCache


class InferenceManager(ActivationManager):
    """Run a TabAbax stage with automatic batching and memory recovery."""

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
        reuse_input_buffer: bool = False,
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
            otherwise XPU, then MPS, and falls back to CPU.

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
            Whether to use async D2H (device-to-host) copy with backend stream/event
            primitives when available. Enables overlapping computation with data
            transfer for better throughput.

        async_depth : int, default=4
            Maximum number of pending async copies before blocking. Higher values
            can improve throughput but increase memory usage for pinned buffers.

        reuse_input_buffer : bool, default=False
            Reuse the first input tensor as output storage when its shape and dtype
            exactly match the output. The caller must ensure batches are independent,
            because completed input slices are overwritten. OOM recovery is disabled
            after the first slice is committed so partially overwritten input is
            never retried silently.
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
        self.reuse_input_buffer = bool(reuse_input_buffer)

        # Normalize offload mode
        self.offload_mode = self._normalize_offload(offload)

        # Setup device
        self.exe_device = resolve_torch_device(device)

        # Initialize buffer pool
        self._buffer_pool = PinnedBufferPool()

        self._is_configured = True

    def get_available_gpu_memory(self) -> float:
        """Get available GPU memory in MB.

        Synchronizes device operations and clears cache before checking to get
        an accurate reading of available memory.

        Backends that expose ``mem_get_info`` (CUDA, XPU) use that API. On MPS,
        which does not provide ``mem_get_info``, free memory is approximated as
        ``recommended_max_memory - current_allocated_memory`` so that
        auto-batching can still run.

        Returns
        -------
        float
            Available GPU memory in megabytes, or 0.0 if the selected backend
            does not expose memory information.
        """
        backend_api = self._get_device_backend_api()
        if backend_api is None:
            return 0.0

        synchronize = getattr(backend_api, "synchronize", None)
        if callable(synchronize):
            synchronize()

        self._empty_backend_cache(backend_api)

        mem_get_info = getattr(backend_api, "mem_get_info", None)
        if callable(mem_get_info):
            try:
                free_mem, _ = mem_get_info(self.exe_device)
            except TypeError:
                # Some backends may expose mem_get_info() without a device argument.
                free_mem, _ = mem_get_info()
            except Exception:
                return 0.0
            return free_mem / (1024 * 1024)

        # MPS (and similar) fallback without mem_get_info.
        recommended = getattr(backend_api, "recommended_max_memory", None)
        current = getattr(backend_api, "current_allocated_memory", None)
        if callable(recommended) and callable(current):
            try:
                free_mem = recommended() - current()
            except Exception:
                return 0.0
            return max(0.0, free_mem) / (1024 * 1024)

        return 0.0

    ################################################################################
    # PATCH BEGIN: auto downgrade helpers. Small tables stay on GPU. When the stored
    # output plus the profiled forward peak exceed safety_factor * free GPU, the
    # stored output moves to CPU, or to disk. A later OOM can promote to disk once.
    ################################################################################
    def _estimate_forward_peak_mb(
        self,
        batch_size: int,
        total_bs: int,
        seq_len: int,
        include_inputs: bool,
        in_dim: Optional[int],
    ) -> float:
        """Profiled forward peak for the batch that will actually run. Unknown encoders return 0."""
        if self.enc_name not in MemoryEstimator.coefficients:
            return 0.0
        bs = max(1, min(int(batch_size), max(1, int(total_bs))))
        return float(
            MemoryEstimator.estimate_peak_mem(
                bs,
                int(seq_len),
                self.enc_name,
                include_inputs=include_inputs and in_dim is not None,
                in_dim=in_dim,
            )
        )

    def _downgrade_gpu_for_forward(
        self,
        mode: OffloadMode,
        *,
        output_mb: float,
        forward_mb: float,
        gpu_free_mb: float,
        cpu_free_mb: float,
        disk_free_mb: float,
    ) -> Tuple[OffloadMode, str]:
        """Keep a small AUTO run on GPU. Move the stored output off GPU when it would sit beside the forward.

        ``mode`` itself only prices the output tensor. The forward peak is extra and stays on GPU
        even after the output is offloaded, so a GPU decision that ignores it can OOM on a large table.
        """
        if self.offload_mode != OffloadMode.AUTO or mode != OffloadMode.GPU or gpu_free_mb <= 0:
            return mode, ""
        if output_mb + forward_mb <= gpu_free_mb * self.safety_factor:
            return mode, ""

        safe_cpu_mb = cpu_free_mb * self.cpu_safety_factor
        has_disk = self.disk_offload_dir is not None
        effective_disk = max(0.0, disk_free_mb - self.disk_min_free_mb) if has_disk else 0.0
        safe_disk_mb = effective_disk * self.disk_safety_factor
        if output_mb <= safe_cpu_mb:
            return OffloadMode.CPU, "output+forward exceeds GPU budget, output fits CPU"
        if has_disk and output_mb <= safe_disk_mb:
            return OffloadMode.DISK, "output+forward exceeds GPU budget, output fits disk"
        if has_disk:
            return OffloadMode.DISK, "output+forward exceeds GPU budget, prefer disk"
        return mode, ""

    def _can_promote_oom_to_disk(self, mode: OffloadMode, disk_promoted: bool) -> bool:
        """True once, only for auto, when the stored output is not already on disk."""
        return (
            self.offload_mode == OffloadMode.AUTO
            and mode != OffloadMode.DISK
            and self.disk_offload_dir is not None
            and not disk_promoted
        )

    ################################################################################
    # PATCH END: auto downgrade helpers
    ################################################################################

    def _run_forward(self, forward_fn: Callable[..., Tensor], inputs: Dict[str, Any]) -> Tensor:
        """Run the stage under the requested gradient and precision settings."""
        with torch.set_grad_enabled(input_grad_enabled()), flash_attn3_toggle(self.use_fa3):
            if self.use_amp:
                with torch.autocast(device_type=self.exe_device.type):
                    return forward_fn(**inputs)
            return forward_fn(**inputs)

    def _reusable_input_buffer(
        self,
        first_value: Tensor,
        output_shape: Tuple[int, ...],
        input_dtype: torch.dtype,
        output_repeat: int,
    ) -> Optional[Tensor]:
        """Return the first input when it can safely provide output storage.

        This only establishes storage compatibility. The caller is responsible for
        enabling this option exclusively for transforms whose leading-dimension
        batches are independent (TabAbax Row1 and Col2).
        """
        if not self.reuse_input_buffer or output_repeat != 1:
            return None
        if first_value.requires_grad:
            return None
        if tuple(first_value.shape) != tuple(output_shape) or first_value.dtype != input_dtype:
            return None
        return first_value

    def __call__(
        self,
        forward_fn: Callable[..., Tensor],
        inputs: OrderedDict[str, Any],
        auto_batch: bool = True,
        output_repeat: int = 1,
    ) -> Tensor:
        """Execute forward pass with automatic batching and memory management.

        This method runs the provided forward function on the inputs, automatically
        handling batch splitting, memory offloading, and OOM recovery. It is the
        main entry point for running inference through the manager.

        Parameters
        ----------
        forward_fn : Callable[..., Tensor]
            Model forward function that takes keyword arguments matching the keys
            in ``inputs`` and returns a tensor output.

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
        - For CPU execution, batching is not supported and the forward runs once
          via ``_run_forward`` (optional AMP + input preparation).
        - Accelerator backends with a usable memory query (CUDA, XPU, and MPS via
          an approximate free-memory estimate) use auto-batching and OOM recovery.
        - When OOM occurs, batch size is halved and inference is retried.
        - Async copy is used when ``use_async=True`` and offloading to CPU/disk.
        """

        if not self._is_configured:
            raise RuntimeError("InferenceManager must be configured before running inference. Call configure() first.")

        # Non-batched execution
        if not auto_batch or input_grad_enabled():
            return self._run_forward(forward_fn, self._prepare_inputs(inputs))

        # CPU: no accelerator memory APIs for safe batch sizing; still route
        # through _run_forward so AMP/grad wrapping stays consistent.
        if self.exe_device.type == "cpu":
            return self._run_forward(forward_fn, self._prepare_inputs(inputs))

        # Extract shape/dtype info
        first_value = next(iter(inputs.values()))
        if not isinstance(first_value, torch.Tensor):
            raise ValueError("First input must be a tensor.")
        if first_value.dim() < 3:
            raise ValueError(f"First tensor input must have at least 3 dimensions, got {first_value.dim()}")

        *batch_dims, seq_len, in_dim = first_value.shape
        input_dtype = first_value.dtype
        inputs_on_device = self._is_tensor_on_exe_device(first_value)
        total_bs = math.prod(batch_dims)

        # Estimate batch size
        gpu_mem, batch_size = self.estimate_safe_batch_size(seq_len, include_inputs=not inputs_on_device, in_dim=in_dim)

        if self.verbose:
            print(
                f"\nAvailable GPU memory: {gpu_mem / 1024:.2f}GB, seq_len: {seq_len}, "
                f"estimated batch size for {self.enc_name}: {batch_size}"
            )

        # Calculate output shape
        if self.out_no_seq:
            output_shape = (*batch_dims, self.out_dim)
        else:
            output_shape = (*batch_dims, seq_len, self.out_dim)
        reusable_outputs = self._reusable_input_buffer(
            first_value,
            tuple(output_shape),
            input_dtype,
            output_repeat,
        )

        # Estimate output size
        output_mb = self._estimate_tensor_mb(tuple(output_shape), input_dtype, repeat=output_repeat)
        cpu_free = self.get_available_cpu_memory()
        disk_free = self.get_available_disk_space(self.disk_offload_dir)

        # Resolve offload mode
        mode, reason = self._resolve_offload_mode(output_mb, gpu_mem, cpu_free, disk_free)
        ################################################################################
        # PATCH BEGIN: after the original output-size decision, auto may move the
        # stored output off GPU when output + forward peak exceed the GPU budget.
        ################################################################################
        forward_mb = self._estimate_forward_peak_mb(
            batch_size, total_bs, seq_len, not inputs_on_device, in_dim
        )
        mode, downgrade_reason = self._downgrade_gpu_for_forward(
            mode,
            output_mb=output_mb,
            forward_mb=forward_mb,
            gpu_free_mb=gpu_mem,
            cpu_free_mb=cpu_free,
            disk_free_mb=disk_free,
        )
        ################################################################################
        # PATCH END
        ################################################################################

        if self.verbose:
            eff_disk = max(0, disk_free - self.disk_min_free_mb)
            print(
                f"Offload decision: mode={mode.name} (reason={reason})\n"
                f"Output size: {output_mb / 1024:.2f}GB (repeat={output_repeat}), "
                ################################################################################
                # PATCH: print the forward-peak estimate used by the downgrade above
                f"forward peak est: {forward_mb / 1024:.2f}GB, "
                ################################################################################
                f"CPU free: {cpu_free / 1024:.2f}GB, "
                f"GPU free: {gpu_mem / 1024:.2f}GB, "
                f"Disk free (effective): {eff_disk / 1024:.2f}GB @ {self.disk_offload_dir}"
            )
            ################################################################################
            # PATCH: log when auto moved the stored output off GPU
            if downgrade_reason:
                print(f"Offload adjusted: mode={mode.name} ({downgrade_reason})")
            if reusable_outputs is not None:
                print("Output storage: reusing the first input buffer in-place")
            ################################################################################

        # Single batch case. A full forward that does not fit falls through to sliced batches.
        if batch_size >= total_bs:
            ################################################################################
            # PATCH BEGIN: single-batch OOM under auto switches the stored output to disk
            # and retries with smaller batches. The else branch below is the original return.
            ################################################################################
            try:
                out = self._run_forward(forward_fn, self._prepare_inputs(inputs))
            except torch.OutOfMemoryError:
                self._empty_backend_cache()
                if total_bs <= self.min_batch_size:
                    raise
                if reusable_outputs is None and self._can_promote_oom_to_disk(mode, disk_promoted=False):
                    mode = OffloadMode.DISK
                    if self.verbose:
                        print("Single-batch OOM under auto, moving stored output to disk and slicing batches")
                batch_size = max(self.min_batch_size, min(int(batch_size), int(total_bs)) // 2)
                if self.verbose:
                    print(f"Single-batch OOM, retrying with batch_size={batch_size}")
            ################################################################################
            # PATCH END
            ################################################################################
            else:
                if reusable_outputs is not None:
                    reusable_outputs.copy_(
                        out.to(device=reusable_outputs.device, dtype=reusable_outputs.dtype)
                    )
                    return reusable_outputs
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

        ################################################################################
        # PATCH: comment only. The allocation below is original. disk_promoted is new.
        # Multi-batch execution. disk_promoted flips at most once after a real OOM.
        ################################################################################
        reuse_active = reusable_outputs is not None
        if reuse_active:
            outputs = reusable_outputs
        else:
            outputs, _ = self._allocate_output_buffer(mode, tuple(output_shape), input_dtype)

        # Setup async copy manager if using async and offloading
        async_copy: Optional[AsyncCopyManager] = None
        if self.use_async and mode != OffloadMode.GPU and not reuse_active:
            async_copy = AsyncCopyManager(
                self.exe_device,
                max_pending=self.async_depth,
                buffer_pool=self._buffer_pool,
            )

        # Track in MB for consistency with disk_flush_mb
        bytes_since_flush_mb = 0.0

        store_cache_keys = self.cache_outputs(inputs)

        # Main inference loop with OOM recovery
        ################################################################################
        # PATCH: already on disk means this loop must not promote again
        disk_promoted = mode == OffloadMode.DISK
        ################################################################################
        reused_slices_written = False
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

                    if reuse_active:
                        outputs[indices].copy_(
                            out.to(device=outputs.device, dtype=outputs.dtype)
                        )
                        reused_slices_written = True
                    elif mode == OffloadMode.GPU:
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

            except torch.OutOfMemoryError as e:
                if async_copy is not None:
                    async_copy.clear()

                if reuse_active and reused_slices_written:
                    raise RuntimeError(
                        "CUDA OOM after an in-place output slice was committed. "
                        "The input buffer is partially overwritten, so retry is refused "
                        "to preserve inference correctness. Re-run the full forward with "
                        "a smaller batch or a lower safety_factor."
                    ) from e

                # Clear pre-allocated cache entries before retry
                for cache_key in store_cache_keys:
                    inputs[cache_key].kv.clear()

                ################################################################################
                # PATCH BEGIN: one OOM under auto drops the GPU/CPU output buffer and
                # retries the same batch with the stored output on disk.
                ################################################################################
                # The full output buffer is what auto left on GPU. Drop it to disk once
                # before giving up, including when the batch is already at its minimum.
                if not reuse_active and self._can_promote_oom_to_disk(mode, disk_promoted):
                    disk_promoted = True
                    del outputs
                    self._empty_backend_cache()
                    mode = OffloadMode.DISK
                    outputs, _ = self._allocate_output_buffer(mode, tuple(output_shape), input_dtype)
                    async_copy = None
                    if self.use_async:
                        async_copy = AsyncCopyManager(
                            self.exe_device,
                            max_pending=self.async_depth,
                            buffer_pool=self._buffer_pool,
                        )
                    bytes_since_flush_mb = 0.0
                    if self.verbose:
                        print("OOM with the stored output on GPU/CPU, retrying with disk")
                    continue
                ################################################################################
                # PATCH END
                ################################################################################

                if batch_size <= self.min_batch_size:
                    raise RuntimeError(
                        f"Failed to execute even with minimum batch size {self.min_batch_size}. Error: {e}"
                    )

                if self.verbose:
                    print(f"OOM with batch_size={batch_size}, reducing to {max(self.min_batch_size, batch_size // 2)}")

                self._empty_backend_cache()

                batch_size = max(self.min_batch_size, batch_size // 2)
