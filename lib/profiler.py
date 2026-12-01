# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic per-stage CUDA-event profiler for transformer blocks.

Used by the ``DiTFastAttnPatch`` node when ``profile=True`` to split a sampling
run into ``attention`` / ``linear_offload`` (MLP fc1/fc2 + weight offload) /
``norm_adaln`` (adaLN projection + RMSNorm + modulation) buckets, plus the whole
``dit_sampling`` wall. Profiling is an offline diagnostic: it synchronizes per
stage (CUDA events) and is never enabled on the production hot path.

The timing core runs on CPU with ``time.perf_counter`` so it is unit-testable
without a GPU; on CUDA tensors it uses ``torch.cuda.Event`` for device-accurate
elapsed time.
"""

from __future__ import annotations

import os

import json
import time
import types
from pathlib import Path

import torch


def _is_cuda(obj) -> bool:
    return isinstance(obj, torch.Tensor) and obj.device.type == "cuda"


class _StageTimer:
    """Context manager accumulating elapsed seconds into a target bucket.

    Records both CUDA-event time (device-accurate) and perf_counter wall time so
    a diagnostic run can reveal stream/graph-capture discrepancies (event time
    collapses to ~0 while CPU wall stays real, or vice versa).
    """

    def __init__(self, sink: dict, key: str, use_cuda: bool, pc_sink: dict | None = None):
        self.sink = sink
        self.key = key
        self.use_cuda = use_cuda
        self.pc_sink = pc_sink if pc_sink is not None else sink
        self._start = None
        self._end = None
        self._cpu0 = 0.0

    def __enter__(self):
        self._cpu0 = time.perf_counter()
        if self.use_cuda:
            self._start = torch.cuda.Event(enable_timing=True)
            self._end = torch.cuda.Event(enable_timing=True)
            self._start.record()
        return self

    def __exit__(self, *exc):
        if self.use_cuda:
            self._end.record()
            torch.cuda.synchronize()
            elapsed = self._start.elapsed_time(self._end) / 1000.0
        else:
            elapsed = time.perf_counter() - self._cpu0
        self.sink[self.key] = self.sink.get(self.key, 0.0) + elapsed
        pc = time.perf_counter() - self._cpu0
        self.pc_sink[self.key] = self.pc_sink.get(self.key, 0.0) + pc
        return False


class StageProfiler:
    """Accumulates per-stage timings and dumps a waterfall JSON.

    Buckets: ``attn_s``, ``linear_offload_s``, ``norm_adaln_s`` (summed over all
    blocks/steps) and ``dit_sampling_s`` (whole-model per-step wall).
    """

    def __init__(self, output_path: str | os.PathLike | None = None):
        self.output_path = Path(output_path) if output_path else None
        self.totals = {"attn_s": 0.0, "linear_offload_s": 0.0, "norm_adaln_s": 0.0, "qkv_s": 0.0, "out_s": 0.0, "final_s": 0.0, "prefetch_s": 0.0}
        self.pc_totals = dict(self.totals)
        self.dit_sampling_s = 0.0
        self.pc_dit_sampling_s = 0.0
        self.step_count = 0
        self.block_count = 0
        self._installed = 0

    # -- installation ---------------------------------------------------- #
    def install_blocks(self, diffusion_model) -> int:
        blocks = None
        for name in ("transformer_blocks", "layers", "blocks"):
            value = getattr(diffusion_model, name, None)
            if value is not None:
                try:
                    blocks = list(value)
                    break
                except TypeError:
                    continue
        if not blocks:
            return 0
        for block in blocks:
            self._wrap_module(block, "attn", "attn_s")
            self._wrap_module(block, "mlp", "linear_offload_s")
            self._wrap_module(block, "adaln_proj", "norm_adaln_s")
            attn = getattr(block, "attn", None)
            if attn is not None:
                self._wrap_module(attn, "qkv_proj", "qkv_s")
                self._wrap_module(attn, "out_proj", "out_s")
            self._wrap_block(block)
            self._installed += 1
        self.block_count = len(blocks)
        return self._installed

    def install_model(self, model) -> None:
        """Wrap model.final_layer.forward into final_s (M4A-0)."""
        if getattr(model, "final_layer", None) is not None:
            self._wrap_module(model, "final_layer", "final_s")

    def _wrap_module(self, block, attr: str, bucket: str):
        sub = getattr(block, attr, None)
        if sub is None:
            return
        # Re-entrancy: a second ``profile=True`` run in the same process must
        # rebind the existing wrapper to the new profiler. Closing over
        # ``self`` here would leave the wrapper writing into the first run's
        # (already dumped) instance, which silently produced an all-zero
        # profile on every re-run.
        sub._relay_profiler = self
        sub._relay_bucket = bucket
        if getattr(sub, "_relay_profiled", False):
            return

        # Decide CUDA vs CPU timing at CALL time from the actual input tensor:
        # H3 offloads params to CPU (20.97 GB > VRAM), so install-time param
        # device is unreliable. The compute tensors are always on the GPU.
        sub._relay_profiled = True
        sub._relay_orig_forward = sub.forward
        sub.forward = types.MethodType(
            lambda module, *a, **k: _timed_module_call(
                module._relay_profiler, module._relay_bucket, module, a, k
            ),
            sub,
        )

    def _wrap_block(self, block):
        # Same re-entrancy contract as ``_wrap_module``.
        block._relay_profiler = self
        if getattr(block, "_relay_block_profiled", False):
            return
        block._relay_block_profiled = True
        block._relay_orig_forward = block.forward

        def block_forward(module, *args, **kwargs):
            profiler = module._relay_profiler
            # args: (x, t_emb, mod_segments, rope_freqs, transformer_options, ...)
            options = kwargs.get("transformer_options")
            if options is None and len(args) >= 5:
                options = args[4]
            step = _read_step(options)
            sink = profiler._step_sink(step)
            x = args[0] if args else None
            use_cuda_local = bool(isinstance(x, torch.Tensor) and x.is_cuda)
            t0 = time.perf_counter()
            start_evt = end_evt = None
            if use_cuda_local:
                start_evt = torch.cuda.Event(enable_timing=True)
                end_evt = torch.cuda.Event(enable_timing=True)
                start_evt.record()
            out = module._relay_orig_forward(*args, **kwargs)
            if use_cuda_local:
                end_evt.record()
                torch.cuda.synchronize()
                elapsed = start_evt.elapsed_time(end_evt) / 1000.0
            else:
                elapsed = time.perf_counter() - t0
            pc = time.perf_counter() - t0
            profiler.dit_sampling_s += elapsed
            profiler.pc_dit_sampling_s += pc
            sink["block_s"] = sink.get("block_s", 0.0) + elapsed
            sink["calls"] = sink.get("calls", 0) + 1
            return out

        block.forward = types.MethodType(block_forward, block)

    def _step_sink(self, step: int) -> dict:
        if not hasattr(self, "_steps"):
            self._steps: dict[int, dict] = {}
        return self._steps.setdefault(step if step is not None else -1, {})

    # -- readout --------------------------------------------------------- #
    def summary(self) -> dict:
        return {
            "attn_s": self.totals["attn_s"],
            "linear_offload_s": self.totals["linear_offload_s"],
            "norm_adaln_s": self.totals["norm_adaln_s"],
            "dit_sampling_s": self.dit_sampling_s,
            "pc_attn_s": self.pc_totals["attn_s"],
            "pc_linear_offload_s": self.pc_totals["linear_offload_s"],
            "pc_norm_adaln_s": self.pc_totals["norm_adaln_s"],
            "pc_dit_sampling_s": self.pc_dit_sampling_s,
            "qkv_s": self.totals["qkv_s"],
            "out_s": self.totals["out_s"],
            "final_s": self.totals["final_s"],
            "prefetch_s": self.totals["prefetch_s"],
            "sdpa_s": self.totals["attn_s"] - self.totals["qkv_s"] - self.totals["out_s"],
            "glue_s": self.dit_sampling_s - self.totals["attn_s"] - self.totals["linear_offload_s"] - self.totals["norm_adaln_s"],
            "blocks": self.block_count,
            "steps": getattr(self, "_steps", {}),
            "stage_timings_s": {
                "dit_sampling": self.dit_sampling_s,
                "attn_s": self.totals["attn_s"],
                "linear_offload_s": self.totals["linear_offload_s"],
                "norm_adaln_s": self.totals["norm_adaln_s"],
            },
        }

    def dump(self):
        if self.output_path is None:
            return
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(
            json.dumps(self.summary(), ensure_ascii=False, indent=2), encoding="utf-8"
        )


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _orig_call(module, *args, **kwargs):
    return module._relay_orig_forward(*args, **kwargs)


def _timed_module_call(profiler, bucket, module, args, kwargs):
    use_cuda = _first_tensor_is_cuda(args, kwargs) or torch.cuda.is_available()
    with _StageTimer(profiler.totals, bucket, use_cuda, pc_sink=profiler.pc_totals):
        return module._relay_orig_forward(*args, **kwargs)


def _first_tensor_is_cuda(args, kwargs) -> bool:
    for value in args:
        if isinstance(value, torch.Tensor):
            return value.is_cuda
    for value in kwargs.values():
        if isinstance(value, torch.Tensor):
            return value.is_cuda
    return False


def _module_uses_cuda(module) -> bool:
    try:
        for param in module.parameters():
            if _is_cuda(param):
                return True
        for buf in module.buffers():
            if _is_cuda(buf):
                return True
    except Exception:
        return False
    return False


def _read_step(options):
    if not isinstance(options, dict):
        return None
    tracked = options.get("_relay_step")
    if isinstance(tracked, tuple) and tracked:
        return tracked[0]
    return None


__all__ = ["StageProfiler"]
