# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic ComfyUI patcher for Joint Temporal + Multi-Branch Guidance Forecasting."""

from __future__ import annotations

from typing import Any

import torch

try:
    from .core.contracts import resolve_step_index_cold
    from .core.tri_axis_accel import (
        NewtonSigmaForecaster,
        TriAxisPolicy,
        TriAxisStats,
    )
except ImportError:
    from core.contracts import resolve_step_index_cold
    from core.tri_axis_accel import (
        NewtonSigmaForecaster,
        TriAxisPolicy,
        TriAxisStats,
    )

TRI_AXIS_RUNTIME_KEY = "tri_axis_accel_runtime"

def _slice_batch_tree(obj: Any, keep_idx: torch.Tensor, orig_batch: int) -> Any:
    if torch.is_tensor(obj):
        if obj.ndim > 0 and obj.shape[0] == orig_batch:
            return obj.index_select(0, keep_idx.to(device=obj.device))
        return obj
    if isinstance(obj, dict):
        return {
            k: (dict(v) if k == "transformer_options" else _slice_batch_tree(v, keep_idx, orig_batch))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_slice_batch_tree(v, keep_idx, orig_batch) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_slice_batch_tree(v, keep_idx, orig_batch) for v in obj)
    return obj

class TriAxisAccelPatcher:
    """Zero-weight, <6 MB VRAM Temporal + Multi-Branch Guidance Differential Forecaster."""

    def __init__(self, policy: TriAxisPolicy) -> None:
        self.policy = policy
        self.stats = TriAxisStats()
        self.cond_forecaster = NewtonSigmaForecaster(
            order=policy.temporal_order,
            curvature_damping=policy.temporal_curvature_damping,
            max_rel_delta=policy.temporal_max_rel_delta,
        )
        self.guidance_forecaster = NewtonSigmaForecaster(
            order=policy.guidance_order,
            curvature_damping=policy.guidance_curvature_damping,
            max_rel_delta=policy.guidance_max_rel_delta,
        )
        self.aux_forecasters: dict[tuple[int, int], NewtonSigmaForecaster] = {}
        self._last_step_index: int = -1
        self._step_branch_ordinals: dict[int, int] = {}
        self._post_warmup_cond_count: int = 0
        self._last_cond_step: int = -1
        self._last_cond_out: torch.Tensor | None = None
        self._last_cond_was_computed: bool = True
        self._last_spatial_shape: tuple[int, ...] | None = None

    def _reset_forecasters(self) -> None:
        self.cond_forecaster.reset()
        self.guidance_forecaster.reset()
        for f in self.aux_forecasters.values():
            f.reset()
        self._last_cond_out = None
        self._last_cond_step = -1
        self._post_warmup_cond_count = 0

    def reset(self) -> None:
        self._reset_forecasters()
        self._last_step_index = -1
        self._step_branch_ordinals.clear()
        self._last_cond_was_computed = True
        self._last_spatial_shape = None
        self.stats.reset()

    def _get_aux_forecaster(self, key: tuple[int, int]) -> NewtonSigmaForecaster:
        f = self.aux_forecasters.get(key)
        if f is None:
            f = NewtonSigmaForecaster(
                order=self.policy.guidance_order,
                curvature_damping=self.policy.guidance_curvature_damping,
                max_rel_delta=self.policy.guidance_max_rel_delta,
            )
            self.aux_forecasters[key] = f
        return f

    def _guidance_decay(self, step_index: int) -> float:
        cutoff = self.policy.guidance_cutoff_step
        if cutoff < 0 or step_index < cutoff:
            return 1.0
        return float(self.policy.guidance_tail_decay) ** (step_index - cutoff + 1)

    def patch(self, model: Any) -> Any:
        patched = model.clone()
        patched.model_options[TRI_AXIS_RUNTIME_KEY] = self.stats
        prev_wrapper = patched.model_options.get("model_function_wrapper")

        def _invoke(model_function, inp, timestep, c_dict):
            if prev_wrapper is not None:
                return prev_wrapper(model_function, {"input": inp, "timestep": timestep, "c": c_dict})
            return model_function(inp, timestep, **c_dict)

        def unet_wrapper(model_function, params):
            inp, timestep = params["input"], params["timestep"]
            c = params.get("c") or {}
            options = c.get("transformer_options") or {}
            tracked = resolve_step_index_cold(options.get("sigmas"), options.get("sample_sigmas"))
            if tracked is None:
                return _invoke(model_function, inp, timestep, c)

            step_idx, total_steps, sigma_val = tracked
            spatial_shape = tuple(inp.shape[1:])

            if step_idx == 0 and self._last_step_index > 0:
                self._reset_forecasters()
            if self._last_spatial_shape is not None and self._last_spatial_shape != spatial_shape:
                self._reset_forecasters()
                self.stats.resolution_resets += 1
            self._last_spatial_shape = spatial_shape

            if step_idx != self._last_step_index:
                self._last_step_index = step_idx
                self._step_branch_ordinals.clear()
                self.stats.total_steps_seen += 1

            cond_or_uncond = params.get("cond_or_uncond") or options.get("cond_or_uncond") or [0]
            batch_size = int(inp.shape[0])
            num_chunks = len(cond_or_uncond)
            if batch_size % num_chunks != 0:
                return _invoke(model_function, inp, timestep, c)
            chunk_b = batch_size // num_chunks
            single_shape = (chunk_b, *spatial_shape)

            # Case 1: Batched [cond, uncond]
            if num_chunks == 2 and cond_or_uncond[0] == 0 and cond_or_uncond[1] == 1:
                self._step_branch_ordinals[0] = self._step_branch_ordinals.get(0, 0) + 1
                self._step_branch_ordinals[1] = self._step_branch_ordinals.get(1, 0) + 1
                run_cond = self.policy.should_compute_cond(
                    step_idx, total_steps, has_history=self.cond_forecaster.matches_shape(single_shape)
                )
                pw_idx = self._post_warmup_cond_count
                if run_cond and step_idx >= self.policy.guidance_warmup_steps:
                    self._post_warmup_cond_count += 1
                run_uncond = self.policy.should_compute_secondary(
                    step_idx,
                    total_steps,
                    has_diff_history=self.guidance_forecaster.matches_shape(single_shape),
                    cond_was_computed=run_cond,
                    post_warmup_cond_index=pw_idx,
                )

                if run_cond and run_uncond:
                    out = _invoke(model_function, inp, timestep, c)
                    yc, yu = out[:chunk_b], out[chunk_b : 2 * chunk_b]
                    self.cond_forecaster.push(sigma_val, yc)
                    self.guidance_forecaster.push(sigma_val, yc - yu)
                    self._last_cond_step, self._last_cond_out, self._last_cond_was_computed = (
                        step_idx, yc.detach(), True
                    )
                    self.stats.cond_computed += 1
                    self.stats.uncond_computed += 1
                    self.stats.last_action = "batched_full"
                    return out

                if run_cond and not run_uncond:
                    keep_idx = torch.arange(0, chunk_b, dtype=torch.long)
                    ts_c = (
                        timestep[:chunk_b]
                        if (torch.is_tensor(timestep) and timestep.ndim > 0 and timestep.shape[0] == batch_size)
                        else timestep
                    )
                    c_sliced = _slice_batch_tree(c, keep_idx, batch_size)
                    c_sliced["transformer_options"]["cond_or_uncond"] = [0]
                    yc = _invoke(model_function, inp[:chunk_b], ts_c, c_sliced)
                    self.cond_forecaster.push(sigma_val, yc)
                    g_hat = self.guidance_forecaster.predict(sigma_val, decay=self._guidance_decay(step_idx))
                    yu_hat = yc - g_hat.to(device=yc.device, dtype=yc.dtype)
                    self._last_cond_step, self._last_cond_out, self._last_cond_was_computed = (
                        step_idx, yc.detach(), True
                    )
                    self.stats.cond_computed += 1
                    self.stats.uncond_forecasted += 1
                    self.stats.batched_slices += 1
                    self.stats.last_action = "batched_slice_cond_only"
                    return torch.cat([yc, yu_hat], dim=0)

                yc_hat = self.cond_forecaster.predict(sigma_val).to(device=inp.device, dtype=inp.dtype)
                g_hat = self.guidance_forecaster.predict(sigma_val, decay=self._guidance_decay(step_idx)).to(
                    device=inp.device, dtype=inp.dtype
                )
                self._last_cond_step, self._last_cond_out, self._last_cond_was_computed = (
                    step_idx, yc_hat.detach(), False
                )
                self.stats.cond_forecasted += 1
                self.stats.uncond_forecasted += 1
                self.stats.full_pass_skips += 1
                self.stats.last_action = "batched_full_skip"
                return torch.cat([yc_hat, yc_hat - g_hat], dim=0)

            # Case 2: Split single-branch calls (cond / uncond / auxiliary SLG or PAG branch)
            if num_chunks == 1:
                flag = int(cond_or_uncond[0])
                ordinal = self._step_branch_ordinals.get(flag, 0)
                self._step_branch_ordinals[flag] = ordinal + 1

                if flag == 0 and ordinal == 0:
                    run_cond = self.policy.should_compute_cond(
                        step_idx, total_steps, has_history=self.cond_forecaster.matches_shape(single_shape)
                    )
                    if run_cond:
                        if step_idx >= self.policy.guidance_warmup_steps:
                            self._post_warmup_cond_count += 1
                        yc = _invoke(model_function, inp, timestep, c)
                        self.cond_forecaster.push(sigma_val, yc)
                        self._last_cond_step, self._last_cond_out, self._last_cond_was_computed = (
                            step_idx, yc.detach(), True
                        )
                        self.stats.cond_computed += 1
                        self.stats.last_action = "split_cond_compute"
                        return yc
                    yc_hat = self.cond_forecaster.predict(sigma_val).to(device=inp.device, dtype=inp.dtype)
                    self._last_cond_step, self._last_cond_out, self._last_cond_was_computed = (
                        step_idx, yc_hat.detach(), False
                    )
                    self.stats.cond_forecasted += 1
                    self.stats.full_pass_skips += 1
                    self.stats.last_action = "split_cond_skip"
                    return yc_hat

                is_aux = ordinal >= 1
                forecaster = self._get_aux_forecaster((flag, ordinal)) if is_aux else self.guidance_forecaster
                have_paired = self._last_cond_step == step_idx and self._last_cond_out is not None
                pw_idx = max(self._post_warmup_cond_count - 1, 0)
                run_sec = self.policy.should_compute_secondary(
                    step_idx,
                    total_steps,
                    has_diff_history=(have_paired and forecaster.matches_shape(single_shape)),
                    cond_was_computed=self._last_cond_was_computed,
                    post_warmup_cond_index=pw_idx,
                )
                if run_sec:
                    ys = _invoke(model_function, inp, timestep, c)
                    if have_paired:
                        forecaster.push(
                            sigma_val,
                            self._last_cond_out.to(device=ys.device, dtype=ys.dtype) - ys,
                        )
                    if is_aux:
                        self.stats.aux_computed += 1
                        self.stats.last_action = "aux_compute"
                    else:
                        self.stats.uncond_computed += 1
                        self.stats.last_action = "split_uncond_compute"
                    return ys

                g_hat = forecaster.predict(sigma_val, decay=self._guidance_decay(step_idx))
                ys_hat = self._last_cond_out.to(device=inp.device, dtype=inp.dtype) - g_hat.to(
                    device=inp.device, dtype=inp.dtype
                )
                self.stats.full_pass_skips += 1
                if is_aux:
                    self.stats.aux_forecasted += 1
                    self.stats.last_action = "aux_skip"
                else:
                    self.stats.uncond_forecasted += 1
                    self.stats.last_action = "split_uncond_skip"
                return ys_hat

            return _invoke(model_function, inp, timestep, c)

        patched.set_model_unet_function_wrapper(unet_wrapper)

        try:
            import comfy.patcher_extension as _pe

            patched.add_callback_with_key(
                _pe.CallbacksMP.ON_CLEANUP,
                "tri_axis_accel_cleanup",
                lambda _patcher: self.reset(),
            )
        except Exception:
            pass

        return patched

__all__ = [
    "TRI_AXIS_RUNTIME_KEY",
    "TriAxisAccelPatcher",
]
