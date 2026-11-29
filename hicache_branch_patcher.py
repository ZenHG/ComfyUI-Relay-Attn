# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""ComfyUI WrappersMP-native HiCache-Branch patcher (OUTER_SAMPLE + CALC_COND_BATCH).

Key design guarantees:
    1. Hooks WrappersMP.OUTER_SAMPLE & WrappersMP.CALC_COND_BATCH (immune to SLG wrapper overrides).
    2. Strips uncond cleanly at the ``conds`` list level (zero brittle tensor-tree slicing).
    3. Automatically detects and accelerates auxiliary guidance branches (e.g. SLG/PAG) by
       per-step call ordinal without hardcoding any model or guidance node name.
    4. Releases all GPU history tensors in OUTER_SAMPLE ``finally`` before VAE decode.
"""

from __future__ import annotations

from typing import Any

import torch

try:
    from .core.hicache_branch import (
        AdaptiveRateTracker,
        HiCacheBranchPolicy,
        HiCacheBranchStats,
        ScaledHermiteForecaster,
        read_scalar_cold,
        read_schedule_cold,
    )
except ImportError:
    from core.hicache_branch import (
        AdaptiveRateTracker,
        HiCacheBranchPolicy,
        HiCacheBranchStats,
        ScaledHermiteForecaster,
        read_scalar_cold,
        read_schedule_cold,
    )

HICACHE_BRANCH_RUNTIME_KEY = "hicache_branch_runtime"

class HiCacheBranchPatcher:
    """WrappersMP-native Scaled-Hermite cache with multi-branch CFG/SLG decoupling."""

    def __init__(self, policy: HiCacheBranchPolicy, *, log_diagnostics: bool = True) -> None:
        self.policy = policy
        self.log_diagnostics = bool(log_diagnostics)
        self.stats = HiCacheBranchStats()
        self.rate_tracker = AdaptiveRateTracker()
        self.primary_forecaster = ScaledHermiteForecaster(
            basis=policy.primary_basis,
            gamma=policy.hermite_gamma,
            max_rel_delta=policy.primary_max_rel_delta,
        )
        self.uncond_diff_forecaster = ScaledHermiteForecaster(
            basis=policy.secondary_basis,
            gamma=policy.secondary_gamma,
            max_rel_delta=policy.secondary_max_rel_delta,
        )
        self.aux_diff_forecasters: dict[int, ScaledHermiteForecaster] = {}

        self._schedule_sigmas: list[float] = []
        self._total_steps: int | None = None
        self._last_step_index: int = -1
        self._last_sigma_seen: float | None = None
        self._mono_step: int = -1
        self._step_call_ordinal: int = 0
        self._post_warmup_primary_count: int = 0
        self._last_primary_step: int = -1
        self._last_primary_out: torch.Tensor | None = None
        self._last_primary_computed: bool = True
        self._logged_run_header: bool = False

    def _clear_tensors(self) -> None:
        self.rate_tracker.reset()
        self.primary_forecaster.reset()
        self.uncond_diff_forecaster.reset()
        for forecaster in self.aux_diff_forecasters.values():
            forecaster.reset()
        self._last_primary_out = None
        self._last_primary_step = -1
        self._post_warmup_primary_count = 0

    def reset_for_run(self, sigmas: Any = None) -> None:
        self._clear_tensors()
        self.stats.reset()
        self._schedule_sigmas = read_schedule_cold(sigmas)
        self._total_steps = (len(self._schedule_sigmas) - 1) if len(self._schedule_sigmas) >= 2 else None
        self._last_step_index = -1
        self._last_sigma_seen = None
        self._mono_step = -1
        self._step_call_ordinal = 0
        self._last_primary_computed = True
        self._logged_run_header = False

    def _get_aux_forecaster(self, ordinal: int) -> ScaledHermiteForecaster:
        f = self.aux_diff_forecasters.get(ordinal)
        if f is None:
            f = ScaledHermiteForecaster(
                basis=self.policy.secondary_basis,
                gamma=self.policy.secondary_gamma,
                max_rel_delta=self.policy.secondary_max_rel_delta,
            )
            self.aux_diff_forecasters[ordinal] = f
        return f

    def _resolve_step(self, timestep: Any, model_options: dict[str, Any]) -> tuple[int, int | None, float] | None:
        sigma_val = read_scalar_cold(timestep)
        if sigma_val is None:
            t_opts = (model_options or {}).get("transformer_options") or {}
            sigma_val = read_scalar_cold(t_opts.get("sigmas"))
        if sigma_val is None:
            return None

        if self._schedule_sigmas and self._total_steps is not None:
            best_idx = min(
                range(self._total_steps),
                key=lambda k: abs(self._schedule_sigmas[k] - sigma_val),
            )
            return best_idx, self._total_steps, sigma_val

        # Fallback if OUTER_SAMPLE was bypassed: check sample_sigmas or monotonic sigma drop.
        t_opts = (model_options or {}).get("transformer_options") or {}
        sched = read_schedule_cold(t_opts.get("sample_sigmas"))
        if len(sched) >= 2:
            self._schedule_sigmas = sched
            self._total_steps = len(sched) - 1
            best_idx = min(range(self._total_steps), key=lambda k: abs(sched[k] - sigma_val))
            return best_idx, self._total_steps, sigma_val

        if self._last_sigma_seen is None or sigma_val > self._last_sigma_seen + 1e-5:
            self._mono_step = 0
        elif sigma_val < self._last_sigma_seen - 1e-5:
            self._mono_step += 1
        self._last_sigma_seen = sigma_val
        return self._mono_step, self._total_steps, sigma_val

    def _pack_target(self, x_in: torch.Tensor, y_out: torch.Tensor) -> torch.Tensor:
        if self.policy.predict_space == "residual":
            return y_out - x_in
        return y_out

    def _unpack_target(self, x_in: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        pred_cast = pred.to(device=x_in.device, dtype=x_in.dtype)
        if self.policy.predict_space == "residual":
            return x_in + pred_cast
        return pred_cast

    def _handle_calc_cond_batch(
        self, executor, model, conds: list[Any], x_in: torch.Tensor, timestep: Any, model_options: dict[str, Any]
    ) -> list[torch.Tensor | None]:
        # Only accelerate tensor latents; pass through non-tensor containers safely.
        if not torch.is_tensor(x_in) or not isinstance(conds, list) or not conds:
            self.stats.passthrough_calls += 1
            self.stats.last_action = "passthrough_non_tensor"
            return executor(model, conds, x_in, timestep, model_options)

        resolved = self._resolve_step(timestep, model_options)
        if resolved is None:
            self.stats.passthrough_calls += 1
            self.stats.last_action = "passthrough_no_sigma"
            return executor(model, conds, x_in, timestep, model_options)

        step_idx, total_steps, sigma_val = resolved
        if step_idx == 0 and self._last_step_index > 0:
            self._clear_tensors()

        if step_idx != self._last_step_index:
            self._last_step_index = step_idx
            self._step_call_ordinal = 0
            self.stats.steps_seen += 1
        ordinal = self._step_call_ordinal
        self._step_call_ordinal += 1

        if self.log_diagnostics and self.stats.steps_seen <= 2 and ordinal < 4:
            non_null = [i for i, c in enumerate(conds) if c is not None]
            print(
                f"[HiCacheBranch] call step={step_idx} ord={ordinal} len={len(conds)} "
                f"active={non_null} shape={tuple(x_in.shape)}",
                flush=True,
            )

        shape_key = tuple(x_in.shape)

        # Case A: Primary call with [cond, uncond] batched together (standard CFG batching)
        if len(conds) == 2 and conds[0] is not None and conds[1] is not None:
            can_try_skip = (
                self.policy.primary_in_active_window(step_idx, total_steps)
                and self.primary_forecaster.matches_shape(shape_key)
            )
            skip_primary = False
            proj_err = 0.0
            if can_try_skip:
                skip_primary, proj_err = self.rate_tracker.can_skip_step_cold(
                    x_in,
                    reuse_threshold=self.policy.reuse_threshold,
                    max_consecutive_skips=self.policy.max_consecutive_skips,
                )
            self.stats.last_projected_err = proj_err
            run_primary = not skip_primary

            pw_idx = self._post_warmup_primary_count
            if run_primary and step_idx >= self.policy.secondary_warmup_steps:
                self._post_warmup_primary_count += 1

            run_uncond = self.policy.should_compute_secondary(
                step_index=step_idx,
                total_steps=total_steps,
                is_auxiliary=False,
                has_history=self.uncond_diff_forecaster.matches_shape(shape_key),
                primary_was_computed=run_primary,
                post_warmup_primary_idx=pw_idx,
            )

            if run_primary and run_uncond:
                outs = executor(model, conds, x_in, timestep, model_options)
                yc, yu = outs[0], outs[1]
                self.rate_tracker.record_computed_cold(x_in, yc)
                self.primary_forecaster.push(sigma_val, self._pack_target(x_in, yc))
                self.uncond_diff_forecaster.push(sigma_val, yc - yu)
                self._last_primary_step, self._last_primary_out, self._last_primary_computed = (
                    step_idx, yc.detach(), True
                )
                self.stats.primary_computed += 1
                self.stats.uncond_computed += 1
                self.stats.last_action = "cfg_both_compute"
                return outs

            if run_primary and not run_uncond:
                # Native ComfyUI list stripping: zero fragile conditioning slicing!
                outs_c = executor(model, [conds[0]], x_in, timestep, model_options)
                yc = outs_c[0]
                self.rate_tracker.record_computed_cold(x_in, yc)
                self.primary_forecaster.push(sigma_val, self._pack_target(x_in, yc))
                decay = self.policy.secondary_decay_factor(step_idx, total_steps)
                g_u_hat = self.uncond_diff_forecaster.predict(sigma_val, decay=decay)
                yu_hat = yc - g_u_hat.to(device=yc.device, dtype=yc.dtype)
                self._last_primary_step, self._last_primary_out, self._last_primary_computed = (
                    step_idx, yc.detach(), True
                )
                self.stats.primary_computed += 1
                self.stats.uncond_skipped += 1
                self.stats.last_action = "cfg_primary_only"
                return [yc, yu_hat]

            # Both skipped: 0 DiT passes!
            yc_hat = self._unpack_target(x_in, self.primary_forecaster.predict(sigma_val))
            decay = self.policy.secondary_decay_factor(step_idx, total_steps)
            g_u_hat = self.uncond_diff_forecaster.predict(sigma_val, decay=decay).to(
                device=x_in.device, dtype=x_in.dtype
            )
            self._last_primary_step, self._last_primary_out, self._last_primary_computed = (
                step_idx, yc_hat.detach(), False
            )
            self.stats.primary_skipped += 1
            self.stats.uncond_skipped += 1
            self.stats.last_action = "cfg_both_skip"
            return [yc_hat, yc_hat - g_u_hat]

        non_null = [i for i, c in enumerate(conds) if c is not None]
        shape_key = tuple(x_in.shape)

        # --- Primary cond-only call: active=[0] (split-CFG first half OR CFG=1 single) ---
        if non_null == [0]:
            is_aux = self._last_primary_step == step_idx and self._last_primary_out is not None
            if is_aux:
                # Auxiliary guidance branch (SLG / PAG) reusing this step's primary output.
                aux_forecaster = self._get_aux_forecaster(ordinal)
                pw_idx = max(self._post_warmup_primary_count - 1, 0)
                run_aux = self.policy.should_compute_secondary(
                    step_index=step_idx,
                    total_steps=total_steps,
                    is_auxiliary=True,
                    has_history=aux_forecaster.matches_shape(shape_key),
                    primary_was_computed=self._last_primary_computed,
                    post_warmup_primary_idx=pw_idx,
                )
                if run_aux:
                    outs = executor(model, conds, x_in, timestep, model_options)
                    y_aux = outs[0]
                    if y_aux is not None:
                        aux_forecaster.push(
                            sigma_val,
                            self._last_primary_out.to(device=y_aux.device, dtype=y_aux.dtype) - y_aux,
                        )
                    self.stats.aux_computed += 1
                    self.stats.last_action = f"aux_{ordinal}_compute"
                    return outs
                decay = self.policy.secondary_decay_factor(step_idx, total_steps)
                g_aux_hat = aux_forecaster.predict(sigma_val, decay=decay)
                y_aux_hat = self._last_primary_out.to(device=x_in.device, dtype=x_in.dtype) - g_aux_hat.to(
                    device=x_in.device, dtype=x_in.dtype
                )
                self.stats.aux_skipped += 1
                self.stats.last_action = f"aux_{ordinal}_skip"
                ret = [None] * len(conds)
                ret[0] = y_aux_hat
                return ret

            # Primary cond (single-branch CFG=1 OR split-CFG cond half)
            can_try_skip = (
                self.policy.primary_in_active_window(step_idx, total_steps)
                and self.primary_forecaster.matches_shape(shape_key)
            )
            skip_primary = False
            proj_err = 0.0
            if can_try_skip:
                skip_primary, proj_err = self.rate_tracker.can_skip_step_cold(
                    x_in,
                    reuse_threshold=self.policy.reuse_threshold,
                    max_consecutive_skips=self.policy.max_consecutive_skips,
                )
            self.stats.last_projected_err = proj_err
            if not skip_primary:
                if step_idx >= self.policy.secondary_warmup_steps:
                    self._post_warmup_primary_count += 1
                outs = executor(model, conds, x_in, timestep, model_options)
                yc = outs[0]
                self.rate_tracker.record_computed_cold(x_in, yc)
                self.primary_forecaster.push(sigma_val, self._pack_target(x_in, yc))
                self._last_primary_step, self._last_primary_out, self._last_primary_computed = (
                    step_idx, yc.detach(), True
                )
                self.stats.primary_computed += 1
                self.stats.last_action = "single_compute" if len(conds) == 1 else "cond_compute"
                return outs

            yc_hat = self._unpack_target(x_in, self.primary_forecaster.predict(sigma_val))
            self._last_primary_step, self._last_primary_out, self._last_primary_computed = (
                step_idx, yc_hat.detach(), False
            )
            self.stats.primary_skipped += 1
            self.stats.last_action = "single_skip" if len(conds) == 1 else "cond_skip"
            ret = [None] * len(conds)
            ret[0] = yc_hat
            return ret

        # --- Uncond-only call: active=[1] (split-CFG secondary half) ---
        if non_null == [1]:
            have_primary = self._last_primary_step == step_idx and self._last_primary_out is not None
            pw_idx = max(self._post_warmup_primary_count - 1, 0)
            run_uncond = self.policy.should_compute_secondary(
                step_index=step_idx,
                total_steps=total_steps,
                is_auxiliary=False,
                has_history=(have_primary and self.uncond_diff_forecaster.matches_shape(shape_key)),
                primary_was_computed=self._last_primary_computed,
                post_warmup_primary_idx=pw_idx,
            )
            if run_uncond or not have_primary:
                outs = executor(model, conds, x_in, timestep, model_options)
                yu = outs[0]
                if have_primary and yu is not None:
                    self.uncond_diff_forecaster.push(
                        sigma_val,
                        self._last_primary_out.to(device=yu.device, dtype=yu.dtype) - yu,
                    )
                self.stats.uncond_computed += 1
                self.stats.last_action = "uncond_compute"
                return outs
            decay = self.policy.secondary_decay_factor(step_idx, total_steps)
            g_u_hat = self.uncond_diff_forecaster.predict(sigma_val, decay=decay)
            yu_hat = self._last_primary_out.to(device=x_in.device, dtype=x_in.dtype) - g_u_hat.to(
                device=x_in.device, dtype=x_in.dtype
            )
            self.stats.uncond_skipped += 1
            self.stats.last_action = "uncond_skip"
            ret = [None] * len(conds)
            ret[1] = yu_hat
            return ret

        self.stats.passthrough_calls += 1
        self.stats.last_action = f"passthrough_nn{non_null}_len{len(conds)}"
        return executor(model, conds, x_in, timestep, model_options)

    def patch(self, model: Any) -> Any:
        from comfy.patcher_extension import CallbacksMP, WrappersMP

        patched = model.clone()
        patched.model_options[HICACHE_BRANCH_RUNTIME_KEY] = self.stats

        def outer_sample_wrapper(
            executor,
            noise,
            latent_image,
            sampler,
            sigmas,
            denoise_mask=None,
            callback=None,
            disable_pbar=False,
            seed=None,
            **kwargs,
        ):
            self.reset_for_run(sigmas)
            try:
                return executor(
                    noise,
                    latent_image,
                    sampler,
                    sigmas,
                    denoise_mask=denoise_mask,
                    callback=callback,
                    disable_pbar=disable_pbar,
                    seed=seed,
                    **kwargs,
                )
            finally:
                # Immediately free GPU cache tensors before VAE decode begins.
                if self.log_diagnostics:
                    s = self.stats
                    print(
                        f"[HiCacheBranch] done | steps={s.steps_seen} "
                        f"prim={s.primary_computed}/{s.primary_computed + s.primary_skipped} "
                        f"uncond={s.uncond_computed}/{s.uncond_computed + s.uncond_skipped} "
                        f"aux={s.aux_computed}/{s.aux_computed + s.aux_skipped} "
                        f"pass={s.passthrough_calls} theo_x={s.theoretical_dit_speedup:.2f} "
                        f"last={s.last_action}",
                        flush=True,
                    )
                self._clear_tensors()

        def calc_cond_batch_wrapper(executor, target_model, conds, x_in, timestep, model_options):
            return self._handle_calc_cond_batch(
                executor, target_model, conds, x_in, timestep, model_options
            )

        patched.add_wrapper_with_key(
            WrappersMP.OUTER_SAMPLE, "collab_hicache_branch_outer", outer_sample_wrapper
        )
        patched.add_wrapper_with_key(
            WrappersMP.CALC_COND_BATCH, "collab_hicache_branch_calc_cond", calc_cond_batch_wrapper
        )
        patched.add_callback_with_key(
            CallbacksMP.ON_CLEANUP,
            "collab_hicache_branch_cleanup",
            lambda _patcher: self._clear_tensors(),
        )
        return patched

__all__ = [
    "HICACHE_BRANCH_RUNTIME_KEY",
    "HiCacheBranchPatcher",
]
