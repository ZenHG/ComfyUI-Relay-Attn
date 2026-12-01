# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""ComfyUI WrappersMP PREDICT_NOISE post-CFG 2nd-order cache patcher (OUTER_SAMPLE + PREDICT_NOISE + ON_CLEANUP)."""

from __future__ import annotations

from typing import Any

import torch

try:
    from .core.post_cfg_cache import (
        AnchorAnchoredRateGate,
        PostCFGCachePolicy,
        PostCFGCacheStats,
        PostCFGForecaster,
        read_scalar_cold,
        read_schedule_cold,
    )
except ImportError:
    from core.post_cfg_cache import (
        AnchorAnchoredRateGate,
        PostCFGCachePolicy,
        PostCFGCacheStats,
        PostCFGForecaster,
        read_scalar_cold,
        read_schedule_cold,
    )

POST_CFG_CACHE_RUNTIME_KEY = "post_cfg_cache_runtime"

class PostCFGCachePatcher:
    """Post-CFG/Post-SLG 2nd-order trajectory cache (WrappersMP.OUTER_SAMPLE + PREDICT_NOISE)."""

    def __init__(self, policy: PostCFGCachePolicy, *, log_diagnostics: bool = True) -> None:
        self.policy = policy
        self.log_diagnostics = bool(log_diagnostics)
        self.stats = PostCFGCacheStats()
        self.gate = AnchorAnchoredRateGate(subsample_factor=policy.subsample_factor)
        self.forecaster = PostCFGForecaster(
            predict_space=policy.predict_space,
            order=policy.order,
            gamma=policy.gamma,
            max_rel_delta=policy.max_rel_delta,
        )
        self._schedule_sigmas: list[float] = []
        self._total_steps: int | None = None
        self._last_sigma_seen: float | None = None
        self._mono_step: int = -1
        self._output_channels: int | None = None
        self._skipped_list: list[int] = []
        self._logged_header: bool = False
        self._is_continuation: bool = False

    def _clear_tensors(self) -> None:
        self.gate.reset()
        self.forecaster.reset()
        self._output_channels = None

    def reset_for_run(self, sigmas: Any = None) -> None:
        self._clear_tensors()
        self.stats.reset()
        self._skipped_list.clear()
        self._schedule_sigmas = read_schedule_cold(sigmas)
        self._total_steps = (
            (len(self._schedule_sigmas) - 1) if len(self._schedule_sigmas) >= 2 else None
        )
        self._last_sigma_seen = None
        self._mono_step = -1
        self._logged_header = False
        self._is_continuation = bool(self._schedule_sigmas and self._schedule_sigmas[0] < 0.85)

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

    def _handle_predict_noise(self, executor, *args, **kwargs):
        if len(args) < 2 or not torch.is_tensor(args[0]):
            self.stats.passthrough_calls += 1
            self.stats.last_action = "passthrough_non_tensor"
            return executor(*args, **kwargs)

        x_raw: torch.Tensor = args[0]
        timestep = args[1]
        model_options = args[2] if len(args) > 2 else kwargs.get("model_options", {})

        resolved = self._resolve_step(timestep, model_options)
        if resolved is None:
            self.stats.passthrough_calls += 1
            self.stats.last_action = "passthrough_no_sigma"
            return executor(*args, **kwargs)

        step_idx, total_steps, sigma_val = resolved
        if step_idx == 0 and self.stats.steps_seen > 0:
            self.reset_for_run(self._schedule_sigmas if self._schedule_sigmas else None)

        self.stats.steps_seen += 1
        if self.log_diagnostics and not self._logged_header:
            self._logged_header = True
            p = self.policy
            print(
                f"[PostCFGCache] active | total_steps={total_steps} x={tuple(x_raw.shape)} "
                f"space={p.predict_space} order={p.order} gamma={p.gamma:.2f} "
                f"thr={p.reuse_threshold:.3f} win=[{p.start_percent:.2f},{p.end_percent:.2f}] "
                f"max_consec={p.max_consecutive_skips}",
                flush=True,
            )

        out_ch = self._output_channels if self._output_channels is not None else int(x_raw.shape[1])
        x_ch = x_raw[:, :out_ch]
        self.stats.step_cost_total += float(x_ch.numel())

        in_window = self.policy.in_active_window(
            step_idx, total_steps, is_continuation=self._is_continuation
        )
        if in_window and self.forecaster.matches_shape(tuple(x_ch.shape)):
            should_skip, projected = self.gate.check_skip_cold(
                x_ch,
                reuse_threshold=self.policy.reuse_threshold,
                max_consecutive_skips=self.policy.max_consecutive_skips,
            )
            self.stats.last_projected_rate = projected
            if self.log_diagnostics:
                in_ch = self.gate.last_input_change
                rel = self.gate.relative_rate
                print(
                    f"[PostCFGCache] gate | step={step_idx}/{total_steps} sigma={sigma_val:.4f} "
                    f"in_change={'n/a' if in_ch is None else f'{in_ch:.5f}'} "
                    f"rel_rate={'n/a' if rel is None else f'{rel:.4f}'} "
                    f"proj={projected:.4f} thr={self.policy.reuse_threshold:.4f} "
                    f"consec={self.gate.consecutive_skips}/{self.policy.max_consecutive_skips} "
                    f"-> {'SKIP' if should_skip else 'COMPUTE'}",
                    flush=True,
                )
            if should_skip:
                pred = self.forecaster.predict(sigma_val, x_ch)
                self.stats.steps_skipped += 1
                self._skipped_list.append(step_idx)
                self.stats.skipped_step_indices = tuple(self._skipped_list)
                self.stats.last_action = f"skip_step_{step_idx}"
                return pred
        elif in_window and self.log_diagnostics:
            print(
                f"[PostCFGCache] gate | step={step_idx}/{total_steps} sigma={sigma_val:.4f} "
                f"-> shape_not_ready (forecaster history empty or shape changed)",
                flush=True,
            )

        output = executor(*args, **kwargs)
        if not torch.is_tensor(output):
            self.stats.passthrough_calls += 1
            self.stats.last_action = "passthrough_non_tensor_out"
            return output

        if self._output_channels is None:
            self._output_channels = int(output.shape[1])
            x_ch = x_raw[:, : self._output_channels]

        self.gate.record_computed_cold(x_ch, output)
        self.forecaster.push(sigma_val, x_ch, output)
        self.stats.steps_computed += 1
        self.stats.step_cost_computed += float(x_ch.numel())
        self.stats.last_action = f"compute_step_{step_idx}"
        return output

    def patch(self, model: Any) -> Any:
        from comfy.patcher_extension import CallbacksMP, WrappersMP

        patched = model.clone()
        patched.model_options[POST_CFG_CACHE_RUNTIME_KEY] = self.stats

        def outer_sample_wrapper(executor, *args, **kwargs):
            sigmas = kwargs.get("sigmas") if "sigmas" in kwargs else (args[3] if len(args) > 3 else None)
            self.reset_for_run(sigmas)
            try:
                return executor(*args, **kwargs)
            finally:
                if self.log_diagnostics and self.stats.steps_seen > 0:
                    st = self.stats
                    print(
                        f"[PostCFGCache] done | computed={st.steps_computed}/{st.steps_seen} "
                        f"skipped={st.steps_skipped} ({st.theoretical_dit_speedup:.2f}x theo DiT / "
                        f"{st.weighted_dit_speedup:.2f}x weighted) "
                        f"skipped_steps={list(st.skipped_step_indices)}",
                        flush=True,
                    )
                self._clear_tensors()

        def predict_noise_wrapper(executor, *args, **kwargs):
            return self._handle_predict_noise(executor, *args, **kwargs)

        patched.add_wrapper_with_key(
            WrappersMP.OUTER_SAMPLE, "relay_post_cfg_cache_outer", outer_sample_wrapper
        )
        patched.add_wrapper_with_key(
            WrappersMP.PREDICT_NOISE, "relay_post_cfg_cache_predict", predict_noise_wrapper
        )
        patched.add_callback_with_key(
            CallbacksMP.ON_CLEANUP,
            "relay_post_cfg_cache_cleanup",
            lambda _patcher: self._clear_tensors(),
        )
        return patched

__all__ = [
    "POST_CFG_CACHE_RUNTIME_KEY",
    "PostCFGCachePatcher",
]
