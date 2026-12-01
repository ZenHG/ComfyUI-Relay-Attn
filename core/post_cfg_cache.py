# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic post-guidance merged-trajectory 2nd-order forecaster + anchor gate (zero sync, <4MB)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

import torch

from .contracts import pause_malloc_graph

_PREDICT_SPACES = ("denoised", "velocity", "residual")

def read_scalar_cold(val: Any) -> float | None:
    """Cold step-entry helper reading a single Python float from a sigma tensor."""
    if val is None:
        return None
    if torch.is_tensor(val):
        return float(val.detach().reshape(-1)[0])
    return float(val)

def read_schedule_cold(sigmas: Any) -> list[float]:
    """Cold run-entry helper reading a 1D sigma schedule once per sampling run."""
    if sigmas is None:
        return []
    if torch.is_tensor(sigmas):
        return [float(v) for v in sigmas.detach().reshape(-1)]
    return [float(v) for v in sigmas]

def _subsample_spatial(x: torch.Tensor, factor: int) -> torch.Tensor:
    if factor <= 1:
        return x
    if x.ndim == 4:
        return x[:, :, ::factor, ::factor]
    if x.ndim == 5:
        return x[:, :, :, ::factor, ::factor]
    return x

def measure_l1_pair_cold(a: torch.Tensor, b: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    """Cold step-entry helper returning ``(||a - b||_1, ||ref||_1)`` in one host transfer."""
    diff = (a.detach().float() - b.detach().float()).abs().mean()
    ref_n = ref.detach().float().abs().mean().clamp_min(1e-6)
    d_f = float(diff)
    if not math.isfinite(d_f):
        d_f = 1e6
    r_f = float(ref_n)
    if not math.isfinite(r_f) or r_f <= 1e-6:
        r_f = 1.0
    return d_f, r_f

def measure_l1_diff_cold(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cold step-entry helper returning ``||a - b||_1``."""
    diff = (a.detach().float() - b.detach().float()).abs().mean()
    val = float(diff)
    return val if math.isfinite(val) else 1e6

def _clamp_delta_trust_region(
    base: torch.Tensor, delta: torch.Tensor, max_rel_delta: float
) -> torch.Tensor:
    """Zero-sync trust-region clamp enforcing ``||delta||_2 <= max_rel_delta * ||base||_2``."""
    if max_rel_delta <= 0.0:
        return torch.zeros_like(delta)
    base_norm = torch.linalg.vector_norm(base.float()).clamp_min(1e-6)
    delta_norm = torch.linalg.vector_norm(delta.float()).clamp_min(1e-12)
    scale = (float(max_rel_delta) * base_norm / delta_norm).clamp(max=1.0)
    return delta * scale.to(dtype=delta.dtype)

@dataclass(frozen=True)
class PostCFGCachePolicy:
    """Pure-Python policy for post-guidance merged-output adaptive caching & forecasting."""

    reuse_threshold: float = 0.20
    start_percent: float = 0.15
    end_percent: float = 0.95
    warmup_steps: int = 4
    tail_exact_steps: int = 2
    max_consecutive_skips: int = 2
    predict_space: str = "denoised"  # "denoised" | "velocity" | "residual"
    order: int = 2  # 0=constant, 1=damped linear, 2=damped quadratic
    gamma: float = 0.75  # 1st-order * gamma, 2nd-order * 0.5*gamma^2
    max_rel_delta: float = 0.25
    subsample_factor: int = 4

    def __post_init__(self) -> None:
        if self.predict_space not in _PREDICT_SPACES:
            raise ValueError(
                f"predict_space must be one of {_PREDICT_SPACES}, got {self.predict_space!r}"
            )
        if self.order not in (0, 1, 2):
            raise ValueError(f"order must be 0, 1, or 2, got {self.order}")
        if not (0.0 <= float(self.reuse_threshold) <= 2.0):
            raise ValueError(f"reuse_threshold out of range: {self.reuse_threshold}")
        if not (0.0 <= float(self.start_percent) <= float(self.end_percent) <= 1.0):
            raise ValueError(f"Invalid percent window: ({self.start_percent}, {self.end_percent})")
        if not (0.0 <= float(self.gamma) <= 1.0):
            raise ValueError(f"gamma must lie in [0, 1], got {self.gamma}")
        if self.max_consecutive_skips < 0 or self.warmup_steps < 0 or self.tail_exact_steps < 0:
            raise ValueError("Step counts and max_consecutive_skips must be >= 0")
        if self.subsample_factor < 1:
            raise ValueError(f"subsample_factor must be >= 1, got {self.subsample_factor}")

    def in_active_window(
        self, step_index: int, total_steps: int | None, *, is_continuation: bool = False
    ) -> bool:
        eff_warmup = min(self.warmup_steps, 2) if is_continuation else self.warmup_steps
        eff_start = 0.0 if is_continuation else self.start_percent
        eff_tail = min(self.tail_exact_steps, 1) if is_continuation else self.tail_exact_steps
        if self.reuse_threshold <= 0.0 or step_index < eff_warmup:
            return False
        if total_steps is not None and total_steps > 0:
            if eff_tail > 0 and step_index >= total_steps - eff_tail:
                return False
            frac = step_index / float(total_steps)
            if frac < eff_start or frac >= self.end_percent:
                return False
        return True

class PostCFGForecaster:
    """Non-uniform sigma damped Newton forecaster for merged post-guidance outputs (zero sync)."""

    def __init__(
        self,
        *,
        predict_space: str = "denoised",
        order: int = 2,
        gamma: float = 0.75,
        max_rel_delta: float = 0.25,
    ) -> None:
        self.predict_space = predict_space
        self.order = int(order)
        self.gamma = float(gamma)
        self.max_rel_delta = float(max_rel_delta)
        self._history: deque[tuple[float, torch.Tensor]] = deque(maxlen=3)
        self._shape_key: tuple[int, ...] | None = None

    def reset(self) -> None:
        self._history.clear()
        self._shape_key = None

    def matches_shape(self, output_shape: tuple[int, ...]) -> bool:
        return self._shape_key == tuple(output_shape) and len(self._history) > 0

    def _to_state(self, x_ch: torch.Tensor, y_out: torch.Tensor, sigma: float) -> torch.Tensor:
        if self.predict_space == "denoised":
            return y_out
        if self.predict_space == "residual":
            return y_out - x_ch
        denom = max(float(sigma), 1e-5)
        return ((x_ch.float() - y_out.float()) / denom).to(dtype=y_out.dtype)

    def _from_state(self, x_ch: torch.Tensor, state_hat: torch.Tensor, sigma: float) -> torch.Tensor:
        st = state_hat.to(device=x_ch.device, dtype=x_ch.dtype)
        if self.predict_space == "denoised":
            return st
        if self.predict_space == "residual":
            return x_ch + st
        return (x_ch.float() - float(sigma) * st.float()).to(dtype=x_ch.dtype)

    def push(self, sigma: float, x_ch: torch.Tensor, y_out: torch.Tensor) -> None:
        shape = tuple(y_out.shape)
        if self._shape_key is not None and self._shape_key != shape:
            self._history.clear()
        self._shape_key = shape
        sig = float(sigma)
        with pause_malloc_graph():
            state = self._to_state(x_ch.detach(), y_out.detach(), sig).clone()
        if self._history and abs(self._history[0][0] - sig) < 1e-7:
            self._history[0] = (sig, state)
        else:
            self._history.appendleft((sig, state))

    def predict(self, target_sigma: float, x_ch: torch.Tensor) -> torch.Tensor:
        if not self._history:
            raise RuntimeError("Cannot forecast with empty history")
        s0, z0 = self._history[0]
        if self.order == 0 or self.gamma <= 0.0 or len(self._history) == 1:
            return self._from_state(x_ch, z0, target_sigma)

        s1, z1 = self._history[1]
        ds01 = s0 - s1
        if abs(ds01) < 1e-7:
            return self._from_state(x_ch, z0, target_sigma)

        dt0 = float(target_sigma) - s0
        d01 = (z0.float() - z1.float()) / ds01
        delta = (self.gamma * dt0) * d01

        if self.order >= 2 and len(self._history) >= 3:
            s2, z2 = self._history[2]
            ds12, ds02 = s1 - s2, s0 - s2
            if abs(ds12) >= 1e-7 and abs(ds02) >= 1e-7:
                d12 = (z1.float() - z2.float()) / ds12
                d012 = (d01 - d12) / ds02
                dt1 = float(target_sigma) - s1
                delta = delta + (0.5 * (self.gamma ** 2) * dt0 * dt1) * d012

        clamped = _clamp_delta_trust_region(z0, delta, self.max_rel_delta)
        z_hat = (z0.float() + clamped).to(dtype=z0.dtype)
        return self._from_state(x_ch, z_hat, target_sigma)

@dataclass
class AnchorAnchoredRateGate:
    """Anchor-referenced cumulative drift gate (keeps anchor fixed at last COMPUTED step)."""

    subsample_factor: int = 4
    relative_rate: float | None = None
    output_prev_norm: float | None = None
    cumulative_change_rate: float = 0.0
    consecutive_skips: int = 0
    x_anchor_sub: torch.Tensor | None = None
    y_anchor_sub: torch.Tensor | None = None
    last_input_change: float | None = None

    def reset(self) -> None:
        self.relative_rate = None
        self.output_prev_norm = None
        self.cumulative_change_rate = 0.0
        self.consecutive_skips = 0
        self.x_anchor_sub = None
        self.y_anchor_sub = None
        self.last_input_change = None

    def check_skip_cold(
        self,
        x_ch: torch.Tensor,
        *,
        reuse_threshold: float,
        max_consecutive_skips: int,
    ) -> tuple[bool, float]:
        x_sub = _subsample_spatial(x_ch, self.subsample_factor)
        if self.x_anchor_sub is None or self.x_anchor_sub.shape != x_sub.shape:
            self.last_input_change = None
            return False, 1.0

        input_change = measure_l1_diff_cold(x_sub, self.x_anchor_sub)
        self.last_input_change = input_change

        if self.relative_rate is None or self.output_prev_norm is None:
            return False, 1.0
        if self.consecutive_skips >= max_consecutive_skips:
            self.cumulative_change_rate = 0.0
            return False, self.cumulative_change_rate

        approx_rate = (self.relative_rate * input_change) / max(self.output_prev_norm, 1e-6)
        projected = self.cumulative_change_rate + approx_rate
        if projected < float(reuse_threshold):
            self.cumulative_change_rate = projected
            self.consecutive_skips += 1
            return True, projected

        self.cumulative_change_rate = 0.0
        return False, projected

    def record_computed_cold(self, x_ch: torch.Tensor, y_out: torch.Tensor) -> None:
        x_sub = _subsample_spatial(x_ch, self.subsample_factor)
        y_sub = _subsample_spatial(y_out, self.subsample_factor)

        if self.y_anchor_sub is not None and self.y_anchor_sub.shape == y_sub.shape:
            out_change, new_y_norm = measure_l1_pair_cold(y_sub, self.y_anchor_sub, y_out)
            if self.last_input_change is not None and self.last_input_change > 1e-7:
                self.relative_rate = min(max(out_change / self.last_input_change, 0.0), 20.0)
            elif self.x_anchor_sub is not None and self.x_anchor_sub.shape == x_sub.shape:
                in_change = measure_l1_diff_cold(x_sub, self.x_anchor_sub)
                if in_change > 1e-7:
                    self.relative_rate = min(max(out_change / in_change, 0.0), 20.0)
            self.output_prev_norm = new_y_norm
        else:
            _, new_y_norm = measure_l1_pair_cold(y_sub, y_sub, y_out)
            self.output_prev_norm = new_y_norm

        self.cumulative_change_rate = 0.0
        self.consecutive_skips = 0
        self.last_input_change = None
        with pause_malloc_graph():
            self.x_anchor_sub = x_sub.detach().clone()
            self.y_anchor_sub = y_sub.detach().clone()

@dataclass
class PostCFGCacheStats:
    """Runtime statistics for post-guidance merged-trajectory caching."""

    steps_seen: int = 0
    steps_computed: int = 0
    steps_skipped: int = 0
    passthrough_calls: int = 0
    step_cost_total: float = 0.0
    step_cost_computed: float = 0.0
    last_action: str = ""
    last_projected_rate: float = 0.0
    skipped_step_indices: tuple[int, ...] = ()

    @property
    def theoretical_dit_speedup(self) -> float:
        return (self.steps_seen / self.steps_computed) if self.steps_computed > 0 else 1.0

    @property
    def weighted_dit_speedup(self) -> float:
        return (self.step_cost_total / self.step_cost_computed) if self.step_cost_computed > 0 else 1.0

    def reset(self) -> None:
        self.steps_seen = 0
        self.steps_computed = 0
        self.steps_skipped = 0
        self.passthrough_calls = 0
        self.step_cost_total = 0.0
        self.step_cost_computed = 0.0
        self.last_action = ""
        self.last_projected_rate = 0.0
        self.skipped_step_indices = ()

__all__ = [
    "AnchorAnchoredRateGate",
    "PostCFGCachePolicy",
    "PostCFGCacheStats",
    "PostCFGForecaster",
    "measure_l1_diff_cold",
    "measure_l1_pair_cold",
    "read_scalar_cold",
    "read_schedule_cold",
]
