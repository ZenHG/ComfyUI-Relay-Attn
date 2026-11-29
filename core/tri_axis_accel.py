# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic Non-Uniform Newton-Taylor Trajectory & Multi-Branch Guidance Differential Forecaster.

Strict architectural invariants:
    1. Zero model-specific or kernel-specific names anywhere in this module.
    2. Zero GPU->CPU synchronization inside hot-path forecasting or trust-region clamping.
    3. Bounded VRAM: stores at most 3 latent-shaped tensors per stream (< 6 MB at 1024^2).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import torch

def parse_int_set(spec: str) -> frozenset[int]:
    """Parse ``'0, 1, 28-29'`` into a frozenset of non-negative integers."""
    result: set[int] = set()
    for part in (spec or "").replace(";", ",").split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid range {token!r}")
            result.update(range(lo, hi + 1))
        else:
            val = int(token)
            if val < 0:
                raise ValueError(f"Index must be non-negative, got {val}")
            result.add(val)
    return frozenset(result)

@dataclass(frozen=True)
class TriAxisPolicy:
    """Pure-Python schedule policy for joint Temporal + Multi-Branch Guidance Forecasting."""

    # Temporal axis (primary cond trajectory forecasting)
    enable_temporal_forecast: bool = True
    temporal_warmup_steps: int = 4
    temporal_tail_exact_steps: int = 2
    temporal_stride: int = 2  # 1=off, 2=compute 1 skip 1, 3=compute 1 skip 2
    temporal_order: int = 2  # 0=reuse, 1=linear, 2=damped quadratic
    temporal_curvature_damping: float = 0.5
    temporal_max_rel_delta: float = 0.25

    # Guidance axis (uncond + auxiliary perturbed guidance branches like SLG/PAG)
    enable_guidance_forecast: bool = True
    guidance_warmup_steps: int = 3
    guidance_every_k_cond: int = 2  # phase-locked to computed cond events (never aliases)
    guidance_cutoff_step: int = 24  # >=0: stop refreshing secondary branches from this step onward
    guidance_tail_decay: float = 0.85
    guidance_order: int = 1
    guidance_curvature_damping: float = 0.35
    guidance_max_rel_delta: float = 0.30

    force_exact_steps: frozenset[int] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.temporal_stride < 1 or self.guidance_every_k_cond < 1:
            raise ValueError("temporal_stride and guidance_every_k_cond must be >= 1")
        if self.temporal_order not in (0, 1, 2) or self.guidance_order not in (0, 1, 2):
            raise ValueError("Forecast orders must be 0, 1, or 2")
        if not (0.0 <= self.temporal_curvature_damping <= 1.0):
            raise ValueError("temporal_curvature_damping must lie in [0, 1]")
        if not (0.0 <= self.guidance_curvature_damping <= 1.0):
            raise ValueError("guidance_curvature_damping must lie in [0, 1]")
        if not (0.0 <= self.guidance_tail_decay <= 1.0):
            raise ValueError("guidance_tail_decay must lie in [0, 1]")

    def should_compute_cond(self, step_index: int, total_steps: int, *, has_history: bool) -> bool:
        if not self.enable_temporal_forecast or self.temporal_stride <= 1 or not has_history:
            return True
        if step_index < 0 or step_index in self.force_exact_steps:
            return True
        if step_index < self.temporal_warmup_steps:
            return True
        if self.temporal_tail_exact_steps > 0 and step_index >= total_steps - self.temporal_tail_exact_steps:
            return True
        offset = step_index - self.temporal_warmup_steps
        return (offset % self.temporal_stride) == 0

    def should_compute_secondary(
        self,
        step_index: int,
        total_steps: int,
        *,
        has_diff_history: bool,
        cond_was_computed: bool,
        post_warmup_cond_index: int,
    ) -> bool:
        """Phase-locked secondary branch decision: never aliases against ``temporal_stride``."""
        if not self.enable_guidance_forecast or not has_diff_history:
            return True
        if step_index < 0 or step_index in self.force_exact_steps:
            return True
        if step_index < self.guidance_warmup_steps:
            return True
        if not cond_was_computed:
            return False
        if self.guidance_cutoff_step >= 0 and step_index >= self.guidance_cutoff_step:
            return False
        if self.guidance_every_k_cond <= 1:
            return True
        return (post_warmup_cond_index % self.guidance_every_k_cond) == 0

def _clamp_delta_trust_region(
    base: torch.Tensor, delta: torch.Tensor, max_rel_delta: float
) -> torch.Tensor:
    """Zero-sync trust-region clamp bounding ``||delta||_2 <= max_rel_delta * ||base||_2``."""
    if max_rel_delta <= 0.0:
        return torch.zeros_like(delta)
    base_norm = torch.linalg.vector_norm(base.float()).clamp_min(1e-6)
    delta_norm = torch.linalg.vector_norm(delta.float()).clamp_min(1e-12)
    scale = (float(max_rel_delta) * base_norm / delta_norm).clamp(max=1.0)
    return delta * scale.to(dtype=delta.dtype)

class NewtonSigmaForecaster:
    """Non-uniform Newton divided-difference forecaster on true ``sigma`` coordinates."""

    def __init__(
        self,
        *,
        order: int = 2,
        curvature_damping: float = 0.5,
        max_rel_delta: float = 0.25,
    ) -> None:
        self.order = int(order)
        self.curvature_damping = float(curvature_damping)
        self.max_rel_delta = float(max_rel_delta)
        self._history: deque[tuple[float, torch.Tensor]] = deque(maxlen=3)
        self._shape_key: tuple[int, ...] | None = None

    def reset(self) -> None:
        self._history.clear()
        self._shape_key = None

    def matches_shape(self, shape: tuple[int, ...]) -> bool:
        return self._shape_key == tuple(shape) and len(self._history) > 0

    def push(self, sigma: float, tensor: torch.Tensor) -> None:
        shape = tuple(tensor.shape)
        if self._shape_key is not None and self._shape_key != shape:
            self._history.clear()
        self._shape_key = shape
        sig = float(sigma)
        if self._history and abs(self._history[0][0] - sig) < 1e-7:
            self._history[0] = (sig, tensor.detach())
        else:
            self._history.appendleft((sig, tensor.detach()))

    def predict(self, target_sigma: float, *, decay: float = 1.0) -> torch.Tensor:
        if not self._history:
            raise RuntimeError("Cannot forecast with empty history")
        s0, y0 = self._history[0]
        if self.order == 0 or len(self._history) == 1:
            return (y0 * float(decay)).to(dtype=y0.dtype) if decay != 1.0 else y0
        s1, y1 = self._history[1]
        ds01 = s0 - s1
        if abs(ds01) < 1e-7:
            return (y0 * float(decay)).to(dtype=y0.dtype) if decay != 1.0 else y0

        dt0 = float(target_sigma) - s0
        d01 = (y0.float() - y1.float()) / ds01
        delta = d01 * dt0

        if self.order >= 2 and len(self._history) >= 3 and self.curvature_damping > 0.0:
            s2, y2 = self._history[2]
            ds12, ds02 = s1 - s2, s0 - s2
            if abs(ds12) >= 1e-7 and abs(ds02) >= 1e-7:
                d12 = (y1.float() - y2.float()) / ds12
                d012 = (d01 - d12) / ds02
                dt1 = float(target_sigma) - s1
                delta = delta + (self.curvature_damping * dt0 * dt1) * d012

        clamped_delta = _clamp_delta_trust_region(y0, delta, self.max_rel_delta)
        pred = y0.float() + clamped_delta
        if decay != 1.0:
            pred = pred * float(decay)
        return pred.to(dtype=y0.dtype)

@dataclass
class TriAxisStats:
    """Zero-sync telemetry for Temporal + Multi-Branch Guidance Forecasting."""

    total_steps_seen: int = 0
    cond_computed: int = 0
    cond_forecasted: int = 0
    uncond_computed: int = 0
    uncond_forecasted: int = 0
    aux_computed: int = 0
    aux_forecasted: int = 0
    full_pass_skips: int = 0
    batched_slices: int = 0
    resolution_resets: int = 0
    last_action: str = ""

    @property
    def total_unit_passes(self) -> int:
        return (
            self.cond_computed
            + self.cond_forecasted
            + self.uncond_computed
            + self.uncond_forecasted
            + self.aux_computed
            + self.aux_forecasted
        )

    @property
    def computed_unit_passes(self) -> int:
        return self.cond_computed + self.uncond_computed + self.aux_computed

    @property
    def theoretical_dit_speedup(self) -> float:
        comp = self.computed_unit_passes
        return (self.total_unit_passes / comp) if comp > 0 else 1.0

    def reset(self) -> None:
        self.total_steps_seen = 0
        self.cond_computed = self.cond_forecasted = 0
        self.uncond_computed = self.uncond_forecasted = 0
        self.aux_computed = self.aux_forecasted = 0
        self.full_pass_skips = self.batched_slices = self.resolution_resets = 0
        self.last_action = ""

__all__ = [
    "NewtonSigmaForecaster",
    "TriAxisPolicy",
    "TriAxisStats",
    "parse_int_set",
]
