# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic Scaled-Hermite / Damped-Newton trajectory forecaster and branch-decoupled gate.

Strict architectural invariants:
    1. Zero model-specific or external node/kernel names in this module.
    2. Zero GPU->CPU synchronization outside explicit ``*_cold`` step-entry helpers.
    3. Bounded VRAM: stores at most 3 latent-shaped tensors per stream (< 10 MB at 1024^2).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

import torch

from .contracts import pause_malloc_graph

_BASIS_MODES = ("hermite", "damped_newton", "zero_order")
_PREDICT_SPACES = ("denoised", "residual")

def read_scalar_cold(val: Any) -> float | None:
    """Cold step-entry helper extracting a single Python float from a scalar/1D sigma tensor."""
    if val is None:
        return None
    if torch.is_tensor(val):
        return float(val.detach().reshape(-1)[0])
    return float(val)

def read_schedule_cold(sigmas: Any) -> list[float]:
    """Cold run-entry helper converting a 1D sigma schedule to Python floats once per run."""
    if sigmas is None:
        return []
    if torch.is_tensor(sigmas):
        return [float(v) for v in sigmas.detach().reshape(-1)]
    return [float(v) for v in sigmas]

def read_transformation_rate_cold(
    x_cur: torch.Tensor,
    x_prev: torch.Tensor,
    y_cur: torch.Tensor,
    y_prev: torch.Tensor,
) -> tuple[float, float]:
    """Cold step-entry helper computing transformation rate ``k = ||dy||_1 / ||dx||_1`` and ``||y_cur||_1``."""
    dx = (x_cur.detach().float() - x_prev.detach().float()).abs().mean()
    dy = (y_cur.detach().float() - y_prev.detach().float()).abs().mean()
    y_norm = y_cur.detach().float().abs().mean().clamp_min(1e-6)
    k_val = (dy / dx.clamp_min(1e-6)).clamp(0.0, 20.0)
    k_f = float(k_val)
    if not math.isfinite(k_f):
        k_f = 1.0
    yn_f = float(y_norm)
    if not math.isfinite(yn_f) or yn_f <= 1e-6:
        yn_f = 1.0
    return k_f, yn_f

def read_relative_input_drift_cold(
    x_cur: torch.Tensor,
    x_prev: torch.Tensor,
    y_ref_norm: float,
) -> float:
    """Cold step-entry helper returning ``||x_cur - x_prev||_1 / y_ref_norm``."""
    dx = (x_cur.detach().float() - x_prev.detach().float()).abs().mean()
    val = float(dx) / max(float(y_ref_norm), 1e-6)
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
class HiCacheBranchPolicy:
    """Pure-Python policy for Scaled-Hermite primary caching + decoupled secondary guidance branches."""

    # Primary branch adaptive cache gate
    enable_primary_cache: bool = True
    reuse_threshold: float = 0.16
    start_percent: float = 0.12
    end_percent: float = 0.90
    warmup_steps: int = 4
    tail_exact_steps: int = 3
    max_consecutive_skips: int = 2
    primary_basis: str = "damped_newton"  # "hermite" | "damped_newton" | "zero_order"
    predict_space: str = "denoised"  # "denoised" | "residual"
    hermite_gamma: float = 0.65
    primary_max_rel_delta: float = 0.25

    # Decoupled secondary branches (uncond + any auxiliary perturbed branch)
    enable_secondary_decouple: bool = True
    secondary_warmup_steps: int = 3
    uncond_every_k_primary: int = 2
    aux_every_k_primary: int = 2
    secondary_cutoff_percent: float = 0.80
    secondary_tail_decay: float = 0.90
    secondary_basis: str = "hermite"
    secondary_gamma: float = 0.55
    secondary_max_rel_delta: float = 0.30

    force_exact_steps: frozenset[int] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.primary_basis not in _BASIS_MODES or self.secondary_basis not in _BASIS_MODES:
            raise ValueError(f"Basis must be one of {_BASIS_MODES}")
        if self.predict_space not in _PREDICT_SPACES:
            raise ValueError(f"predict_space must be one of {_PREDICT_SPACES}")
        if not (0.0 <= self.reuse_threshold <= 2.0):
            raise ValueError(f"reuse_threshold out of range: {self.reuse_threshold}")
        if not (0.0 <= self.start_percent <= self.end_percent <= 1.0):
            raise ValueError(f"Invalid percent window: ({self.start_percent}, {self.end_percent})")
        if not (0.0 <= self.hermite_gamma <= 1.0) or not (0.0 <= self.secondary_gamma <= 1.0):
            raise ValueError("Contraction gamma must lie in [0, 1]")
        if self.uncond_every_k_primary < 1 or self.aux_every_k_primary < 1:
            raise ValueError("every_k_primary values must be >= 1")
        if self.max_consecutive_skips < 0:
            raise ValueError("max_consecutive_skips must be >= 0")

    def primary_in_active_window(self, step_index: int, total_steps: int | None) -> bool:
        if not self.enable_primary_cache or self.reuse_threshold <= 0.0:
            return False
        if step_index < 0 or step_index in self.force_exact_steps:
            return False
        if step_index < self.warmup_steps:
            return False
        if total_steps is not None and total_steps > 0:
            if self.tail_exact_steps > 0 and step_index >= total_steps - self.tail_exact_steps:
                return False
            frac = step_index / float(total_steps)
            if frac < self.start_percent or frac >= self.end_percent:
                return False
        return True

    def should_compute_secondary(
        self,
        *,
        step_index: int,
        total_steps: int | None,
        is_auxiliary: bool,
        has_history: bool,
        primary_was_computed: bool,
        post_warmup_primary_idx: int,
    ) -> bool:
        """Phase-locked secondary branch schedule tied to computed primary events."""
        if not self.enable_secondary_decouple or not has_history:
            return True
        if step_index < 0 or step_index in self.force_exact_steps:
            return True
        if step_index < self.secondary_warmup_steps:
            return True
        if not primary_was_computed:
            return False
        if total_steps is not None and total_steps > 0 and self.secondary_cutoff_percent < 1.0:
            if (step_index / float(total_steps)) >= self.secondary_cutoff_percent:
                return False
        every_k = self.aux_every_k_primary if is_auxiliary else self.uncond_every_k_primary
        if every_k <= 1:
            return True
        return (post_warmup_primary_idx % every_k) == 0

    def secondary_decay_factor(self, step_index: int, total_steps: int | None) -> float:
        if total_steps is None or total_steps <= 0 or self.secondary_cutoff_percent >= 1.0:
            return 1.0
        cutoff_step = int(math.floor(self.secondary_cutoff_percent * total_steps))
        if step_index < cutoff_step:
            return 1.0
        return float(self.secondary_tail_decay) ** (step_index - cutoff_step + 1)

class ScaledHermiteForecaster:
    """Non-uniform sigma Scaled-Hermite & Damped-Newton forecaster (zero hot-path sync)."""

    def __init__(
        self,
        *,
        basis: str = "damped_newton",
        gamma: float = 0.65,
        max_rel_delta: float = 0.25,
    ) -> None:
        self.basis = basis
        self.gamma = float(gamma)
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
        with pause_malloc_graph():
            stored = tensor.detach().clone()
        if self._history and abs(self._history[0][0] - sig) < 1e-7:
            self._history[0] = (sig, stored)
        else:
            self._history.appendleft((sig, stored))

    def predict(self, target_sigma: float, *, decay: float = 1.0) -> torch.Tensor:
        if not self._history:
            raise RuntimeError("Cannot forecast with empty history")
        s0, y0 = self._history[0]
        if self.basis == "zero_order" or self.gamma <= 0.0 or len(self._history) == 1:
            return (y0 * float(decay)).to(dtype=y0.dtype) if decay != 1.0 else y0

        s1, y1 = self._history[1]
        ds01 = s0 - s1
        if abs(ds01) < 1e-7:
            return (y0 * float(decay)).to(dtype=y0.dtype) if decay != 1.0 else y0

        dt0 = float(target_sigma) - s0
        d01 = (y0.float() - y1.float()) / ds01
        delta = (self.gamma * dt0) * d01

        if len(self._history) >= 3:
            s2, y2 = self._history[2]
            ds12, ds02 = s1 - s2, s0 - s2
            if abs(ds12) >= 1e-7 and abs(ds02) >= 1e-7:
                d12 = (y1.float() - y2.float()) / ds12
                d012 = (d01 - d12) / ds02
                if self.basis == "hermite":
                    # Probabilist's Scaled-Hermite He_2(u) = max(u^2 - 1, 0):
                    # suppresses noisy 2nd-order finite difference on 1-step hops (u <= 1),
                    # activates damped curvature smoothly on multi-step jumps (u > 1).
                    u = dt0 / ds01
                    he2_excess = max(u * u - 1.0, 0.0)
                    if he2_excess > 0.0:
                        delta = delta + (0.5 * (self.gamma ** 2) * he2_excess * (ds01 ** 2)) * d012
                else:
                    # Non-uniform Damped-Newton: exact interpolation at s0 and s1,
                    # smooth gamma^2-contracted curvature active on 1-step hops.
                    dt1 = float(target_sigma) - s1
                    delta = delta + ((self.gamma ** 2) * dt0 * dt1) * d012

        clamped = _clamp_delta_trust_region(y0, delta, self.max_rel_delta)
        pred = y0.float() + clamped
        if decay != 1.0:
            pred = pred * float(decay)
        return pred.to(dtype=y0.dtype)

@dataclass
class AdaptiveRateTracker:
    """Tracks input-to-output transformation rate k and cumulative skip error budget."""

    rate_k: float = 1.0
    y_ref_norm: float = 1.0
    accum_error: float = 0.0
    consecutive_skips: int = 0
    last_computed_x: torch.Tensor | None = None
    last_computed_y: torch.Tensor | None = None
    last_seen_x: torch.Tensor | None = None

    def reset(self) -> None:
        self.rate_k = 1.0
        self.y_ref_norm = 1.0
        self.accum_error = 0.0
        self.consecutive_skips = 0
        self.last_computed_x = None
        self.last_computed_y = None
        self.last_seen_x = None

    def can_skip_step_cold(
        self,
        x_cur: torch.Tensor,
        *,
        reuse_threshold: float,
        max_consecutive_skips: int,
    ) -> tuple[bool, float]:
        """Evaluate whether cumulative relative drift stays within ``reuse_threshold``."""
        if (
            self.last_seen_x is None
            or self.last_computed_y is None
            or self.last_seen_x.shape != x_cur.shape
        ):
            return False, 1.0
        if self.consecutive_skips >= max_consecutive_skips:
            return False, self.accum_error
        rel_dx = read_relative_input_drift_cold(x_cur, self.last_seen_x, self.y_ref_norm)
        step_err = self.rate_k * rel_dx
        projected_err = self.accum_error + step_err
        if projected_err <= float(reuse_threshold):
            self.accum_error = projected_err
            self.consecutive_skips += 1
            with pause_malloc_graph():
                self.last_seen_x = x_cur.detach().clone()
            return True, projected_err
        return False, projected_err

    def record_computed_cold(self, x_cur: torch.Tensor, y_cur: torch.Tensor) -> None:
        """Update transformation rate k after an exact primary evaluation."""
        if (
            self.last_computed_x is not None
            and self.last_computed_y is not None
            and self.last_computed_x.shape == x_cur.shape
            and self.last_computed_y.shape == y_cur.shape
        ):
            new_k, new_yn = read_transformation_rate_cold(
                x_cur, self.last_computed_x, y_cur, self.last_computed_y
            )
            # Mild EMA smoothing prevents single-step spike from freezing skips.
            self.rate_k = 0.7 * new_k + 0.3 * self.rate_k
            self.y_ref_norm = new_yn
        else:
            # First anchor step: establish y_ref_norm cleanly.
            _, new_yn = read_transformation_rate_cold(x_cur, x_cur, y_cur, y_cur)
            self.y_ref_norm = new_yn
        self.accum_error = 0.0
        self.consecutive_skips = 0
        with pause_malloc_graph():
            x_copy = x_cur.detach().clone()
            self.last_computed_x = x_copy
            self.last_seen_x = x_copy
            self.last_computed_y = y_cur.detach().clone()

@dataclass
class HiCacheBranchStats:
    """Zero-sync runtime telemetry across primary, uncond, and auxiliary branches."""

    steps_seen: int = 0
    primary_computed: int = 0
    primary_skipped: int = 0
    uncond_computed: int = 0
    uncond_skipped: int = 0
    aux_computed: int = 0
    aux_skipped: int = 0
    passthrough_calls: int = 0
    last_action: str = ""
    last_projected_err: float = 0.0

    @property
    def total_unit_passes(self) -> int:
        return (
            self.primary_computed
            + self.primary_skipped
            + self.uncond_computed
            + self.uncond_skipped
            + self.aux_computed
            + self.aux_skipped
        )

    @property
    def computed_unit_passes(self) -> int:
        return self.primary_computed + self.uncond_computed + self.aux_computed

    @property
    def theoretical_dit_speedup(self) -> float:
        comp = self.computed_unit_passes
        return (self.total_unit_passes / comp) if comp > 0 else 1.0

    def reset(self) -> None:
        self.steps_seen = 0
        self.primary_computed = self.primary_skipped = 0
        self.uncond_computed = self.uncond_skipped = 0
        self.aux_computed = self.aux_skipped = 0
        self.passthrough_calls = 0
        self.last_action = ""
        self.last_projected_err = 0.0

__all__ = [
    "AdaptiveRateTracker",
    "HiCacheBranchPolicy",
    "HiCacheBranchStats",
    "ScaledHermiteForecaster",
    "read_relative_input_drift_cold",
    "read_scalar_cold",
    "read_schedule_cold",
    "read_transformation_rate_cold",
]
