# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic layer-selective mixed-precision attention policy and 1-pass sensitivity scorer.

Strict architectural invariant:
    This module MUST remain completely free of model-specific branches or names,
    and MUST perform zero GPU->CPU synchronization inside hot-path methods.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable

import torch


def parse_index_set(spec: str) -> frozenset[int]:
    """Parse ``'0, 1, 45, 48-49'`` into a frozenset of non-negative integer indices."""
    result: set[int] = set()
    for part in (spec or "").replace(";", ",").split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid index range {token!r}")
            result.update(range(lo, hi + 1))
        else:
            val = int(token)
            if val < 0:
                raise ValueError(f"Index must be non-negative, got {val}")
            result.add(val)
    return frozenset(result)


def format_index_set(indices: Iterable[int]) -> str:
    """Format sorted indices cleanly as a comma-separated string."""
    return ",".join(str(i) for i in sorted({int(v) for v in indices}))


@dataclass(frozen=True)
class LayerPrecisionPolicy:
    """Pure-Python, zero-sync policy choosing exact vs fast backend per (step, block)."""

    target_steps: frozenset[int] = field(default_factory=lambda: frozenset({0}))
    exact_layers: frozenset[int] = field(default_factory=frozenset)
    exact_backend: str = "sdpa"
    fast_backend: str = "kitchen"
    min_tokens: int = 12288

    def __post_init__(self) -> None:
        if self.min_tokens < 0:
            raise ValueError(f"min_tokens must be >= 0, got {self.min_tokens}")
        if not self.exact_backend or not self.fast_backend:
            raise ValueError("exact_backend and fast_backend must be non-empty")

    def select_backend(
        self,
        *,
        tokens: int,
        step_index: int,
        block_index: int | None,
        has_mask: bool,
    ) -> tuple[str, str]:
        """Return ``(backend_name, reason)`` with O(1) pure-Python checks (zero sync)."""
        if has_mask:
            return self.exact_backend, "mask"
        if tokens < self.min_tokens:
            return self.exact_backend, "min_tokens"
        if step_index < 0:
            return self.exact_backend, "no_schedule"
        if self.target_steps and step_index not in self.target_steps:
            return self.exact_backend, "untargeted_step"
        if block_index is None:
            return self.exact_backend, "no_block_index"
        if block_index in self.exact_layers:
            return self.exact_backend, "exact_layer"
        return self.fast_backend, "fast_layer"


@dataclass(frozen=True)
class LayerSensitivityRecord:
    """Cold-path quantization sensitivity record for one transformer block."""

    block_index: int
    full_rel_l2: float
    primary_span_rel_l2: float
    aux_span_rel_l2: float
    composite_score: float


def select_exact_layers_from_profile(
    records: list[LayerSensitivityRecord],
    *,
    budget_k: int,
    always_exact: Iterable[int] = (),
) -> tuple[int, ...]:
    """Select the Pareto-optimal ``budget_k`` layers to keep on exact precision.

    Boundary anchor layers in ``always_exact`` are reserved first; remaining
    slots are filled strictly by descending ``composite_score``.
    """
    budget_k = int(budget_k)
    if budget_k < 0:
        raise ValueError(f"budget_k must be >= 0, got {budget_k}")
    if budget_k == 0 or not records:
        return ()

    valid_blocks = {rec.block_index for rec in records}
    chosen: list[int] = []
    seen: set[int] = set()
    for blk in sorted({int(b) for b in always_exact}):
        if blk in valid_blocks and blk not in seen and len(chosen) < budget_k:
            chosen.append(blk)
            seen.add(blk)

    ranked = sorted(records, key=lambda r: (-r.composite_score, r.block_index))
    for rec in ranked:
        if len(chosen) >= budget_k:
            break
        if rec.block_index not in seen:
            chosen.append(rec.block_index)
            seen.add(rec.block_index)

    return tuple(sorted(chosen))


def _span_rel_l2_cold(
    exact_out: torch.Tensor,
    fast_out: torch.Tensor,
    seq_dim: int,
    span: tuple[int, int] | None,
) -> float:
    if span is None:
        a, b = exact_out.float(), fast_out.float()
    else:
        s0, s1 = int(span[0]), int(span[1])
        a = exact_out.narrow(seq_dim, s0, s1 - s0).float()
        b = fast_out.narrow(seq_dim, s0, s1 - s0).float()
    num = torch.linalg.vector_norm(a - b)
    den = torch.linalg.vector_norm(a).clamp_min(1e-12)
    val = float((num / den).to("cpu").item())
    return val if math.isfinite(val) else 1e6


def compute_layer_perturbation_cold(
    exact_out: torch.Tensor,
    fast_out: torch.Tensor,
    *,
    block_index: int,
    primary_span: tuple[int, int] | None = None,
    aux_span: tuple[int, int] | None = None,
    aux_weight: float = 0.5,
) -> LayerSensitivityRecord:
    """Cold-path helper (calibration only) computing exact-vs-fast local RelL2 per span."""
    if exact_out.shape != fast_out.shape:
        raise ValueError(f"Shape mismatch: {tuple(exact_out.shape)} vs {tuple(fast_out.shape)}")
    seq_dim = 1 if exact_out.ndim == 3 else 2
    full_err = _span_rel_l2_cold(exact_out, fast_out, seq_dim, None)
    prim_err = _span_rel_l2_cold(exact_out, fast_out, seq_dim, primary_span) if primary_span is not None else full_err
    aux_err = _span_rel_l2_cold(exact_out, fast_out, seq_dim, aux_span) if aux_span is not None else 0.0
    score = prim_err + float(aux_weight) * aux_err
    return LayerSensitivityRecord(
        block_index=int(block_index),
        full_rel_l2=full_err,
        primary_span_rel_l2=prim_err,
        aux_span_rel_l2=aux_err,
        composite_score=score,
    )


__all__ = [
    "LayerPrecisionPolicy",
    "LayerSensitivityRecord",
    "compute_layer_perturbation_cold",
    "format_index_set",
    "parse_index_set",
    "select_exact_layers_from_profile",
]
