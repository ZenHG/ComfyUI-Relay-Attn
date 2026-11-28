# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic step/layer policy and kernel registry for canonical block-sparse attention."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Callable

import torch

from .contracts import CanonicalBlockPlan

_CANONICAL_BACKENDS: dict[str, Callable[..., tuple[torch.Tensor, bool]]] = {}

def register_canonical_backend(
    name: str, fn: Callable[..., tuple[torch.Tensor, bool]]
) -> None:
    key = str(name).strip()
    if not key:
        raise ValueError("Canonical backend name must be non-empty")
    _CANONICAL_BACKENDS[key] = fn

def get_canonical_backend(name: str) -> Callable[..., tuple[torch.Tensor, bool]]:
    key = str(name).strip()
    fn = _CANONICAL_BACKENDS.get(key)
    if fn is None:
        raise RuntimeError(
            f"Canonical sparse backend {key!r} is not registered; "
            f"available={sorted(_CANONICAL_BACKENDS)}"
        )
    return fn

def canonical_backend_names() -> tuple[str, ...]:
    return tuple(sorted(_CANONICAL_BACKENDS))

def parse_step_topk_overrides(spec: str) -> dict[int, float]:
    """Parse ``'7:0.35,6:0.25'`` into ``{7: 0.35, 6: 0.25}``."""
    result: dict[int, float] = {}
    text = (spec or "").strip()
    if not text:
        return result
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"Invalid step_topk_overrides entry {token!r}; expected 'step:ratio'")
        step_str, ratio_str = token.split(":", 1)
        step = int(step_str.strip())
        ratio = float(ratio_str.strip())
        if step < 0 or not (0.0 < ratio <= 1.0):
            raise ValueError(f"Invalid step/ratio in {token!r}: step>=0 and 0<ratio<=1 required")
        result[step] = ratio
    return result

def parse_layer_indices(text: str) -> tuple[int, ...]:
    return tuple(sorted({int(v) for v in re.findall(r"\d+", text or "")}))

@dataclass(frozen=True)
class CanonicalSparsePolicy:
    """Pure-Python, zero-sync routing policy for canonical block-sparse attention."""

    exact_first_steps: int = 1
    exact_last_steps: int = 1
    exact_layers: tuple[int, ...] = field(default_factory=tuple)
    min_tokens: int = 12288
    default_topk_ratio: float = 0.20
    step_topk_overrides: dict[int, float] = field(default_factory=dict)
    tau: float = 1.0
    reweight: bool = True
    tail_granularity: str = "query"
    anchor_dtype: str = "float32"
    layout_mode: str = "raster_direct"  # "raster_direct" | "morton3d" | "raster_invperm"
    strict: bool = True

    def __post_init__(self) -> None:
        if self.exact_first_steps < 0 or self.exact_last_steps < 0:
            raise ValueError("exact_first_steps and exact_last_steps must be >= 0")
        if not (0.0 < float(self.default_topk_ratio) <= 1.0):
            raise ValueError(
                f"default_topk_ratio must lie in (0, 1], got {self.default_topk_ratio}"
            )
        if self.tail_granularity not in ("query", "block"):
            raise ValueError(
                f"tail_granularity must be 'query' or 'block', got {self.tail_granularity!r}"
            )
        if self.anchor_dtype not in ("float32", "bfloat16"):
            raise ValueError(
                f"anchor_dtype must be 'float32' or 'bfloat16', got {self.anchor_dtype!r}"
            )
        if self.layout_mode not in ("raster_direct", "morton3d", "raster_invperm"):
            raise ValueError(f"Unsupported layout_mode: {self.layout_mode!r}")

    @property
    def use_morton_3d(self) -> bool:
        return self.layout_mode == "morton3d"

    @property
    def direct_output(self) -> bool:
        return self.layout_mode == "raster_direct"

    def topk_for_step(self, step_index: int) -> float:
        return float(self.step_topk_overrides.get(step_index, self.default_topk_ratio))

    def exact_reason(
        self,
        *,
        tokens: int,
        step_index: int,
        total_steps: int,
        block_index: int,
        plan: CanonicalBlockPlan | None,
    ) -> str | None:
        if tokens < self.min_tokens:
            return "min_tokens"
        if step_index < 0:
            return "no_schedule"
        if step_index < self.exact_first_steps:
            return "first_step"
        if self.exact_last_steps and step_index >= total_steps - self.exact_last_steps:
            return "last_step"
        if block_index in self.exact_layers:
            return "exact_layer"
        if plan is None or plan.aligned_sparse_tokens <= 0:
            return "no_sparse_blocks"
        return None

__all__ = [
    "CanonicalSparsePolicy",
    "canonical_backend_names",
    "get_canonical_backend",
    "parse_layer_indices",
    "parse_step_topk_overrides",
    "register_canonical_backend",
]
