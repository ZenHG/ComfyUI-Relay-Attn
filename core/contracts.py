# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic contracts, canonical block alignment, and zero-sync telemetry.

Strict architectural invariant:
    This module MUST remain completely free of model-specific branches or names.
    All topology extraction belongs inside ``adapters/``.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Protocol, runtime_checkable

import torch


def pause_malloc_graph():
    """Return a context manager that pauses allocator graph recording if active.

    Falls back to a no-op context manager when running outside the host runtime
    or when the host does not expose ``comfy.model_prefetch.pause_malloc_graph``.
    """
    try:
        import comfy.model_prefetch as _model_prefetch
    except Exception:
        return nullcontext()
    pause_fn = getattr(_model_prefetch, "pause_malloc_graph", None)
    return pause_fn() if callable(pause_fn) else nullcontext()


def _part1by2_u16(n: torch.Tensor) -> torch.Tensor:
    """Interleave the lower 16 bits of an int64 tensor with two zero bits each."""
    x = n.to(torch.int64) & 0xFFFF
    x = (x | (x << 16)) & 0x0000FF0000FF
    x = (x | (x << 8)) & 0x00F00F00F00F
    x = (x | (x << 4)) & 0x0C30C30C30C3
    x = (x | (x << 2)) & 0x249249249249
    return x


def morton_order_3d(
    t: int,
    h: int,
    w: int,
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return a deterministic 3D Z-order (Morton) permutation of ``T * H * W`` indices.

    Computed in integer arithmetic on CPU (zero CUDA synchronization) and moved
    to ``device`` once; callers should cache the returned permutation per layout.
    """
    t, h, w = int(t), int(h), int(w)
    if t <= 0 or h <= 0 or w <= 0:
        raise ValueError(f"grid_shape_3d must have positive dims, got {(t, h, w)}")
    if max(t, h, w) > 0xFFFF:
        raise ValueError(f"grid_shape_3d axes must be <= 65535, got {(t, h, w)}")

    total = t * h * w
    linear = torch.arange(total, dtype=torch.int64, device="cpu")
    hw = h * w
    coord_t = linear // hw
    rem = linear - coord_t * hw
    coord_h = rem // w
    coord_w = rem - coord_h * w

    # Interleave (t, h, w) so spatial/temporal neighbors cluster inside 64/128-token blocks.
    codes = _part1by2_u16(coord_w) | (_part1by2_u16(coord_h) << 1) | (_part1by2_u16(coord_t) << 2)
    order = torch.argsort(codes, stable=True)
    if torch.device(device).type != "cpu":
        with pause_malloc_graph():
            return order.to(device=device, dtype=torch.long)
    return order.to(dtype=torch.long)


def _merge_spans(spans: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    if not spans:
        return ()
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, stop in ordered[1:]:
        prev_start, prev_stop = merged[-1]
        if start <= prev_stop:
            merged[-1] = (prev_start, max(prev_stop, stop))
        else:
            merged.append((start, stop))
    return tuple(merged)


@dataclass(frozen=True)
class CanonicalBlockPlan:
    """Canonical sparse-first permutation and block-aligned sink specification.

    Layout order after applying ``perm``:
        ``[aligned_sparse (0..aligned_sparse_tokens) | sparse_tail (aligned..sparse_tokens) | non_sparse_sinks (sparse_tokens..total_tokens)]``

    Both ``sparse_tail`` and all ``non_sparse_sinks`` occupy the contiguous tail
    block intervals ``sink_block_range`` (in ``block_size`` units) and
    ``sink_q_block_range`` (in ``q_block_size`` units), guaranteeing zero leakage
    of non-block-aligned conditioning/auxiliary tokens into sparse blocks.
    """

    perm: torch.Tensor
    inv_perm: torch.Tensor
    total_tokens: int
    sparse_tokens: int
    aligned_sparse_tokens: int
    block_size: int
    q_block_size: int
    sink_block_range: tuple[int, int]
    sink_q_block_range: tuple[int, int]
    direct_sparse_start: int | None
    morton_ordered: bool = False

    @property
    def sparse_tail_tokens(self) -> int:
        return self.sparse_tokens - self.aligned_sparse_tokens

    @property
    def exact_sink_tokens(self) -> int:
        return self.total_tokens - self.aligned_sparse_tokens

    @property
    def total_k_blocks(self) -> int:
        return self.sink_block_range[1]

    @property
    def total_q_blocks(self) -> int:
        return self.sink_q_block_range[1]

    def to_canonical(self, tensor: torch.Tensor, *, seq_dim: int = 1) -> torch.Tensor:
        """Reorder a native-order tensor into canonical sparse-first order."""
        return tensor.index_select(seq_dim, self.perm)

    def from_canonical(self, tensor: torch.Tensor, *, seq_dim: int = 1) -> torch.Tensor:
        """Restore a canonical sparse-first tensor back to native packed order."""
        return tensor.index_select(seq_dim, self.inv_perm)

    def direct_scatter_indices(self) -> torch.Tensor:
        """Analytical native destination index for each canonical row when direct scatter is valid.

        Equivalent to ``perm`` (i.e., ``out_native[direct_scatter_indices()[i]] = out_canonical[i]``),
        which is identical to ``out_canonical.index_select(seq_dim, inv_perm)``.
        """
        if self.direct_sparse_start is None:
            raise ValueError("direct_sparse_start is unavailable for non-contiguous or Morton plans")
        v0 = self.direct_sparse_start
        n_sparse = self.sparse_tokens
        idx = torch.arange(self.total_tokens, dtype=torch.long, device=self.perm.device)
        dest = idx.clone()
        dest[:n_sparse] = idx[:n_sparse] + v0
        dest[n_sparse : n_sparse + v0] = idx[n_sparse : n_sparse + v0] - n_sparse
        return dest


def build_canonical_plan(
    total_tokens: int,
    sparse_span: tuple[int, int] | None,
    *,
    block_size: int = 64,
    q_block_size: int = 128,
    grid_shape_3d: tuple[int, int, int] | None = None,
    use_morton_3d: bool = False,
    align_to_q_block: bool = True,
    device: torch.device | str = "cpu",
) -> CanonicalBlockPlan:
    """Construct a block-aligned canonical sparse-first permutation plan."""
    total_tokens = int(total_tokens)
    block_size = int(block_size)
    q_block_size = int(q_block_size)
    if total_tokens <= 0:
        raise ValueError(f"total_tokens must be positive, got {total_tokens}")
    if block_size <= 0 or q_block_size <= 0:
        raise ValueError(
            f"block_size and q_block_size must be positive, got ({block_size}, {q_block_size})"
        )

    total_k_blks = math.ceil(total_tokens / block_size)
    total_q_blks = math.ceil(total_tokens / q_block_size)

    if sparse_span is None:
        with pause_malloc_graph():
            identity = torch.arange(total_tokens, dtype=torch.long, device=device)
            return CanonicalBlockPlan(
                perm=identity,
                inv_perm=identity.clone(),
                total_tokens=total_tokens,
                sparse_tokens=0,
                aligned_sparse_tokens=0,
                block_size=block_size,
                q_block_size=q_block_size,
                sink_block_range=(0, total_k_blks),
                sink_q_block_range=(0, total_q_blks),
                direct_sparse_start=None,
                morton_ordered=False,
            )

    s0, s1 = int(sparse_span[0]), int(sparse_span[1])
    if not (0 <= s0 < s1 <= total_tokens):
        raise ValueError(
            f"sparse_span {(s0, s1)} out of bounds for total_tokens={total_tokens}"
        )
    n_sparse = s1 - s0

    align_unit = math.lcm(block_size, q_block_size) if align_to_q_block else block_size
    aligned_sparse = (n_sparse // align_unit) * align_unit
    sink_first_k_blk = aligned_sparse // block_size
    sink_first_q_blk = aligned_sparse // q_block_size

    morton_applied = False
    if use_morton_3d:
        if grid_shape_3d is None:
            raise ValueError("use_morton_3d=True requires grid_shape_3d")
        if math.prod(grid_shape_3d) != n_sparse:
            raise ValueError(
                f"grid_shape_3d {grid_shape_3d} product {math.prod(grid_shape_3d)} "
                f"!= sparse_tokens {n_sparse}"
            )
        local_order = morton_order_3d(*grid_shape_3d, device="cpu")
        sparse_idx_cpu = s0 + local_order
        morton_applied = True
    else:
        sparse_idx_cpu = torch.arange(s0, s1, dtype=torch.long)

    before_idx_cpu = torch.arange(0, s0, dtype=torch.long)
    after_idx_cpu = torch.arange(s1, total_tokens, dtype=torch.long)
    perm_cpu = torch.cat((sparse_idx_cpu, before_idx_cpu, after_idx_cpu), dim=0)
    inv_perm_cpu = torch.empty_like(perm_cpu)
    inv_perm_cpu[perm_cpu] = torch.arange(total_tokens, dtype=torch.long)

    with pause_malloc_graph():
        target = torch.device(device)
        perm = perm_cpu.to(device=target) if target.type != "cpu" else perm_cpu
        inv_perm = inv_perm_cpu.to(device=target) if target.type != "cpu" else inv_perm_cpu

    direct_start = None if morton_applied else s0
    return CanonicalBlockPlan(
        perm=perm,
        inv_perm=inv_perm,
        total_tokens=total_tokens,
        sparse_tokens=n_sparse,
        aligned_sparse_tokens=aligned_sparse,
        block_size=block_size,
        q_block_size=q_block_size,
        sink_block_range=(sink_first_k_blk, total_k_blks),
        sink_q_block_range=(sink_first_q_blk, total_q_blks),
        direct_sparse_start=direct_start,
        morton_ordered=morton_applied,
    )


@dataclass(frozen=True)
class SegmentSpec:
    """Model-agnostic sequence layout metadata emitted by adapters."""

    total_tokens: int
    exact_kv_spans: tuple[tuple[int, int], ...]
    exact_q_spans: tuple[tuple[int, int], ...]
    sparse_span: tuple[int, int] | None
    grid_shape_3d: tuple[int, int, int] | None = None
    block_size: int = 64
    q_block_size: int = 128
    segment_kinds: tuple[tuple[int, int, str], ...] = ()

    def __post_init__(self) -> None:
        if self.total_tokens <= 0:
            raise ValueError(f"total_tokens must be positive, got {self.total_tokens}")
        if self.block_size <= 0 or self.q_block_size <= 0:
            raise ValueError(
                f"block_size/q_block_size must be positive, got ({self.block_size}, {self.q_block_size})"
            )
        for label, spans in (("exact_kv_spans", self.exact_kv_spans), ("exact_q_spans", self.exact_q_spans)):
            for start, stop in spans:
                if not (0 <= start < stop <= self.total_tokens):
                    raise ValueError(
                        f"{label} span {(start, stop)} out of bounds for total_tokens={self.total_tokens}"
                    )
        if self.sparse_span is not None:
            s0, s1 = self.sparse_span
            if not (0 <= s0 < s1 <= self.total_tokens):
                raise ValueError(
                    f"sparse_span {(s0, s1)} out of bounds for total_tokens={self.total_tokens}"
                )
            for start, stop in self.exact_q_spans:
                if max(start, s0) < min(stop, s1):
                    raise ValueError(
                        f"exact_q_span {(start, stop)} overlaps sparse_span {(s0, s1)}"
                    )
            if self.grid_shape_3d is not None:
                if any(dim <= 0 for dim in self.grid_shape_3d):
                    raise ValueError(f"grid_shape_3d must be positive, got {self.grid_shape_3d}")
                if math.prod(self.grid_shape_3d) != (s1 - s0):
                    raise ValueError(
                        f"grid_shape_3d {self.grid_shape_3d} does not match sparse_span length {s1 - s0}"
                    )

    @property
    def sparse_tokens(self) -> int:
        if self.sparse_span is None:
            return 0
        return self.sparse_span[1] - self.sparse_span[0]

    @property
    def exact_tokens(self) -> int:
        return self.total_tokens - self.sparse_tokens

    def merged_exact_kv_spans(self) -> tuple[tuple[int, int], ...]:
        return _merge_spans(self.exact_kv_spans)

    def merged_exact_q_spans(self) -> tuple[tuple[int, int], ...]:
        return _merge_spans(self.exact_q_spans)

    def aligned_sink_block_range(self, *, align_to_q_block: bool = True) -> tuple[int, int]:
        """Return canonical tail ``[sink_first_block, total_blocks)`` in ``block_size`` units."""
        total_blks = math.ceil(self.total_tokens / self.block_size)
        if self.sparse_span is None:
            return (0, total_blks)
        align_unit = math.lcm(self.block_size, self.q_block_size) if align_to_q_block else self.block_size
        aligned_sparse = (self.sparse_tokens // align_unit) * align_unit
        return (aligned_sparse // self.block_size, total_blks)

    def build_canonical_plan(
        self,
        *,
        device: torch.device | str = "cpu",
        use_morton_3d: bool = False,
        align_to_q_block: bool = True,
    ) -> CanonicalBlockPlan:
        return build_canonical_plan(
            self.total_tokens,
            self.sparse_span,
            block_size=self.block_size,
            q_block_size=self.q_block_size,
            grid_shape_3d=self.grid_shape_3d,
            use_morton_3d=use_morton_3d,
            align_to_q_block=align_to_q_block,
            device=device,
        )


@dataclass(frozen=True)
class DispatchPlan:
    """Per-(step, block) routing decision."""

    exact_backend: str
    approx_backend: str | None = None
    corrector_mode: str = "none"
    fallback_on_error: bool = True


@runtime_checkable
class ResidualCorrector(Protocol):
    """Pluggable error-correction strategy with explicit VRAM budget."""

    def apply(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
        sparse_out: torch.Tensor,
        exact_fn: Callable[..., torch.Tensor],
        step_idx: int,
        block_idx: int,
        spec: SegmentSpec | None,
    ) -> tuple[torch.Tensor, bool]:
        ...


@runtime_checkable
class BlockAttentionAdapter(Protocol):
    """Adapter interface isolating model-specific layouts and chunked QKV producers."""

    def extract_spec(self, transformer_options: dict[str, Any] | None) -> SegmentSpec | None:
        ...

    def canonical_plan(
        self,
        transformer_options: dict[str, Any] | None,
        device: torch.device | str,
        *,
        use_morton_3d: bool = False,
        align_to_q_block: bool = True,
    ) -> CanonicalBlockPlan | None:
        ...

    def reset(self) -> None:
        ...


@dataclass
class TelemetrySink:
    """Zero-sync runtime telemetry; scalar readout is deferred until after sampling."""

    quality_mode: str = "strict"
    max_error_events: int = 4096
    total: int = 0
    exact: int = 0
    approximate: int = 0
    probe: int = 0
    fallback: int = 0
    kernel_error: int = 0
    approximate_calls: int = 0
    residual_cache: int = 0
    residual_window: int = 0
    output_share: int = 0
    quality_pass: int = 0
    quality_fallback: int = 0
    last_reason: str = ""
    _error_count: int = 0
    _error_buffer: torch.Tensor | None = field(default=None, repr=False)

    def ensure_error_buffer(self, device: torch.device | str) -> None:
        """Preallocate static error buffer outside allocator graph capture."""
        target = torch.device(device)
        if (
            self._error_buffer is None
            or self._error_buffer.device != target
            or self._error_buffer.numel() != self.max_error_events
        ):
            with pause_malloc_graph():
                self._error_buffer = torch.zeros(
                    self.max_error_events, dtype=torch.float32, device=target
                )

    def record_error_tensor(self, error_scalar: torch.Tensor) -> None:
        """Record a 0-D GPU/CPU error tensor asynchronously with zero synchronization."""
        if self._error_buffer is None:
            self.ensure_error_buffer(error_scalar.device)
        slot = self._error_count % self.max_error_events
        self._error_buffer[slot].copy_(error_scalar.detach().to(dtype=torch.float32).reshape(()))
        self._error_count += 1

    def reset(self) -> None:
        self.total = self.exact = self.approximate = 0
        self.probe = self.fallback = self.kernel_error = 0
        self.approximate_calls = self.residual_cache = self.residual_window = 0
        self.output_share = self.quality_pass = self.quality_fallback = 0
        self.last_reason = ""
        self._error_count = 0

    def read_errors_cold(self) -> list[float]:
        """Cold-path readout to be called strictly AFTER sampling finishes."""
        if self._error_buffer is None or self._error_count == 0:
            return []
        valid = min(self._error_count, self.max_error_events)
        return [float(v) for v in self._error_buffer[:valid].detach().to("cpu").tolist()]

    def last_error_cold(self) -> float:
        """Cold-path scalar readout for the most recent recorded error."""
        if self._error_buffer is None or self._error_count == 0:
            return 0.0
        slot = (self._error_count - 1) % self.max_error_events
        return float(self._error_buffer[slot].detach().to("cpu").item())



def resolve_step_index_cold(
    current_sigma: Any,
    sample_sigmas: Any,
) -> tuple[int, int, float] | None:
    """Resolve ``(step_index, total_steps, sigma_float)`` ONCE at step entry (outside block loop).

    Using nearest-neighbor match against ``sample_sigmas`` guarantees exact
    ``step_index`` resolution both during sequential sampling and during
    out-of-order single-step snapshot replay (L2 evaluation).
    """
    if current_sigma is None or sample_sigmas is None:
        return None
    sigma_val = (
        float(current_sigma.detach().reshape(-1)[0].to("cpu").item())
        if torch.is_tensor(current_sigma)
        else float(current_sigma)
    )
    if torch.is_tensor(sample_sigmas):
        sched = [float(v) for v in sample_sigmas.detach().reshape(-1).to("cpu").tolist()]
    else:
        sched = [float(v) for v in sample_sigmas]
    if len(sched) < 2:
        return 0, 1, sigma_val
    total_steps = len(sched) - 1
    best_idx = min(range(total_steps), key=lambda k: abs(sched[k] - sigma_val))
    return best_idx, total_steps, sigma_val

__all__ = [
    "BlockAttentionAdapter",
    "CanonicalBlockPlan",
    "DispatchPlan",
    "ResidualCorrector",
    "SegmentSpec",
    "TelemetrySink",
    "build_canonical_plan",
    "morton_order_3d",
    "pause_malloc_graph",
    "resolve_step_index_cold",
]
