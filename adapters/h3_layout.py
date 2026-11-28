# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""MiniMax H3 layout adapter emitting model-agnostic SegmentSpec and CanonicalBlockPlan.

All MiniMax H3 packed-sequence semantics (``minimax_h3_layout``, ``PackedLayout``,
segment kinds, 1x2x2 patch grid, chunked QKV materialization, and ``spark_attn``
keyword translation) are strictly isolated inside this adapter module.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import torch

try:
    from ..core.contracts import CanonicalBlockPlan, SegmentSpec, pause_malloc_graph
except ImportError:  # standalone source-tree tests
    from core.contracts import CanonicalBlockPlan, SegmentSpec, pause_malloc_graph

_EXACT_KINDS = frozenset({"text", "cond", "cond_audio", "ref_img", "ref_audio", "audio"})
_SPARSE_SCOPES = frozenset({"target-video"})
_DEFAULT_PRODUCER_CHUNK = 16384


def _normalize_segments(layout: Any) -> tuple[int, tuple[tuple[int, int, str], ...]]:
    raw_segments = getattr(layout, "segments", None)
    if not raw_segments:
        raise ValueError("minimax_h3_layout is missing a non-empty segments table")

    normalized: list[tuple[int, int, str]] = []
    expected_start = 0
    for item in raw_segments:
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise ValueError(f"Invalid minimax_h3_layout segment entry: {item!r}")
        start, stop, kind = int(item[0]), int(item[1]), str(item[2])
        if start != expected_start or stop <= start:
            raise ValueError(
                f"minimax_h3_layout segments must be contiguous and non-empty; "
                f"expected start={expected_start}, got {(start, stop, kind)}"
            )
        normalized.append((start, stop, kind))
        expected_start = stop

    seq_len = int(getattr(layout, "seq_len", expected_start))
    if seq_len != expected_start:
        raise ValueError(
            f"minimax_h3_layout.seq_len ({seq_len}) does not match segment end ({expected_start})"
        )
    return seq_len, tuple(normalized)


def _extract_video_grid_3d(
    layout: Any,
    video_start: int,
    video_stop: int,
) -> tuple[int, int, int] | None:
    """Resolve ``(T, H_patch, W_patch)`` without triggering any CUDA synchronization."""
    n_video = video_stop - video_start

    # Fast O(1) path: PackedLayout.signature = (text_len, latent_t, latent_h, latent_w, audio_t)
    # with MiniMax H3 patch_size = (1, 2, 2).
    signature = getattr(layout, "signature", None)
    if isinstance(signature, (tuple, list)) and len(signature) == 5:
        _, latent_t, latent_h, latent_w, _ = (int(v) for v in signature)
        if latent_t > 0 and latent_h > 0 and latent_w > 0 and latent_h % 2 == 0 and latent_w % 2 == 0:
            grid = (latent_t, latent_h // 2, latent_w // 2)
            if math.prod(grid) == n_video:
                return grid

    # Cold CPU-only fallback: inspect layout.position_ids if it lives on CPU.
    position_ids = getattr(layout, "position_ids", None)
    if (
        torch.is_tensor(position_ids)
        and position_ids.device.type == "cpu"
        and position_ids.ndim == 2
        and position_ids.shape[1] == 3
        and position_ids.shape[0] >= video_stop
    ):
        video_pos = position_ids[video_start:video_stop]
        t_dim = int(torch.unique(video_pos[:, 0]).numel())
        h_dim = int(torch.unique(video_pos[:, 1]).numel())
        w_dim = int(torch.unique(video_pos[:, 2]).numel())
        if t_dim > 0 and h_dim > 0 and w_dim > 0 and t_dim * h_dim * w_dim == n_video:
            return (t_dim, h_dim, w_dim)

    return None


def extract_h3_segment_spec(
    layout: Any,
    *,
    sparse_scope: str = "target-video",
    block_size: int = 64,
    q_block_size: int = 128,
) -> SegmentSpec:
    """Convert ComfyUI's ``PackedLayout`` into a model-agnostic ``SegmentSpec``."""
    if sparse_scope not in _SPARSE_SCOPES:
        raise ValueError(f"Unsupported H3 sparse_scope: {sparse_scope!r}")

    seq_len, segments = _normalize_segments(layout)
    video_spans = [(start, stop) for start, stop, kind in segments if kind == "video"]
    if len(video_spans) != 1:
        raise ValueError(
            f"MiniMax H3 target-video sparse scope requires exactly 1 video segment, "
            f"got {len(video_spans)}"
        )
    v_start, v_stop = video_spans[0]

    exact_spans: list[tuple[int, int]] = []
    for start, stop, kind in segments:
        if kind == "video":
            continue
        if kind not in _EXACT_KINDS:
            raise ValueError(f"Unsupported MiniMax H3 packed segment kind: {kind!r}")
        exact_spans.append((start, stop))

    grid_3d = _extract_video_grid_3d(layout, v_start, v_stop)
    exact_tuple = tuple(exact_spans)
    return SegmentSpec(
        total_tokens=seq_len,
        exact_kv_spans=exact_tuple,
        exact_q_spans=exact_tuple,
        sparse_span=(v_start, v_stop),
        grid_shape_3d=grid_3d,
        block_size=block_size,
        q_block_size=q_block_size,
        segment_kinds=segments,
    )


class H3LayoutAdapter:
    """Cached MiniMax H3 layout adapter with AIMDO-safe canonical plan & chunked QKV producer."""

    def __init__(
        self,
        *,
        sparse_scope: str = "target-video",
        block_size: int = 64,
        q_block_size: int = 128,
        producer_chunk: int = _DEFAULT_PRODUCER_CHUNK,
    ) -> None:
        if sparse_scope not in _SPARSE_SCOPES:
            raise ValueError(f"Unsupported H3 sparse_scope: {sparse_scope!r}")
        if producer_chunk <= 0 or producer_chunk % block_size != 0:
            raise ValueError(
                f"producer_chunk must be a positive multiple of block_size ({block_size}), "
                f"got {producer_chunk}"
            )
        self.sparse_scope = sparse_scope
        self.block_size = int(block_size)
        self.q_block_size = int(q_block_size)
        self.producer_chunk = int(producer_chunk)
        self._spec_cache: dict[tuple[int, int, str], SegmentSpec] = {}
        self._plan_cache: dict[tuple[int, int, str, str, bool, bool], CanonicalBlockPlan] = {}

    def reset(self) -> None:
        """Clear cached specs and permutation buffers (call on run reset / ON_CLEANUP)."""
        self._spec_cache.clear()
        self._plan_cache.clear()

    def extract_spec(self, transformer_options: dict[str, Any] | None) -> SegmentSpec | None:
        if not transformer_options:
            return None
        layout = transformer_options.get("minimax_h3_layout")
        if layout is None:
            return None
        seq_len = int(getattr(layout, "seq_len", 0))
        key = (id(layout), seq_len, self.sparse_scope)
        cached = self._spec_cache.get(key)
        if cached is not None:
            return cached
        spec = extract_h3_segment_spec(
            layout,
            sparse_scope=self.sparse_scope,
            block_size=self.block_size,
            q_block_size=self.q_block_size,
        )
        self._spec_cache[key] = spec
        return spec

    def canonical_plan(
        self,
        transformer_options: dict[str, Any] | None,
        device: torch.device | str,
        *,
        use_morton_3d: bool = False,
        align_to_q_block: bool = True,
    ) -> CanonicalBlockPlan | None:
        spec = self.extract_spec(transformer_options)
        if spec is None:
            return None
        layout = transformer_options["minimax_h3_layout"]
        dev_str = str(torch.device(device))
        key = (
            id(layout),
            spec.total_tokens,
            self.sparse_scope,
            dev_str,
            bool(use_morton_3d),
            bool(align_to_q_block),
        )
        cached = self._plan_cache.get(key)
        if cached is not None:
            return cached
        plan = spec.build_canonical_plan(
            device=device,
            use_morton_3d=use_morton_3d,
            align_to_q_block=align_to_q_block,
        )
        self._plan_cache[key] = plan
        return plan

    @staticmethod
    def spark_kwargs(plan: CanonicalBlockPlan, *, direct_output: bool = True) -> dict[str, Any]:
        """Translate a ``CanonicalBlockPlan`` into exact ``spark_attn`` boundary arguments."""
        use_direct = bool(direct_output and plan.direct_sparse_start is not None)
        return {
            "video_tokens": plan.sparse_tokens,
            "sink_blocks": [plan.sink_block_range[0], plan.sink_block_range[1]],
            "sink_q": [plan.sink_block_range[0], plan.sink_block_range[1]],
            "video_start": plan.direct_sparse_start if use_direct else 0,
        }

    def chunked_qkv_produce(
        self,
        attn: Any,
        x: torch.Tensor,
        rope_freqs: torch.Tensor | None,
        plan: CanonicalBlockPlan,
        *,
        rms_rope_fn: Callable[..., None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Materialize contiguous BTHD ``(q, k, v)`` in canonical order without 1.74 GB double-copy."""
        tokens = x.shape[0]
        if tokens != plan.total_tokens:
            raise ValueError(f"x tokens ({tokens}) != plan.total_tokens ({plan.total_tokens})")
        heads = int(attn.heads)
        head_dim = int(attn.head_dim)
        inner = heads * head_dim

        q = torch.empty((1, tokens, heads, head_dim), dtype=x.dtype, device=x.device)
        k = torch.empty_like(q)
        v = torch.empty_like(q)

        v0 = plan.direct_sparse_start
        n_sparse = plan.sparse_tokens
        v_end = (v0 + n_sparse) if v0 is not None else None

        with pause_malloc_graph():
            for start in range(0, tokens, self.producer_chunk):
                stop = min(start + self.producer_chunk, tokens)
                offset: int | None = None
                if v0 is not None and v_end is not None:
                    if stop <= n_sparse:
                        offset = v0
                    elif start >= n_sparse and stop <= v_end:
                        offset = -n_sparse
                    elif start >= v_end:
                        offset = 0

                if offset is None:
                    indices = plan.perm[start:stop]
                    source = x.index_select(0, indices)
                    chunk_freqs = rope_freqs.index_select(1, indices) if rope_freqs is not None else None
                else:
                    source = x[start + offset : stop + offset]
                    chunk_freqs = (
                        rope_freqs[:, start + offset : stop + offset]
                        if rope_freqs is not None
                        else None
                    )

                projected = attn.qkv_proj(source)
                qc, kc, vc = projected.split(inner, dim=-1)
                chunk_len = stop - start
                qc_4d = qc.view(1, chunk_len, heads, head_dim)
                kc_4d = kc.view(1, chunk_len, heads, head_dim)
                vc_4d = vc.view(1, chunk_len, heads, head_dim)

                if rms_rope_fn is not None and chunk_freqs is not None:
                    rms_rope_fn(
                        qc_4d,
                        kc_4d,
                        chunk_freqs,
                        attn.q_norm,
                        attn.k_norm,
                        q[:, start:stop],
                        k[:, start:stop],
                    )
                else:
                    q[:, start:stop].copy_(attn.q_norm(qc_4d))
                    k[:, start:stop].copy_(attn.k_norm(kc_4d))
                v[:, start:stop].copy_(vc_4d)

        return q, k, v


__all__ = [
    "H3LayoutAdapter",
    "extract_h3_segment_spec",
]
