# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""MiniMax H3 packed-layout adapter for static prefix K/V reuse."""

from __future__ import annotations

from dataclasses import dataclass
import types

import torch

try:
    from ..backends import get_exact_backend
    from ..runtime import StepTracker
    from ..segment_kv import SegmentKVCache, SegmentKVCacheMiss
    from ..static_kv import StaticKVCache, StaticKVCacheMiss
except ImportError:  # standalone source-tree tests
    from lib.backends import get_exact_backend
    from lib.runtime import StepTracker
    from lib.segment_kv import SegmentKVCache, SegmentKVCacheMiss
    from lib.static_kv import StaticKVCache, StaticKVCacheMiss

_STATIC_KINDS = frozenset({"text", "cond", "cond_audio", "ref_img", "ref_audio"})
_DYNAMIC_KINDS = frozenset({"audio", "video"})
_PINNED_KINDS = frozenset({"cond", "cond_audio", "ref_img", "ref_audio"})
RUNTIME_KEY = "h3_static_kv_runtime"


def _unwrap(value):
    if hasattr(value, "tensor") and callable(getattr(value, "take", None)):
        return value.take()
    return value


def _prefix_signature(prefix):
    prefix = prefix.detach()
    return (
        torch.sum(prefix, dtype=torch.float32),
        torch.linalg.vector_norm(prefix, dtype=torch.float32),
    )


def _signatures_equal(current, cached):
    return cached is not None and all(
        torch.equal(a, b) for a, b in zip(current, cached, strict=True)
    )


def layout_boundaries(layout):
    static_rows = 0
    active_rows = 0
    seen_dynamic = False
    expected_start = 0
    for start, stop, kind in layout.segments:
        if start != expected_start or stop <= start:
            raise ValueError("Packed layout segments must be contiguous and non-empty")
        expected_start = stop
        if kind in _STATIC_KINDS:
            if seen_dynamic:
                raise ValueError("Static conditioning rows must form a packed prefix")
            static_rows += stop - start
        elif kind in _DYNAMIC_KINDS:
            seen_dynamic = True
            active_rows += stop - start
        else:
            raise ValueError(f"Unsupported packed layout segment: {kind!r}")
    if static_rows == 0 or active_rows == 0:
        raise ValueError("Static K/V reuse requires both static prefix and active target rows")
    return static_rows, active_rows


def reference_segment_bounds(layout):
    pinned = [(start, stop) for start, stop, kind in layout.segments if kind in _PINNED_KINDS]
    if not pinned:
        raise ValueError("No time-pinned reference segment")
    start = pinned[0][0]
    stop = pinned[-1][1]
    for segment_start, _segment_stop, kind in layout.segments:
        if start <= segment_start < stop and kind not in _PINNED_KINDS:
            raise ValueError("Reference rows must form one contiguous segment")
        if kind in _PINNED_KINDS and not start <= segment_start < stop:
            raise ValueError("Reference rows must form one contiguous segment")
    return start, stop


def _active_layout(layout, static_rows):
    active = types.SimpleNamespace(**vars(layout))
    active.position_ids = layout.position_ids[static_rows:]
    active.segments = [
        (max(0, start - static_rows), stop - static_rows, kind)
        for start, stop, kind in layout.segments
        if stop > static_rows
    ]
    active.seq_len = active.position_ids.shape[0]
    return active


def _active_mod_segments(mod_segments, static_rows):
    if mod_segments is None:
        return None
    return [
        (max(0, start - static_rows), stop - static_rows, row)
        for start, stop, row in mod_segments
        if stop > static_rows
    ]


def _layout_without_segment(layout, start, stop):
    active = types.SimpleNamespace(**vars(layout))
    offset = stop - start
    active.position_ids = torch.cat((layout.position_ids[:start], layout.position_ids[stop:]), dim=0)
    segments = []
    for segment_start, segment_stop, kind in layout.segments:
        if segment_stop <= start:
            segments.append((segment_start, segment_stop, kind))
        elif segment_start >= stop:
            segments.append((segment_start - offset, segment_stop - offset, kind))
        elif start <= segment_start and segment_stop <= stop:
            continue
        else:
            raise ValueError("Modulation segment overlaps the cached reference boundary")
    active.segments = segments
    active.seq_len = active.position_ids.shape[0]
    return active


def _mod_without_segment(mod_segments, start, stop):
    if mod_segments is None:
        return None
    offset = stop - start
    result = []
    for segment_start, segment_stop, row in mod_segments:
        if segment_stop <= start:
            result.append((segment_start, segment_stop, row))
        elif segment_start >= stop:
            result.append((segment_start - offset, segment_stop - offset, row))
        elif start <= segment_start and segment_stop <= stop:
            continue
        else:
            raise ValueError("Modulation segment overlaps the cached reference boundary")
    return result


def _has_block_replacements(transformer_options):
    replacements = (transformer_options.get("patches_replace") or {}).get("dit", {})
    return any(key[0] == "double_block" for key in replacements)


@dataclass
class H3StaticKVRuntime:
    calls: int = 0
    blocks: int = 0
    step_index: int = -1
    total_steps: int = 0
    seq_len: int = 0
    static_rows: int = 0
    active_rows: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_bytes: int = 0
    last_block_index: int = -1
    last_status: str = ""
    last_layout: str = ""

    def reset(self):
        self.calls = self.blocks = 0
        self.step_index = self.total_steps = -1
        self.seq_len = self.static_rows = self.active_rows = 0
        self.cache_hits = self.cache_misses = self.cache_bytes = 0
        self.last_block_index = -1
        self.last_status = ""
        self.last_layout = ""


class H3StaticKVAdapter:
    def __init__(self, mode="instrument", refresh_every=2, max_bytes=0):
        if mode not in {"instrument", "reuse", "reference_reuse"}:
            raise ValueError(f"Unsupported H3 static K/V mode: {mode!r}")
        self.mode = mode
        self.refresh_every = int(refresh_every)
        self.max_bytes = int(max_bytes)
        if self.refresh_every < 1:
            raise ValueError("refresh_every must be at least 1")
        if self.max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        self.runtime = H3StaticKVRuntime()
        self.tracker = StepTracker()
        self.cache = None
        self.exact_fn = get_exact_backend("sdpa") if mode in {"reuse", "reference_reuse"} else None
        self._active_only = False
        self._prefix_signature = None
        self._layout_key = None

    def _reset_cache(self):
        self.cache = None
        self._prefix_signature = None
        self._layout_key = None

    def _attention_override(self, q, k, v, heads, mask=None, **kwargs):
        q, k, v = _unwrap(q), _unwrap(k), _unwrap(v)
        options = kwargs.get("transformer_options") or {}
        block_index = options.get("block_index")
        if self.cache is None or block_index is None:
            return self.exact_fn(q, k, v, heads, mask=mask, **kwargs)
        if self._active_only:
            try:
                out, _ = self.cache.run_active(
                    q,
                    k,
                    v,
                    heads,
                    self.exact_fn,
                    block_index,
                    mask=mask,
                    **kwargs,
                )
            except (StaticKVCacheMiss, SegmentKVCacheMiss):
                self.runtime.cache_misses += 1
                raise
            self.runtime.cache_hits += 1
        else:
            out, _ = self.cache.run(
                q,
                k,
                v,
                heads,
                self.exact_fn,
                block_index,
                self.runtime.step_index,
                mask=mask,
                **kwargs,
            )
            self.runtime.cache_misses += 1
        self.runtime.cache_bytes = self.cache.cached_bytes
        return out

    def _options_with_block_wrappers(self, self_model, transformer_options):
        patches_replace = dict(transformer_options.get("patches_replace") or {})
        block_replacements = dict(patches_replace.get("dit") or {})
        for index in range(len(self_model.blocks)):
            existing = block_replacements.get(("double_block", index))

            def block_wrap(args, original_block, index=index, existing=existing):
                self.runtime.blocks += 1
                self.runtime.last_block_index = index
                if existing is not None:
                    return existing(args, original_block)
                original = original_block["original_block"] if isinstance(original_block, dict) else original_block
                return original(args)

            block_replacements[("double_block", index)] = block_wrap
        patches_replace["dit"] = block_replacements
        options = dict(transformer_options)
        options["patches_replace"] = patches_replace
        return options

    def wrap_run_blocks(self, original):
        def wrapped(self_model, h, t_emb, mod_segments, layout, transformer_options):
            tracked = self.tracker.update(transformer_options)
            if tracked is not None and self.tracker.just_reset:
                self.runtime.reset()
                self._reset_cache()
            self.runtime.calls += 1
            if tracked is not None:
                self.runtime.step_index, self.runtime.total_steps = tracked
            try:
                static_rows, active_rows = layout_boundaries(layout)
            except ValueError:
                self._active_only = False
                self.runtime.last_status = "unsupported_layout"
                return original(self_model, h, t_emb, mod_segments, layout, transformer_options)

            self.runtime.seq_len = static_rows + active_rows
            self.runtime.static_rows = static_rows
            self.runtime.active_rows = active_rows
            self.runtime.last_layout = str(layout.segments)
            if self.mode == "instrument":
                options = self._options_with_block_wrappers(self_model, transformer_options)
                try:
                    out = original(self_model, h, t_emb, mod_segments, layout, options)
                except Exception:
                    self.runtime.last_status = "error"
                    raise
                self.runtime.last_status = "instrumented"
                return out

            if self.mode == "reference_reuse":
                try:
                    start, stop = reference_segment_bounds(layout)
                except ValueError:
                    self._active_only = False
                    self.runtime.last_status = "unsupported_reference"
                    return original(self_model, h, t_emb, mod_segments, layout, transformer_options)
                total_rows = layout.segments[-1][1]
                self.runtime.seq_len = total_rows
                self.runtime.static_rows = stop - start
                self.runtime.active_rows = total_rows - (stop - start)
                if self.cache is None or self.cache.segment_start != start or self.cache.segment_stop != stop:
                    self.cache = SegmentKVCache(
                        start,
                        stop,
                        refresh_every=self.refresh_every,
                        max_bytes=self.max_bytes,
                    )
                reference_signature = _prefix_signature(h[start:stop])
                layout_key = (
                    tuple(h.shape),
                    h.dtype,
                    h.device,
                    tuple(layout.segments),
                    tuple(layout.position_ids.shape),
                    start,
                    stop,
                )
                can_reuse = (
                    tracked is not None
                    and self.runtime.step_index % self.refresh_every != 0
                    and _signatures_equal(reference_signature, self._prefix_signature)
                    and layout_key == self._layout_key
                    and not _has_block_replacements(transformer_options)
                )
                if can_reuse:
                    options = self._options_with_block_wrappers(self_model, transformer_options)
                    active_h = torch.cat((h[:start], h[stop:]), dim=0)
                    self._active_only = True
                    try:
                        out = original(
                            self_model,
                            active_h,
                            t_emb,
                            _mod_without_segment(mod_segments, start, stop),
                            _layout_without_segment(layout, start, stop),
                            options,
                        )
                    except SegmentKVCacheMiss:
                        self._active_only = False
                        self.runtime.last_status = "fallback_full_missing_cache"
                        options = self._options_with_block_wrappers(self_model, transformer_options)
                        out = original(self_model, h, t_emb, mod_segments, layout, options)
                        self._prefix_signature = reference_signature
                        self._layout_key = layout_key
                        self.runtime.cache_bytes = self.cache.cached_bytes
                        return out
                    finally:
                        self._active_only = False
                    full_out = h.clone()
                    full_out[:start] = out[:start]
                    full_out[stop:] = out[start:]
                    self.runtime.last_status = "reference_reuse"
                    self.runtime.cache_bytes = self.cache.cached_bytes
                    return full_out

                self._active_only = False
                options = self._options_with_block_wrappers(self_model, transformer_options)
                try:
                    out = original(self_model, h, t_emb, mod_segments, layout, options)
                except Exception:
                    self.runtime.last_status = "error"
                    raise
                self._prefix_signature = reference_signature
                self._layout_key = layout_key
                self.runtime.cache_bytes = self.cache.cached_bytes
                self.runtime.last_status = "full_refresh"
                return out

            if self.cache is None or self.cache.prefix_tokens != static_rows:
                self.cache = StaticKVCache(
                    static_rows,
                    refresh_every=self.refresh_every,
                    max_bytes=self.max_bytes,
                )
            prefix_signature = _prefix_signature(h[:static_rows])
            layout_key = (
                tuple(h.shape),
                h.dtype,
                h.device,
                tuple(layout.segments),
                tuple(layout.position_ids.shape),
            )
            can_reuse = (
                tracked is not None
                and self.runtime.step_index % self.refresh_every != 0
                and _signatures_equal(prefix_signature, self._prefix_signature)
                and layout_key == self._layout_key
                and hasattr(layout, "position_ids")
                and not _has_block_replacements(transformer_options)
            )
            if can_reuse:
                options = self._options_with_block_wrappers(self_model, transformer_options)
                self._active_only = True
                try:
                    out = original(
                        self_model,
                        h[static_rows:],
                        t_emb,
                        _active_mod_segments(mod_segments, static_rows),
                        _active_layout(layout, static_rows),
                        options,
                    )
                except StaticKVCacheMiss:
                    self._active_only = False
                    self.runtime.last_status = "fallback_full_missing_cache"
                    options = self._options_with_block_wrappers(self_model, transformer_options)
                    out = original(self_model, h, t_emb, mod_segments, layout, options)
                    self._prefix_signature = prefix_signature
                    self._layout_key = layout_key
                    self.runtime.cache_bytes = self.cache.cached_bytes
                    return out
                finally:
                    self._active_only = False
                full_out = h.clone()
                full_out[static_rows:] = out
                self.runtime.last_status = "active_reuse"
                self.runtime.cache_bytes = self.cache.cached_bytes
                return full_out

            self._active_only = False
            options = self._options_with_block_wrappers(self_model, transformer_options)
            try:
                out = original(self_model, h, t_emb, mod_segments, layout, options)
            except Exception:
                self.runtime.last_status = "error"
                raise
            self._prefix_signature = prefix_signature
            self._layout_key = layout_key
            self.runtime.cache_bytes = self.cache.cached_bytes
            self.runtime.last_status = "full_refresh"
            return out

        return wrapped

    def patch(self, model, mode="instrument"):
        if mode != self.mode:
            raise ValueError(f"Adapter mode {self.mode!r} does not match requested mode {mode!r}")
        patched = model.clone()
        patched.model_options[RUNTIME_KEY] = self.runtime
        diffusion_model = patched.get_model_object("diffusion_model")
        original = patched.get_model_object("diffusion_model._run_blocks")
        original = getattr(original, "__func__", original)
        wrapped = self.wrap_run_blocks(original)
        if self.mode in {"reuse", "reference_reuse"}:
            def container_function(q, k, v, heads, **kwargs):
                return self._attention_override(q, k, v, heads, **kwargs)

            container_function.container_function = container_function
            patched.set_model_optimized_attention(container_function)
        patched.add_object_patch(
            "diffusion_model._run_blocks",
            types.MethodType(wrapped, diffusion_model),
        )
        return patched
