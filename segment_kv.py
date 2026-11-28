# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic K/V reuse for one contiguous middle segment."""

from __future__ import annotations

import torch


class SegmentKVCacheMiss(RuntimeError):
    """The active-only path has no valid segment K/V entry."""


class SegmentKVCache:
    def __init__(self, segment_start: int, segment_stop: int, refresh_every: int = 2, max_bytes: int = 0):
        self.segment_start = int(segment_start)
        self.segment_stop = int(segment_stop)
        self.refresh_every = int(refresh_every)
        self.max_bytes = int(max_bytes)
        if not 0 <= self.segment_start < self.segment_stop:
            raise ValueError("segment_start/segment_stop must satisfy 0 <= start < stop")
        if self.refresh_every < 1:
            raise ValueError("refresh_every must be at least 1")
        if self.max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        self._cache = {}
        self._cache_bytes = 0
        self._cache_step = None

    @property
    def cached_bytes(self):
        return self._cache_bytes

    def clear(self):
        self._cache.clear()
        self._cache_bytes = 0
        self._cache_step = None

    @staticmethod
    def _entry_bytes(k, v):
        return k.numel() * k.element_size() + v.numel() * v.element_size()

    @staticmethod
    def _contract(q, k, v, heads):
        return (
            tuple(q.shape),
            tuple(k.shape),
            tuple(v.shape),
            q.dtype,
            k.dtype,
            v.dtype,
            q.device,
            k.device,
            v.device,
            heads,
        )

    def run(self, q, k, v, heads, exact_fn, block_index, step_index, mask=None, **kwargs):
        if q.ndim not in (3, 4) or k.ndim != q.ndim or v.ndim != q.ndim:
            return exact_fn(q, k, v, heads, mask=mask, **kwargs), False
        sequence_dim = 1 if q.ndim == 3 else 2
        tokens = q.shape[sequence_dim]
        if self.segment_stop > tokens or k.shape[sequence_dim] != tokens or v.shape[sequence_dim] != tokens:
            return exact_fn(q, k, v, heads, mask=mask, **kwargs), False
        if step_index == 0 and self._cache_step != 0:
            self.clear()
        self._cache_step = step_index
        if self.refresh_every == 1:
            return exact_fn(q, k, v, heads, mask=mask, **kwargs), False

        out = exact_fn(q, k, v, heads, mask=mask, **kwargs)
        cached_k = k.narrow(sequence_dim, self.segment_start, self.segment_stop - self.segment_start).detach().clone()
        cached_v = v.narrow(sequence_dim, self.segment_start, self.segment_stop - self.segment_start).detach().clone()
        entry_bytes = self._entry_bytes(cached_k, cached_v)
        previous = self._cache.pop(block_index, None)
        if previous is not None:
            self._cache_bytes -= self._entry_bytes(previous[0], previous[1])
        if self.max_bytes and self._cache_bytes + entry_bytes > self.max_bytes:
            return out, False
        self._cache[block_index] = (cached_k, cached_v, self._contract(q, k, v, heads))
        self._cache_bytes += entry_bytes
        return out, False

    def run_active(self, q, k, v, heads, exact_fn, block_index, mask=None, **kwargs):
        if mask is not None or q.ndim not in (3, 4) or k.ndim != q.ndim or v.ndim != q.ndim:
            raise SegmentKVCacheMiss("Segment reuse requires unmasked 3D/4D self-attention")
        entry = self._cache.get(block_index)
        if entry is None:
            raise SegmentKVCacheMiss(f"No segment K/V cache for block {block_index}")
        cached_k, cached_v, contract = entry
        sequence_dim = 1 if q.ndim == 3 else 2
        segment_length = self.segment_stop - self.segment_start
        active_tokens = contract[0][sequence_dim] - segment_length
        if q.shape[sequence_dim] != active_tokens or k.shape[sequence_dim] != active_tokens or v.shape[sequence_dim] != active_tokens:
            raise SegmentKVCacheMiss("Active token count changed")
        for current, cached in ((k, cached_k), (v, cached_v)):
            if current.dtype != cached.dtype or current.device != cached.device:
                raise SegmentKVCacheMiss("Active K/V dtype or device changed")
            for dim in range(current.ndim):
                if dim != sequence_dim and current.shape[dim] != cached.shape[dim]:
                    raise SegmentKVCacheMiss("Active K/V non-sequence shape changed")
        full_k = torch.cat((k.narrow(sequence_dim, 0, self.segment_start), cached_k, k.narrow(sequence_dim, self.segment_start, active_tokens - self.segment_start)), dim=sequence_dim)
        full_v = torch.cat((v.narrow(sequence_dim, 0, self.segment_start), cached_v, v.narrow(sequence_dim, self.segment_start, active_tokens - self.segment_start)), dim=sequence_dim)
        return exact_fn(q, full_k, full_v, heads, mask=mask, **kwargs), True
