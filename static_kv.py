# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic static prefix K/V reuse for full attention."""

from __future__ import annotations

import torch


class StaticKVCacheMiss(RuntimeError):
    """The active-only path has no valid static prefix K/V entry."""


class StaticKVCache:
    """Cache static prefix K/V while every query still attends to full K/V."""

    def __init__(self, prefix_tokens: int, refresh_every: int = 1, max_bytes: int = 0):
        self.prefix_tokens = int(prefix_tokens)
        self.refresh_every = int(refresh_every)
        self.max_bytes = int(max_bytes)
        if self.prefix_tokens < 0:
            raise ValueError("prefix_tokens must be non-negative")
        if self.refresh_every < 1:
            raise ValueError("refresh_every must be at least 1")
        if self.max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        self._cache = {}
        self._cache_bytes = 0
        self._cache_step = None

    def clear(self):
        self._cache.clear()
        self._cache_bytes = 0
        self._cache_step = None

    @property
    def cached_bytes(self):
        return self._cache_bytes

    @staticmethod
    def _entry_bytes(k, v):
        return k.numel() * k.element_size() + v.numel() * v.element_size()

    @staticmethod
    def _query_signature(q_prefix):
        q_prefix = q_prefix.detach()
        return (
            torch.sum(q_prefix, dtype=torch.float32),
            torch.linalg.vector_norm(q_prefix, dtype=torch.float32),
        )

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

    def run_active(self, q, k, v, heads, exact_fn, block_index, mask=None, **kwargs):
        if mask is not None or q.ndim not in (3, 4) or k.ndim != q.ndim or v.ndim != q.ndim:
            raise StaticKVCacheMiss("Active-only reuse requires unmasked 3D/4D self-attention")
        entry = self._cache.get(block_index)
        if entry is None:
            raise StaticKVCacheMiss(f"No static K/V cache for block {block_index}")
        cached_k, cached_v = entry[:2]
        sequence_dim = 1 if q.ndim == 3 else 2
        for current, cached in ((k, cached_k), (v, cached_v)):
            if current.dtype != cached.dtype or current.device != cached.device:
                raise StaticKVCacheMiss("Active K/V dtype or device changed")
            for dim in range(current.ndim):
                if dim != sequence_dim and current.shape[dim] != cached.shape[dim]:
                    raise StaticKVCacheMiss("Active K/V non-sequence shape changed")
        full_k = torch.cat((cached_k, k), dim=sequence_dim)
        full_v = torch.cat((cached_v, v), dim=sequence_dim)
        return exact_fn(q, full_k, full_v, heads, mask=mask, **kwargs), True

    def run(
        self,
        q,
        k,
        v,
        heads,
        exact_fn,
        block_index,
        step_index,
        mask=None,
        **kwargs,
    ):
        if step_index == 0 and self._cache_step != 0:
            self.clear()
        self._cache_step = step_index
        if self.refresh_every == 1:
            return exact_fn(q, k, v, heads, mask=mask, **kwargs), False
        if q.ndim not in (3, 4) or k.ndim != q.ndim or v.ndim != q.ndim:
            return exact_fn(q, k, v, heads, mask=mask, **kwargs), False
        sequence_dim = 1 if q.ndim == 3 else 2
        tokens = q.shape[sequence_dim]
        if self.prefix_tokens == 0 or self.prefix_tokens > tokens:
            return exact_fn(q, k, v, heads, mask=mask, **kwargs), False
        if k.shape[sequence_dim] != tokens or v.shape[sequence_dim] != tokens:
            return exact_fn(q, k, v, heads, mask=mask, **kwargs), False

        q_prefix = q.narrow(sequence_dim, 0, self.prefix_tokens)
        k_prefix = k.narrow(sequence_dim, 0, self.prefix_tokens)
        v_prefix = v.narrow(sequence_dim, 0, self.prefix_tokens)
        contract = self._contract(q, k, v, heads)
        entry = self._cache.get(block_index)
        if entry is not None and step_index % self.refresh_every:
            cached_k, cached_v, cached_query_signature, cached_contract = entry
            if contract == cached_contract:
                query_signature = self._query_signature(q_prefix)
                signatures_match = all(
                    torch.equal(current, cached)
                    for current, cached in zip(query_signature, cached_query_signature, strict=True)
                )
                if signatures_match and torch.equal(k_prefix, cached_k) and torch.equal(v_prefix, cached_v):
                    dynamic_k = k.narrow(
                        sequence_dim,
                        self.prefix_tokens,
                        tokens - self.prefix_tokens,
                    )
                    dynamic_v = v.narrow(
                        sequence_dim,
                        self.prefix_tokens,
                        tokens - self.prefix_tokens,
                    )
                    full_k = torch.cat((cached_k, dynamic_k), dim=sequence_dim)
                    full_v = torch.cat((cached_v, dynamic_v), dim=sequence_dim)
                    return exact_fn(q, full_k, full_v, heads, mask=mask, **kwargs), True

        out = exact_fn(q, k, v, heads, mask=mask, **kwargs)
        entry_bytes = self._entry_bytes(k_prefix, v_prefix)
        previous = self._cache.pop(block_index, None)
        if previous is not None:
            self._cache_bytes -= self._entry_bytes(previous[0], previous[1])
        if self.max_bytes and self._cache_bytes + entry_bytes > self.max_bytes:
            return out, False
        self._cache[block_index] = (
            k_prefix.detach().clone(),
            v_prefix.detach().clone(),
            self._query_signature(q_prefix),
            contract,
        )
        self._cache_bytes += entry_bytes
        return out, False
