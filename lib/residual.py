# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Exact-probe quality measurement for approximate attention backends."""

from __future__ import annotations

import torch


def select_probe_indices(tokens: int, count: int) -> torch.Tensor:
    if count <= 0:
        return torch.empty(0, dtype=torch.long)
    if count >= tokens:
        return torch.arange(tokens, dtype=torch.long)
    if count == 1:
        return torch.zeros(1, dtype=torch.long)
    return torch.floor(
        torch.arange(count, dtype=torch.float64) * (tokens - 1) / (count - 1)
    ).long()


def relative_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return (
        torch.linalg.vector_norm(a.float() - b.float())
        / torch.linalg.vector_norm(a.float()).clamp_min(1e-30)
    ).item()


def _query_layout(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 3:
        return tensor
    if tensor.ndim == 4:
        return tensor.permute(0, 2, 1, 3).reshape(tensor.shape[0], tensor.shape[2], -1)
    raise ValueError(f"attention output must be 3D or 4D, got {tuple(tensor.shape)}")


def probe_relative_error(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    approximate_output: torch.Tensor,
    exact_fn,
    probe_count: int,
    **kwargs,
):
    """Measure exact-vs-approximate error on deterministic query probes."""
    query_dim = 1 if q.ndim == 3 else 2
    tokens = q.shape[query_dim]
    indices = select_probe_indices(tokens, probe_count).to(q.device)
    if indices.numel() == 0:
        return 0.0, 0
    probe_q = q.index_select(query_dim, indices)
    exact_probe = _query_layout(exact_fn(probe_q, k, v, heads, **kwargs))
    approximate_probe = _query_layout(approximate_output).index_select(1, indices)
    return relative_l2(exact_probe, approximate_probe), indices.numel()


__all__ = ["probe_relative_error", "relative_l2", "select_probe_indices"]
