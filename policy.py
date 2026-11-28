# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic policy for collaborative exact/approximate attention."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class AttentionPolicy:
    exact_first_steps: int = 0
    exact_last_steps: int = 0
    exact_layers: tuple[int, ...] = field(default_factory=tuple)
    min_tokens: int = 0
    supported_devices: tuple[str, ...] = ("cuda",)
    supported_dtypes: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16)
    supported_head_dims: tuple[int, ...] = (64, 128)


@dataclass(frozen=True)
class PolicyContext:
    tokens: int
    heads: int
    head_dim: int
    dtype: torch.dtype
    device_type: str
    has_mask: bool
    gqa: bool
    step_index: int
    total_steps: int
    block_index: int | None


@dataclass(frozen=True)
class PolicyDecision:
    exact: bool
    reason: str


def should_use_exact(policy: AttentionPolicy, context: PolicyContext) -> PolicyDecision:
    if context.has_mask:
        return PolicyDecision(True, "mask")
    if context.device_type not in policy.supported_devices:
        return PolicyDecision(True, "device")
    if context.dtype not in policy.supported_dtypes:
        return PolicyDecision(True, "dtype")
    if context.head_dim not in policy.supported_head_dims:
        return PolicyDecision(True, "head_dim")
    if context.gqa:
        return PolicyDecision(True, "gqa")
    if context.tokens < policy.min_tokens:
        return PolicyDecision(True, "min_tokens")
    if context.step_index < policy.exact_first_steps:
        return PolicyDecision(True, "first_step")
    if policy.exact_last_steps and context.step_index >= context.total_steps - policy.exact_last_steps:
        return PolicyDecision(True, "last_step")
    if context.block_index in policy.exact_layers:
        return PolicyDecision(True, "layer")
    return PolicyDecision(False, "approximate")
