# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic contracts and layout primitives for collaborative attention."""

from __future__ import annotations

from .contracts import (
    BlockAttentionAdapter,
    CanonicalBlockPlan,
    DispatchPlan,
    ResidualCorrector,
    SegmentSpec,
    TelemetrySink,
    build_canonical_plan,
    morton_order_3d,
    pause_malloc_graph,
    resolve_step_index_cold,
)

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
