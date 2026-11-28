# -*- coding: utf-8 -*-  
# SPDX-License-Identifier: MIT  
"""Model-agnostic contracts, canonical block-sparse policy, and telemetry primitives."""

from __future__ import annotations

from .block_sparse_policy import (  
    CanonicalSparsePolicy,  
    canonical_backend_names,  
    get_canonical_backend,  
    parse_layer_indices,  
    parse_step_topk_overrides,  
    register_canonical_backend,  
)  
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
    "CanonicalSparsePolicy",  
    "DispatchPlan",  
    "ResidualCorrector",  
    "SegmentSpec",  
    "TelemetrySink",  
    "build_canonical_plan",  
    "canonical_backend_names",  
    "get_canonical_backend",  
    "morton_order_3d",  
    "parse_layer_indices",  
    "parse_step_topk_overrides",  
    "pause_malloc_graph",  
    "register_canonical_backend",  
    "resolve_step_index_cold",  
]