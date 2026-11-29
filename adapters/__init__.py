# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-specific adapters for the collaborative attention core."""

from .h3_layout import H3LayoutAdapter, extract_h3_segment_spec
from .h3_static_kv import H3StaticKVAdapter, RUNTIME_KEY

__all__ = [
    "H3LayoutAdapter",
    "H3StaticKVAdapter",
    "RUNTIME_KEY",
    "BLOCK_SPARSE_RUNTIME_KEY",
    "REBLOCK_REUSE_RUNTIME_KEY",
    "adapter_names",
    "extract_h3_segment_spec",
    "get_model_adapter",
]

_ADAPTERS = {"h3": H3StaticKVAdapter}


def adapter_names():
    return tuple(_ADAPTERS)


def get_model_adapter(name, **kwargs):
    try:
        factory = _ADAPTERS[name]
    except KeyError as error:
        raise ValueError(f"Unknown model adapter: {name!r}") from error
    return factory(**kwargs)

from .h3_block_sparse import BLOCK_SPARSE_RUNTIME_KEY, H3BlockSparsePatcher  # noqa: E402

_BLOCK_SPARSE_ADAPTERS = {
    "h3_canonical_bf16_sink": H3BlockSparsePatcher,
}

def block_sparse_adapter_names() -> tuple[str, ...]:
    return tuple(sorted(_BLOCK_SPARSE_ADAPTERS))

def build_block_sparse_patcher(name: str, policy, *, producer_chunk: int = 16384):
    cls = _BLOCK_SPARSE_ADAPTERS.get(name)
    if cls is None:
        raise ValueError(f"Unknown block-sparse adapter: {name!r}")
    return cls(policy, producer_chunk=producer_chunk)

from .h3_reblock_reuse import H3ReblockReusePatcher, REBLOCK_REUSE_RUNTIME_KEY  # noqa: E402

_REBLOCK_REUSE_ADAPTERS = {
    "h3_landmark_tree_reuse": H3ReblockReusePatcher,
}


def reblock_reuse_adapter_names() -> tuple[str, ...]:
    return tuple(sorted(_REBLOCK_REUSE_ADAPTERS))


def build_reblock_reuse_patcher(name: str, policy):
    cls = _REBLOCK_REUSE_ADAPTERS.get(name)
    if cls is None:
        raise ValueError(f"Unknown reblock-reuse adapter: {name!r}")
    return cls(policy)
