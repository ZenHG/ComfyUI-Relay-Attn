# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-specific adapters for the collaborative attention core."""

from .h3_layout import H3LayoutAdapter, extract_h3_segment_spec
from .h3_static_kv import H3StaticKVAdapter, RUNTIME_KEY

__all__ = [
    "H3LayoutAdapter",
    "H3StaticKVAdapter",
    "RUNTIME_KEY",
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
