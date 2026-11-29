# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""ComfyUI entry point with a stable synthetic package for sibling imports."""

from __future__ import annotations

import sys
import types
from pathlib import Path

_PACKAGE = "_collaborative_attention_core"
if _PACKAGE not in sys.modules:
    module = types.ModuleType(_PACKAGE)
    module.__path__ = [str(Path(__file__).resolve().parent)]
    sys.modules[_PACKAGE] = module

from _collaborative_attention_core.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
