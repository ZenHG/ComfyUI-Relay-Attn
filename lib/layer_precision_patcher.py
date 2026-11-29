# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic zero-copy layer-selective mixed-precision attention patcher.

Features:
- Forwards AttentionTensorContainer directly to target `.container_function` (0 MB extra VRAM).
- Chain-safe `unet_function_wrapper` + deterministic `updated_by_wrapper` guard for direct L2 replay.
- Zero hot-path GPU->CPU sync; O(1) pure-Python per-block dispatch.
- Built-in 1-pass calibration probe mode measuring all L layers on the clean exact trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch

try:
    from .core.contracts import resolve_step_index_cold
    from .core.layer_precision import (
        LayerPrecisionPolicy,
        LayerSensitivityRecord,
        compute_layer_perturbation_cold,
    )
except ImportError:
    from core.contracts import resolve_step_index_cold
    from core.layer_precision import (
        LayerPrecisionPolicy,
        LayerSensitivityRecord,
        compute_layer_perturbation_cold,
    )

LAYER_PRECISION_RUNTIME_KEY = "layer_precision_runtime"


def _unwrap_container(tensor: Any) -> torch.Tensor:
    take = getattr(tensor, "take", None)
    return take() if callable(take) else tensor


def _peek_container(tensor: Any) -> torch.Tensor:
    """Inspect shape/metadata WITHOUT consuming a single-owner AttentionTensorContainer."""
    inner = getattr(tensor, "tensor", None)
    return inner if torch.is_tensor(inner) else tensor


@dataclass
class LayerPrecisionRuntime:
    total: int = 0
    exact_calls: int = 0
    fast_calls: int = 0
    last_reason: str = ""
    probe_records: list[LayerSensitivityRecord] = field(default_factory=list)

    def reset(self) -> None:
        self.total = self.exact_calls = self.fast_calls = 0
        self.last_reason = ""
        self.probe_records.clear()


@dataclass
class _StepState:
    step_index: int = -1
    total_steps: int = 1
    updated_by_wrapper: bool = False

    def reset(self) -> None:
        self.step_index = -1
        self.total_steps = 1
        self.updated_by_wrapper = False

    def update_cold(self, options: dict[str, Any] | None, *, from_wrapper: bool) -> tuple[int, int] | None:
        if not options:
            return None
        resolved = resolve_step_index_cold(options.get("sigmas"), options.get("sample_sigmas"))
        if resolved is None:
            return None
        self.step_index, self.total_steps, _ = resolved
        self.updated_by_wrapper = from_wrapper
        return self.step_index, self.total_steps


def install_layer_precision_patch(
    model: Any,
    policy: LayerPrecisionPolicy,
    *,
    exact_fn: Callable[..., torch.Tensor],
    fast_fn: Callable[..., torch.Tensor],
    probe_mode: bool = False,
    probe_span_extractor: Callable[[dict[str, Any]], tuple[tuple[int, int] | None, tuple[int, int] | None]] | None = None,
    probe_aux_weight: float = 0.5,
) -> Any:
    """Install a zero-copy, chain-safe layer-selective mixed-precision attention patch on ``model``."""
    patched = model.clone()
    runtime = LayerPrecisionRuntime()
    step_state = _StepState()
    patched.model_options[LAYER_PRECISION_RUNTIME_KEY] = runtime

    prev_wrapper = patched.model_options.get("model_function_wrapper")

    def unet_wrapper(model_function, params):
        c = params.get("c") or {}
        options = c.get("transformer_options") or {}
        step_state.update_cold(options, from_wrapper=True)
        try:
            if prev_wrapper is not None:
                return prev_wrapper(model_function, params)
            return model_function(params["input"], params["timestep"], **c)
        finally:
            step_state.updated_by_wrapper = False

    patched.set_model_unet_function_wrapper(unet_wrapper)

    def _choose(
        q_peek: torch.Tensor, mask: Any, options: dict[str, Any]
    ) -> tuple[Callable[..., torch.Tensor], str, int | None]:
        block_index = options.get("block_index")
        if block_index == 0:
            if step_state.updated_by_wrapper:
                step_state.updated_by_wrapper = False
            elif options.get("sigmas") is not None:
                step_state.update_cold(options, from_wrapper=False)

        tokens = int(q_peek.shape[2] if q_peek.ndim == 4 else q_peek.shape[1])
        backend_name, reason = policy.select_backend(
            tokens=tokens,
            step_index=step_state.step_index,
            block_index=block_index,
            has_mask=mask is not None,
        )
        runtime.total += 1
        runtime.last_reason = reason
        if backend_name == policy.fast_backend:
            runtime.fast_calls += 1
            return fast_fn, reason, block_index
        runtime.exact_calls += 1
        return exact_fn, reason, block_index

    def _run_probe_pass(q_raw, k_raw, v_raw, heads, mask, kwargs, options, block_index):
        """1-pass cold calibration: measure local exact-vs-fast error, propagate exact output."""
        q_t, k_t, v_t = _unwrap_container(q_raw), _unwrap_container(k_raw), _unwrap_container(v_raw)
        out_exact = exact_fn(q_t, k_t, v_t, heads, mask=mask, **kwargs)
        if (
            block_index is not None
            and mask is None
            and (not policy.target_steps or step_state.step_index in policy.target_steps)
        ):
            out_fast = fast_fn(q_t, k_t, v_t, heads, mask=None, **kwargs)
            prim_span, aux_span = (
                probe_span_extractor(options) if probe_span_extractor is not None else (None, None)
            )
            rec = compute_layer_perturbation_cold(
                out_exact,
                out_fast,
                block_index=block_index,
                primary_span=prim_span,
                aux_span=aux_span,
                aux_weight=probe_aux_weight,
            )
            runtime.probe_records.append(rec)
            del out_fast
        return out_exact

    def override(q, k, v, heads, mask=None, **kwargs):
        options = kwargs.get("transformer_options") or {}
        q_peek = _peek_container(q)
        target_fn, _reason, block_index = _choose(q_peek, mask, options)
        if probe_mode:
            return _run_probe_pass(q, k, v, heads, mask, kwargs, options, block_index)
        return target_fn(
            _unwrap_container(q), _unwrap_container(k), _unwrap_container(v), heads, mask=mask, **kwargs
        )

    def container_function(q, k, v, heads, mask=None, **kwargs):
        options = kwargs.get("transformer_options") or {}
        q_peek = _peek_container(q)
        target_fn, _reason, block_index = _choose(q_peek, mask, options)
        if probe_mode:
            return _run_probe_pass(q, k, v, heads, mask, kwargs, options, block_index)
        cfn = getattr(target_fn, "container_function", None)
        if cfn is not None:
            return cfn(q, k, v, heads, mask=mask, **kwargs)
        return target_fn(
            _unwrap_container(q), _unwrap_container(k), _unwrap_container(v), heads, mask=mask, **kwargs
        )

    override.container_function = container_function
    patched.set_model_optimized_attention(override)
    return patched


__all__ = [
    "LAYER_PRECISION_RUNTIME_KEY",
    "LayerPrecisionRuntime",
    "install_layer_precision_patch",
]
