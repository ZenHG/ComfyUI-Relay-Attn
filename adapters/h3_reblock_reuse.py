# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""MiniMax H3 adapter hooking ComfyUI-Spark-H3's Landmark-Tree planner for spatiotemporal reuse.

Design guarantees:
    1. Zero modification to upstream ``ComfyUI-Spark-H3`` files.
    2. ContextVar-scoped activation: sibling or unpatched models sharing the same
       ``comfyui_backend`` module experience zero behavioral change.
    3. 100% bitwise parity with official ``MiniMaxH3SparkAttentionSM120`` when
       ``reuse_layers=1`` and ``cross_step_mode='off'``.
    4. Chain-safe ``unet_function_wrapper`` + ``ON_CLEANUP`` + end-of-step GPU slot release.
"""

from __future__ import annotations

from contextlib import contextmanager
import contextvars
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
from typing import Any, Callable

import torch

try:
    from ..core.contracts import resolve_step_index_cold
    from ..core.reblock_schedule import (
        ReblockReuseStats,
        SpatiotemporalPermCache,
        SpatiotemporalReusePolicy,
        block_key_coherence_tensor,
    )
except ImportError:
    from core.contracts import resolve_step_index_cold
    from core.reblock_schedule import (
        ReblockReuseStats,
        SpatiotemporalPermCache,
        SpatiotemporalReusePolicy,
        block_key_coherence_tensor,
    )

REBLOCK_REUSE_RUNTIME_KEY = "spatiotemporal_reblock_reuse_runtime"
_ACTIVE_SESSION: contextvars.ContextVar = contextvars.ContextVar(
    "_collab_active_reblock_reuse_session", default=None
)
_HOOKED_BACKEND_MODULES: set[int] = set()
_SPARK_NODE_DIR_NAMES = ("ComfyUI-Spark-H3",)


@dataclass
class _ActiveReuseSession:
    cache: SpatiotemporalPermCache
    step_index: int
    eval_seq: int
    total_steps: int


def _candidate_spark_node_dirs() -> list[Path]:
    candidates: list[Path] = []
    env_dir = os.environ.get("H3_SPARK_CUSTOM_NODE_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    try:
        import folder_paths

        for root in folder_paths.get_folder_paths("custom_nodes") or ():
            for name in _SPARK_NODE_DIR_NAMES:
                candidates.append(Path(root) / name)
    except Exception:
        pass
    abs_self = Path(__file__).absolute()
    if len(abs_self.parents) >= 3:
        for name in _SPARK_NODE_DIR_NAMES:
            candidates.append(abs_self.parents[2] / name)
    unique: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        s = str(path)
        if s not in seen:
            seen.add(s)
            unique.append(path)
    return unique


def _find_spark_backend_modules() -> list[Any]:
    """Find all loaded ComfyUI-Spark-H3 ``comfyui_backend`` module instances."""
    found: list[Any] = []
    seen_ids: set[int] = set()
    for mod in list(sys.modules.values()):
        if mod is None or id(mod) in seen_ids:
            continue
        if hasattr(mod, "_comfy_reblock_permutations") and hasattr(mod, "ComfySparkController"):
            found.append(mod)
            seen_ids.add(id(mod))
    if found:
        return found

    for node_dir in _candidate_spark_node_dirs():
        backend_py = node_dir / "comfyui_backend.py"
        if not backend_py.is_file():
            continue
        spec = importlib.util.spec_from_file_location("_collab_spark_backend_hook", str(backend_py))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            found.append(mod)
            break
    return found


def _install_backend_reblock_hook(backend_mod: Any) -> None:
    """Idempotently wrap ``backend_mod._comfy_reblock_permutations`` with ContextVar dispatch."""
    mod_id = id(backend_mod)
    if mod_id in _HOOKED_BACKEND_MODULES:
        return
    original_fn = getattr(backend_mod, "_comfy_reblock_permutations")
    try:
        already = bool(getattr(original_fn, "_collab_reblock_hooked", False))
    except Exception:
        already = False
    if already:
        _HOOKED_BACKEND_MODULES.add(mod_id)
        return

    def hooked_reblock_permutations(
        controller, q, k, layout, layer, *, query_sample_indices=None, consume_key=False
    ):
        session = _ACTIVE_SESSION.get()
        if session is None or not getattr(controller, "reblock_enabled", True):
            return original_fn(
                controller,
                q,
                k,
                layout,
                layer,
                query_sample_indices=query_sample_indices,
                consume_key=consume_key,
            )

        cache = session.cache
        policy = cache.policy
        stats = cache.stats
        stats.total_calls += 1
        seq_len = int(getattr(layout, "video_tokens", q.shape[1]))

        # 1. Fast path: intra-step cross-layer reuse (0.00 ms, zero GPU->CPU sync).
        intra = cache.lookup_intra_step(eval_seq=session.eval_seq, layer_index=int(layer))
        if intra is not None:
            stats.layer_reuses += 1
            stats.last_action = "layer_reuse"
            controller.counts["reblock_reuse_calls"] += 1
            return intra

        # 2. Cross-step reuse path (fixed schedule OR adaptive key-coherence gate).
        cross = cache.lookup_cross_step(
            step_index=session.step_index,
            layer_index=int(layer),
            seq_len=seq_len,
            device=q.device,
        )
        if cross is not None:
            (qp, qi, kp), ref_coh = cross
            accept = True
            if policy.cross_step_mode == "adaptive_coherence" and ref_coh is not None:
                cur_coh_t = block_key_coherence_tensor(
                    k,
                    kp,
                    block_size=policy.block_size,
                    sample_blocks=policy.coherence_sample_blocks,
                    intra_stride=policy.coherence_intra_stride,
                )
                cur_coh = float(cur_coh_t.to("cpu").item())
                accept = cur_coh >= ref_coh * (1.0 - float(policy.coherence_drop_tol))
                if accept:
                    stats.coherence_reuses += 1
                else:
                    stats.coherence_rebuilds += 1
            if accept:
                stats.step_reuses += 1
                stats.last_action = "step_reuse"
                controller.counts["reblock_reuse_calls"] += 1
                cache.store(
                    qp,
                    qi,
                    kp,
                    eval_seq=session.eval_seq,
                    step_index=session.step_index,
                    layer_index=int(layer),
                    seq_len=seq_len,
                    store_cross_step=False,
                )
                return qp, qi, kp

        # 3. Cache miss or coherence-triggered rebuild: invoke official Landmark-Tree builder.
        prev_ctrl_reuse = getattr(controller, "reblock_reuse_layers", 1)
        controller.reblock_reuse_layers = 1
        try:
            qp, qi, kp = original_fn(
                controller,
                q,
                k,
                layout,
                layer,
                query_sample_indices=query_sample_indices,
                consume_key=consume_key,
            )
        finally:
            controller.reblock_reuse_layers = prev_ctrl_reuse

        stats.builds += 1
        stats.last_action = "build"
        if qp is not None and qi is not None and kp is not None:
            ref_coh_val: float | None = None
            if policy.cross_step_mode == "adaptive_coherence":
                ref_coh_val = float(
                    block_key_coherence_tensor(
                        k,
                        kp,
                        block_size=policy.block_size,
                        sample_blocks=policy.coherence_sample_blocks,
                        intra_stride=policy.coherence_intra_stride,
                    )
                    .to("cpu")
                    .item()
                )
            cache.store(
                qp,
                qi,
                kp,
                eval_seq=session.eval_seq,
                step_index=session.step_index,
                layer_index=int(layer),
                seq_len=seq_len,
                ref_coherence=ref_coh_val,
                store_cross_step=True,
            )
        return qp, qi, kp

    hooked_reblock_permutations._collab_reblock_hooked = True
    hooked_reblock_permutations._collab_original = original_fn
    setattr(backend_mod, "_comfy_reblock_permutations", hooked_reblock_permutations)
    _HOOKED_BACKEND_MODULES.add(mod_id)


@dataclass
class _StepTrackerState:
    step_index: int = -1
    total_steps: int = 1
    eval_seq: int = 0

    def reset(self) -> None:
        self.step_index = -1
        self.total_steps = 1
        self.eval_seq = 0

    def update_cold(self, options: dict[str, Any] | None) -> tuple[int, int] | None:
        if not options:
            return None
        resolved = resolve_step_index_cold(options.get("sigmas"), options.get("sample_sigmas"))
        if resolved is None:
            return None
        self.step_index, self.total_steps, _ = resolved
        self.eval_seq += 1
        return self.step_index, self.total_steps


class H3ReblockReusePatcher:
    """Zero-weight spatiotemporal Landmark-Tree reuse patcher composing over Spark-H3."""

    def __init__(
        self,
        policy: SpatiotemporalReusePolicy,
        *,
        backend_modules_loader: Callable[[], list[Any]] | None = None,
    ) -> None:
        self.policy = policy
        self.cache = SpatiotemporalPermCache(policy)
        self.step_state = _StepTrackerState()
        self._backend_loader = backend_modules_loader or _find_spark_backend_modules

    @property
    def stats(self) -> ReblockReuseStats:
        return self.cache.stats

    def reset(self) -> None:
        self.cache.reset()
        self.step_state.reset()
        self.cache.stats.reset()

    @contextmanager
    def session_context(self, step_index: int, *, total_steps: int = 8):
        """Explicit context manager for standalone L2 snapshot replay bypassing unet_wrapper."""
        self.step_state.step_index = int(step_index)
        self.step_state.total_steps = int(total_steps)
        self.step_state.eval_seq += 1
        session = _ActiveReuseSession(
            cache=self.cache,
            step_index=self.step_state.step_index,
            eval_seq=self.step_state.eval_seq,
            total_steps=self.step_state.total_steps,
        )
        token = _ACTIVE_SESSION.set(session)
        try:
            yield self.cache.stats
        finally:
            _ACTIVE_SESSION.reset(token)
            self.cache.clear_intra_step()

    def patch(self, model: Any) -> Any:
        modules = self._backend_loader()
        if not modules:
            raise RuntimeError(
                "H3ReblockReusePatcher could not locate ComfyUI-Spark-H3's comfyui_backend module. "
                "Connect MiniMaxH3SparkAttentionSM120 before SpatiotemporalReblockReusePatch."
            )
        for mod in modules:
            _install_backend_reblock_hook(mod)

        patched = model.clone()
        patched.model_options[REBLOCK_REUSE_RUNTIME_KEY] = self.cache.stats
        prev_wrapper = patched.model_options.get("model_function_wrapper")

        def unet_wrapper(model_function, params):
            c = params.get("c") or {}
            options = c.get("transformer_options") or {}
            prev_step = self.step_state.step_index
            tracked = self.step_state.update_cold(options)
            if tracked is not None and tracked[0] == 0 and prev_step != 0:
                self.cache.reset()

            session = _ActiveReuseSession(
                cache=self.cache,
                step_index=self.step_state.step_index,
                eval_seq=self.step_state.eval_seq,
                total_steps=self.step_state.total_steps,
            )
            token = _ACTIVE_SESSION.set(session)
            try:
                if prev_wrapper is not None:
                    return prev_wrapper(model_function, params)
                return model_function(params["input"], params["timestep"], **c)
            finally:
                _ACTIVE_SESSION.reset(token)
                self.cache.clear_intra_step()

        patched.set_model_unet_function_wrapper(unet_wrapper)

        try:
            import comfy.patcher_extension as _pe

            patched.add_callback_with_key(
                _pe.CallbacksMP.ON_CLEANUP,
                "h3_spatiotemporal_reblock_reuse_cleanup",
                lambda _patcher: self.reset(),
            )
        except Exception:
            pass

        return patched


__all__ = [
    "H3ReblockReusePatcher",
    "REBLOCK_REUSE_RUNTIME_KEY",
]