# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Non-invasive runtime reuse for chunked sparse attention producers.

Two zero-weight-modification optimizations targeting chunked QKV producers:
1. Fix 1A (single-cast ``qkv_proj`` reuse): caches the result of ComfyUI's
   ``CastBiasWeightContext`` (dequantize + LoRA + requantize) across all
   ``PRODUCER_CHUNK`` slices within a single block attention call.
2. Fix 1B (cross-resolution ``(kmean, vscale)`` reuse): seeds a new sequence-
   length key in ``SparseAttnPatch.pooled`` from an existing entry for the
   same block and conditioning branch so progressive high-res steps skip the
   second bootstrap pass.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import types
from typing import Any

import torch

try:
    from ..core.contracts import pause_malloc_graph
except ImportError:
    from core.contracts import pause_malloc_graph

CHUNKED_QKV_REUSE_RUNTIME_KEY = "chunked_qkv_reuse_runtime"


@dataclass
class ChunkedQKVReuseStats:
    """Runtime statistics for chunked QKV cast and cross-resolution stats reuse."""

    blocks_patched: int = 0
    sessions_opened: int = 0
    cast_misses: int = 0
    cast_hits: int = 0
    cross_res_hits: int = 0
    cross_res_misses: int = 0
    passthrough_calls: int = 0

    def reset(self) -> None:
        self.sessions_opened = 0
        self.cast_misses = 0
        self.cast_hits = 0
        self.cross_res_hits = 0
        self.cross_res_misses = 0
        self.passthrough_calls = 0

    def format_summary(self) -> str:
        return (
            f"blocks={self.blocks_patched} sessions={self.sessions_opened} "
            f"cast_misses={self.cast_misses} cast_hits={self.cast_hits} "
            f"cross_res_hits={self.cross_res_hits} cross_res_misses={self.cross_res_misses} "
            f"passthrough={self.passthrough_calls}"
        )


def _get_cast_helpers() -> tuple[Any, Any]:
    """Lazily import ComfyUI's CastBiasWeightContext and QuantizedTensor."""
    try:
        from comfy.ops import CastBiasWeightContext
    except ImportError:
        return None, None
    try:
        from comfy.quant_ops import QuantizedTensor
    except ImportError:
        QuantizedTensor = None
    return CastBiasWeightContext, QuantizedTensor


class _CastReuseSession:
    """Holds cached (weight, bias) pairs and open CastBiasWeightContext guards."""

    def __init__(self, stats: ChunkedQKVReuseStats, allow_unprefetched: bool) -> None:
        self.stats = stats
        self.allow_unprefetched = bool(allow_unprefetched)
        self.entries: dict[tuple[Any, ...], tuple[Any, Any]] = {}
        self.open_contexts: list[Any] = []

    def close(self) -> None:
        self.entries.clear()
        first_error: BaseException | None = None
        for ctx in reversed(self.open_contexts):
            try:
                ctx.__exit__(None, None, None)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        self.open_contexts.clear()
        if first_error is not None:
            raise first_error


@dataclass
class _SolStatsSession:
    stats: ChunkedQKVReuseStats
    enabled: bool = True


def _cast_forward_wrapper(module: Any, *args: Any, **kwargs: Any) -> Any:
    session: _CastReuseSession | None = getattr(module, "_relay_qkv_cast_session", None)
    if session is None:
        return module._relay_qkv_orig_cast_forward(*args, **kwargs)

    if not args or not torch.is_tensor(args[0]):
        session.stats.passthrough_calls += 1
        return module._relay_qkv_orig_cast_forward(*args, **kwargs)

    if not session.allow_unprefetched and not hasattr(module, "_prefetch"):
        session.stats.passthrough_calls += 1
        return module._relay_qkv_orig_cast_forward(*args, **kwargs)

    x = args[0]
    is_mixed_precision = hasattr(module, "_forward") and hasattr(module, "_full_precision_mm")
    if is_mixed_precision:
        compute_dtype = args[1] if len(args) > 1 else kwargs.get("compute_dtype", None)
        want_requant = bool(args[2] if len(args) > 2 else kwargs.get("want_requant", False))
        weight_only_quant = bool(args[3] if len(args) > 3 else kwargs.get("weight_only_quant", False))
        cache_key: tuple[Any, ...] = (
            "mp",
            compute_dtype,
            want_requant,
            weight_only_quant,
            x.device,
            x.dtype,
        )
        cached = session.entries.get(cache_key)
        if cached is not None:
            session.stats.cast_hits += 1
            return module._forward(x, cached[0], cached[1])

        cast_ctx_cls, quant_tensor_cls = _get_cast_helpers()
        if cast_ctx_cls is None:
            session.stats.passthrough_calls += 1
            return module._relay_qkv_orig_cast_forward(*args, **kwargs)

        if not weight_only_quant:
            ctx = cast_ctx_cls(
                module,
                x,
                offloadable=True,
                compute_dtype=compute_dtype,
                want_requant=want_requant,
            )
            weight, bias = ctx.__enter__()
            session.open_contexts.append(ctx)
            if (
                module._full_precision_mm
                and quant_tensor_cls is not None
                and isinstance(weight, quant_tensor_cls)
            ):
                weight = weight.dequantize()
        else:
            ctx = cast_ctx_cls(
                module,
                input=None,
                dtype=module.weight.dtype,
                device=x.device,
                bias_dtype=x.dtype,
                offloadable=True,
                compute_dtype=compute_dtype,
                want_requant=True,
            )
            weight, bias = ctx.__enter__()
            session.open_contexts.append(ctx)
            weight = weight.to(dtype=x.dtype)

        session.entries[cache_key] = (weight, bias)
        session.stats.cast_misses += 1
        return module._forward(x, weight, bias)

    cache_key = ("plain", x.device, x.dtype)
    cached = session.entries.get(cache_key)
    if cached is not None:
        session.stats.cast_hits += 1
        return torch.nn.functional.linear(x, cached[0], cached[1])

    cast_ctx_cls, _ = _get_cast_helpers()
    if cast_ctx_cls is None:
        session.stats.passthrough_calls += 1
        return module._relay_qkv_orig_cast_forward(*args, **kwargs)

    ctx = cast_ctx_cls(module, x, offloadable=True)
    weight, bias = ctx.__enter__()
    session.open_contexts.append(ctx)
    session.entries[cache_key] = (weight, bias)
    session.stats.cast_misses += 1
    return torch.nn.functional.linear(x, weight, bias)


def install_qkv_cast_wrapper(module: Any) -> bool:
    """Idempotently wrap ``module.forward_comfy_cast_weights`` for session reuse."""
    if module is None or not callable(getattr(module, "forward_comfy_cast_weights", None)):
        return False
    if getattr(module, "_relay_qkv_cast_wrapped", False):
        return True
    module._relay_qkv_cast_wrapped = True
    module._relay_qkv_orig_cast_forward = module.forward_comfy_cast_weights
    module._relay_qkv_cast_session = None
    module.forward_comfy_cast_weights = types.MethodType(_cast_forward_wrapper, module)
    return True


@contextmanager
def qkv_cast_reuse_session(
    module: Any,
    stats: ChunkedQKVReuseStats,
    *,
    enabled: bool = True,
    allow_unprefetched: bool = True,
):
    """Activate single-cast ``qkv_proj`` reuse across chunk slices for one call."""
    if not enabled or module is None or not install_qkv_cast_wrapper(module):
        yield
        return

    prev = getattr(module, "_relay_qkv_cast_session", None)
    session = _CastReuseSession(stats, allow_unprefetched=allow_unprefetched)
    module._relay_qkv_cast_session = session
    try:
        yield
    finally:
        module._relay_qkv_cast_session = prev
        session.close()


def _find_cross_res_entry(
    pooled: dict[Any, Any],
    key: Any,
    heads: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not isinstance(key, tuple) or len(key) < 3:
        return None
    for prev_key, prev_val in reversed(list(pooled.items())):
        if (
            not isinstance(prev_key, tuple)
            or len(prev_key) != len(key)
            or prev_key[:-2] != key[:-2]
            or prev_key[-1] != key[-1]
        ):
            continue
        if not isinstance(prev_val, tuple) or len(prev_val) != 2:
            continue
        kmean, vscale = prev_val
        if not torch.is_tensor(kmean) or not torch.is_tensor(vscale):
            continue
        if (
            kmean.ndim != 2
            or kmean.shape[0] != heads
            or kmean.device != device
            or vscale.shape != kmean.shape
            or vscale.device != device
        ):
            continue
        return kmean, vscale
    return None


def _sol_stats_wrapper(
    sparse_patch: Any,
    key: Any,
    chunks: Any,
    n: int,
    heads: int,
    freqs: torch.Tensor,
    qk_norm_weights: Any,
    **kwargs: Any,
) -> Any:
    session: _SolStatsSession | None = getattr(sparse_patch, "_relay_sol_stats_session", None)
    if session is not None and session.enabled and key not in sparse_patch.pooled:
        prev_val = _find_cross_res_entry(sparse_patch.pooled, key, heads, freqs.device)
        if prev_val is not None:
            with pause_malloc_graph():
                sparse_patch.pooled[key] = (
                    prev_val[0].detach().clone(),
                    prev_val[1].detach().clone(),
                )
            session.stats.cross_res_hits += 1
        else:
            session.stats.cross_res_misses += 1
    return sparse_patch._relay_orig_sol_attn_chunked(
        key, chunks, n, heads, freqs, qk_norm_weights, **kwargs
    )


def install_sol_stats_wrapper(sparse_patch: Any) -> bool:
    """Idempotently wrap ``sparse_patch.sol_attn_chunked`` for cross-res stats reuse."""
    if (
        sparse_patch is None
        or not isinstance(getattr(sparse_patch, "pooled", None), dict)
        or not callable(getattr(sparse_patch, "sol_attn_chunked", None))
    ):
        return False
    if getattr(sparse_patch, "_relay_sol_stats_wrapped", False):
        return True
    sparse_patch._relay_sol_stats_wrapped = True
    sparse_patch._relay_orig_sol_attn_chunked = sparse_patch.sol_attn_chunked
    sparse_patch._relay_sol_stats_session = None
    sparse_patch.sol_attn_chunked = types.MethodType(_sol_stats_wrapper, sparse_patch)
    return True


@contextmanager
def sol_stats_reuse_session(
    sparse_patch: Any,
    stats: ChunkedQKVReuseStats,
    *,
    enabled: bool = True,
):
    """Activate cross-resolution ``(kmean, vscale)`` seeding for one call."""
    if not enabled or sparse_patch is None or not install_sol_stats_wrapper(sparse_patch):
        yield
        return

    prev = getattr(sparse_patch, "_relay_sol_stats_session", None)
    sparse_patch._relay_sol_stats_session = _SolStatsSession(stats=stats, enabled=True)
    try:
        yield
    finally:
        sparse_patch._relay_sol_stats_session = prev


def _is_sparse_patch(obj: Any) -> bool:
    return isinstance(getattr(obj, "pooled", None), dict) and callable(
        getattr(obj, "sol_attn_chunked", None)
    )


def _extract_sparse_patch(fn: Any, _seen: set[int] | None = None, _depth: int = 0) -> Any:
    if fn is None or _depth > 2:
        return None
    if _seen is None:
        _seen = set()
    obj_id = id(fn)
    if obj_id in _seen:
        return None
    _seen.add(obj_id)

    if _is_sparse_patch(fn):
        return fn

    closure = getattr(fn, "__closure__", None)
    if not closure:
        return None
    for cell in closure:
        try:
            val = cell.cell_contents
        except ValueError:
            continue
        if _is_sparse_patch(val):
            return val
        if callable(val):
            found = _extract_sparse_patch(val, _seen, _depth + 1)
            if found is not None:
                return found
    return None


def _get_model_blocks(model: Any) -> list[Any] | None:
    try:
        diffusion_model = model.get_model_object("diffusion_model")
    except Exception:
        return None
    if diffusion_model is None:
        return None
    for attr in ("blocks", "transformer_blocks", "layers"):
        value = getattr(diffusion_model, attr, None)
        if value is not None:
            try:
                return list(value)
            except TypeError:
                continue
    return None


class ChunkedQKVReusePatcher:
    """Wraps upstream BlockSparseAttention patches to reuse QKV casts and Sol stats."""

    def __init__(
        self,
        *,
        reuse_qkv_cast: bool = True,
        reuse_cross_res_stats: bool = True,
        log_diagnostics: bool = True,
    ) -> None:
        self.reuse_qkv_cast = bool(reuse_qkv_cast)
        self.reuse_cross_res_stats = bool(reuse_cross_res_stats)
        self.log_diagnostics = bool(log_diagnostics)
        self.stats = ChunkedQKVReuseStats()
        self._logged_this_run = False

    def _begin_run(self) -> None:
        self.stats.reset()
        self._logged_this_run = False

    def _finish_run(self, *, reset_after: bool = False) -> None:
        if self.log_diagnostics and not self._logged_this_run:
            if self.stats.sessions_opened > 0 or self.stats.cross_res_hits > 0:
                self._logged_this_run = True
                print(f"[ChunkedQKVReuse] done | {self.stats.format_summary()}", flush=True)
        if reset_after:
            self.stats.reset()

    def patch(self, model: Any) -> Any:
        patched = model.clone()
        patched.model_options[CHUNKED_QKV_REUSE_RUNTIME_KEY] = self.stats

        t_opts = dict(patched.model_options.get("transformer_options") or {})
        patches_replace = dict(t_opts.get("patches_replace") or {})
        dit_replaces = dict(patches_replace.get("dit") or {})
        blocks = _get_model_blocks(patched)

        sparse_patch = None
        for fn in dit_replaces.values():
            sparse_patch = _extract_sparse_patch(fn)
            if sparse_patch is not None:
                break
        if sparse_patch is None:
            sparse_patch = _extract_sparse_patch(t_opts.get("chunked_attention_override"))
        if sparse_patch is None:
            sparse_patch = _extract_sparse_patch(t_opts.get("optimized_attention_override"))

        blocks_patched = 0
        stats = self.stats
        reuse_qkv_cast = self.reuse_qkv_cast
        reuse_cross_res_stats = self.reuse_cross_res_stats

        for key, orig_block_patch in list(dit_replaces.items()):
            if not (isinstance(key, tuple) and len(key) == 2 and key[0] == "double_block"):
                continue
            idx = key[1]
            if not isinstance(idx, int) or blocks is None or not (0 <= idx < len(blocks)):
                continue

            block = blocks[idx]
            attn_mod = getattr(block, "attn", None)
            qkv_mod = getattr(attn_mod, "qkv_proj", None) if attn_mod is not None else None
            local_sparse = _extract_sparse_patch(orig_block_patch) or sparse_patch

            def _make_block_wrapper(orig_patch_fn, qkv_module, sp_patch):
                def wrapped_block_patch(args, extra):
                    orig_block_fn = extra["original_block"]

                    def wrapped_original_block(inner_args):
                        inner_attn = inner_args.get("attention")
                        if inner_attn is None:
                            return orig_block_fn(inner_args)

                        def wrapped_attention(h, rope_freqs=None, transformer_options=None, **attn_kwargs):
                            if transformer_options is None:
                                transformer_options = {}
                            stats.sessions_opened += 1
                            allow_unprefetched = not bool(getattr(sp_patch, "vsa", False))
                            with qkv_cast_reuse_session(
                                qkv_module,
                                stats,
                                enabled=reuse_qkv_cast,
                                allow_unprefetched=allow_unprefetched,
                            ):
                                with sol_stats_reuse_session(
                                    sp_patch,
                                    stats,
                                    enabled=reuse_cross_res_stats,
                                ):
                                    return inner_attn(
                                        h,
                                        rope_freqs=rope_freqs,
                                        transformer_options=transformer_options,
                                        **attn_kwargs,
                                    )

                        return orig_block_fn({**inner_args, "attention": wrapped_attention})

                    return orig_patch_fn(args, {**extra, "original_block": wrapped_original_block})

                return wrapped_block_patch

            if hasattr(patched, "set_model_patch_replace"):
                patched.set_model_patch_replace(
                    _make_block_wrapper(orig_block_patch, qkv_mod, local_sparse),
                    "dit",
                    "double_block",
                    idx,
                )
                blocks_patched += 1

        chunked_wrapped = False
        orig_chunked = t_opts.get("chunked_attention_override")
        if (
            blocks_patched == 0
            and callable(orig_chunked)
            and sparse_patch is not None
            and reuse_cross_res_stats
        ):
            def wrapped_chunked_override(*args, **kwargs):
                stats.sessions_opened += 1
                with sol_stats_reuse_session(sparse_patch, stats, enabled=True):
                    return orig_chunked(*args, **kwargs)

            t_opts["chunked_attention_override"] = wrapped_chunked_override
            patched.model_options["transformer_options"] = t_opts
            chunked_wrapped = True

        self.stats.blocks_patched = blocks_patched
        if blocks_patched == 0 and not chunked_wrapped and self.log_diagnostics:
            print(
                "[ChunkedQKVReuse] no upstream BlockSparseAttention patches found "
                "— place this node AFTER BlockSparseAttention",
                flush=True,
            )

        if hasattr(patched, "add_wrapper_with_key"):
            try:
                from comfy.patcher_extension import CallbacksMP, WrappersMP

                def outer_sample_wrapper(executor, *args, **kwargs):
                    self._begin_run()
                    try:
                        return executor(*args, **kwargs)
                    finally:
                        self._finish_run(reset_after=False)

                patched.add_wrapper_with_key(
                    WrappersMP.OUTER_SAMPLE,
                    "relay_chunked_qkv_reuse_outer",
                    outer_sample_wrapper,
                )
                if hasattr(patched, "add_callback_with_key"):
                    patched.add_callback_with_key(
                        CallbacksMP.ON_CLEANUP,
                        "relay_chunked_qkv_reuse_cleanup",
                        lambda _patcher: self._finish_run(reset_after=True),
                    )
            except ImportError:
                pass

        return patched


__all__ = [
    "CHUNKED_QKV_REUSE_RUNTIME_KEY",
    "ChunkedQKVReusePatcher",
    "ChunkedQKVReuseStats",
    "install_qkv_cast_wrapper",
    "install_sol_stats_wrapper",
    "qkv_cast_reuse_session",
    "sol_stats_reuse_session",
]
