# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""MiniMax H3 M2A canonical block-sparse patcher (Video-First Exact Sink + chunked QKV + spark_attn).

Isolates all MiniMax H3 / spark_h3_kitchen specifics inside ``adapters/`` while
keeping ``core/`` strictly model-agnostic and zero-sync on the hot path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

try:
    from ..core.block_sparse_policy import (
        CanonicalSparsePolicy,
        register_canonical_backend,
    )
    from ..core.contracts import (
        CanonicalBlockPlan,
        TelemetrySink,
        resolve_step_index_cold,
    )
    from .h3_layout import H3LayoutAdapter
except ImportError:  # standalone source-tree tests
    from core.block_sparse_policy import (
        CanonicalSparsePolicy,
        register_canonical_backend,
    )
    from core.contracts import (
        CanonicalBlockPlan,
        TelemetrySink,
        resolve_step_index_cold,
    )
    from adapters.h3_layout import H3LayoutAdapter

BLOCK_SPARSE_RUNTIME_KEY = "canonical_block_sparse_runtime"

def _force_comfy_rope() -> bool:
    """Diagnostic toggle: runs/.m2a_force_comfy_rope forces the comfy rms_rope fallback."""
    try:
        return (Path(__file__).resolve().parents[1] / "runs" / ".m2a_force_comfy_rope").exists()
    except Exception:
        return False


def _make_h3_rms_rope_fn(device: torch.device) -> Callable[..., None] | None:
    """Return a zero-copy fused RMSNorm + split-half RoPE callable for chunked QKV production."""
    # Prefer spark_h3_kitchen's direct-to-destination C++ kernel (writes straight into q/k slices).
    try:
        if _force_comfy_rope():
            raise ImportError("forced comfy rope")
        import comfy.model_management as _mm
        from spark_h3_kitchen.backends import cuda as _sk_cuda

        if hasattr(_sk_cuda, "_C") and hasattr(_sk_cuda._C, "rms_rope") and device.type == "cuda":
            wrap = _sk_cuda._wrap_for_dlpack

            def _spark_rms_rope(qc, kc, freqs, q_norm, k_norm, q_dst, k_dst):
                qw = _mm.cast_to(q_norm.weight, device=qc.device)
                kw = _mm.cast_to(k_norm.weight, device=kc.device)
                rot_dim = freqs.shape[-3] * 2
                stream = torch.cuda.current_stream(qc.device).cuda_stream
                _sk_cuda._C.rms_rope(
                    *(wrap(t) for t in (qc, kc, freqs, qw, kw, q_dst, k_dst)),
                    q_norm.eps,
                    stream,
                    True,
                    rot_dim,
                )

            return _spark_rms_rope
    except Exception:
        pass

    # Fallback: ComfyUI native comfy.quant_ops.ck.rms_rope_split_half_ (in-place on chunk buffer).
    try:
        import comfy.model_management as _mm
        import comfy.quant_ops as _qops

        if hasattr(_qops, "ck") and hasattr(_qops.ck, "rms_rope_split_half_"):

            def _comfy_rms_rope(qc, kc, freqs, q_norm, k_norm, q_dst, k_dst):
                qw = _mm.cast_to(q_norm.weight, device=qc.device)
                kw = _mm.cast_to(k_norm.weight, device=kc.device)
                rot_dim = freqs.shape[-3] * 2
                _qops.ck.rms_rope_split_half_(
                    qc, kc, freqs, qw, kw, epsilon=q_norm.eps, rot_dim=rot_dim
                )
                q_dst.copy_(qc)
                k_dst.copy_(kc)

            return _comfy_rms_rope
    except Exception:
        pass

    return None

@torch.no_grad()
def spark_canonical_kernel(
    q_bthd: torch.Tensor,
    k_bthd: torch.Tensor,
    v_bthd: torch.Tensor,
    *,
    plan: CanonicalBlockPlan,
    topk_ratio: float = 0.20,
    tau: float = 1.0,
    reweight: bool = True,
    tail_granularity: str = "query",
    anchor_dtype: str = "float32",
    direct_output: bool = True,
    query_permutation: torch.Tensor | None = None,
    key_permutation: torch.Tensor | None = None,
    query_inverse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool]:
    """Execute SM120 ``spark_attn`` on canonical Video-First contiguous BTHD tensors.

    Returns ``(output_bthd, output_already_native_order)``.
    """
    if q_bthd.dtype != torch.bfloat16 or q_bthd.shape[-1] != 128:
        raise RuntimeError(
            f"spark_attn requires BF16 BTHD with head_dim=128, got {q_bthd.dtype} {tuple(q_bthd.shape)}"
        )
    if not (q_bthd.is_contiguous() and k_bthd.is_contiguous() and v_bthd.is_contiguous()):
        raise RuntimeError("spark_attn requires contiguous BTHD Q/K/V")

    try:
        from spark_h3_kitchen.backends.cuda import spark_attn
    except (ImportError, OSError) as exc:
        raise RuntimeError("spark_h3_kitchen SM120 extension is not available") from exc

    kwargs = H3LayoutAdapter.spark_kwargs(plan, direct_output=direct_output)
    used_direct = kwargs["video_start"] != 0
    out = spark_attn(
        q_bthd,
        k_bthd,
        v_bthd,
        tail_granularity=tail_granularity,
        anchor_dtype=torch.bfloat16 if anchor_dtype == "bfloat16" else torch.float32,
        topk_ratio=float(topk_ratio),
        tau=float(tau),
        query_permutation=query_permutation,
        key_permutation=key_permutation,
        query_inverse=query_inverse,
        reweight=bool(reweight),
        **kwargs,
    )
    return out, used_direct

register_canonical_backend("canonical_bf16_sink_sparse", spark_canonical_kernel)

@dataclass
class _StepState:
    step_index: int = -1
    total_steps: int = 1
    last_sigma: float | None = None
    last_sigma_obj_id: int | None = None

    def reset(self) -> None:
        self.step_index = -1
        self.total_steps = 1
        self.last_sigma = None
        self.last_sigma_obj_id = None

    def update_cold(self, transformer_options: dict[str, Any] | None) -> tuple[int, int] | None:
        if not transformer_options:
            return None
        current = transformer_options.get("sigmas")
        schedule = transformer_options.get("sample_sigmas")
        resolved = resolve_step_index_cold(current, schedule)
        if resolved is None:
            return None
        step_idx, total_steps, sigma_val = resolved
        self.step_index = step_idx
        self.total_steps = total_steps
        self.last_sigma = sigma_val
        self.last_sigma_obj_id = id(current)
        return step_idx, total_steps

class H3BlockSparsePatcher:
    """Block-level M2A patcher avoiding 1.74 GB QKV double-copy and hot-path sync."""

    def __init__(
        self,
        policy: CanonicalSparsePolicy,
        *,
        producer_chunk: int = 16384,
        kernel_fn: Callable[..., tuple[torch.Tensor, bool]] | None = None,
        rms_rope_fn: Callable[..., None] | None = None,
    ) -> None:
        self.policy = policy
        self.layout_adapter = H3LayoutAdapter(
            sparse_scope="target-video",
            block_size=64,
            q_block_size=64,  # 64-block granularity matches spark_attn on ALL resolutions
            producer_chunk=producer_chunk,
        )
        self.kernel_fn = kernel_fn if kernel_fn is not None else spark_canonical_kernel
        self._explicit_rms_rope_fn = rms_rope_fn
        self.telemetry = TelemetrySink(quality_mode="canonical_sparse")
        self.step_state = _StepState()

    def reset(self) -> None:
        self.layout_adapter.reset()
        self.step_state.reset()
        self.telemetry.reset()

    def _run_block_sparse_attention(
        self,
        attn: Any,
        x: torch.Tensor,
        rope_freqs: torch.Tensor | None,
        plan: CanonicalBlockPlan,
        step_index: int,
    ) -> torch.Tensor:
        tokens = x.shape[0]
        inner = int(attn.heads) * int(attn.head_dim)
        rms_rope = (
            self._explicit_rms_rope_fn
            if self._explicit_rms_rope_fn is not None
            else _make_h3_rms_rope_fn(x.device)
        )
        q, k, v = self.layout_adapter.chunked_qkv_produce(
            attn, x, rope_freqs, plan, rms_rope_fn=rms_rope
        )
        topk = self.policy.topk_for_step(step_index)
        try:
            out, already_native = self.kernel_fn(
                q,
                k,
                v,
                plan=plan,
                topk_ratio=topk,
                tau=self.policy.tau,
                reweight=self.policy.reweight,
                tail_granularity=self.policy.tail_granularity,
                anchor_dtype=self.policy.anchor_dtype,
                direct_output=self.policy.direct_output,
            )
        finally:
            # Release 1.74 GB Q/K/V immediately before inverse scatter or out_proj.
            del q, k, v

        if not already_native:
            out = plan.from_canonical(out, seq_dim=1)
        return attn.out_proj(out.reshape(tokens, inner))

    def patch(self, model: Any) -> Any:
        diffusion_model = model.get_model_object("diffusion_model")
        blocks = getattr(diffusion_model, "blocks", None)
        if blocks is None:
            raise TypeError("Target model does not expose a transformer blocks list")

        patched = model.clone()
        patched.model_options[BLOCK_SPARSE_RUNTIME_KEY] = self.telemetry

        # 1. Step-entry wrapper (runs ONCE per denoising step, outside malloc_graph_begin).
        def unet_wrapper(model_function, params):
            c = params.get("c") or {}
            options = c.get("transformer_options") or {}
            prev_step = self.step_state.step_index
            tracked = self.step_state.update_cold(options)
            if tracked is not None and (tracked[0] == 0 and prev_step != 0):
                self.layout_adapter.reset()
            return model_function(params["input"], params["timestep"], **c)

        patched.set_model_unet_function_wrapper(unet_wrapper)

        # 2. Per-block replacement passing custom `attention` callback when sparse is active.
        for layer_idx, block in enumerate(blocks):
            def _make_block_patch(block=block, layer_idx=layer_idx):
                def block_patch(args, extra):
                    x = args["img"]
                    rope_freqs = args.get("rope_freqs")
                    options = args.get("transformer_options") or {}
                    self.telemetry.total += 1

                    # Fallback step resolution only if invoked outside unet_wrapper
                    if self.step_state.step_index < 0 and options.get("sigmas") is not None:
                        self.step_state.update_cold(options)

                    step_idx = self.step_state.step_index
                    total_steps = self.step_state.total_steps

                    plan = self.layout_adapter.canonical_plan(
                        options,
                        x.device,
                        use_morton_3d=self.policy.use_morton_3d,
                        align_to_q_block=False,
                    )
                    reason = self.policy.exact_reason(
                        tokens=int(x.shape[0]),
                        step_index=step_idx,
                        total_steps=total_steps,
                        block_index=layer_idx,
                        plan=plan,
                    )
                    if reason is not None:
                        self.telemetry.exact += 1
                        self.telemetry.last_reason = reason
                        return extra["original_block"](args)

                    def sparse_attn_callback(h, rope_freqs=None, transformer_options={}):
                        return self._run_block_sparse_attention(
                            block.attn, h, rope_freqs, plan, step_idx
                        )

                    try:
                        self.telemetry.approximate_calls += 1
                        result = extra["original_block"]({**args, "attention": sparse_attn_callback})
                        self.telemetry.approximate += 1
                        self.telemetry.last_reason = f"canonical_sparse:{self.policy.layout_mode}"
                        return result
                    except Exception:
                        self.telemetry.kernel_error += 1
                        if self.policy.strict:
                            raise
                        self.telemetry.fallback += 1
                        self.telemetry.exact += 1
                        self.telemetry.last_reason = "kernel_error_fallback"
                        return extra["original_block"](args)

                return block_patch

            patched.set_model_patch_replace(_make_block_patch(), "dit", "double_block", layer_idx)

        # 3. Release cached permutation buffers on model cleanup.
        try:
            import comfy.patcher_extension as _pe

            patched.add_callback_with_key(
                _pe.CallbacksMP.ON_CLEANUP,
                "h3_canonical_block_sparse_cleanup",
                lambda _patcher: self.reset(),
            )
        except Exception:
            pass

        return patched

__all__ = [
    "BLOCK_SPARSE_RUNTIME_KEY",
    "H3BlockSparsePatcher",
    "spark_canonical_kernel",
]
