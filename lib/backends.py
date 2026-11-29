# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""ComfyUI backend adapters used by collaborative attention."""

from __future__ import annotations

import functools
import math

import torch
from einops import rearrange

from comfy.ldm.modules import attention as comfy_attention

try:
    from .core.contracts import pause_malloc_graph
except ImportError:  # standalone source-tree tests
    from core.contracts import pause_malloc_graph

try:
    import comfy_kitchen
except Exception:  # optional dependency
    comfy_kitchen = None

try:
    from comfy_extras.nodes_tomesd import bipartite_soft_matching_random2d
except Exception:  # optional dependency
    bipartite_soft_matching_random2d = None

try:
    from spas_sage_attn import block_sparse_sage2_attn_cuda, spas_sage2_attn_meansim_topk_cuda
except Exception:  # optional dependency
    block_sparse_sage2_attn_cuda = None
    spas_sage2_attn_meansim_topk_cuda = None


def get_exact_backend(name: str):
    aliases = {
        "sdpa": "pytorch",
        "pytorch": "pytorch",
        "kitchen": "comfy_kitchen_int8",
        "comfy_kitchen_int8": "comfy_kitchen_int8",
        "sage": "sage",
        "sage3": "sage3",
        "flash": "flash",
        "flash4": "flash4",
        "xformers": "xformers",
    }
    function = comfy_attention.get_attention_function(aliases.get(name, name), None)
    if function is None:
        raise RuntimeError(f"Exact attention backend {name!r} is not registered")
    return function


class BackendIneligibleError(RuntimeError):
    """The current tensor contract is valid but unsupported by this backend."""


_WINDOW_BLOCK_MASK_CACHE = {}


def _window_block_mask(seq_len: int, window_size: int, batch: int, heads: int, device):
    key = (seq_len, window_size, batch, heads, device)
    cached = _WINDOW_BLOCK_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    with pause_malloc_graph():
        q_blocks = (seq_len + 127) // 128
        k_blocks = (seq_len + 63) // 64
        q_index = torch.arange(q_blocks, device=device).unsqueeze(1)
        k_index = torch.arange(k_blocks, device=device).unsqueeze(0)
        q_start, q_end = q_index * 128, (q_index + 1) * 128
        k_start, k_end = k_index * 64, (k_index + 1) * 64
        allowed = (k_end > q_start - window_size) & (k_start < q_end + window_size)
        mask = allowed.to(torch.int8).unsqueeze(0).unsqueeze(0)
        mask = mask.expand(batch, heads, -1, -1).contiguous()
    _WINDOW_BLOCK_MASK_CACHE[key] = mask
    return mask


def attention_tome(
    q,
    k,
    v,
    heads,
    mask=None,
    attn_precision=None,
    skip_reshape=False,
    skip_output_reshape=False,
    token_ratio=0.3,
    **kwargs,
):
    """Merge self-attention tokens with ComfyUI's mature ToMe matcher."""
    if mask is not None:
        raise ValueError("ToMe adapter does not accept an attention mask")
    if bipartite_soft_matching_random2d is None:
        raise BackendIneligibleError("ComfyUI ToMe matcher is not available")
    token_ratio = float(token_ratio)
    if not 0.0 <= token_ratio <= 1.0:
        raise ValueError(f"token_ratio must lie in [0, 1], got {token_ratio}")
    transformer_options = kwargs.get("transformer_options") or {}
    original_shape = transformer_options.get("original_shape")
    if original_shape is not None and len(original_shape) != 4:
        raise ValueError(f"original_shape must be BCHW, got {tuple(original_shape)}")
    if skip_reshape:
        if q.ndim != 4:
            raise ValueError(f"skip_reshape=True expects 4D q, got {tuple(q.shape)}")
        batch, _, tokens, dim_head = q.shape
        q_bsd = q.permute(0, 2, 1, 3).reshape(batch, tokens, heads * dim_head)
        k_bsd = k.permute(0, 2, 1, 3).reshape(batch, tokens, heads * dim_head)
        v_bsd = v.permute(0, 2, 1, 3).reshape(batch, tokens, heads * dim_head)
    else:
        if q.ndim != 3:
            raise ValueError(f"skip_reshape=False expects 3D q, got {tuple(q.shape)}")
        q_bsd, k_bsd, v_bsd = q, k, v
        tokens = q.shape[1]
    if q_bsd.shape != k_bsd.shape or q_bsd.shape != v_bsd.shape:
        raise ValueError("ToMe currently requires equal Q/K/V shapes")
    if original_shape is None:
        if tokens < 2 or tokens % 2:
            raise BackendIneligibleError("ToMe fallback grid requires an even token count >= 2")
        width, height = tokens // 2, 2
    else:
        _, _, original_h, original_w = map(int, original_shape)
        original_tokens = original_h * original_w
        downsample = int(math.ceil(math.sqrt(original_tokens / max(tokens, 1))))
        if downsample > 1:
            raise ValueError("ToMe token merging is unavailable at this downsample ratio")
        width = int(math.ceil(original_w / downsample))
        height = int(math.ceil(original_h / downsample))
        if width * height != tokens:
            raise ValueError(
                "ToMe requires a rectangular token grid matching original_shape: "
                f"grid={width}x{height}, tokens={tokens}"
            )
    merge, unmerge = bipartite_soft_matching_random2d(
        q_bsd,
        width,
        height,
        2,
        2,
        int(tokens * token_ratio),
        no_rand=True,
    )
    merged_q, merged_k, merged_v = merge(q_bsd), merge(k_bsd), merge(v_bsd)
    merged_out = comfy_attention.attention_pytorch(
        merged_q,
        merged_k,
        merged_v,
        heads,
        mask=None,
        attn_precision=attn_precision,
        skip_reshape=False,
        skip_output_reshape=False,
        **kwargs,
    )
    out = unmerge(merged_out)
    if skip_reshape and skip_output_reshape:
        return out.reshape(q.shape[0], heads, tokens, dim_head).permute(0, 1, 2, 3).contiguous()
    return out


def attention_sol(
    q,
    k,
    v,
    heads,
    mask=None,
    attn_precision=None,
    skip_reshape=False,
    skip_output_reshape=False,
    tau=1.0,
    topk_ratio=0.0,
    extra_tokens=256,
    **kwargs,
):
    """Adapter for comfy-kitchen's maintained training-free Sol-Attn kernel."""
    if mask is not None:
        raise ValueError("Sol-Attn adapter does not accept an attention mask")
    if comfy_kitchen is None or not comfy_kitchen.sol_attn_is_available():
        raise BackendIneligibleError("comfy-kitchen Sol-Attn is not available on this device")
    if not q.is_cuda:
        raise BackendIneligibleError("Sol-Attn requires CUDA")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Sol-Attn requires fp16/bf16, got {q.dtype}")
    if skip_reshape:
        if q.ndim != 4:
            raise ValueError(f"skip_reshape=True expects 4D q, got {tuple(q.shape)}")
        q_bthd = q.permute(0, 2, 1, 3).contiguous()
        k_bthd = k.permute(0, 2, 1, 3).contiguous()
        v_bthd = v.permute(0, 2, 1, 3).contiguous()
    else:
        if q.ndim != 3:
            raise ValueError(f"skip_reshape=False expects 3D q, got {tuple(q.shape)}")
        q_bthd = rearrange(q, "b s (h d) -> b s h d", h=heads).contiguous()
        k_bthd = rearrange(k, "b s (h d) -> b s h d", h=heads).contiguous()
        v_bthd = rearrange(v, "b s (h d) -> b s h d", h=heads).contiguous()
    if q_bthd.shape[-1] != 128:
        raise ValueError(f"Sol-Attn requires head_dim 128, got {q_bthd.shape[-1]}")
    if q_bthd.shape != k_bthd.shape or q_bthd.shape != v_bthd.shape:
        raise ValueError("Sol-Attn currently requires equal Q/K/V shapes")
    extra_tokens = int(extra_tokens)
    if extra_tokens not in (0, 64, 128, 192, 256):
        raise ValueError("Sol-Attn extra_tokens must be 0 or a multiple of 64 up to 256")
    out = comfy_kitchen.sol_attn(
        q_bthd,
        k_bthd,
        v_bthd,
        tau=float(tau),
        topk_ratio=float(topk_ratio),
        tail=True,
        token_aug=extra_tokens,
    )
    if not isinstance(out, torch.Tensor) or out.shape != q_bthd.shape:
        raise RuntimeError(
            f"Sol-Attn returned an unexpected result: expected {tuple(q_bthd.shape)}, "
            f"got {getattr(out, 'shape', type(out))}"
        )
    if skip_output_reshape:
        if skip_reshape:
            return out.permute(0, 2, 1, 3).contiguous()
        return rearrange(out, "b s h d -> b h s d").contiguous()
    return rearrange(out, "b s h d -> b s (h d)").contiguous()


def attention_window_sparse(
    q,
    k,
    v,
    heads,
    mask=None,
    attn_precision=None,
    skip_reshape=False,
    skip_output_reshape=False,
    window_size=128,
    **kwargs,
):
    """Local-window attention using the maintained block-sparse SageAttention kernel."""
    if mask is not None:
        raise ValueError("Window-sparse backend generates its own mask")
    if kwargs.get("causal", False):
        raise ValueError("Window-sparse backend currently supports symmetric windows only")
    if block_sparse_sage2_attn_cuda is None:
        raise BackendIneligibleError("spas_sage_attn block-sparse kernel is not installed")
    if not q.is_cuda:
        raise BackendIneligibleError("Window-sparse backend requires CUDA")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Window-sparse backend requires fp16/bf16, got {q.dtype}")
    window_size = int(window_size)
    if window_size < -1:
        raise ValueError(f"window_size must be >= -1 (auto), got {window_size}")
    if skip_reshape:
        if q.ndim != 4:
            raise ValueError(f"skip_reshape=True expects 4D q, got {tuple(q.shape)}")
        q_hnd, k_hnd, v_hnd = q, k, v
    else:
        if q.ndim != 3:
            raise ValueError(f"skip_reshape=False expects 3D q, got {tuple(q.shape)}")
        q_hnd = rearrange(q, "b s (h d) -> b h s d", h=heads).contiguous()
        k_hnd = rearrange(k, "b s (h d) -> b h s d", h=heads).contiguous()
        v_hnd = rearrange(v, "b s (h d) -> b h s d", h=heads).contiguous()
    if q_hnd.shape[-1] not in (64, 128):
        raise ValueError(f"Window-sparse backend supports head_dim 64/128, got {q_hnd.shape[-1]}")
    if q_hnd.shape[-2] < 128:
        raise ValueError("Window-sparse backend requires seq_len >= 128")
    if q_hnd.shape != k_hnd.shape or q_hnd.shape != v_hnd.shape:
        raise ValueError("Window-sparse backend currently requires equal Q/K/V shapes")
    batch, _, seq_len, _ = q_hnd.shape
    if window_size < 0:
        # auto: local window ~ 1/4 of sequence, snapped to 64, clamped [128, seq_len]
        auto = ((seq_len // 4) // 64) * 64
        window_size = max(128, min(seq_len, auto if auto > 0 else 128))
    block_mask = _window_block_mask(seq_len, window_size, batch, heads, q.device)
    out = block_sparse_sage2_attn_cuda(
        q_hnd,
        k_hnd,
        v_hnd,
        mask_id=block_mask,
        dropout_p=0.0,
        scale=None,
        smooth_k=True,
        pvthreshd=1_000_000.0,
        attention_sink=False,
        tensor_layout="HND",
        output_dtype=q.dtype,
        return_sparsity=False,
    )
    if isinstance(out, tuple):
        out = out[0]
    if not isinstance(out, torch.Tensor) or out.shape != q_hnd.shape:
        raise RuntimeError(
            f"block_sparse_sage2_attn_cuda returned an unexpected result: expected {tuple(q_hnd.shape)}, "
            f"got {getattr(out, 'shape', type(out))}"
        )
    out = out.to(v.dtype)
    if skip_output_reshape:
        return out
    return rearrange(out, "b h s d -> b s (h d)")


def get_approximate_backend(name: str, *, topk=0.5, window_size=128, tau=1.0, token_ratio=0.3, extra_tokens=256):
    if name == "tome":
        return functools.partial(attention_tome, token_ratio=float(token_ratio))
    if name in ("window_sparse", "sparge_window"):
        return functools.partial(attention_window_sparse, window_size=int(window_size))
    if name == "sparge":
        return functools.partial(attention_sparge, topk=float(topk))
    if name == "sol":
        return functools.partial(
            attention_sol,
            tau=float(tau),
            topk_ratio=float(topk),
            extra_tokens=int(extra_tokens),
        )
    raise RuntimeError(f"Approximate attention backend {name!r} is not registered")


def attention_sparge(
    q,
    k,
    v,
    heads,
    mask=None,
    attn_precision=None,
    skip_reshape=False,
    skip_output_reshape=False,
    topk=0.5,
    **kwargs,
):
    if mask is not None:
        raise ValueError("SpargeAttn adapter does not accept an attention mask")
    if spas_sage2_attn_meansim_topk_cuda is None:
        raise BackendIneligibleError("spas_sage_attn is not installed")
    if not q.is_cuda:
        raise BackendIneligibleError("SpargeAttn requires CUDA")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"SpargeAttn requires fp16/bf16, got {q.dtype}")
    if skip_reshape:
        if q.ndim != 4:
            raise ValueError(f"skip_reshape=True expects 4D q, got {tuple(q.shape)}")
        q_hnd, k_hnd, v_hnd = q, k, v
        dim_head = q.shape[-1]
    else:
        if q.ndim != 3:
            raise ValueError(f"skip_reshape=False expects 3D q, got {tuple(q.shape)}")
        b, _, width = q.shape
        dim_head = width // heads
        q_hnd = rearrange(q, "b s (h d) -> b h s d", h=heads).contiguous()
        k_hnd = rearrange(k, "b s (h d) -> b h s d", h=heads).contiguous()
        v_hnd = rearrange(v, "b s (h d) -> b h s d", h=heads).contiguous()
    if dim_head not in (64, 128):
        raise ValueError(f"SpargeAttn adapter supports head_dim 64/128, got {dim_head}")
    if q_hnd.shape[-2] < 128:
        raise ValueError("SpargeAttn requires seq_len >= 128")
    if q_hnd.shape != k_hnd.shape or q_hnd.shape != v_hnd.shape:
        raise ValueError("SpargeAttn adapter currently requires equal Q/K/V shapes")

    out = spas_sage2_attn_meansim_topk_cuda(
        q_hnd,
        k_hnd,
        v_hnd,
        is_causal=bool(kwargs.get("causal", False)),
        scale=None,
        topk=float(topk),
        smooth_k=True,
        pvthreshd=1_000_000.0,
        attention_sink=False,
        tensor_layout="HND",
        output_dtype=q.dtype,
        return_sparsity=False,
    )
    if isinstance(out, tuple):
        out = out[0]
    if not isinstance(out, torch.Tensor) or out.shape != q_hnd.shape:
        raise RuntimeError(
            f"spas_sage_attn returned an unexpected result: expected {tuple(q_hnd.shape)}, "
            f"got {getattr(out, 'shape', type(out))}"
        )
    out = out.to(v.dtype)
    if skip_output_reshape:
        return out
    return rearrange(out, "b h s d -> b s (h d)")


def _unwrap_container(x):
    take = getattr(x, "take", None)
    return take() if callable(take) else x


def _attention_sparge_container(q, k, v, heads, **kwargs):
    return attention_sparge(_unwrap_container(q), _unwrap_container(k), _unwrap_container(v), heads, **kwargs)


def _attention_tome_container(q, k, v, heads, **kwargs):
    return attention_tome(_unwrap_container(q), _unwrap_container(k), _unwrap_container(v), heads, **kwargs)


def _attention_sol_container(q, k, v, heads, **kwargs):
    return attention_sol(_unwrap_container(q), _unwrap_container(k), _unwrap_container(v), heads, **kwargs)


def _attention_window_sparse_container(q, k, v, heads, **kwargs):
    return attention_window_sparse(_unwrap_container(q), _unwrap_container(k), _unwrap_container(v), heads, **kwargs)


attention_sparge.container_function = _attention_sparge_container
attention_tome.container_function = _attention_tome_container
attention_sol.container_function = _attention_sol_container
attention_window_sparse.container_function = _attention_window_sparse_container


__all__ = [
    "BackendIneligibleError",
    "attention_sparge",
    "attention_sol",
    "attention_tome",
    "attention_window_sparse",
    "get_approximate_backend",
    "get_exact_backend",
]
