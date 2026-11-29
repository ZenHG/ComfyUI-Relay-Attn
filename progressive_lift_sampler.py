# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Unified 4D/5D PDD-safe Progressive-Resolution Sampler & Resolution-Gated Stage-2 Backend Patch.

Guarantees:
    1. PDD-safe & 0 extra NFE: runs native ``sigmas[:k+1]`` untouched, captures exact
       ``x0_low`` from step ``k-1`` via ComfyUI's callback, converts via ``process_latent_out``.
    2. Exact model-native re-noising: passes ``x0_lifted_vae`` into Stage-2 ``guider.sample``
       on ``sigmas[k:]`` so ``process_latent_in + noise_scaling(sigmas[k])`` stays 100% on-manifold.
    3. Composes orthogonally with ``PostCFGCachePatch`` (MOSS <30s) and
       ``ResolutionGatedAttentionPatch`` (High-Res H3-Image 2K-4K).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F

try:
    from .core.progressive_lift import (
        ProgressiveLiftConfig,
        artifact_aware_lift,
        snap_latent_spatial,
        spatial_resize_latent,
    )
except ImportError:
    from core.progressive_lift import (
        ProgressiveLiftConfig,
        artifact_aware_lift,
        snap_latent_spatial,
        spatial_resize_latent,
    )

RESOLUTION_GATE_RUNTIME_KEY = "resolution_gate_runtime"

def _model_process_latent_out(guider: Any, latent: torch.Tensor) -> torch.Tensor:
    mp = getattr(guider, "model_patcher", None)
    inner = getattr(mp, "model", None) if mp is not None else None
    fn = getattr(inner, "process_latent_out", None)
    return fn(latent) if callable(fn) else latent

def _vae_pixel_anchor_roundtrip(
    vae: Any,
    x0_low_vae_space: torch.Tensor,
    target_hw: tuple[int, int],
    *,
    pixel_upsample: str = "bicubic",
) -> torch.Tensor:
    """Decode low-res clean latent -> pixel-space upscale -> re-encode into same latent space."""
    th, tw = int(target_hw[0]), int(target_hw[1])
    is_5d = x0_low_vae_space.ndim == 5
    h_low, w_low = int(x0_low_vae_space.shape[-2]), int(x0_low_vae_space.shape[-1])

    decoded = vae.decode(x0_low_vae_space)
    orig_ndim = decoded.ndim
    if orig_ndim == 5:
        b, t, px_h_low, px_w_low, c = decoded.shape
        px_nchw = decoded.reshape(b * t, px_h_low, px_w_low, c).permute(0, 3, 1, 2).float()
    else:
        px_h_low, px_w_low = int(decoded.shape[1]), int(decoded.shape[2])
        px_nchw = decoded.permute(0, 3, 1, 2).float()

    px_h_hi = max(1, int(round(px_h_low * (th / float(h_low)))))
    px_w_hi = max(1, int(round(px_w_low * (tw / float(w_low)))))
    align_corners = False if pixel_upsample in ("bilinear", "bicubic") else None
    px_up = F.interpolate(
        px_nchw, size=(px_h_hi, px_w_hi), mode=pixel_upsample, align_corners=align_corners
    ).clamp(0.0, 1.0)

    if orig_ndim == 5:
        px_out = px_up.permute(0, 2, 3, 1).reshape(b, t, px_h_hi, px_w_hi, c).to(dtype=decoded.dtype)
    else:
        px_out = px_up.permute(0, 2, 3, 1).to(dtype=decoded.dtype)

    encoded = vae.encode(px_out)
    if is_5d and encoded.ndim == 4:
        encoded = encoded.unsqueeze(2)
    return encoded

def run_progressive_lift_sampling(
    guider: Any,
    noise: Any,
    sigmas: torch.Tensor,
    latent_image: dict[str, Any],
    vae: Any,
    config: ProgressiveLiftConfig,
    *,
    sampler: Any,
    callback: Callable[..., None] | None = None,
    disable_pbar: bool = False,
    log_diagnostics: bool = True,
) -> dict[str, Any]:
    """Execute PDD-safe, 0-extra-NFE two-stage progressive sampling on 4D or 5D latents."""
    samples = latent_image["samples"]
    n_steps = max(int(sigmas.numel()) - 1, 1)
    k = min(max(int(config.transition_step), 0), n_steps - 1)
    seed = int(getattr(noise, "seed", 0))

    target_hw = (int(samples.shape[-2]), int(samples.shape[-1]))
    low_hw = snap_latent_spatial(
        target_hw[0], target_hw[1], scale=config.lowres_scale, align_multiple=config.align_multiple
    )

    if k == 0 or low_hw == target_hw:
        noise_full = noise.generate_noise(latent_image)
        out = guider.sample(
            noise_full,
            samples,
            sampler,
            sigmas,
            denoise_mask=latent_image.get("noise_mask"),
            callback=callback,
            disable_pbar=disable_pbar,
            seed=seed,
        )
        return {**latent_image, "samples": out}

    if log_diagnostics:
        s_k = float(sigmas[k].detach().to("cpu").item())
        print(
            f"[ProgressiveLift] plan | shape={tuple(samples.shape)} low_hw={low_hw} -> target_hw={target_hw} "
            f"steps={k}+{n_steps - k}={n_steps} sigma_k={s_k:.4f} rho={config.rho:.2f} "
            f"freq_decoupled={config.frequency_decoupled}(hf={config.hf_preserve_ratio:.2f})",
            flush=True,
        )

    # Stage 1: Native low-res prefix sigmas[:k+1] (preserves exact PDD sigma intervals)
    low_shape = (*samples.shape[:-2], low_hw[0], low_hw[1])
    low_samples = torch.zeros(low_shape, dtype=samples.dtype, device=samples.device)
    low_latent = {**latent_image, "samples": low_samples}
    if latent_image.get("noise_mask") is not None:
        low_latent["noise_mask"] = spatial_resize_latent(
            latent_image["noise_mask"], low_hw, mode="nearest"
        )

    captured_x0_internal: list[torch.Tensor] = []

    def stage1_callback(step: int, x0: torch.Tensor, x: torch.Tensor, total_steps: int) -> None:
        if torch.is_tensor(x0):
            captured_x0_internal.clear()
            captured_x0_internal.append(x0.detach().clone())
        if callback is not None:
            callback(step, x0, x, n_steps)

    noise_low = noise.generate_noise(low_latent)
    x_low_end_vae = guider.sample(
        noise_low,
        low_samples,
        sampler,
        sigmas[: k + 1],
        denoise_mask=low_latent.get("noise_mask"),
        callback=stage1_callback,
        disable_pbar=disable_pbar,
        seed=seed,
    )
    x0_low_vae = (
        _model_process_latent_out(guider, captured_x0_internal[0])
        if captured_x0_internal
        else x_low_end_vae
    )

    # Transition: Frequency-Decoupled Artifact-Aware Lift in VAE latent space
    pixel_fn = (
        (lambda z, hw: _vae_pixel_anchor_roundtrip(vae, z, hw, pixel_upsample=config.pixel_upsample))
        if (vae is not None and config.rho > 0.0)
        else None
    )
    x0_lifted_vae = artifact_aware_lift(
        x0_low_vae,
        target_hw,
        config=config,
        pixel_anchor_fn=pixel_fn,
        generate_mask=latent_image.get("noise_mask"),
    )

    # Stage 2: Native high-res continuation on sigmas[k:]
    def stage2_callback(step: int, x0: torch.Tensor, x: torch.Tensor, total_steps: int) -> None:
        if callback is not None:
            callback(k + step, x0, x, n_steps)

    noise_hi = noise.generate_noise(latent_image)
    out_hi = guider.sample(
        noise_hi,
        x0_lifted_vae,
        sampler,
        sigmas[k:],
        denoise_mask=latent_image.get("noise_mask"),
        callback=stage2_callback,
        disable_pbar=disable_pbar,
        seed=seed + 1,
    )
    return {**latent_image, "samples": out_hi}

@dataclass
class ResolutionGateStats:
    total: int = 0
    lowres_exact: int = 0
    highres_fast: int = 0

    def reset(self) -> None:
        self.total = self.lowres_exact = self.highres_fast = 0

def install_resolution_gated_attention_patch(
    model: Any,
    *,
    exact_fn: Callable[..., torch.Tensor],
    fast_fn: Callable[..., torch.Tensor],
    highres_min_tokens: int = 10000,
) -> Any:
    """Zero-copy, model-agnostic token-length router: exact at low-res Stage 1, fast INT8/Sage at high-res Stage 2."""
    patched = model.clone()
    stats = ResolutionGateStats()
    patched.model_options[RESOLUTION_GATE_RUNTIME_KEY] = stats

    def _peek(t: Any) -> torch.Tensor:
        inner = getattr(t, "tensor", None)
        return inner if torch.is_tensor(inner) else t

    def _unwrap(t: Any) -> torch.Tensor:
        take = getattr(t, "take", None)
        return take() if callable(take) else t

    def _select(q_peek: torch.Tensor, mask: Any) -> Callable[..., torch.Tensor]:
        stats.total += 1
        tokens = int(q_peek.shape[2] if q_peek.ndim == 4 else q_peek.shape[1])
        if mask is None and tokens >= int(highres_min_tokens):
            stats.highres_fast += 1
            return fast_fn
        stats.lowres_exact += 1
        return exact_fn

    def override(q, k, v, heads, mask=None, **kwargs):
        fn = _select(_peek(q), mask)
        return fn(_unwrap(q), _unwrap(k), _unwrap(v), heads, mask=mask, **kwargs)

    def container_function(q, k, v, heads, mask=None, **kwargs):
        fn = _select(_peek(q), mask)
        cfn = getattr(fn, "container_function", None)
        if cfn is not None:
            return cfn(q, k, v, heads, mask=mask, **kwargs)
        return fn(_unwrap(q), _unwrap(k), _unwrap(v), heads, mask=mask, **kwargs)

    override.container_function = container_function
    patched.set_model_optimized_attention(override)
    return patched

__all__ = [
    "RESOLUTION_GATE_RUNTIME_KEY",
    "ResolutionGateStats",
    "install_resolution_gated_attention_patch",
    "run_progressive_lift_sampling",
]
