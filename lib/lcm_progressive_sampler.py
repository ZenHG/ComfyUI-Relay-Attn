# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Single-Pass Native LCM Progressive-Resolution Sampler (drop-in replacement for SamplerLCM).

Directly plugs into ComfyUI's ``SamplerCustom`` ``sampler`` socket so:
    1. Exact ``SamplerLCM`` ``s_noise -> s_noise_end`` linear schedule is preserved across
       the Stage-1 -> Stage-2 resolution lift (zero +22% late-step noise spike).
    2. Single ``CFGGuider.sample`` invocation: zero duplicate conditioning setup and lower
       peak VRAM than two-stage ``guider.sample`` wrappers.
    3. Exact ``process_latent_out`` -> tiled image-VAE pixel anchor -> ``process_latent_in``
       -> ``model_sampling.noise_scaling`` roundtrip (4D & 5D unified, 12 GB VRAM safe).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

try:
    from .core.progressive_lift import (
        ProgressiveLiftConfig,
        artifact_aware_lift,
        snap_latent_spatial,
    )
except ImportError:
    from core.progressive_lift import (
        ProgressiveLiftConfig,
        artifact_aware_lift,
        snap_latent_spatial,
    )

def _unwrap_base_model(model: Any) -> Any:
    """Walk ``.inner_model`` chain to reach ComfyUI's BaseModel (holds model_sampling & latent hooks)."""
    cur = model
    for _ in range(6):
        if hasattr(cur, "model_sampling"):
            return cur
        nxt = getattr(cur, "inner_model", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return cur

def _sample_unit_noise(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
    noise_clip_std: float = 0.0,
) -> torch.Tensor:
    eps = torch.randn(shape, device=device, dtype=dtype)
    clip = float(noise_clip_std)
    if clip > 0.0:
        eps = eps.clamp(-clip, clip)
    return eps

def _noise_scale_step(
    base_model: Any,
    sigma: torch.Tensor,
    noise: torch.Tensor,
    clean_latent: torch.Tensor,
    *,
    max_denoise: bool = False,
) -> torch.Tensor:
    ms = getattr(base_model, "model_sampling", None)
    fn = getattr(ms, "noise_scaling", None) if ms is not None else None
    if callable(fn):
        return fn(sigma, noise, clean_latent, max_denoise=max_denoise)
    sig = sigma.to(device=clean_latent.device, dtype=torch.float32)
    out = sig * noise.float() + (1.0 - sig) * clean_latent.float()
    return out.to(dtype=clean_latent.dtype)

def _tiled_vae_pixel_anchor(
    vae: Any,
    x0_low_vae: torch.Tensor,
    target_hw: tuple[int, int],
    *,
    pixel_upsample: str = "bicubic",
    tile_size: int = 512,
    tile_overlap: int = 64,
) -> torch.Tensor:
    """12 GB VRAM-safe tiled decode -> pixel bicubic -> 4D NHWC tiled encode."""
    th, tw = int(target_hw[0]), int(target_hw[1])
    is_5d = x0_low_vae.ndim == 5
    h_low, w_low = int(x0_low_vae.shape[-2]), int(x0_low_vae.shape[-1])

    decode_fn = getattr(vae, "decode_tiled", None)
    if callable(decode_fn):
        decoded = decode_fn(x0_low_vae, tile_x=tile_size, tile_y=tile_size, overlap=tile_overlap)
    else:
        decoded = vae.decode(x0_low_vae)

    if decoded.ndim == 5:
        b, t, px_h_low, px_w_low, c = decoded.shape
        px_nhwc_low = decoded.reshape(b * t, px_h_low, px_w_low, c)
    else:
        px_h_low, px_w_low = int(decoded.shape[1]), int(decoded.shape[2])
        px_nhwc_low = decoded

    px_h_hi = max(1, int(round(px_h_low * (th / float(h_low)))))
    px_w_hi = max(1, int(round(px_w_low * (tw / float(w_low)))))
    align_corners = False if pixel_upsample in ("bilinear", "bicubic") else None

    px_nchw = px_nhwc_low.permute(0, 3, 1, 2).float()
    px_up = F.interpolate(
        px_nchw, size=(px_h_hi, px_w_hi), mode=pixel_upsample, align_corners=align_corners
    ).clamp(0.0, 1.0)
    # ComfyUI VAE.encode / encode_tiled strictly expects 4D NHWC [N, H_px, W_px, 3]
    px_nhwc_hi = px_up.permute(0, 2, 3, 1).to(dtype=decoded.dtype).contiguous()
    del decoded, px_nhwc_low, px_nchw, px_up

    encode_fn = getattr(vae, "encode_tiled", None)
    if callable(encode_fn):
        encoded = encode_fn(px_nhwc_hi, tile_x=tile_size, tile_y=tile_size, overlap=tile_overlap)
    else:
        encoded = vae.encode(px_nhwc_hi)
    del px_nhwc_hi

    if is_5d and encoded.ndim == 4:
        encoded = encoded.unsqueeze(2)
    return encoded

@torch.no_grad()
def sample_lcm_progressive(
    model: Any,
    x: torch.Tensor,
    sigmas: torch.Tensor,
    extra_args: dict[str, Any] | None = None,
    callback: Any = None,
    disable: bool | None = None,
    noise_sampler: Any = None,
    s_noise: float = 1.1,
    s_noise_end: float = 0.9,
    noise_clip_std: float = 0.0,
    vae: Any = None,
    lift_config: ProgressiveLiftConfig | None = None,
    tile_size: int = 512,
    tile_overlap: int = 64,
    log_diagnostics: bool = True,
) -> torch.Tensor:
    """Single-pass LCM consistency sampler with uninterrupted s_noise schedule and mid-flight lift."""
    extra_args = {} if extra_args is None else extra_args
    base_model = _unwrap_base_model(model)
    n_steps = max(len(sigmas) - 1, 0)
    if n_steps == 0:
        return x

    cfg = lift_config or ProgressiveLiftConfig()
    target_shape = tuple(x.shape)
    target_hw = (int(x.shape[-2]), int(x.shape[-1]))
    low_hw = snap_latent_spatial(
        target_hw[0], target_hw[1], scale=cfg.lowres_scale, align_multiple=cfg.align_multiple
    )

    # Guard: lift only on full-denoise canvas without spatial denoise_mask
    has_mask = extra_args.get("denoise_mask") is not None
    s0_val = float(sigmas[0].detach().to("cpu").item())
    k = min(max(int(cfg.transition_step), 0), n_steps - 1)
    do_lift = (k > 0) and (low_hw != target_hw) and (not has_mask) and (s0_val >= 0.98)

    if do_lift:
        low_shape = (*target_shape[:-2], low_hw[0], low_hw[1])
        eps_low0 = _sample_unit_noise(
            low_shape, device=x.device, dtype=x.dtype, noise_clip_std=noise_clip_std
        )
        zeros_low = torch.zeros(low_shape, device=x.device, dtype=x.dtype)
        cur_x = _noise_scale_step(base_model, sigmas[0], eps_low0, zeros_low, max_denoise=True)
        del eps_low0, zeros_low
        if log_diagnostics:
            sk_val = float(sigmas[k].detach().to("cpu").item())
            print(
                f"[LCMProgressive] active | target={target_shape} low_hw={low_hw} -> target_hw={target_hw} "
                f"steps={k}+{n_steps - k}={n_steps} s_noise={s_noise:.2f}->{s_noise_end:.2f} "
                f"sigma_k={sk_val:.4f} rho={cfg.rho:.2f} freq={cfg.frequency_decoupled}",
                flush=True,
            )
    else:
        cur_x = x

    sig_cpu = [float(v) for v in sigmas.detach().reshape(-1).to("cpu").tolist()]
    num_renoise = sum(1 for idx in range(n_steps) if sig_cpu[idx + 1] > 0.0)
    s_start = float(s_noise)
    s_end = s_start if s_noise_end is None else float(s_noise_end)

    proc_out = getattr(base_model, "process_latent_out", None)
    proc_in = getattr(base_model, "process_latent_in", None)

    renoise_idx = 0
    for i in range(n_steps):
        s_in = cur_x.new_ones([cur_x.shape[0]])
        denoised = model(cur_x, sigmas[i] * s_in, **extra_args)
        if callback is not None:
            callback({"x": cur_x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})

        if sig_cpu[i + 1] <= 0.0:
            cur_x = denoised
            continue

        frac = renoise_idx / max(num_renoise - 1, 1)
        s_noise_i = s_start + (s_end - s_start) * frac
        renoise_idx += 1

        if do_lift and i == k - 1:
            x0_low_vae = proc_out(denoised) if callable(proc_out) else denoised
            del cur_x, denoised
            try:
                import comfy.model_management as _mm
                _mm.soft_empty_cache()
            except Exception:
                pass

            pixel_fn = (
                (
                    lambda z, hw: _tiled_vae_pixel_anchor(
                        vae,
                        z,
                        hw,
                        pixel_upsample=cfg.pixel_upsample,
                        tile_size=tile_size,
                        tile_overlap=tile_overlap,
                    )
                )
                if (vae is not None and cfg.rho > 0.0)
                else None
            )
            x0_lifted_vae = artifact_aware_lift(
                x0_low_vae, target_hw, config=cfg, pixel_anchor_fn=pixel_fn
            )
            if log_diagnostics:
                m_lo, s_lo = float(x0_low_vae.float().mean().cpu()), float(x0_low_vae.float().std().cpu())
                m_hi, s_hi = float(x0_lifted_vae.float().mean().cpu()), float(x0_lifted_vae.float().std().cpu())
                print(
                    f"[LCMProgressive] lift@step{i} (s_noise={s_noise_i:.3f}) | "
                    f"x0_low(mean={m_lo:.3f},std={s_lo:.3f}) -> x0_lifted(mean={m_hi:.3f},std={s_hi:.3f})",
                    flush=True,
                )
            del x0_low_vae

            x0_lifted_in = proc_in(x0_lifted_vae) if callable(proc_in) else x0_lifted_vae
            del x0_lifted_vae

            eps_hi = _sample_unit_noise(
                target_shape, device=x0_lifted_in.device, dtype=x0_lifted_in.dtype,
                noise_clip_std=noise_clip_std,
            )
            cur_x = _noise_scale_step(
                base_model, sigmas[i + 1], eps_hi * s_noise_i, x0_lifted_in, max_denoise=False
            )
            del eps_hi, x0_lifted_in
        else:
            eps = _sample_unit_noise(
                tuple(denoised.shape), device=denoised.device, dtype=denoised.dtype,
                noise_clip_std=noise_clip_std,
            )
            cur_x = _noise_scale_step(
                base_model, sigmas[i + 1], eps * s_noise_i, denoised, max_denoise=False
            )
            del eps, denoised

    return cur_x

__all__ = ["sample_lcm_progressive"]
