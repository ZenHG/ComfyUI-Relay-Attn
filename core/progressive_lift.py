from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import torch
import torch.nn.functional as F

def snap_latent_spatial(height: int, width: int, *, scale: float, align_multiple: int = 4) -> tuple[int, int]:
    def _snap(dim: int) -> int:
        raw = max(align_multiple, int(round(dim * float(scale))))
        return min(max(align_multiple, (raw // align_multiple) * align_multiple), dim)
    return _snap(int(height)), _snap(int(width))

def spatial_resize_latent(latent: torch.Tensor, target_hw: tuple[int, int], *, mode: str = "nearest") -> torch.Tensor:
    th, tw = int(target_hw[0]), int(target_hw[1])
    ac = False if mode in ("bilinear", "bicubic") else None
    if latent.ndim == 4:
        return latent if latent.shape[-2:] == (th, tw) else F.interpolate(latent, size=(th, tw), mode=mode, align_corners=ac)
    b, c, t, h, w = latent.shape
    if (h, w) == (th, tw): return latent
    flat = latent.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    return F.interpolate(flat, size=(th, tw), mode=mode, align_corners=ac).reshape(b, t, c, th, tw).permute(0, 2, 1, 3, 4).contiguous()

@dataclass(frozen=True)
class ProgressiveLiftConfig:
    transition_step: int = 4
    lowres_scale: float = 0.5
    align_multiple: int = 4
    rho: float = 0.35
    w_min: float = 0.5
    w_max: float = 1.0
    latent_upsample: str = "nearest"
    pixel_upsample: str = "bicubic"
    frequency_decoupled: bool = True
    hf_preserve_ratio: float = 0.35

def _low_pass_3x3(x_4d: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(F.pad(x_4d, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)

def compute_artifact_blend_mask(z_direct, z_pixel, *, rho, w_min, w_max, frequency_decoupled=True, generate_mask=None):
    is_5d = z_direct.ndim == 5
    if is_5d:
        b, c, t, h, w = z_direct.shape
        zd = z_direct.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
        zp = z_pixel.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
    else:
        b, c, h, w = z_direct.shape; t = 1
        zd, zp = z_direct.float(), z_pixel.float()
    if rho <= 0.0:
        return torch.zeros((b, 1, t, h, w) if is_5d else (b, 1, h, w), dtype=z_direct.dtype, device=z_direct.device)
    diff_raw = torch.linalg.vector_norm(zd - zp, dim=1, keepdim=True)
    if frequency_decoupled:
        diff_hf = torch.linalg.vector_norm((zd - _low_pass_3x3(zd)) - (zp - _low_pass_3x3(zp)), dim=1, keepdim=True)
        score = 0.35 * diff_raw + 0.65 * diff_hf
    else:
        score = diff_raw
    flat = score.reshape(score.shape[0], -1)
    if rho >= 1.0:
        wf = torch.where(flat > 1e-8, torch.full_like(flat, float(w_max)), torch.zeros_like(flat))
    else:
        thresh = torch.quantile(flat, 1.0 - float(rho), dim=-1, keepdim=True)
        denom = (flat.amax(dim=-1, keepdim=True).clamp_min(1e-8) - thresh).clamp_min(1e-8)
        wf = torch.where((flat >= thresh) & (flat > 1e-8), float(w_min) + (float(w_max) - float(w_min)) * ((flat - thresh) / denom).clamp(0.0, 1.0), torch.zeros_like(flat))
    m4 = wf.reshape(score.shape[0], 1, h, w)
    return (m4.reshape(b, t, 1, h, w).permute(0, 2, 1, 3, 4).contiguous() if is_5d else m4).to(dtype=z_direct.dtype)

def artifact_aware_lift(x0_low, target_hw, *, config, pixel_anchor_fn=None, generate_mask=None):
    zd = spatial_resize_latent(x0_low, target_hw, mode=config.latent_upsample)
    if config.rho <= 0.0 or pixel_anchor_fn is None:
        return zd
    zp = pixel_anchor_fn(x0_low, target_hw).to(device=zd.device, dtype=zd.dtype)
    if zp.shape != zd.shape:
        zp = spatial_resize_latent(zp, target_hw, mode="bilinear")
    blend = compute_artifact_blend_mask(zd, zp, rho=config.rho, w_min=config.w_min, w_max=config.w_max, frequency_decoupled=config.frequency_decoupled, generate_mask=generate_mask)
    if config.frequency_decoupled and config.hf_preserve_ratio > 0.0:
        is_5d = zd.ndim == 5
        if is_5d:
            b, c, t, h, w = zd.shape
            zdf = zd.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
            zpf = zp.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
            mf = blend.permute(0, 2, 1, 3, 4).reshape(b * t, 1, h, w).float()
        else:
            zdf, zpf, mf = zd.float(), zp.float(), blend.float()
        lpd, lpp = _low_pass_3x3(zdf), _low_pass_3x3(zpf)
        hfd, hfp = zdf - lpd, zpf - lpp
        m_hf = mf * (1.0 - float(config.hf_preserve_ratio))
        out = ((1.0 - mf) * lpd + mf * lpp) + ((1.0 - m_hf) * hfd + m_hf * hfp)
        return (out.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous() if is_5d else out).to(dtype=zd.dtype)
    return ((1.0 - blend.float()) * zd.float() + blend.float() * zp.float()).to(dtype=zd.dtype)
