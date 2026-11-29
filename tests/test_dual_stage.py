from __future__ import annotations
import ast, re, types, unittest
from pathlib import Path
import torch
import torch.nn.functional as F

from core.progressive_lift import ProgressiveLiftConfig
from progressive_lift_sampler import (
    install_resolution_gated_attention_patch,
    run_progressive_lift_sampling,
)

class _FakeNoise:
    def __init__(self, seed=42):
        self.seed = seed

    def generate_noise(self, latent_dict):
        gen = torch.Generator().manual_seed(self.seed + latent_dict["samples"].numel())
        return torch.randn(latent_dict["samples"].shape, generator=gen, dtype=latent_dict["samples"].dtype)

class _FakeVAE:
    """Invertible 2x spatial-stride mock VAE for testing decode -> pixel upscale -> encode."""
    def decode(self, z):
        # z: [B, C, 1, H, W] or [B, C, H, W] -> return [B, H*2, W*2, 3] in [0, 1]
        z4 = z[:, :, 0] if z.ndim == 5 else z
        rgb = F.interpolate(z4[:, :3], scale_factor=2, mode="bilinear", align_corners=False)
        return torch.sigmoid(rgb).permute(0, 2, 3, 1)

    def encode(self, img):
        # img: [B, H_px, W_px, 3] -> [B, 24, H_px//2, W_px//2]
        nchw = img.permute(0, 3, 1, 2)
        low = F.interpolate(nchw, scale_factor=0.5, mode="area")
        return low.repeat(1, 8, 1, 1)

class _FakeGuider:
    """Simulates ComfyUI CFGGuider with non-trivial process_latent_in/out scaling & native noise_scaling."""
    def __init__(self, scale=0.35, shift=0.12):
        self.scale = scale
        self.shift = shift
        self.stage_sigmas_seen = []
        self.stage_shapes_seen = []
        self.stage_x_start_seen = []
        self.model_patcher = types.SimpleNamespace(
            model=types.SimpleNamespace(
                process_latent_in=lambda x: (x - self.shift) * self.scale,
                process_latent_out=lambda x: x / self.scale + self.shift,
            )
        )

    def sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False, seed=0):
        self.stage_sigmas_seen.append([round(float(v), 4) for v in sigmas.tolist()])
        self.stage_shapes_seen.append(tuple(latent_image.shape))
        x_in = self.model_patcher.model.process_latent_in(latent_image)
        s0 = float(sigmas[0].item())
        max_denoise = s0 >= 0.9999
        x = noise if max_denoise else (s0 * noise + (1.0 - s0) * x_in)
        self.stage_x_start_seen.append(x.clone())

        # Run native Euler loop over sigmas
        for i in range(len(sigmas) - 1):
            s = float(sigmas[i].item())
            sn = float(sigmas[i + 1].item())
            # Clean internal target x0_internal = (0.5 - shift) * scale
            denoised = torch.full_like(x, (0.5 - self.shift) * self.scale)
            if callback is not None:
                callback(i, denoised, x, len(sigmas) - 1)
            d = (x - denoised) / max(s, 1e-6)
            x = x + d * (sn - s)
        return self.model_patcher.model.process_latent_out(x)

class _FakeContainer:
    def __init__(self, t):
        self.tensor = t
    def take(self):
        return self.tensor

class _FakeAttnModel:
    def __init__(self):
        self.model_options = {}
        self.opt_attn = None
    def clone(self):
        c = _FakeAttnModel()
        c.model_options = dict(self.model_options)
        return c
    def set_model_optimized_attention(self, fn):
        self.opt_attn = fn

class TestDualStageStack(unittest.TestCase):
    def test_5d_h3_image_2048_pdd_safe_zero_extra_nfe_and_scale_roundtrip(self):
        # 5D H3-Image 2048^2 latent: [1, 24, 1, 128, 128] (stride 16px/tok -> 16384 tokens at 1.0x, 4096 at 0.5x)
        guider = _FakeGuider(scale=0.35, shift=0.12)
        sigmas = torch.tensor([1.0, 0.94, 0.86, 0.74, 0.53, 0.28, 0.0])  # 6 steps
        latent = {"samples": torch.zeros(1, 24, 1, 64, 64)}  # compact 64x64 -> 32x32 for fast CPU test
        cfg = ProgressiveLiftConfig(
            transition_step=4, lowres_scale=0.5, align_multiple=4,
            rho=0.35, w_min=0.5, w_max=1.0, frequency_decoupled=True, hf_preserve_ratio=0.35,
        )
        cb_steps = []
        out = run_progressive_lift_sampling(
            guider, _FakeNoise(42), sigmas, latent, _FakeVAE(), cfg,
            sampler="euler", callback=lambda s, x0, x, tot: cb_steps.append((s, tot)),
            log_diagnostics=False,
        )
        self.assertEqual(tuple(out["samples"].shape), (1, 24, 1, 64, 64))
        # EXACT 6 total NFE: 4 steps in Stage 1 + 2 steps in Stage 2!
        self.assertEqual(cb_steps, [(0, 6), (1, 6), (2, 6), (3, 6), (4, 6), (5, 6)])
        # PDD-safe: Stage 1 received native sigmas[:5] (ending at 0.53, NOT hacked to 0.0!)
        self.assertEqual(guider.stage_sigmas_seen[0], [1.0, 0.94, 0.86, 0.74, 0.53])
        self.assertEqual(guider.stage_sigmas_seen[1], [0.53, 0.28, 0.0])
        self.assertEqual(guider.stage_shapes_seen, [(1, 24, 1, 32, 32), (1, 24, 1, 64, 64)])
        # Final output must be close to true VAE-space 0.5 (verifying scale/shift roundtrip had ZERO drift!)
        self.assertAlmostEqual(float(out["samples"].mean().item()), 0.5, places=2)

    def test_resolution_gated_attention_routes_stage1_exact_and_stage2_fast(self):
        hits = []
        def exact_fn(q, k, v, heads, **kw): return q
        exact_fn.container_function = lambda q, k, v, heads, **kw: (hits.append("exact"), q.take())[1]
        def fast_fn(q, k, v, heads, **kw): return q
        fast_fn.container_function = lambda q, k, v, heads, **kw: (hits.append("fast"), q.take())[1]

        patched = install_resolution_gated_attention_patch(
            _FakeAttnModel(), exact_fn=exact_fn, fast_fn=fast_fn, highres_min_tokens=10000
        )
        # Stage 1 @ 1024^2: 4096 tokens -> exact SDPA
        q_lo = _FakeContainer(torch.empty(1, 2, 4096, 8))
        patched.opt_attn.container_function(q_lo, q_lo, q_lo, heads=2, mask=None)
        # Stage 2 @ 2048^2: 16384 tokens -> fast Kitchen/Sage
        q_hi = _FakeContainer(torch.empty(1, 2, 16384, 8))
        patched.opt_attn.container_function(q_hi, q_hi, q_hi, heads=2, mask=None)

        self.assertEqual(hits, ["exact", "fast"])
        st = patched.model_options["resolution_gate_runtime"]
        self.assertEqual((st.lowres_exact, st.highres_fast), (1, 1))

if __name__ == "__main__":
    unittest.main()
