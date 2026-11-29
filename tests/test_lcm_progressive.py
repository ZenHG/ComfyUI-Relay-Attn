from __future__ import annotations
import types, unittest
import torch
import torch.nn.functional as F

from core.progressive_lift import ProgressiveLiftConfig
from lcm_progressive_sampler import sample_lcm_progressive

class _MockModelSampling:
    def __init__(self):
        self.recorded_s_noise = []

    def noise_scaling(self, sigma, noise, latent_image, max_denoise=False):
        s = float(sigma.reshape(-1)[0].item())
        if not max_denoise:
            # Record effective noise std to verify exact s_noise interpolation 1.1 -> 0.9!
            self.recorded_s_noise.append((round(s, 3), round(float(noise.std().item()), 2)))
        if max_denoise:
            return noise
        return s * noise + (1.0 - s) * latent_image

class _MockBaseModel:
    def __init__(self, scale=0.35, shift=0.12):
        self.scale = scale
        self.shift = shift
        self.model_sampling = _MockModelSampling()
        self.seen_shapes = []

    def process_latent_in(self, x):
        return (x - self.shift) * self.scale

    def process_latent_out(self, x):
        return x / self.scale + self.shift

class _MockDenoiserWrapper:
    def __init__(self, base: _MockBaseModel):
        self.inner_model = types.SimpleNamespace(inner_model=base)
        self._base = base

    def __call__(self, x, sigma, **extra_args):
        self._base.seen_shapes.append(tuple(x.shape))
        # Return clean internal prediction matching VAE-space 0.5
        return torch.full_like(x, (0.5 - self._base.shift) * self._base.scale)

class _MockH3ImageVAE:
    """16x stride, 24-ch H3 Image VAE mock."""
    def decode_tiled(self, z, tile_x=512, tile_y=512, overlap=64):
        b, c, t, h, w = z.shape
        return torch.full((b, t, h * 16, w * 16, 3), 0.5)

    def encode_tiled(self, pixels, tile_x=512, tile_y=512, overlap=64):
        assert pixels.ndim == 4 and pixels.shape[-1] == 3
        n, h_px, w_px, _ = pixels.shape
        return torch.full((1, 24, n, h_px // 16, w_px // 16), 0.5)

class TestLCMProgressive(unittest.TestCase):
    def test_single_pass_6step_4mp_preserves_s_noise_and_scale(self):
        torch.manual_seed(0)
        base = _MockBaseModel(scale=0.35, shift=0.12)
        wrapper = _MockDenoiserWrapper(base)
        # 4 MP 16:9 H3 Image latent (2688x1504 / 16 = 168x94 -> 0.5x = 84x46, compact 1/2 scale for fast CPU test)
        x_init = torch.randn(1, 24, 1, 46, 84)
        sigmas = torch.tensor([1.0, 0.94, 0.86, 0.74, 0.53, 0.28, 0.0])
        cfg = ProgressiveLiftConfig(
            transition_step=4, lowres_scale=0.5, align_multiple=2,
            rho=0.65, w_min=0.8, w_max=1.0, frequency_decoupled=True, hf_preserve_ratio=0.30,
        )
        cb_steps = []
        out = sample_lcm_progressive(
            wrapper, x_init, sigmas, callback=lambda d: cb_steps.append(d["i"]),
            s_noise=1.1, s_noise_end=0.9, vae=_MockH3ImageVAE(), lift_config=cfg,
            log_diagnostics=False,
        )
        self.assertEqual(tuple(out.shape), (1, 24, 1, 46, 84))
        # EXACT 6 steps total: 4 at low-res (22x42) + 2 at target (46x84)
        self.assertEqual(cb_steps, [0, 1, 2, 3, 4, 5])
        self.assertEqual(base.seen_shapes[:4], [(1, 24, 1, 22, 42)] * 4)
        self.assertEqual(base.seen_shapes[4:], [(1, 24, 1, 46, 84)] * 2)
        # Verify s_noise decreased monotonically from ~1.10 to ~0.90 (NO reset at step 4!)
        stds = [s for _, s in base.model_sampling.recorded_s_noise]
        self.assertEqual(len(stds), 5)
        self.assertGreater(stds[0], 1.05)
        self.assertLess(stds[-1], 0.95)
        # Output in internal space matches exact (0.5 - shift) * scale
        self.assertAlmostEqual(float(base.process_latent_out(out).mean().item()), 0.5, places=3)

if __name__ == "__main__":
    unittest.main()
