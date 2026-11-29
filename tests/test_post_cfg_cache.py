from __future__ import annotations
import ast
import math
import re
import unittest
from pathlib import Path
import torch

from core.post_cfg_cache import PostCFGCachePolicy
from lib.post_cfg_cache_patcher import PostCFGCachePatcher

def _run_ode_with_patcher(patcher: PostCFGCachePatcher | None, *, cfg: float = 3.0):
    torch.manual_seed(42)
    x0_true = torch.randn(1, 16, 16, 16)
    eps0 = torch.randn_like(x0_true)
    c1 = torch.randn_like(x0_true) * 0.45
    c2 = torch.randn_like(x0_true) * 0.30
    jitters = [torch.randn_like(x0_true) * 0.012 for _ in range(30)]

    ts = [1.0 - i / 30.0 for i in range(31)]
    sigmas = torch.tensor([3.0 * t / (1.0 + 2.0 * t) if t > 0 else 0.0 for t in ts])
    if patcher is not None:
        patcher.reset_for_run(sigmas)

    def merged_predict_noise(x, timestep, model_options, seed=0):
        s = float(timestep.reshape(-1)[0].item())
        step_i = min(range(30), key=lambda k: abs(float(sigmas[k].item()) - s))
        clean = x0_true + c1 * (s ** 1.5) + c2 * math.sin(math.pi * s) + jitters[step_i]
        x_exp = (1.0 - s) * x0_true + s * eps0
        return clean + 0.30 * (x - x_exp)

    x = eps0.clone()
    for i in range(30):
        s, sn = float(sigmas[i].item()), float(sigmas[i + 1].item())
        t_in = torch.tensor([s])
        if patcher is not None:
            y = patcher._handle_predict_noise(merged_predict_noise, x, t_in, {}, 0)
        else:
            y = merged_predict_noise(x, t_in, {}, 0)
        d = (x - y) / max(s, 1e-6)
        x = x + d * (sn - s)
    return x

class TestPostCFGCache(unittest.TestCase):
    def test_denoised_2nd_order_beats_residual_0order_at_same_or_higher_skip_count(self):
        x_ref = _run_ode_with_patcher(None)

        # Baseline: LazyCache-equivalent 0-order residual at thr=0.20
        p_res0 = PostCFGCachePatcher(
            PostCFGCachePolicy(
                reuse_threshold=0.20,
                start_percent=0.15,
                end_percent=0.95,
                warmup_steps=4,
                tail_exact_steps=2,
                max_consecutive_skips=2,
                predict_space="residual",
                order=0,
                gamma=0.0,
            ),
            log_diagnostics=False,
        )
        x_res0 = _run_ode_with_patcher(p_res0)
        err_res0 = float((x_res0 - x_ref).norm() / x_ref.norm())

        # Upgraded: denoised 2nd-order damped Newton at SAME threshold=0.20
        p_den2 = PostCFGCachePatcher(
            PostCFGCachePolicy(
                reuse_threshold=0.20,
                start_percent=0.15,
                end_percent=0.95,
                warmup_steps=4,
                tail_exact_steps=2,
                max_consecutive_skips=2,
                predict_space="denoised",
                order=2,
                gamma=0.75,
            ),
            log_diagnostics=False,
        )
        x_den2 = _run_ode_with_patcher(p_den2)
        err_den2 = float((x_den2 - x_ref).norm() / x_ref.norm())

        # Upgraded velocity 2nd-order at SAME threshold=0.20
        p_vel2 = PostCFGCachePatcher(
            PostCFGCachePolicy(
                reuse_threshold=0.20,
                start_percent=0.15,
                end_percent=0.95,
                warmup_steps=4,
                tail_exact_steps=2,
                max_consecutive_skips=2,
                predict_space="velocity",
                order=2,
                gamma=0.75,
            ),
            log_diagnostics=False,
        )
        x_vel2 = _run_ode_with_patcher(p_vel2)
        err_vel2 = float((x_vel2 - x_ref).norm() / x_ref.norm())

        print(
            f"\\n[ODE 30-step] res0: skips={p_res0.stats.steps_skipped}/30 ({p_res0.stats.theoretical_dit_speedup:.2f}x) err={err_res0:.5f}"
            f" | den2: skips={p_den2.stats.steps_skipped}/30 ({p_den2.stats.theoretical_dit_speedup:.2f}x) err={err_den2:.5f}"
            f" | vel2: skips={p_vel2.stats.steps_skipped}/30 ({p_vel2.stats.theoretical_dit_speedup:.2f}x) err={err_vel2:.5f}"
        )

        self.assertGreaterEqual(p_res0.stats.steps_skipped, 8)
        self.assertGreaterEqual(p_den2.stats.steps_skipped, p_res0.stats.steps_skipped)
        self.assertLess(err_den2, err_res0 * 0.40)
        self.assertLess(err_vel2, err_res0 * 0.45)

    def test_extra_input_channels_inpainting_safe(self):
        # Input x has 20 channels (e.g. concatenated mask), merged output has 16 channels
        p = PostCFGCachePatcher(
            PostCFGCachePolicy(reuse_threshold=0.50, warmup_steps=2, tail_exact_steps=0, predict_space="velocity", order=2),
            log_diagnostics=False,
        )
        sigmas = torch.linspace(1.0, 0.1, 6)
        p.reset_for_run(sigmas)

        def fake_exec(x, timestep, opts):
            return x[:, :16] * 0.9

        for i in range(5):
            out = p._handle_predict_noise(fake_exec, torch.ones(1, 20, 8, 8) * (1.0 - 0.01 * i), torch.tensor([float(sigmas[i])]), {})
            self.assertEqual(tuple(out.shape), (1, 16, 8, 8))
        self.assertGreater(p.stats.steps_skipped, 0)
        self.assertEqual(p.stats.passthrough_calls, 0)

    def test_core_post_cfg_cache_redlines(self):
        path = Path(__file__).resolve().parents[1] / "core" / "post_cfg_cache.py"
        src = path.read_text(encoding="utf-8")
        forbidden = re.compile(r"\\b(minimax|h3|moss|qwen|wan|spark|slg|easycache|lazycache)\\b", re.IGNORECASE)
        self.assertEqual(forbidden.findall(src), [])
        forbid_a = {"item", "cpu", "tolist", "unique", "equal"}
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.endswith("_cold"):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        self.assertNotIn(sub.func.attr, forbid_a)

if __name__ == "__main__":
    unittest.main()
