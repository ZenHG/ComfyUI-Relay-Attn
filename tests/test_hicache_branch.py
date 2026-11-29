# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""L0 tests for WrappersMP-native HiCache-Branch (CFG + auxiliary SLG + CFG=1 + AST redlines)."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import unittest

import torch

from core.hicache_branch import HiCacheBranchPolicy, ScaledHermiteForecaster
from hicache_branch_patcher import HiCacheBranchPatcher

class TestHiCacheBranch(unittest.TestCase):
    def test_three_branch_cfg_plus_auxiliary_decoupling_and_native_list_stripping(self):
        policy = HiCacheBranchPolicy(
            reuse_threshold=0.16,
            warmup_steps=4,
            tail_exact_steps=3,
            max_consecutive_skips=2,
            primary_basis="damped_newton",
            hermite_gamma=0.65,
            secondary_warmup_steps=3,
            uncond_every_k_primary=2,
            aux_every_k_primary=2,
            secondary_cutoff_percent=0.80,
        )
        patcher = HiCacheBranchPatcher(policy, log_diagnostics=False)
        sigmas = torch.linspace(1.0, 0.0, 31)
        patcher.reset_for_run(sigmas)

        torch.manual_seed(0)
        x0_true = torch.randn(1, 16, 16, 16)
        eps = torch.randn_like(x0_true)
        g_u_vec = torch.randn_like(x0_true) * 0.15
        g_aux_vec = torch.randn_like(x0_true) * 0.08

        exec_calls = []

        def fake_executor(model, conds, x_in, timestep, model_options):
            s = float(timestep.reshape(-1)[0].item())
            exec_calls.append(len(conds))
            is_aux = bool(model_options.get("is_aux", False))
            yc = x0_true + 0.05 * (s ** 2) * eps
            if is_aux:
                return [yc - (1.0 + 0.2 * s) * g_aux_vec]
            if len(conds) == 2:
                yu = yc - (1.0 + 0.3 * s) * g_u_vec
                return [yc, yu]
            return [yc]

        for step in range(30):
            s = float(sigmas[step].item())
            t_in = torch.tensor([s])
            x_in = (1.0 - s) * x0_true + s * eps

            # Primary [cond, uncond] call
            out_cfg = patcher._handle_calc_cond_batch(
                fake_executor, None, ["pos", "neg"], x_in, t_in, {}
            )
            self.assertEqual(len(out_cfg), 2)
            self.assertIsNotNone(out_cfg[0])
            self.assertIsNotNone(out_cfg[1])

            # Auxiliary SLG-style post_cfg call on the same step
            out_aux = patcher._handle_calc_cond_batch(
                fake_executor, None, ["pos"], x_in, t_in, {"is_aux": True}
            )
            self.assertEqual(len(out_aux), 1)
            self.assertIsNotNone(out_aux[0])

        st = patcher.stats
        self.assertEqual(st.steps_seen, 30)
        self.assertEqual(st.passthrough_calls, 0)
        self.assertEqual(st.total_unit_passes, 90)
        self.assertGreater(st.primary_skipped, 0)
        self.assertGreater(st.uncond_skipped, 0)
        self.assertGreater(st.aux_skipped, 0)
        self.assertGreater(st.theoretical_dit_speedup, 1.8)
        # Verify native list stripping executed single-cond calls (len == 1) without tensor slicing
        self.assertIn(1, exec_calls)

    def test_damped_newton_beats_zero_order_on_curved_nonuniform_trajectory(self):
        torch.manual_seed(7)
        a = torch.randn(1, 16, 16, 16)
        b = torch.randn_like(a) * 0.4
        c = torch.randn_like(a) * 0.3

        def curve(s: float) -> torch.Tensor:
            return a + b * s + c * (s ** 2)

        f_zero = ScaledHermiteForecaster(basis="zero_order", gamma=0.0, max_rel_delta=0.5)
        f_dn = ScaledHermiteForecaster(basis="damped_newton", gamma=1.0, max_rel_delta=0.5)
        f_hm = ScaledHermiteForecaster(basis="hermite", gamma=0.8, max_rel_delta=0.5)

        for s in (0.90, 0.78, 0.62):
            y = curve(s)
            f_zero.push(s, y)
            f_dn.push(s, y)
            f_hm.push(s, y)

        target_s = 0.45
        y_true = curve(target_s)
        err_zero = float(torch.linalg.vector_norm(f_zero.predict(target_s) - y_true).item())
        err_dn = float(torch.linalg.vector_norm(f_dn.predict(target_s) - y_true).item())
        err_hm = float(torch.linalg.vector_norm(f_hm.predict(target_s) - y_true).item())

        self.assertLess(err_dn, err_zero * 0.05)
        self.assertLess(err_hm, err_zero * 0.50)

    def test_single_branch_cfg1_compatibility(self):
        policy = HiCacheBranchPolicy(reuse_threshold=0.20, warmup_steps=2, tail_exact_steps=1)
        patcher = HiCacheBranchPatcher(policy, log_diagnostics=False)
        sigmas = torch.linspace(1.0, 0.0, 7)
        patcher.reset_for_run(sigmas)

        x0 = torch.randn(1, 24, 1, 16, 16)
        eps = torch.randn_like(x0)

        def fake_exec(model, conds, x_in, timestep, model_options):
            return [x0.clone()]

        for step in range(6):
            s = float(sigmas[step].item())
            out = patcher._handle_calc_cond_batch(
                fake_exec, None, ["pos"], (1.0 - s) * x0 + s * eps, torch.tensor([s]), {}
            )
            self.assertEqual(len(out), 1)
            self.assertEqual(tuple(out[0].shape), tuple(x0.shape))

        self.assertEqual(patcher.stats.passthrough_calls, 0)
        self.assertEqual(patcher.stats.steps_seen, 6)

    def test_core_hicache_branch_redlines(self):
        path = Path(__file__).resolve().parents[1] / "core" / "hicache_branch.py"
        src = path.read_text(encoding="utf-8")
        forbidden_names = re.compile(
            r"\b(minimax|h3|moss|qwen|wan|spark|slg|easycache|lazycache)\b", re.IGNORECASE
        )
        self.assertEqual(forbidden_names.findall(src), [])
        forbid_a = {"item", "cpu", "tolist", "unique", "equal"}
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.endswith("_cold"):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        self.assertNotIn(sub.func.attr, forbid_a)

if __name__ == "__main__":
    unittest.main()
