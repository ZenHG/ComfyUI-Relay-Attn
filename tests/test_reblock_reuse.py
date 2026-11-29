# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""L0 tests for spatiotemporal permutation reuse, 0-VRAM storage modes, coherence gate, and branch isolation."""

from __future__ import annotations

import ast
import collections
from pathlib import Path
import re
import types
import unittest

import torch

from adapters.h3_reblock_reuse import (
    H3ReblockReusePatcher,
    REBLOCK_REUSE_RUNTIME_KEY,
)
from core.reblock_schedule import (
    SpatiotemporalReusePolicy,
    invert_permutation_gpu,
    pack_perm_entry,
    parse_step_or_layer_set,
    unpack_perm_entry,
)


def _make_fake_spark_backend():
    mod = types.ModuleType("_fake_spark_backend")
    mod.build_counter = 0

    class ComfySparkController:
        def __init__(self):
            self.reblock_enabled = True
            self.reblock_reuse_layers = 1
            self.counts = collections.Counter()

    def _comfy_reblock_permutations(
        controller, q, k, layout, layer, *, query_sample_indices=None, consume_key=False
    ):
        mod.build_counter += 1
        n = int(layout.video_tokens)
        k_vid = k[:, :n, :, 0].transpose(1, 2)
        perm = torch.argsort(k_vid, dim=-1).to(dtype=torch.int32).contiguous()
        inv = invert_permutation_gpu(perm)
        return perm, inv, perm

    mod.ComfySparkController = ComfySparkController
    mod._comfy_reblock_permutations = _comfy_reblock_permutations
    return mod


class _FakeModel:
    def __init__(self, backend_mod, num_layers=50, n_vid=256, heads=4, dim=16):
        self.backend_mod = backend_mod
        self.controller = backend_mod.ComfySparkController()
        self.num_layers = num_layers
        self.n_vid = n_vid
        self.heads = heads
        self.dim = dim
        self.model_options = {}

    def clone(self):
        c = _FakeModel(self.backend_mod, self.num_layers, self.n_vid, self.heads, self.dim)
        c.controller = self.controller
        c.model_options = dict(self.model_options)
        return c

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn

    def run_step(self, k_per_layer, sigma_val, sample_sigmas):
        opts = {
            "sigmas": torch.tensor([sigma_val], dtype=torch.float32),
            "sample_sigmas": torch.tensor(sample_sigmas, dtype=torch.float32),
        }
        layout = types.SimpleNamespace(video_tokens=self.n_vid)

        def model_fn(inp, timestep, **c):
            return [
                self.backend_mod._comfy_reblock_permutations(
                    self.controller, k_per_layer[layer], k_per_layer[layer], layout, layer
                )
                for layer in range(self.num_layers)
            ]

        w = self.model_options.get("model_function_wrapper")
        if w is not None:
            return w(
                model_fn,
                {"input": None, "timestep": sigma_val * 1000.0, "c": {"transformer_options": opts}},
            )
        return model_fn(None, sigma_val * 1000.0, transformer_options=opts)


class TestSpatiotemporalReblockReuse(unittest.TestCase):
    def test_fixed_reuse2_plus_cross_step_reduces_350_builds_to_100(self):
        backend = _make_fake_spark_backend()
        base = _FakeModel(backend, num_layers=50, n_vid=256, heads=4, dim=16)
        policy = SpatiotemporalReusePolicy(
            reuse_layers=2,
            reuse_start_layer=0,
            cross_step_mode="fixed",
            reuse_steps=parse_step_or_layer_set("2,4,6"),
            always_refresh_steps=parse_step_or_layer_set("1,7"),
            storage_mode="cpu_pinned",
        )
        patcher = H3ReblockReusePatcher(policy, backend_modules_loader=lambda: [backend])
        patched = patcher.patch(base)

        sigmas = [1.0, 0.9882, 0.9730, 0.9524, 0.9231, 0.8780, 0.8000, 0.6316, 0.0]
        torch.manual_seed(0)
        k_layers = [torch.randn(1, 300, 4, 16) for _ in range(50)]

        for step in range(1, 8):
            perms = patched.run_step(k_layers, sigmas[step], sigmas)
            self.assertEqual(len(perms), 50)
            qp, qi, _kp = perms[0]
            arange = torch.arange(256, dtype=torch.int32).view(1, 1, 256).expand_as(qp)
            self.assertTrue(torch.equal(torch.gather(qp, -1, qi.long()), arange))

        st = patched.model_options[REBLOCK_REUSE_RUNTIME_KEY]
        self.assertEqual(st.total_calls, 350)
        self.assertEqual(st.builds, 100)
        self.assertEqual(st.layer_reuses, 175)
        self.assertEqual(st.step_reuses, 75)
        self.assertAlmostEqual(st.hit_rate, 250 / 350, places=6)
        self.assertEqual(backend.build_counter, 100)
        self.assertEqual(st.cache_entries, 25)
        for entry in patcher.cache._cross_step_store.values():
            self.assertEqual(entry.q_perm.device.type, "cpu")
            self.assertIsNone(entry.k_perm)

        before = backend.build_counter
        _ = base.run_step(k_layers, sigmas[2], sigmas)
        self.assertEqual(backend.build_counter - before, 50)

    def test_adaptive_coherence_reuses_on_mild_drift_and_rebuilds_on_heavy_drift(self):
        backend = _make_fake_spark_backend()
        base = _FakeModel(backend, num_layers=4, n_vid=256, heads=4, dim=16)
        policy = SpatiotemporalReusePolicy(
            reuse_layers=2,
            reuse_start_layer=0,
            cross_step_mode="adaptive_coherence",
            always_refresh_steps=frozenset({1}),
            coherence_drop_tol=0.10,
            storage_mode="gpu_compact",
        )
        patcher = H3ReblockReusePatcher(policy, backend_modules_loader=lambda: [backend])
        patched = patcher.patch(base)
        sigmas = [1.0, 0.9882, 0.9730, 0.9524, 0.9231, 0.8780, 0.8000, 0.6316, 0.0]

        torch.manual_seed(1)
        base_k = []
        for _ in range(4):
            k = torch.randn(1, 300, 4, 16) * 0.05
            k[:, :256, :, 0] = torch.randn(1, 256, 4) * 3.0
            base_k.append(k)

        _ = patched.run_step(base_k, sigmas[1], sigmas)
        self.assertEqual(patcher.stats.builds, 2)
        self.assertEqual(patcher.stats.layer_reuses, 2)

        mild_k = [k + 0.02 * torch.randn_like(k) for k in base_k]
        _ = patched.run_step(mild_k, sigmas[2], sigmas)
        self.assertEqual(patcher.stats.builds, 2)
        self.assertEqual(patcher.stats.coherence_reuses, 2)
        self.assertEqual(patcher.stats.step_reuses, 2)

        scrambled_k = [k[:, torch.randperm(300), :, :] for k in base_k]
        _ = patched.run_step(scrambled_k, sigmas[3], sigmas)
        self.assertEqual(patcher.stats.coherence_rebuilds, 2)
        self.assertEqual(patcher.stats.builds, 4)

    def test_storage_modes_gpu_compact_and_long_seq_fallback(self):
        perm = torch.stack([torch.randperm(512) for _ in range(4)], dim=0).unsqueeze(0).to(torch.int32)
        inv = invert_permutation_gpu(perm)
        for mode in ("cpu_pinned", "gpu_compact", "gpu_direct"):
            entry = pack_perm_entry(perm, inv, perm, storage_mode=mode, seq_len=512, built_step=1)
            qp, qi, kp = unpack_perm_entry(entry, torch.device("cpu"))
            self.assertTrue(torch.equal(qp, perm))
            self.assertTrue(torch.equal(qi, inv))
            self.assertTrue(kp is qp)

        big_perm = torch.arange(70000, dtype=torch.int32).view(1, 1, 70000)
        entry_big = pack_perm_entry(
            big_perm, big_perm, big_perm, storage_mode="gpu_compact", seq_len=70000, built_step=1
        )
        self.assertEqual(entry_big.mode, "cpu_pinned")
        qp_b, _, _ = unpack_perm_entry(entry_big, torch.device("cpu"))
        self.assertTrue(torch.equal(qp_b, big_perm))

    def test_core_reblock_schedule_redlines(self):
        path = Path(__file__).resolve().parents[1] / "core" / "reblock_schedule.py"
        src = path.read_text(encoding="utf-8")
        self.assertEqual(
            re.compile(r"\b(minimax|h3|moss|qwen|wan|spark)\b", re.IGNORECASE).findall(src), []
        )
        forbid_a = {"item", "cpu", "tolist", "unique", "equal"}
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.endswith("_cold"):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        self.assertNotIn(sub.func.attr, forbid_a)


if __name__ == "__main__":
    unittest.main()
