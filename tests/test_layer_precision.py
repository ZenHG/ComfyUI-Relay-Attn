# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""L0 tests for zero-copy layer-selective precision dispatch, 1-pass calibration probe, and AST redlines."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import unittest

import torch

from core.layer_precision import (
    LayerPrecisionPolicy,
    LayerSensitivityRecord,
    format_index_set,
    parse_index_set,
    select_exact_layers_from_profile,
)
from lib.layer_precision_patcher import (
    LAYER_PRECISION_RUNTIME_KEY,
    install_layer_precision_patch,
)


class _FakeContainer:
    def __init__(self, t: torch.Tensor):
        self.tensor = t
        self.consumed = False

    def take(self) -> torch.Tensor:
        if self.consumed:
            raise RuntimeError("Container consumed twice")
        self.consumed = True
        return self.tensor


class _FakeModel:
    def __init__(self, num_blocks: int = 10):
        self.num_blocks = num_blocks
        self.model_options = {}
        self._opt_attn = None

    def clone(self):
        c = _FakeModel(self.num_blocks)
        c.model_options = dict(self.model_options)
        c._opt_attn = self._opt_attn
        return c

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn

    def set_model_optimized_attention(self, fn):
        self._opt_attn = fn

    def run_step(self, qkv_per_block, sigma_val, sample_sigmas, *, bypass_wrapper=False):
        opts = {
            "sigmas": torch.tensor([sigma_val], dtype=torch.float32),
            "sample_sigmas": torch.tensor(sample_sigmas, dtype=torch.float32),
        }

        def model_fn(inp, timestep, **c):
            o = c["transformer_options"]
            outs = []
            for idx, (q, k, v) in enumerate(qkv_per_block):
                o["block_index"] = idx
                cfn = getattr(self._opt_attn, "container_function", self._opt_attn)
                outs.append(
                    cfn(
                        _FakeContainer(q),
                        _FakeContainer(k),
                        _FakeContainer(v),
                        heads=2,
                        mask=None,
                        skip_reshape=True,
                        transformer_options=o,
                    )
                )
            return outs

        w = None if bypass_wrapper else self.model_options.get("model_function_wrapper")
        if w is not None:
            return w(
                model_fn,
                {"input": None, "timestep": sigma_val * 1000.0, "c": {"transformer_options": opts}},
            )
        return model_fn(None, sigma_val * 1000.0, transformer_options=opts)


class TestLayerSelectivePrecision(unittest.TestCase):
    def test_parse_and_pareto_selection(self):
        self.assertEqual(parse_index_set("0, 1, 45, 48-49"), frozenset({0, 1, 45, 48, 49}))
        self.assertEqual(format_index_set({49, 0, 45, 1}), "0,1,45,49")
        records = [
            LayerSensitivityRecord(i, 0.01 * (i + 1), 0.01 * (i + 1), 0.0, 0.01 * (i + 1))
            for i in range(10)
        ]
        chosen = select_exact_layers_from_profile(records, budget_k=4, always_exact=(0,))
        self.assertEqual(chosen, (0, 7, 8, 9))

    def test_zero_copy_container_dispatch_and_direct_replay(self):
        exact_container_hits, fast_container_hits = [], []

        def exact_fn(q, k, v, heads, **kw):
            return q + 1.0

        def exact_cfn(q, k, v, heads, **kw):
            exact_container_hits.append(kw["transformer_options"]["block_index"])
            return q.take() + 1.0

        exact_fn.container_function = exact_cfn

        def fast_fn(q, k, v, heads, **kw):
            return q + 2.0

        def fast_cfn(q, k, v, heads, **kw):
            fast_container_hits.append(kw["transformer_options"]["block_index"])
            return q.take() + 2.0

        fast_fn.container_function = fast_cfn

        policy = LayerPrecisionPolicy(
            target_steps=frozenset({0}), exact_layers=frozenset({0, 8, 9}), min_tokens=16
        )
        patched = install_layer_precision_patch(
            _FakeModel(10), policy, exact_fn=exact_fn, fast_fn=fast_fn
        )
        sigmas = [1.0, 0.9882, 0.9730, 0.9524, 0.9231, 0.8780, 0.8000, 0.6316, 0.0]
        qkv = [(torch.zeros(1, 2, 32, 8),) * 3 for _ in range(10)]

        _ = patched.run_step(qkv, sigmas[0], sigmas, bypass_wrapper=False)
        self.assertEqual(exact_container_hits, [0, 8, 9])
        self.assertEqual(fast_container_hits, [1, 2, 3, 4, 5, 6, 7])

        exact_container_hits.clear()
        fast_container_hits.clear()
        _ = patched.run_step(qkv, sigmas[3], sigmas, bypass_wrapper=True)
        self.assertEqual(exact_container_hits, list(range(10)))
        self.assertEqual(fast_container_hits, [])

        exact_container_hits.clear()
        fast_container_hits.clear()
        _ = patched.run_step(qkv, sigmas[0], sigmas, bypass_wrapper=True)
        self.assertEqual(exact_container_hits, [0, 8, 9])
        self.assertEqual(fast_container_hits, [1, 2, 3, 4, 5, 6, 7])

    def test_one_pass_probe_ranks_noisy_layers_on_clean_trajectory(self):
        torch.manual_seed(0)
        qkv = [(torch.randn(1, 2, 64, 8),) * 3 for _ in range(10)]

        def exact_fn(q, k, v, heads, **kw):
            return q.clone()

        def fast_fn(q, k, v, heads, **kw):
            noise = 0.50 if kw["transformer_options"]["block_index"] in (4, 9) else 0.02
            return q + noise * torch.ones_like(q)

        policy = LayerPrecisionPolicy(target_steps=frozenset({0}), min_tokens=16)
        patched = install_layer_precision_patch(
            _FakeModel(10),
            policy,
            exact_fn=exact_fn,
            fast_fn=fast_fn,
            probe_mode=True,
            probe_span_extractor=lambda _o: ((16, 64), (0, 16)),
        )
        sigmas = [1.0, 0.9882, 0.9730, 0.9524, 0.9231, 0.8780, 0.8000, 0.6316, 0.0]
        outs = patched.run_step(qkv, sigmas[0], sigmas, bypass_wrapper=True)
        for idx, out in enumerate(outs):
            self.assertTrue(torch.equal(out, qkv[idx][0]))
        rt = patched.model_options[LAYER_PRECISION_RUNTIME_KEY]
        self.assertEqual(len(rt.probe_records), 10)
        self.assertEqual(
            select_exact_layers_from_profile(rt.probe_records, budget_k=3, always_exact=(0,)),
            (0, 4, 9),
        )

    def test_core_layer_precision_redlines(self):
        path = Path(__file__).resolve().parents[1] / "core" / "layer_precision.py"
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
