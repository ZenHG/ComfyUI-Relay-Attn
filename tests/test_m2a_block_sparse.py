# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""L0 verification suite for M2A canonical block-sparse policy, out-of-order L2 replay, and H3 patcher."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import types
import unittest

import torch
import torch.nn as nn

from adapters.h3_block_sparse import BLOCK_SPARSE_RUNTIME_KEY, H3BlockSparsePatcher
from core.block_sparse_policy import (
    CanonicalSparsePolicy,
    canonical_backend_names,
    parse_layer_indices,
    parse_step_topk_overrides,
)
from core.contracts import resolve_step_index_cold

def _mock_h3_layout(text_len=53, ref_len=19, audio_len=14, t=2, h=16, w=16):
    video_len = t * (h // 2) * (w // 2)
    segments = [
        (0, text_len, "text"),
        (text_len, text_len + ref_len, "ref_img"),
        (text_len + ref_len, text_len + ref_len + audio_len, "audio"),
        (text_len + ref_len + audio_len, text_len + ref_len + audio_len + video_len, "video"),
    ]
    total = segments[-1][1]
    return types.SimpleNamespace(
        seq_len=total,
        segments=segments,
        signature=(text_len, t, h, w, audio_len // 2),
    )

class _ToyAttn(nn.Module):
    def __init__(self, hidden=16, heads=2, head_dim=8):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.qkv_proj = nn.Linear(hidden, heads * head_dim * 3, bias=False)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        self.out_proj = nn.Linear(heads * head_dim, hidden, bias=False)

    def forward(self, x, rope_freqs=None, transformer_options={}):
        s = x.shape[0]
        q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
        q = self.q_norm(q.view(1, s, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(1, s, self.heads, self.head_dim)).transpose(1, 2)
        v = v.view(1, s, self.heads, self.head_dim).transpose(1, 2)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.transpose(1, 2).reshape(s, -1))

class _ToyBlock(nn.Module):
    def __init__(self, hidden=16, heads=2, head_dim=8):
        super().__init__()
        self.attn = _ToyAttn(hidden, heads, head_dim)

    def forward(self, x, rope_freqs=None, transformer_options={}, attention=None):
        attn_fn = self.attn if attention is None else attention
        return x + attn_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

class _ToyModelPatcher:
    def __init__(self, num_blocks=4):
        self.diffusion_model = types.SimpleNamespace(
            blocks=nn.ModuleList([_ToyBlock() for _ in range(num_blocks)])
        )
        self.model_options = {}
        self._unet_wrapper = None
        self._block_patches = {}

    def clone(self):
        cloned = _ToyModelPatcher(0)
        cloned.diffusion_model = self.diffusion_model
        cloned.model_options = dict(self.model_options)
        cloned._unet_wrapper = self._unet_wrapper
        cloned._block_patches = dict(self._block_patches)
        return cloned

    def get_model_object(self, name):
        if name == "diffusion_model":
            return self.diffusion_model
        raise KeyError(name)

    def set_model_unet_function_wrapper(self, fn):
        self._unet_wrapper = fn

    def set_model_patch_replace(self, fn, group, kind, idx):
        self._block_patches[(group, kind, idx)] = fn

    def run_step(self, x, sigma_val, sample_sigmas, layout):
        options = {
            "sigmas": torch.tensor([sigma_val], dtype=torch.float32),
            "sample_sigmas": torch.tensor(sample_sigmas, dtype=torch.float32),
            "minimax_h3_layout": layout,
        }

        def model_fn(inp, timestep, **c):
            h = inp
            opts = c["transformer_options"]
            for idx, block in enumerate(self.diffusion_model.blocks):
                def orig(args, b=block):
                    return {
                        "img": b(
                            args["img"],
                            args.get("rope_freqs"),
                            args["transformer_options"],
                            args.get("attention"),
                        )
                    }

                patch = self._block_patches.get(("dit", "double_block", idx))
                args = {"img": h, "rope_freqs": None, "transformer_options": opts}
                h = patch(args, {"original_block": orig})["img"] if patch is not None else orig(args)["img"]
            return h

        if self._unet_wrapper is not None:
            return self._unet_wrapper(
                model_fn,
                {"input": x, "timestep": sigma_val * 1000.0, "c": {"transformer_options": options}},
            )
        return model_fn(x, sigma_val * 1000.0, transformer_options=options)

class TestM2ACanonicalBlockSparse(unittest.TestCase):
    def test_resolve_step_index_out_of_order_l2_replay(self):
        sigmas = [1.0, 0.9882, 0.9730, 0.9524, 0.9231, 0.8780, 0.8000, 0.6316, 0.0]
        for expected_step in (5, 7, 3, 0):
            idx, total, _ = resolve_step_index_cold(
                torch.tensor([sigmas[expected_step]]), torch.tensor(sigmas)
            )
            self.assertEqual(idx, expected_step)
            self.assertEqual(total, 8)

    def test_step_topk_overrides_and_policy_arms(self):
        overrides = parse_step_topk_overrides("7:0.35, 6:0.25")
        self.assertEqual(overrides, {7: 0.35, 6: 0.25})
        self.assertEqual(parse_layer_indices("0, 1, 48, 49"), (0, 1, 48, 49))

        policy = CanonicalSparsePolicy(
            exact_first_steps=1,
            exact_last_steps=0,
            exact_layers=(0,),
            min_tokens=128,
            default_topk_ratio=0.15,
            step_topk_overrides={7: 0.35},
            layout_mode="morton3d",
        )
        self.assertAlmostEqual(policy.topk_for_step(3), 0.15)
        self.assertAlmostEqual(policy.topk_for_step(7), 0.35)
        self.assertTrue(policy.use_morton_3d)
        self.assertFalse(policy.direct_output)

    @unittest.skip("obsolete: kernel_fn path removed (direct delegation)")
    def test_patcher_numerical_parity_with_exact_sdpa_across_all_layout_modes(self):
        def exact_canonical_sdpa(q, k, v, *, plan, direct_output=True, **kwargs):
            out = (
                torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                )
                .transpose(1, 2)
                .contiguous()
            )
            if direct_output and plan.direct_sparse_start is not None:
                dest = plan.direct_scatter_indices()
                native = torch.empty_like(out)
                native[:, dest, :, :] = out
                return native, True
            return out, False

        layout = _mock_h3_layout()
        sigmas = [1.0, 0.9882, 0.9730, 0.9524, 0.9231, 0.8780, 0.8000, 0.6316, 0.0]
        torch.manual_seed(0)
        x = torch.randn(214, 16)
        base_model = _ToyModelPatcher(num_blocks=4)
        ref_out = base_model.run_step(x, sigmas[3], sigmas, layout)

        for mode in ("raster_direct", "raster_invperm", "morton3d"):
            policy = CanonicalSparsePolicy(
                exact_first_steps=1,
                exact_last_steps=1,
                exact_layers=(0,),
                min_tokens=128,
                default_topk_ratio=0.20,
                layout_mode=mode,
            )
            patcher = H3BlockSparsePatcher(policy, producer_chunk=64, kernel_fn=exact_canonical_sdpa)
            patched = patcher.patch(base_model)
            cand_out = patched.run_step(x, sigmas[3], sigmas, layout)
            self.assertTrue(torch.allclose(cand_out, ref_out, atol=1e-5), f"Parity failed for {mode}")

            sink = patched.model_options[BLOCK_SPARSE_RUNTIME_KEY]
            self.assertEqual(sink.total, 4)
            self.assertEqual(sink.exact, 1)
            self.assertEqual(sink.approximate, 3)

            patcher.telemetry.reset()
            _ = patched.run_step(x, sigmas[0], sigmas, layout)
            self.assertEqual(sink.exact, 4)
            self.assertEqual(sink.approximate, 0)

    def test_core_modules_strictly_model_agnostic_and_zero_sync(self):
        self.assertIn("canonical_bf16_sink_sparse", canonical_backend_names())
        core_dir = Path(__file__).resolve().parents[1] / "core"
        forbidden_models = re.compile(r"\b(minimax|h3|moss|qwen|wan|spark)\b", re.IGNORECASE)
        cold_fns = {"read_errors_cold", "last_error_cold", "resolve_step_index_cold", "_span_rel_l2_cold", "compute_layer_perturbation_cold"}
        forbidden_attrs = {"item", "cpu", "tolist", "unique", "equal"}

        for py_file in sorted(core_dir.glob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            self.assertEqual(forbidden_models.findall(src), [], f"Model name leaked in {py_file.name}")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name not in cold_fns:
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                            self.assertNotIn(
                                sub.func.attr,
                                forbidden_attrs,
                                f"Hot-path sync in {py_file.name}:{node.name}:{sub.lineno}",
                            )

if __name__ == "__main__":
    unittest.main()
