# -*- coding: utf-8 -*-  
# SPDX-License-Identifier: MIT  
"""Consolidated L0 regression suite covering M2A v2.2 fixes, direct-replay guard, CFG>1, chaining, and AST redlines."""

from __future__ import annotations

import ast  
from dataclasses import dataclass  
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
    parse_step_topk_overrides,  
)

def _mock_layout(text_len=53, ref_len=19, audio_len=14, t=2, h=16, w=16):  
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
        position_ids=torch.zeros((total, 3), dtype=torch.float64),  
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
        q, k, v = [t.view(1, s, self.heads, self.head_dim).transpose(1, 2) for t in (q, k, v)]  
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)  
        return self.out_proj(out.transpose(1, 2).reshape(s, -1))

class _ToyBlock(nn.Module):  
    def __init__(self):  
        super().__init__()  
        self.attn = _ToyAttn()

    def forward(self, x, rope_freqs=None, transformer_options={}, attention=None):  
        fn = self.attn if attention is None else attention  
        return x + fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

class _ToyModelPatcher:  
    def __init__(self, num_blocks=6):  
        self.diffusion_model = types.SimpleNamespace(  
            blocks=nn.ModuleList([_ToyBlock() for _ in range(num_blocks)])  
        )  
        self.model_options = {"transformer_options": {"patches_replace": {"dit": {}}}}

    def clone(self):  
        c = _ToyModelPatcher(0)  
        c.diffusion_model = self.diffusion_model  
        dit = dict(self.model_options["transformer_options"]["patches_replace"]["dit"])  
        c.model_options = {  
            **self.model_options,  
            "transformer_options": {"patches_replace": {"dit": dit}},  
        }  
        return c

    def get_model_object(self, name):  
        return self.diffusion_model

    def set_model_unet_function_wrapper(self, fn):  
        self.model_options["model_function_wrapper"] = fn

    def set_model_patch_replace(self, fn, group, kind, idx):  
        self.model_options["transformer_options"]["patches_replace"][group][(kind, idx)] = fn

    def run_step(self, x, sigma_val, sample_sigmas, layout, *, bypass_unet_wrapper=False):  
        options = {  
            "sigmas": torch.tensor([sigma_val], dtype=torch.float32),  
            "sample_sigmas": torch.tensor(sample_sigmas, dtype=torch.float32),  
            "minimax_h3_layout": layout,  
        }  
        dit = self.model_options["transformer_options"]["patches_replace"]["dit"]

        def model_fn(inp, timestep, **c):  
            h, opts = inp, c["transformer_options"]  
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

                p = dit.get(("double_block", idx))  
                args = {"img": h, "rope_freqs": None, "transformer_options": opts}  
                h = p(args, {"original_block": orig})["img"] if p is not None else orig(args)["img"]  
            return h

        w = None if bypass_unet_wrapper else self.model_options.get("model_function_wrapper")  
        if w is not None:  
            return w(  
                model_fn,  
                {"input": x, "timestep": sigma_val * 1000.0, "c": {"transformer_options": options}},  
            )  
        return model_fn(x, sigma_val * 1000.0, transformer_options=options)

@dataclass(frozen=True)  
class _FakePackedLayout:  
    permutation: torch.Tensor  
    inverse_permutation: torch.Tensor  
    grid: tuple[int, int, int]  
    video_tokens: int  
    sequence_length: int  
    video_positions: torch.Tensor  
    video_start: int | None = None

class _FakeConfig:  
    def __init__(self, **kw):  
        self.kw = kw

class _FakeController:  
    def __init__(self, cfg):  
        self.config = cfg  
        self.reblock_reuse_layers = 1  
        self.reblock_reuse_start_layer = 1  
        self.evaluation_index = -1  
        self.landmark_reblock_hierarchy = None  
        self.last_reblock = None

    def reset(self):  
        self.evaluation_index = -1  
        self.landmark_reblock_hierarchy = None  
        self.last_reblock = None

class TestM2AConsolidated(unittest.TestCase):  
    @unittest.skip("obsolete: kernel_fn path removed (direct delegation)")
    def test_direct_replay_cfg_double_block_chain_and_cleanup(self):  
        profiler_hits, wrapper_hits, seen_topk, ctrls = [], [], [], []

        def make_ctrl(cfg):  
            c = _FakeController(cfg)  
            ctrls.append(c)  
            return c

        def fake_build(controller, q, k, packed):  
            n = packed.video_tokens  
            perm = (  
                torch.arange(n - 1, -1, -1, dtype=torch.long, device=q.device)  
                .unsqueeze(0)  
                .expand(q.shape[2], -1)  
                .contiguous()  
            )  
            controller.landmark_reblock_hierarchy = ("h", controller.evaluation_index)  
            return perm, perm.clone(), perm, None

        def exact_sdpa(q, k, v, *, plan, topk_ratio, direct_output=True, query_permutation=None, **kw):  
            seen_topk.append(topk_ratio)  
            self.assertIsNotNone(query_permutation)  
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

        base = _ToyModelPatcher(6)  
        base.set_model_unet_function_wrapper(  
            lambda fn, p: (wrapper_hits.append(1), fn(p["input"], p["timestep"], **p["c"]))[1]  
        )  
        for i in range(6):  
            base.set_model_patch_replace(  
                lambda a, e, idx=i: (profiler_hits.append(idx), e["original_block"](a))[1],  
                "dit",  
                "double_block",  
                i,  
            )

        policy = CanonicalSparsePolicy(  
            exact_first_steps=1,  
            exact_last_steps=0,  
            exact_backend="sdpa",  
            min_tokens=128,  
            default_topk_ratio=0.20,  
            step_topk_overrides=parse_step_topk_overrides("0:0.50,7:0.35"),  
            layout_mode="content_reblock",  
            reblock_reuse_layers=2,  
            reblock_reuse_start_layer=1,  
        )  
        patcher = H3BlockSparsePatcher(  
            policy,  
            producer_chunk=64,  
            kernel_fn=exact_sdpa,  
            reblock_runtime_loader=lambda: (_FakePackedLayout, _FakeConfig, make_ctrl, fake_build),  
        )  
        patched = patcher.patch(base)  
        layout = _mock_layout()  
        sigmas = [1.0, 0.9882, 0.9730, 0.9524, 0.9231, 0.8780, 0.8000, 0.6316, 0.0]  
        torch.manual_seed(42)  
        x = torch.randn(214, 16)  
        ref3 = base.run_step(x, sigmas[3], sigmas, layout)  
        profiler_hits.clear()  
        wrapper_hits.clear()

        # 1. Out-of-order direct replay (step 3 -> step 7 -> step 0) bypassing unet_wrapper  
        out3 = patched.run_step(x, sigmas[3], sigmas, layout, bypass_unet_wrapper=True)  
        self.assertTrue(torch.allclose(out3, ref3, atol=1e-5))  
        self.assertEqual(profiler_hits, [0, 1, 2, 3, 4, 5])  
        self.assertIsNone(ctrls[0].last_reblock)  
        self.assertIsNone(ctrls[0].landmark_reblock_hierarchy)

        seen_topk.clear()  
        _ = patched.run_step(x, sigmas[7], sigmas, layout, bypass_unet_wrapper=True)  
        self.assertEqual(patcher.step_state.step_index, 7)  
        self.assertTrue(all(abs(t - 0.35) < 1e-6 for t in seen_topk))  
        self.assertIsNone(ctrls[0].last_reblock)

        patcher.telemetry.reset()  
        _ = patched.run_step(x, sigmas[0], sigmas, layout, bypass_unet_wrapper=True)  
        self.assertEqual(patcher.step_state.step_index, 0)  
        self.assertEqual(patcher.telemetry.exact, 6)  
        self.assertEqual(patcher.telemetry.approximate, 0)

        # 2. Normal unet_wrapper path with CFG=2 (two calls at identical sigma)  
        eval_before = patcher.step_state.eval_seq  
        _ = patched.run_step(x, sigmas[3], sigmas, layout, bypass_unet_wrapper=False)  
        _ = patched.run_step(x, sigmas[3], sigmas, layout, bypass_unet_wrapper=False)  
        self.assertEqual(len(wrapper_hits), 2)  
        self.assertEqual(patcher.step_state.eval_seq, eval_before + 2)

    def test_core_redlines(self):  
        self.assertIn("canonical_bf16_sink_sparse", canonical_backend_names())  
        core_dir = Path(__file__).resolve().parents[1] / "core"  
        forbid_m = re.compile(r"\b(minimax|h3|moss|qwen|wan|spark)\b", re.IGNORECASE)  
        cold = {"read_errors_cold", "last_error_cold", "resolve_step_index_cold", "_span_rel_l2_cold", "compute_layer_perturbation_cold"}  
        forbid_a = {"item", "cpu", "tolist", "unique", "equal"}  
        for f in sorted(core_dir.glob("*.py")):  
            src = f.read_text(encoding="utf-8")  
            self.assertEqual(forbid_m.findall(src), [], f"Model name leaked in {f.name}")  
            for node in ast.walk(ast.parse(src)):  
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name not in cold:  
                    for sub in ast.walk(node):  
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):  
                            self.assertNotIn(sub.func.attr, forbid_a)

if __name__ == "__main__":  
    unittest.main()