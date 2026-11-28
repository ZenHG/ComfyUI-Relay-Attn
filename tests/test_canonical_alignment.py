# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""L0 unit tests for non-64-aligned sink boundaries, 3D Morton alignment, and architectural guardrails."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
import sys
import types
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, r"I:\ComfyUI")

import torch
import torch.nn as nn

from adapters.h3_layout import H3LayoutAdapter, extract_h3_segment_spec
from core.contracts import (
    SegmentSpec,
    TelemetrySink,
    build_canonical_plan,
    morton_order_3d,
)


def _mock_h3_ref2v_layout(
    *,
    text_len: int = 1446,
    ref_img_len: int = 1393,
    audio_len: int = 414,
    latent_t: int = 37,
    latent_h: int = 48,
    latent_w: int = 84,
    include_signature: bool = True,
    include_position_ids: bool = True,
):
    """Build a lightweight stand-in matching ComfyUI MiniMaxH3 PackedLayout."""
    video_len = latent_t * (latent_h // 2) * (latent_w // 2)
    segments = []
    cursor = 0
    for kind, length in (
        ("text", text_len),
        ("ref_img", ref_img_len),
        ("audio", audio_len),
        ("video", video_len),
    ):
        if length > 0:
            segments.append((cursor, cursor + length, kind))
            cursor += length

    ns = types.SimpleNamespace(seq_len=cursor, segments=segments)
    if include_signature:
        ns.signature = (text_len, latent_t, latent_h, latent_w, audio_len // 2)
    if include_position_ids:
        pos = torch.zeros((cursor, 3), dtype=torch.float64)
        v_start = cursor - video_len
        t_grid = torch.arange(latent_t, dtype=torch.float64)
        h_grid = torch.arange(latent_h // 2, dtype=torch.float64)
        w_grid = torch.arange(latent_w // 2, dtype=torch.float64)
        tt, hh, ww = torch.meshgrid(t_grid, h_grid, w_grid, indexing="ij")
        pos[v_start:, 0] = tt.reshape(-1)
        pos[v_start:, 1] = hh.reshape(-1)
        pos[v_start:, 2] = ww.reshape(-1)
        ns.position_ids = pos
    return ns


class _DummyAttention(nn.Module):
    def __init__(self, hidden: int = 16, heads: int = 2, head_dim: int = 8):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.qkv_proj = nn.Linear(hidden, heads * head_dim * 3, bias=False)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()


class TestH3Non64AlignedBoundary(unittest.TestCase):
    """Verify real H3 corrected Ref2V non-64-multiple prefix alignment."""

    def test_h3_ref2v_exact_40549_boundary_and_zero_leakage(self):
        layout = _mock_h3_ref2v_layout()  # 1446 + 1393 + 414 + 37296 = 40549
        adapter = H3LayoutAdapter(block_size=64, q_block_size=128)
        options = {"minimax_h3_layout": layout}

        spec = adapter.extract_spec(options)
        self.assertIsNotNone(spec)
        self.assertEqual(spec.total_tokens, 40549)
        self.assertEqual(spec.sparse_span, (3253, 40549))
        self.assertEqual(spec.sparse_tokens, 37296)
        self.assertEqual(spec.exact_tokens, 3253)
        self.assertEqual(spec.merged_exact_kv_spans(), ((0, 3253),))
        self.assertEqual(spec.merged_exact_q_spans(), ((0, 3253),))
        self.assertEqual(spec.grid_shape_3d, (37, 24, 42))
        self.assertEqual(spec.aligned_sink_block_range(), (582, 634))

        plan = adapter.canonical_plan(options, device="cpu", use_morton_3d=False)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.aligned_sparse_tokens, 37248)
        self.assertEqual(plan.sparse_tail_tokens, 48)
        self.assertEqual(plan.exact_sink_tokens, 3301)  # 48 video tail + 3253 non-video
        self.assertEqual(plan.sink_block_range, (582, 634))
        self.assertEqual(plan.sink_q_block_range, (291, 317))
        self.assertEqual(plan.direct_sparse_start, 3253)
        self.assertFalse(plan.morton_ordered)

        # Verify spark_attn keyword translation
        kwargs = adapter.spark_kwargs(plan, direct_output=True)
        self.assertEqual(
            kwargs,
            {
                "video_tokens": 37296,
                "sink_blocks": [582, 634],
                "sink_q": [582, 634],
                "video_start": 3253,
            },
        )

        # Every non-video token (especially the 53 non-64-aligned audio tail tokens [3200..3253))
        # MUST map to canonical index >= 37296 >= aligned_sparse_tokens (37248).
        non_video_native = torch.arange(0, 3253, dtype=torch.long)
        non_video_canon = plan.inv_perm[non_video_native]
        self.assertGreaterEqual(int(non_video_canon.min().item()), 37296)
        self.assertGreaterEqual(int((non_video_canon // 64).min().item()), 582)
        self.assertGreaterEqual(int((non_video_canon // 128).min().item()), 291)

        # Specifically audit the 53 unaligned audio tokens [3200, 3253)
        unaligned_audio_canon = plan.inv_perm[3200:3253]
        self.assertEqual(unaligned_audio_canon.numel(), 53)
        self.assertTrue(bool((unaligned_audio_canon >= plan.aligned_sparse_tokens).all()))

        # The 48 trailing video tokens [40501, 40549) also land in Exact Sink block 582
        video_tail_canon = plan.inv_perm[40501:40549]
        self.assertTrue(bool((video_tail_canon == torch.arange(37248, 37296)).all()))
        self.assertTrue(bool(((video_tail_canon // 64) == 582).all()))

        # All sparse-zone tokens [0, 37248) belong strictly to native video [3253, 40501)
        sparse_native = plan.perm[: plan.aligned_sparse_tokens]
        self.assertTrue(bool((sparse_native >= 3253).all()))
        self.assertTrue(bool((sparse_native < 40501).all()))

    def test_h3_image_model_without_audio_and_cpu_position_fallback(self):
        layout = _mock_h3_ref2v_layout(
            text_len=257,
            ref_img_len=513,
            audio_len=0,
            latent_t=1,
            latent_h=64,
            latent_w=64,
            include_signature=False,
            include_position_ids=True,
        )
        spec = extract_h3_segment_spec(layout)
        self.assertEqual(spec.total_tokens, 257 + 513 + 1024)
        self.assertEqual(spec.sparse_span, (770, 1794))
        self.assertEqual(spec.grid_shape_3d, (1, 32, 32))
        plan = spec.build_canonical_plan(device="cpu")
        self.assertEqual(plan.aligned_sparse_tokens, 1024)
        self.assertEqual(plan.sink_block_range, (16, math.ceil(1794 / 64)))
        self.assertEqual(plan.direct_sparse_start, 770)


class TestRemainderSweepAndDirectScatter(unittest.TestCase):
    """Exhaustive non-64 / non-128 remainder sweep and direct scatter equivalence."""

    def test_exhaustive_remainder_sweep(self):
        prefix_mods = (0, 1, 13, 53, 63)
        sparse_mods = (0, 1, 48, 63, 64, 65, 127)
        suffix_lens = (0, 17, 64)

        for p_mod in prefix_mods:
            prefix = 64 + p_mod if p_mod > 0 else 0
            for s_mod in sparse_mods:
                n_sparse = 256 + s_mod
                for suffix in suffix_lens:
                    total = prefix + n_sparse + suffix
                    s0, s1 = prefix, prefix + n_sparse
                    for align_q in (True, False):
                        plan = build_canonical_plan(
                            total,
                            (s0, s1),
                            block_size=64,
                            q_block_size=128,
                            align_to_q_block=align_q,
                        )
                        arange_s = torch.arange(total, dtype=torch.long)
                        self.assertTrue(torch.equal(plan.inv_perm[plan.perm], arange_s))
                        self.assertTrue(torch.equal(plan.perm[plan.inv_perm], arange_s))

                        unit = 128 if align_q else 64
                        self.assertEqual(plan.aligned_sparse_tokens % unit, 0)
                        self.assertEqual(plan.sink_block_range[0] * 64, plan.aligned_sparse_tokens)
                        if align_q:
                            self.assertEqual(plan.sink_q_block_range[0] * 128, plan.aligned_sparse_tokens)

                        if prefix > 0:
                            pre_canon = plan.inv_perm[:s0]
                            self.assertTrue(bool((pre_canon >= plan.aligned_sparse_tokens).all()))
                            self.assertTrue(bool(((pre_canon // 64) >= plan.sink_block_range[0]).all()))
                        if suffix > 0:
                            suf_canon = plan.inv_perm[s1:]
                            self.assertTrue(bool((suf_canon >= plan.aligned_sparse_tokens).all()))
                            self.assertTrue(bool(((suf_canon // 64) >= plan.sink_block_range[0]).all()))

                        dest = plan.direct_scatter_indices()
                        self.assertTrue(torch.equal(dest, plan.perm))
                        x_native = torch.randn(1, total, 4)
                        x_canon = plan.to_canonical(x_native, seq_dim=1)
                        out_inv = plan.from_canonical(x_canon, seq_dim=1)
                        out_scatter = torch.empty_like(x_native)
                        out_scatter[:, dest, :] = x_canon
                        self.assertTrue(torch.equal(out_inv, x_native))
                        self.assertTrue(torch.equal(out_scatter, x_native))

    def test_short_sparse_span_below_alignment_becomes_all_exact(self):
        plan = build_canonical_plan(300, (53, 150), block_size=64, q_block_size=128, align_to_q_block=True)
        self.assertEqual(plan.aligned_sparse_tokens, 0)
        self.assertEqual(plan.sink_block_range, (0, math.ceil(300 / 64)))
        self.assertEqual(plan.sink_q_block_range, (0, math.ceil(300 / 128)))

    def test_none_sparse_span_is_identity_exact(self):
        plan = build_canonical_plan(517, None, block_size=64, q_block_size=128)
        self.assertTrue(torch.equal(plan.perm, torch.arange(517)))
        self.assertEqual(plan.sink_block_range, (0, 9))
        self.assertIsNone(plan.direct_sparse_start)


class TestMorton3DAndChunkedProducer(unittest.TestCase):
    """Verify 3D Morton Z-order bijection, locality gain, and chunked QKV parity."""

    def test_morton_3d_h3_grid_bijection_and_locality(self):
        t, h, w = 37, 24, 42
        order = morton_order_3d(t, h, w)
        n = t * h * w
        self.assertEqual(order.shape, (n,))
        self.assertTrue(torch.equal(order.sort().values, torch.arange(n, dtype=torch.long)))

        def mean_intra_block_l1(perm_idx: torch.Tensor) -> float:
            trimmed = perm_idx[: (n // 64) * 64].view(-1, 64)
            ct = trimmed // (h * w)
            rem = trimmed % (h * w)
            ch = rem // w
            cw = rem % w
            coords = torch.stack((ct, ch, cw), dim=-1).float()
            centroid = coords.mean(dim=1, keepdim=True)
            return float((coords - centroid).abs().sum(dim=-1).mean().item())

        raster_dist = mean_intra_block_l1(torch.arange(n, dtype=torch.long))
        morton_dist = mean_intra_block_l1(order)
        self.assertLess(morton_dist, raster_dist * 0.5)

        layout = _mock_h3_ref2v_layout()
        adapter = H3LayoutAdapter()
        plan = adapter.canonical_plan({"minimax_h3_layout": layout}, device="cpu", use_morton_3d=True)
        self.assertTrue(plan.morton_ordered)
        self.assertIsNone(plan.direct_sparse_start)
        self.assertEqual(plan.sink_block_range, (582, 634))
        self.assertTrue(bool((plan.inv_perm[:3253] >= 37296).all()))
        self.assertEqual(adapter.spark_kwargs(plan, direct_output=True)["video_start"], 0)

    def test_chunked_qkv_produce_matches_full_materialization(self):
        layout = _mock_h3_ref2v_layout(
            text_len=53,
            ref_img_len=19,
            audio_len=14,
            latent_t=2,
            latent_h=16,
            latent_w=16,
        )
        adapter = H3LayoutAdapter(block_size=64, q_block_size=128, producer_chunk=64)
        attn = _DummyAttention(hidden=16, heads=2, head_dim=8)
        x = torch.randn(214, 16)
        rope_freqs = torch.randn(1, 214, 1, 4, 2, 2)

        for use_morton in (False, True):
            plan = adapter.canonical_plan({"minimax_h3_layout": layout}, device="cpu", use_morton_3d=use_morton)
            seen_freqs = []

            def capture_rope(qc, kc, freqs, q_norm, k_norm, q_dst, k_dst):
                seen_freqs.append(freqs.clone())
                q_dst.copy_(q_norm(qc))
                k_dst.copy_(k_norm(kc))

            q_chunk, k_chunk, v_chunk = adapter.chunked_qkv_produce(
                attn, x, rope_freqs, plan, rms_rope_fn=capture_rope
            )

            q_ref, k_ref, v_ref = attn.qkv_proj(x).split(16, dim=-1)
            q_ref = plan.to_canonical(q_ref.view(1, 214, 2, 8), seq_dim=1)
            k_ref = plan.to_canonical(k_ref.view(1, 214, 2, 8), seq_dim=1)
            v_ref = plan.to_canonical(v_ref.view(1, 214, 2, 8), seq_dim=1)
            freqs_ref = plan.to_canonical(rope_freqs, seq_dim=1)

            self.assertTrue(torch.allclose(q_chunk, q_ref, atol=1e-6))
            self.assertTrue(torch.allclose(k_chunk, k_ref, atol=1e-6))
            self.assertTrue(torch.allclose(v_chunk, v_ref, atol=1e-6))
            self.assertTrue(torch.equal(torch.cat(seen_freqs, dim=1), freqs_ref))


class TestValidationAndL0StaticGuardrails(unittest.TestCase):
    """Error handling plus AST/regex enforcement of core architectural redlines."""

    def test_invalid_layouts_raise_value_error(self):
        with self.assertRaises(ValueError):
            SegmentSpec(
                total_tokens=256,
                exact_kv_spans=((0, 100),),
                exact_q_spans=((0, 100),),
                sparse_span=(80, 256),
            )
        bad_layout = types.SimpleNamespace(seq_len=200, segments=[(0, 50, "text"), (60, 200, "video")])
        with self.assertRaises(ValueError):
            extract_h3_segment_spec(bad_layout)
        self.assertIsNone(H3LayoutAdapter().extract_spec({}))

    def test_telemetry_sink_async_record_and_cold_read(self):
        sink = TelemetrySink(max_error_events=4)
        for idx in range(6):
            sink.record_error_tensor(torch.tensor(float(idx) * 0.01))
        self.assertAlmostEqual(sink.last_error_cold(), 0.05, places=6)
        self.assertEqual(len(sink.read_errors_cold()), 4)
        sink.reset()
        self.assertEqual(sink.read_errors_cold(), [])
        self.assertEqual(sink.last_error_cold(), 0.0)

    def test_core_contracts_model_agnostic_and_hot_path_zero_sync(self):
        contracts_path = Path(__file__).resolve().parents[1] / "core" / "contracts.py"
        source = contracts_path.read_text(encoding="utf-8")

        forbidden_models = re.compile(r"\b(minimax|h3|moss|qwen|wan|spark)\b", re.IGNORECASE)
        matches = forbidden_models.findall(source)
        self.assertEqual(
            matches,
            [],
            f"core/contracts.py must be model-agnostic, found forbidden tokens: {matches}",
        )

        tree = ast.parse(source)
        cold_methods = {"read_errors_cold", "last_error_cold", "resolve_step_index_cold"}
        forbidden_attrs = {"item", "cpu", "tolist", "unique", "equal"}
        violations: list[str] = []

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in cold_methods:
                    continue
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        if sub.func.attr in forbidden_attrs:
                            violations.append(f"{node.name}:{sub.lineno} calls .{sub.func.attr}()")

        self.assertEqual(violations, [], f"Hot-path sync violations found: {violations}")


if __name__ == "__main__":
    unittest.main()
