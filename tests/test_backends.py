from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import PropertyMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, r"I:\ComfyUI")

import torch
import lib.backends as backends


class TomeBackendTests(unittest.TestCase):
    def test_merges_qkv_tokens_then_restores_the_original_sequence(self):
        q = torch.randn(1, 16, 8)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        seen = {}

        def attention(q, k, v, heads, **kwargs):
            seen["tokens"] = q.shape[1]
            return q

        with patch.object(backends, "bipartite_soft_matching_random2d", wraps=backends.bipartite_soft_matching_random2d) as matching:
            with patch.object(backends.comfy_attention, "attention_pytorch", attention):
                out = backends.attention_tome(
                    q,
                    k,
                    v,
                    heads=2,
                    token_ratio=0.5,
                    transformer_options={"original_shape": (1, 1, 4, 4)},
                )
        self.assertEqual(seen["tokens"], 8)
        self.assertEqual(tuple(out.shape), tuple(q.shape))
        self.assertTrue(matching.call_args.kwargs["no_rand"])

    def test_tome_uses_a_generic_grid_when_original_shape_is_missing(self):
        q = torch.randn(1, 16, 8)
        seen = {}

        def attention(q, k, v, heads, **kwargs):
            seen["tokens"] = q.shape[1]
            return q

        with patch.object(backends.comfy_attention, "attention_pytorch", attention):
            out = backends.attention_tome(q, q, q, heads=2, token_ratio=0.5)
        self.assertEqual(seen["tokens"], 8)
        self.assertEqual(tuple(out.shape), tuple(q.shape))

    def test_tome_registry_exposes_the_token_merge_adapter(self):
        backend = backends.get_approximate_backend("tome", token_ratio=0.3)
        self.assertTrue(callable(backend))


class SolBackendTests(unittest.TestCase):
    def test_adapts_comfy_layout_and_passes_routing_parameters(self):
        q = torch.randn(1, 256, 256, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        seen = {}

        def kernel(q, k, v, **kwargs):
            seen["shape"] = tuple(q.shape)
            seen["tau"] = kwargs["tau"]
            seen["topk_ratio"] = kwargs["topk_ratio"]
            seen["token_aug"] = kwargs["token_aug"]
            return q

        fake_kitchen = type("Kitchen", (), {"sol_attn_is_available": staticmethod(lambda: True), "sol_attn": staticmethod(kernel)})
        with patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True):
            with patch.object(backends, "comfy_kitchen", fake_kitchen):
                out = backends.attention_sol(q, k, v, 2, tau=1.3, topk_ratio=0.25, extra_tokens=256)
        torch.testing.assert_close(out, q)
        self.assertEqual(seen["shape"], (1, 256, 2, 128))
        self.assertEqual(seen["tau"], 1.3)
        self.assertEqual(seen["topk_ratio"], 0.25)
        self.assertEqual(seen["token_aug"], 256)

    def test_sol_registry_exposes_the_kitchen_adapter(self):
        backend = backends.get_approximate_backend("sol", topk=0.25, tau=1.3)
        self.assertTrue(callable(backend))


class WindowSparseBackendTests(unittest.TestCase):
    def test_builds_block_local_mask_and_restores_output_layout(self):
        q = torch.randn(1, 256, 256, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        seen = {}

        def kernel(q, k, v, **kwargs):
            seen["mask"] = kwargs["mask_id"].clone()
            return q

        with patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True):
            with patch.object(backends, "block_sparse_sage2_attn_cuda", kernel):
                out = backends.attention_window_sparse(q, k, v, 2, window_size=0)
        torch.testing.assert_close(out, q)
        expected = torch.tensor(
            [
                [
                    [[1, 1, 0, 0], [0, 0, 1, 1]],
                    [[1, 1, 0, 0], [0, 0, 1, 1]],
                ]
            ],
            dtype=torch.int8,
        )
        torch.testing.assert_close(seen["mask"], expected)

    def test_window_sparse_registry_exposes_the_block_sparse_adapter(self):
        backend = backends.get_approximate_backend("window_sparse", window_size=64)
        self.assertTrue(callable(backend))


class SpargeBackendTests(unittest.TestCase):
    def test_adapts_comfy_layout_and_restores_output_layout(self):
        q = torch.randn(1, 256, 256, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        seen = {}

        def kernel(q, k, v, **kwargs):
            seen["shape"] = tuple(q.shape)
            seen["layout"] = kwargs.get("tensor_layout")
            return q

        with patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True):
            with patch.object(backends, "spas_sage2_attn_meansim_topk_cuda", kernel):
                out = backends.attention_sparge(q, k, v, 2, topk=0.5)
        torch.testing.assert_close(out, q)
        self.assertEqual(seen["shape"], (1, 2, 256, 128))
        self.assertEqual(seen["layout"], "HND")


if __name__ == "__main__":
    unittest.main()
