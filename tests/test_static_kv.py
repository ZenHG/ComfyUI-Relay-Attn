from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from lib.static_kv import StaticKVCache, StaticKVCacheMiss


def exact_attention(q, k, v, heads, mask=None, **kwargs):
    input_ndim = q.ndim
    if input_ndim == 3:
        batch, tokens, width = q.shape
        head_dim = width // heads
        q = q.reshape(batch, tokens, heads, head_dim).transpose(1, 2)
        k = k.reshape(batch, k.shape[1], heads, head_dim).transpose(1, 2)
        v = v.reshape(batch, v.shape[1], heads, head_dim).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    if input_ndim == 3 and not kwargs.get("skip_output_reshape", False):
        out = out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)
    return out


class StaticKVCacheTests(unittest.TestCase):
    def test_invalid_cache_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            StaticKVCache(prefix_tokens=-1)
        with self.assertRaises(ValueError):
            StaticKVCache(prefix_tokens=2, refresh_every=0)
        with self.assertRaises(ValueError):
            StaticKVCache(prefix_tokens=2, max_bytes=-1)

    def test_static_kv_reuse_matches_full_attention_when_dynamic_tokens_change(self):
        torch.manual_seed(7)
        prefix_q = torch.randn(1, 2, 8)
        prefix_k = torch.randn_like(prefix_q)
        prefix_v = torch.randn_like(prefix_q)
        dynamic_q = torch.randn(1, 4, 8)
        dynamic_k = torch.randn_like(dynamic_q)
        dynamic_v = torch.randn_like(dynamic_q)
        cache = StaticKVCache(prefix_tokens=2, refresh_every=2)

        out0, reused0 = cache.run(
            torch.cat((prefix_q, dynamic_q), dim=1),
            torch.cat((prefix_k, dynamic_k), dim=1),
            torch.cat((prefix_v, dynamic_v), dim=1),
            heads=2,
            exact_fn=exact_attention,
            block_index=0,
            step_index=0,
        )
        dynamic_q = torch.randn_like(dynamic_q)
        dynamic_k = torch.randn_like(dynamic_k)
        dynamic_v = torch.randn_like(dynamic_v)
        q = torch.cat((prefix_q, dynamic_q), dim=1)
        k = torch.cat((prefix_k, dynamic_k), dim=1)
        v = torch.cat((prefix_v, dynamic_v), dim=1)

        out1, reused1 = cache.run(
            q,
            k,
            v,
            heads=2,
            exact_fn=exact_attention,
            block_index=0,
            step_index=1,
        )

        self.assertFalse(reused0)
        self.assertTrue(reused1)
        torch.testing.assert_close(out1, exact_attention(q, k, v, heads=2))

    def test_active_only_reuse_prepends_cached_static_kv(self):
        torch.manual_seed(31)
        prefix_q = torch.randn(1, 2, 8)
        prefix_k = torch.randn_like(prefix_q)
        prefix_v = torch.randn_like(prefix_q)
        active_q = torch.randn(1, 4, 8)
        active_k = torch.randn_like(active_q)
        active_v = torch.randn_like(active_q)
        cache = StaticKVCache(prefix_tokens=2, refresh_every=2)
        cache.run(
            torch.cat((prefix_q, active_q), dim=1),
            torch.cat((prefix_k, active_k), dim=1),
            torch.cat((prefix_v, active_v), dim=1),
            2,
            exact_attention,
            0,
            0,
        )
        active_q = torch.randn_like(active_q)
        active_k = torch.randn_like(active_k)
        active_v = torch.randn_like(active_v)

        out, reused = cache.run_active(active_q, active_k, active_v, 2, exact_attention, 0)

        expected = exact_attention(active_q, torch.cat((prefix_k, active_k), dim=1), torch.cat((prefix_v, active_v), dim=1), 2)
        self.assertTrue(reused)
        torch.testing.assert_close(out, expected)

    def test_step_zero_refresh_keeps_all_block_entries(self):
        q = torch.randn(1, 6, 8)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        cache = StaticKVCache(prefix_tokens=2, refresh_every=2)
        cache.run(q, k, v, 2, exact_attention, 0, 0)
        cache.run(q, k, v, 2, exact_attention, 1, 0)

        _, reused0 = cache.run_active(q[:, 2:], k[:, 2:], v[:, 2:], 2, exact_attention, 0)
        _, reused1 = cache.run_active(q[:, 2:], k[:, 2:], v[:, 2:], 2, exact_attention, 1)

        self.assertTrue(reused0)
        self.assertTrue(reused1)

    def test_active_only_without_cache_fails_closed(self):
        q = torch.randn(1, 4, 8)
        cache = StaticKVCache(prefix_tokens=2, refresh_every=2)

        with self.assertRaises(StaticKVCacheMiss):
            cache.run_active(q, q, q, 2, exact_attention, 0)

    def test_four_dimensional_layout_follows_the_refresh_schedule(self):
        torch.manual_seed(23)
        prefix_q = torch.randn(1, 2, 2, 4)
        prefix_k = torch.randn_like(prefix_q)
        prefix_v = torch.randn_like(prefix_q)
        dynamic_q = torch.randn(1, 2, 4, 4)
        dynamic_k = torch.randn_like(dynamic_q)
        dynamic_v = torch.randn_like(dynamic_q)
        cache = StaticKVCache(prefix_tokens=2, refresh_every=2)

        tensors = (
            torch.cat((prefix_q, dynamic_q), dim=2),
            torch.cat((prefix_k, dynamic_k), dim=2),
            torch.cat((prefix_v, dynamic_v), dim=2),
        )
        _, reused0 = cache.run(*tensors, 2, exact_attention, 0, 0)
        dynamic_q = torch.randn_like(dynamic_q)
        tensors = (
            torch.cat((prefix_q, dynamic_q), dim=2),
            torch.cat((prefix_k, dynamic_k), dim=2),
            torch.cat((prefix_v, dynamic_v), dim=2),
        )
        out1, reused1 = cache.run(*tensors, 2, exact_attention, 0, 1)
        _, reused2 = cache.run(*tensors, 2, exact_attention, 0, 2)

        self.assertEqual((reused0, reused1, reused2), (False, True, False))
        torch.testing.assert_close(out1, exact_attention(*tensors, 2))

    def test_unsupported_cache_contract_falls_back_to_full_attention(self):
        q = torch.randn(1, 1, 8)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        cache = StaticKVCache(prefix_tokens=2, refresh_every=2)

        out, reused = cache.run(q, k, v, 2, exact_attention, 0, 0)

        self.assertFalse(reused)
        torch.testing.assert_close(out, exact_attention(q, k, v, 2))

    def test_token_shape_change_invalidates_the_cached_block(self):
        torch.manual_seed(29)
        cache = StaticKVCache(prefix_tokens=2, refresh_every=3)
        q = torch.randn(1, 6, 8)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        cache.run(q, k, v, 2, exact_attention, 0, 0)
        q = torch.cat((q, torch.zeros(1, 2, 8)), dim=1)
        k = torch.cat((k, torch.zeros(1, 2, 8)), dim=1)
        v = torch.cat((v, torch.zeros(1, 2, 8)), dim=1)

        out, reused = cache.run(q, k, v, 2, exact_attention, 0, 1)

        self.assertFalse(reused)
        torch.testing.assert_close(out, exact_attention(q, k, v, 2))

    def test_budget_smaller_than_one_block_disables_caching(self):
        torch.manual_seed(17)
        q = torch.randn(1, 6, 8)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        cache = StaticKVCache(prefix_tokens=2, refresh_every=2, max_bytes=1)

        _, reused0 = cache.run(q, k, v, 2, exact_attention, 0, 0)
        _, reused1 = cache.run(q, k, v, 2, exact_attention, 0, 1)

        self.assertFalse(reused0)
        self.assertFalse(reused1)

    def test_prefix_qkv_changes_invalidate_the_cached_block(self):
        for changed in ("q", "k", "v"):
            with self.subTest(changed=changed):
                torch.manual_seed(11)
                prefix = {name: torch.randn(1, 2, 8) for name in ("q", "k", "v")}
                dynamic = {name: torch.randn(1, 4, 8) for name in ("q", "k", "v")}
                cache = StaticKVCache(prefix_tokens=2, refresh_every=3)

                tensors = {name: torch.cat((prefix[name], dynamic[name]), dim=1) for name in prefix}
                cache.run(tensors["q"], tensors["k"], tensors["v"], 2, exact_attention, 0, 0)
                prefix[changed][0, 0, 0] += 1.0
                tensors = {name: torch.cat((prefix[name], dynamic[name]), dim=1) for name in prefix}

                out, reused = cache.run(tensors["q"], tensors["k"], tensors["v"], 2, exact_attention, 0, 1)

                self.assertFalse(reused)
                torch.testing.assert_close(out, exact_attention(tensors["q"], tensors["k"], tensors["v"], 2))


if __name__ == "__main__":
    unittest.main()
