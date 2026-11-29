from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from lib.segment_kv import SegmentKVCache, SegmentKVCacheMiss


def exact_attention(q, k, v, heads, mask=None, **kwargs):
    batch, q_tokens, width = q.shape
    head_dim = width // heads
    q = q.reshape(batch, q_tokens, heads, head_dim).transpose(1, 2)
    k = k.reshape(batch, k.shape[1], heads, head_dim).transpose(1, 2)
    v = v.reshape(batch, v.shape[1], heads, head_dim).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out.transpose(1, 2).reshape(batch, q_tokens, width)


class SegmentKVCacheTests(unittest.TestCase):
    def test_middle_segment_reuse_restores_full_kv_order(self):
        torch.manual_seed(41)
        text_q = torch.randn(1, 2, 8)
        text_k = torch.randn_like(text_q)
        text_v = torch.randn_like(text_q)
        ref_q = torch.randn(1, 2, 8)
        ref_k = torch.randn_like(ref_q)
        ref_v = torch.randn_like(ref_q)
        target_q = torch.randn(1, 2, 8)
        target_k = torch.randn_like(target_q)
        target_v = torch.randn_like(target_q)
        cache = SegmentKVCache(segment_start=2, segment_stop=4, refresh_every=2)
        cache.run(
            torch.cat((text_q, ref_q, target_q), dim=1),
            torch.cat((text_k, ref_k, target_k), dim=1),
            torch.cat((text_v, ref_v, target_v), dim=1),
            2,
            exact_attention,
            0,
            0,
        )
        text_q = torch.randn_like(text_q)
        text_k = torch.randn_like(text_k)
        text_v = torch.randn_like(text_v)
        target_q = torch.randn_like(target_q)
        target_k = torch.randn_like(target_k)
        target_v = torch.randn_like(target_v)
        active_q = torch.cat((text_q, target_q), dim=1)
        active_k = torch.cat((text_k, target_k), dim=1)
        active_v = torch.cat((text_v, target_v), dim=1)

        out, reused = cache.run_active(active_q, active_k, active_v, 2, exact_attention, 0)

        expected = exact_attention(
            active_q,
            torch.cat((text_k, ref_k, target_k), dim=1),
            torch.cat((text_v, ref_v, target_v), dim=1),
            2,
        )
        self.assertTrue(reused)
        torch.testing.assert_close(out, expected)

    def test_budget_smaller_than_segment_disables_cache(self):
        q = torch.randn(1, 6, 8)
        cache = SegmentKVCache(segment_start=2, segment_stop=4, max_bytes=1)
        cache.run(q, q, q, 2, exact_attention, 0, 0)
        active = torch.cat((q[:, :2], q[:, 4:]), dim=1)
        with self.assertRaises(SegmentKVCacheMiss):
            cache.run_active(active, active, active, 2, exact_attention, 0)

    def test_step_zero_refresh_keeps_all_blocks(self):
        q = torch.randn(1, 6, 8)
        cache = SegmentKVCache(segment_start=2, segment_stop=4)
        cache.run(q, q, q, 2, exact_attention, 0, 0)
        cache.run(q, q, q, 2, exact_attention, 1, 0)
        active = torch.cat((q[:, :2], q[:, 4:]), dim=1)
        self.assertTrue(cache.run_active(active, active, active, 2, exact_attention, 0)[1])
        self.assertTrue(cache.run_active(active, active, active, 2, exact_attention, 1)[1])

    def test_active_without_cache_fails_closed(self):
        q = torch.randn(1, 4, 8)
        cache = SegmentKVCache(segment_start=2, segment_stop=4)
        with self.assertRaises(SegmentKVCacheMiss):
            cache.run_active(q, q, q, 2, exact_attention, 0)


if __name__ == "__main__":
    unittest.main()
