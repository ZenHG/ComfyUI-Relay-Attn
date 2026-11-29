from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from lib.policy import AttentionPolicy, PolicyContext, should_use_exact


def context(**overrides):
    values = {
        "tokens": 4096,
        "heads": 24,
        "head_dim": 128,
        "dtype": torch.bfloat16,
        "device_type": "cuda",
        "has_mask": False,
        "gqa": False,
        "step_index": 5,
        "total_steps": 30,
        "block_index": 10,
    }
    values.update(overrides)
    return PolicyContext(**values)


class PolicyTests(unittest.TestCase):
    def test_mask_always_forces_exact(self):
        decision = should_use_exact(AttentionPolicy(), context(has_mask=True))
        self.assertTrue(decision.exact)
        self.assertEqual(decision.reason, "mask")

    def test_unsupported_tensor_contracts_force_exact(self):
        cases = [
            (context(device_type="cpu"), "device"),
            (context(dtype=torch.float32), "dtype"),
            (context(head_dim=96), "head_dim"),
            (context(gqa=True), "gqa"),
        ]
        for ctx, reason in cases:
            with self.subTest(reason=reason):
                decision = should_use_exact(AttentionPolicy(), ctx)
                self.assertTrue(decision.exact)
                self.assertEqual(decision.reason, reason)

    def test_step_layer_and_token_budgets_force_exact(self):
        policy = AttentionPolicy(
            exact_first_steps=1,
            exact_last_steps=1,
            exact_layers=(22,),
            min_tokens=4096,
        )
        cases = [
            (context(step_index=0, total_steps=30), "first_step"),
            (context(step_index=29, total_steps=30), "last_step"),
            (context(block_index=22), "layer"),
            (context(tokens=4095), "min_tokens"),
        ]
        for ctx, reason in cases:
            with self.subTest(reason=reason):
                decision = should_use_exact(policy, ctx)
                self.assertTrue(decision.exact)
                self.assertEqual(decision.reason, reason)


if __name__ == "__main__":
    unittest.main()
