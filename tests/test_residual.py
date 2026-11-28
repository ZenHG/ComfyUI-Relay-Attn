from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from residual import probe_relative_error


class ProbeLayoutTests(unittest.TestCase):
    def test_skip_reshape_outputs_are_compared_in_query_layout(self):
        q = torch.randn(1, 2, 5, 4)
        approximate = torch.zeros(1, 5, 8)

        def exact(probe_q, k, v, heads, **kwargs):
            self.assertEqual(tuple(probe_q.shape), (1, 2, 2, 4))
            return torch.ones_like(probe_q)

        error, probes = probe_relative_error(
            q,
            q,
            q,
            heads=2,
            approximate_output=approximate,
            exact_fn=exact,
            probe_count=2,
            skip_reshape=True,
        )
        self.assertEqual(probes, 2)
        self.assertAlmostEqual(error, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
