from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from lib.context_window import axis_weights, fuse_axis, fuse_grid, plan_axis, plan_grid


class ContextWindowTests(unittest.TestCase):
    def test_axis_planning_preserves_full_coverage_with_overlap(self):
        windows = plan_axis(10, 4, 1)
        self.assertEqual([(w.start, w.length) for w in windows], [(0, 4), (3, 4), (6, 4)])
        self.assertEqual(windows[1].lead_overlap, 1)
        self.assertEqual(windows[1].tail_overlap, 1)
        covered = torch.zeros(10)
        for window in windows:
            covered[window.start : window.start + window.length] += 1
        self.assertTrue(torch.all(covered > 0))

    def test_axis_planning_allows_a_short_edge_tile(self):
        windows = plan_axis(10, 4, 0)
        self.assertEqual([(w.start, w.length) for w in windows], [(0, 4), (4, 4), (8, 2)])

    def test_axis_weights_ramp_only_overlap_edges(self):
        weights = axis_weights(4, 1, 1)
        self.assertLess(weights[0].item(), weights[1].item())
        self.assertLess(weights[-1].item(), weights[-2].item())
        self.assertAlmostEqual(weights[1].item(), 1.0)
        self.assertAlmostEqual(weights[2].item(), 1.0)

    def test_axis_fusion_reconstructs_constant_and_nonoverlapping_values(self):
        source = torch.arange(10, dtype=torch.float32).reshape(1, 10, 1)
        windows = plan_axis(10, 4, 0)
        outputs = [source[:, w.start : w.start + w.length] for w in windows]
        torch.testing.assert_close(fuse_axis(outputs, windows, 10, dim=1), source)
        constant = torch.ones(1, 10, 3)
        outputs = [constant[:, w.start : w.start + w.length] for w in windows]
        torch.testing.assert_close(fuse_axis(outputs, windows, 10, dim=1), constant)

    def test_grid_fusion_reconstructs_constant_canvas(self):
        windows = plan_grid(4, 4, 2, 2, 1, 1)
        outputs = [torch.ones(1, w.height * w.width, 3) for w in windows]
        out = fuse_grid(outputs, windows, 4, 4)
        torch.testing.assert_close(out, torch.ones(1, 16, 3))


if __name__ == "__main__":
    unittest.main()
