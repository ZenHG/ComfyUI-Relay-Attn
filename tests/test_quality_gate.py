from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quality_gate import QualityThresholds, evaluate_metrics


class QualityGateTests(unittest.TestCase):
    def test_all_three_metrics_must_pass(self):
        thresholds = QualityThresholds()
        passed = evaluate_metrics({"ssim": 0.995, "psnr_db": 38.0, "lpips": 0.01}, thresholds)
        self.assertTrue(all(passed.values()))
        failed = evaluate_metrics({"ssim": 0.995, "psnr_db": 38.0, "lpips": 0.03}, thresholds)
        self.assertFalse(failed["lpips_pass"])
        self.assertFalse(all(failed.values()))

    def test_identical_metrics_pass_strict_boundary(self):
        thresholds = QualityThresholds(ssim_min=0.99, psnr_min_db=36.0, lpips_max=0.02)
        checks = evaluate_metrics({"ssim": 0.99, "psnr_db": 36.0, "lpips": 0.02}, thresholds)
        self.assertTrue(all(checks.values()))


if __name__ == "__main__":
    unittest.main()
