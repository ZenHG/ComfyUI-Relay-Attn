from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from lib.calibration import (
    CandidateLoss,
    OfflineCalibrator,
    block_threshold,
    choose_candidate,
    normalize_plan,
    whole_transformer_loss,
)


class CalibrationTests(unittest.TestCase):
    def test_whole_transformer_loss_matches_official_default_formula(self):
        reference = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
        candidate = torch.tensor([[[[1.0, 2.0], [3.0, 5.0]]]])
        expected = ((reference - candidate) / (torch.maximum(reference, candidate) + 1e-6)).abs().clamp(0, 10).mean()
        self.assertAlmostEqual(whole_transformer_loss(reference, candidate), expected.item(), places=7)
        self.assertEqual(whole_transformer_loss(reference, reference), 0.0)

    def test_nested_transformer_outputs_are_supported(self):
        reference = [torch.ones(1, 2), torch.zeros(1, 2)]
        candidate = {"output": [torch.ones(1, 2), torch.zeros(1, 2)]}
        self.assertEqual(whole_transformer_loss(reference, candidate), 0.0)

    def test_all_transformer_outputs_contribute_to_loss(self):
        reference = [torch.zeros(1, 2), torch.zeros(1, 2)]
        candidate = [torch.zeros(1, 2), torch.ones(1, 2)]
        self.assertAlmostEqual(whole_transformer_loss(reference, candidate), 0.5, places=6)

    def test_depth_threshold_and_candidate_order(self):
        self.assertAlmostEqual(block_threshold(0, 4, 0.08), 0.02)
        self.assertAlmostEqual(block_threshold(3, 4, 0.08), 0.08)
        selected = choose_candidate(
            [CandidateLoss("output_share", 0.10), CandidateLoss("residual_window", 0.01)],
            threshold=0.05,
        )
        self.assertEqual(selected, "residual_window")
        self.assertEqual(choose_candidate([CandidateLoss("output_share", 0.10)], 0.05), "full")

    def test_offline_calibrator_selects_per_block_methods_from_whole_output(self):
        from lib.ditfastattn import ResidualSchedule

        schedule = ResidualSchedule(["full", "full"])
        schedule.outputs[0] = torch.tensor([10.0])
        schedule.outputs[1] = torch.tensor([10.0])
        schedule.residuals[0] = torch.tensor([0.0])
        schedule.residuals[1] = torch.tensor([0.0])

        def forward(x, timestep, context, transformer_options):
            trial = transformer_options.get("_collaborative_calibration_trial")
            if trial is None:
                return torch.tensor([10.0])
            block, method = trial
            if block == 0 and method == "output_share":
                return torch.tensor([11.0])
            if block == 0 and method == "residual_window":
                return torch.tensor([10.1])
            return torch.tensor([10.0])

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plan.json"
            calibrator = OfflineCalibrator(schedule, threshold=0.04, metric="relative_l1", output_path=str(output))
            raw = calibrator.calibrate_step(
                forward,
                (torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([0.0]), {}),
                {},
                step_index=1,
                total_steps=2,
                block_count=2,
            )
            self.assertEqual(raw.item(), 10.0)
            self.assertEqual(schedule.method_for(0, 1), "residual_window")
            self.assertEqual(schedule.method_for(1, 1), "output_share")
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["block_methods"]["0"][1], "residual_window")
            self.assertEqual(len(payload["decisions"]), 3)
            self.assertTrue(any(item["selected"] for item in payload["decisions"]))

    def test_candidates_use_previous_step_cache_not_current_raw_output(self):
        from lib.ditfastattn import ResidualSchedule

        schedule = ResidualSchedule(["full", "full"])
        schedule.outputs[0] = torch.tensor([9.0])
        schedule.residuals[0] = torch.tensor([0.0])

        def forward(x, timestep, context, transformer_options):
            trial = transformer_options.get("_collaborative_calibration_trial")
            if trial is None:
                return torch.tensor([10.0])
            _, method = trial
            if method == "output_share":
                return schedule.outputs[0].clone()
            if method == "residual_window":
                return torch.tensor([10.1])
            return torch.tensor([10.0])

        with tempfile.TemporaryDirectory() as directory:
            calibrator = OfflineCalibrator(
                schedule,
                threshold=0.04,
                metric="relative_l1",
                output_path=str(Path(directory) / "plan.json"),
            )
            calibrator.calibrate_step(
                forward,
                (torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([0.0]), {}),
                {},
                step_index=1,
                total_steps=2,
                block_count=1,
            )
        self.assertEqual(schedule.method_for(0, 1), "residual_window")

    def test_plan_requires_exact_step_count_and_known_methods(self):
        plan = normalize_plan({"0": ["full", "residual_window", "full"]}, 3)
        self.assertEqual(plan[0], ["full", "residual_window", "full"])
        with self.assertRaises(ValueError):
            normalize_plan({"0": ["full"]}, 3)
        with self.assertRaises(ValueError):
            normalize_plan({"0": ["full", "unknown", "full"]}, 3)


if __name__ == "__main__":
    unittest.main()
