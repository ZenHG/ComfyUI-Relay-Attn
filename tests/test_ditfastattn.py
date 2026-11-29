from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from lib.ditfastattn import ResidualSchedule


class ResidualScheduleTests(unittest.TestCase):
    def test_full_step_caches_residual_for_window_step(self):
        schedule = ResidualSchedule(["full", "residual_window"])
        q = torch.ones(1, 4, 8)
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approx = lambda q, k, v, heads, **kwargs: q
        first = schedule.run(q, q, q, 1, exact, approx, block_index=0, step_index=0)
        second = schedule.run(q, q, q, 1, exact, approx, block_index=0, step_index=1)
        torch.testing.assert_close(first, q * 2)
        torch.testing.assert_close(second, q * 2)

    def test_per_block_plan_round_trip_and_calibration_cache_flags(self):
        schedule = ResidualSchedule.from_plan({0: ["full", "full"], 3: ["full", "residual_window"]}, 2)
        self.assertEqual(schedule.method_for(3, 1), "residual_window")
        self.assertEqual(schedule.to_plan()[3], ["full", "residual_window"])
        schedule.capture_all_residuals = True
        schedule.store_outputs = True
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approximate = lambda q, k, v, heads, **kwargs: q
        q = torch.ones(1, 4, 8)
        schedule.run(q, q, q, 1, exact, approximate, block_index=0, step_index=0)
        self.assertTrue(schedule.has_residual(0))
        torch.testing.assert_close(schedule.outputs[0], q * 2)
        schedule.freeze_cache = True
        schedule.cache_residual(0, q * 3, q)
        schedule.run(q, q, q, 1, exact, approximate, block_index=0, step_index=0)
        torch.testing.assert_close(schedule.residuals[0], q)
        torch.testing.assert_close(schedule.outputs[0], q * 2)

    def test_changed_token_count_falls_back_to_full_instead_of_adding_stale_residual(self):
        schedule = ResidualSchedule(["full", "residual_window"])
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approximate = lambda q, k, v, heads, **kwargs: q
        first_q = torch.ones(1, 4, 8)
        schedule.run(first_q, first_q, first_q, 1, exact, approximate, block_index=0, step_index=0)
        second_q = torch.ones(1, 5, 8)
        out = schedule.run(second_q, second_q, second_q, 1, exact, approximate, block_index=0, step_index=1)
        torch.testing.assert_close(out, second_q * 2)

    def test_cache_budget_skips_residual_instead_of_oversubscribing_memory(self):
        schedule = ResidualSchedule(["full", "residual_window"])
        schedule.cache_budget_bytes = 64
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approximate = lambda q, k, v, heads, **kwargs: q
        q = torch.ones(1, 4, 8)
        schedule.run(q, q, q, 1, exact, approximate, block_index=0, step_index=0)
        self.assertFalse(schedule.has_residual(0))
        out = schedule.run(q, q, q, 1, exact, approximate, block_index=0, step_index=1)
        torch.testing.assert_close(out, q * 2)

    def test_without_residual_runs_window_without_caching(self):
        schedule = ResidualSchedule(["full", "residual_window_without_residual"])
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approximate = lambda q, k, v, heads, **kwargs: q * 3
        q = torch.ones(1, 4, 8)
        schedule.run(q, q, q, 1, exact, approximate, block_index=0, step_index=0)
        out = schedule.run(q, q, q, 1, exact, approximate, block_index=0, step_index=1)
        torch.testing.assert_close(out, q * 3)
        self.assertFalse(schedule.has_residual(0))

    def test_output_share_reuses_previous_output(self):
        schedule = ResidualSchedule(["full", "output_share"])
        q = torch.ones(1, 4, 8)
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approx = lambda q, k, v, heads, **kwargs: q
        schedule.run(q, q, q, 1, exact, approx, block_index=0, step_index=0)
        out = schedule.run(q, q, q, 1, exact, approx, block_index=0, step_index=1)
        torch.testing.assert_close(out, q * 2)

    def test_missing_residual_falls_back_to_full(self):
        schedule = ResidualSchedule(["residual_window"])
        q = torch.ones(1, 4, 8)
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approx = lambda q, k, v, heads, **kwargs: q
        out = schedule.run(q, q, q, 1, exact, approx, block_index=0, step_index=0)
        torch.testing.assert_close(out, q * 2)


if __name__ == "__main__":
    unittest.main()
