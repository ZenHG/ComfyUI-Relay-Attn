from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from lib.runtime import StepTracker


class StepTrackerTests(unittest.TestCase):
    def test_tracks_sigma_changes_and_resets_on_new_run(self):
        tracker = StepTracker()
        schedule = torch.tensor([1.0, 0.5, 0.0])
        current = torch.tensor([1.0])
        options = {"sigmas": current, "sample_sigmas": schedule}
        self.assertEqual(tracker.update(options), (0, 2))
        self.assertEqual(tracker.update(options), (0, 2))
        current[0] = 0.5
        self.assertEqual(tracker.update(options), (1, 2))
        current[0] = 1.0
        self.assertEqual(tracker.update(options), (0, 2))

    def test_missing_schedule_is_safe_exact(self):
        tracker = StepTracker()
        self.assertIsNone(tracker.update({"sigmas": torch.tensor([1.0])}))


if __name__ == "__main__":
    unittest.main()
