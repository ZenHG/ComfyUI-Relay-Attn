from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.anchors import AnchorCapture


class _FakeDiff:
    def _forward(self, x, timestep, context, transformer_options={}, **kwargs):
        # H3 returns [-video_out, -audio_out]
        return [-x[0] * 0.5, -x[1] * 0.5]


class _FakeModel:
    def __init__(self):
        self.diff = _FakeDiff()

    def get_model_object(self, name):
        assert name == "diffusion_model"
        return self.diff


class AnchorCaptureTests(unittest.TestCase):
    def _options(self, step, total=8):
        # StepTracker needs sigmas + sample_sigmas
        sig = [1.0 - 0.1 * i for i in range(total + 1)]
        return {"sigmas": torch.tensor([sig[step]]),
                "sample_sigmas": torch.tensor(sig)}

    def test_capture_writes_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            cap = AnchorCapture(tmp, "0,2")
            model = _FakeModel()
            cap.install(model)
            x = [torch.ones(1, 4, 4), torch.ones(1, 2, 4)]
            for step in range(4):
                model.diff._forward(x, torch.tensor([1000.0 - step]), None,
                                    self._options(step))
            files = sorted(p.name for p in Path(tmp).glob("step*.pt"))
            self.assertEqual(files, ["step0.pt", "step2.pt"])
            rec = torch.load(Path(tmp) / "step0.pt", map_location="cpu")
            self.assertEqual(rec["step"], 0)
            self.assertIn("input", rec)
            self.assertIn("output", rec)

    def test_replay_injects_frozen_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref"
            cand = Path(tmp) / "cand"
            cap = AnchorCapture(str(ref), "0")
            model = _FakeModel()
            cap.install(model)
            x = [torch.ones(1, 4, 4), torch.ones(1, 2, 4)]
            model.diff._forward(x, torch.tensor([1000.0]), None, self._options(0))

            # candidate replays the frozen input; output must reflect the frozen x
            cap2 = AnchorCapture(str(cand), "0", replay_dir=str(ref))
            model2 = _FakeModel()
            cap2.install(model2)
            other = [torch.zeros(1, 4, 4), torch.zeros(1, 2, 4)]
            model2.diff._forward(other, torch.tensor([1000.0]), None, self._options(0))
            rec = torch.load(cand / "step0.pt", map_location="cpu")
            # replay replaced input with ref's ones -> output = -0.5
            self.assertTrue(torch.allclose(rec["output"][0], torch.full((1, 4, 4), -0.5)))


if __name__ == "__main__":
    unittest.main()
