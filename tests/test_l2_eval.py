from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "tools"))

import l2_eval  # noqa: E402


def _make_snapshot(dir_path: Path, step: int, sigma: float, seed: int):
    g = torch.Generator().manual_seed(seed)
    video_x = torch.randn(1, 4, 8, 8, generator=g)
    audio_x = torch.randn(1, 4, 16, generator=g)
    video_v = torch.randn(1, 4, 8, 8, generator=g)
    audio_v = torch.randn(1, 4, 16, generator=g)
    rec = {"step": step, "sigma": sigma,
           "input": [video_x, audio_x], "output": [-video_v, -audio_v]}
    torch.save(rec, dir_path / f"step{step}.pt")


class L2EvalTests(unittest.TestCase):
    def test_self_control_is_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "snap"
            snap.mkdir()
            for step, sigma in ((0, 1.0), (3, 0.952), (5, 0.878), (7, 0.632)):
                _make_snapshot(snap, step, sigma, seed=100 + step)
            report = l2_eval.compare(snap, snap, None)
            self.assertTrue(report["passed"])
            for info in report["per_step"].values():
                for m in info["streams"].values():
                    self.assertAlmostEqual(m["v_rel_l2"], 0.0, places=5)
                    self.assertAlmostEqual(m["x0_rel_l2"], 0.0, places=5)
                    self.assertAlmostEqual(m["cos"], 1.0, places=5)

    def test_perturbed_candidate_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref"
            cand = Path(tmp) / "cand"
            ref.mkdir()
            cand.mkdir()
            for step, sigma in ((0, 1.0), (3, 0.952), (5, 0.878), (7, 0.632)):
                _make_snapshot(ref, step, sigma, seed=200 + step)
                _make_snapshot(cand, step, sigma, seed=999 + step)  # different velocity
            report = l2_eval.compare(ref, cand, None)
            self.assertFalse(report["passed"])

    def test_step_gate_bands(self):
        self.assertEqual(l2_eval._step_gates(0)["band"], "step0")
        self.assertEqual(l2_eval._step_gates(3)["band"], "mid")
        self.assertEqual(l2_eval._step_gates(7)["band"], "tail")
        self.assertIn("audio_v_rel_l2", l2_eval._step_gates(5))

    def test_self_check_ref_blocks_drift(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref"
            live = Path(tmp) / "live"
            ref.mkdir()
            live.mkdir()
            for step, sigma in ((3, 0.952), (5, 0.878)):
                _make_snapshot(ref, step, sigma, seed=300 + step)
                _make_snapshot(live, step, sigma, seed=300 + step)  # identical
            chk = l2_eval.self_check_ref(ref, live)
            self.assertTrue(chk["ok"])
            self.assertAlmostEqual(chk["max_rel_l2"], 0.0, places=5)
            # drift: different seed -> blocks
            _make_snapshot(live, 3, 0.952, seed=999)
            chk2 = l2_eval.self_check_ref(ref, live)
            self.assertFalse(chk2["ok"])
            self.assertGreater(chk2["max_rel_l2"], 1e-4)


if __name__ == "__main__":
    unittest.main()
