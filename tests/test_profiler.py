from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.profiler import StageProfiler


class _Attn(torch.nn.Module):
    def forward(self, x, rope_freqs=None, transformer_options={}):
        return x + 1.0


class _MLP(torch.nn.Module):
    def forward(self, x):
        return x * 2.0


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _Attn()
        self.mlp = _MLP()

    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        return self.mlp(self.attn(x, transformer_options=transformer_options))


class _Model(torch.nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList(blocks)


class StageProfilerTests(unittest.TestCase):
    def test_cpu_accumulation_and_dump(self):
        block = _Block()
        model = _Model([block])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "profile.json"
            prof = StageProfiler(out)
            installed = prof.install_blocks(model)
            self.assertEqual(installed, 1)
            self.assertEqual(prof.block_count, 1)

            x = torch.zeros(4)
            options = {"_collab_step": (0, 8)}
            for step in range(8):
                options["_collab_step"] = (step, 8)
                block(x, None, (), None, options)

            summary = prof.summary()
            self.assertGreater(summary["attn_s"], 0.0)
            self.assertGreater(summary["linear_offload_s"], 0.0)
            self.assertGreater(summary["dit_sampling_s"], 0.0)
            # block wall must be >= sum of its two wrapped submodules
            self.assertGreaterEqual(
                summary["dit_sampling_s"],
                summary["attn_s"] + summary["linear_offload_s"] - 1e-6,
            )
            self.assertEqual(summary["blocks"], 1)
            self.assertEqual(len(summary["steps"]), 8)

            prof.dump()
            self.assertTrue(out.exists())
            import json
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("stage_timings_s", data)
            self.assertIn("attn_s", data["stage_timings_s"])

    def test_no_blocks_is_safe(self):
        class _Empty:
            pass
        prof = StageProfiler(None)
        self.assertEqual(prof.install_blocks(_Empty()), 0)
        prof.dump()  # no output path -> no-op


if __name__ == "__main__":
    unittest.main()
