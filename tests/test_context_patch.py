from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, r"I:\ComfyUI")

import torch
from comfy import conds as comfy_conds
from comfy import utils as comfy_utils
from lib.context_patch import ContextWindowRuntime, context_window_calc_cond_batch


def run_wrapper(x, *, tile=2, overlap=0, runtime=None):
    calls = []

    def executor(inner_model, conds, x_in, timestep, model_options):
        calls.append(x_in)
        if isinstance(x_in, list):
            return [[x_in[0] * 2, x_in[1] * 3]]
        return [x_in * 2]

    result = context_window_calc_cond_batch(
        executor,
        object(),
        [{}],
        x,
        torch.tensor([1.0]),
        {},
        tile_height=tile,
        tile_width=tile,
        overlap_height=overlap,
        overlap_width=overlap,
        blend_profile="cosine",
        runtime=runtime,
    )
    return result[0], calls


class ContextPatchTests(unittest.TestCase):
    def test_5d_video_is_tiled_and_fused_exactly_for_linear_executor(self):
        x = torch.arange(16, dtype=torch.float32).reshape(1, 1, 1, 4, 4)
        out, calls = run_wrapper(x)
        self.assertEqual(len(calls), 4)
        torch.testing.assert_close(out, x * 2)

    def test_4d_image_layout_is_preserved(self):
        x = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
        out, calls = run_wrapper(x)
        self.assertEqual(len(calls), 4)
        torch.testing.assert_close(out, x * 2)

    def test_channel_last_5d_video_layout_is_supported(self):
        x = torch.arange(5 * 4 * 4 * 3, dtype=torch.float32).reshape(1, 5, 4, 4, 3)
        out, calls = run_wrapper(x)
        self.assertEqual(len(calls), 4)
        torch.testing.assert_close(out, x * 2)

    def test_overlapping_windows_preserve_output(self):
        x = torch.arange(16, dtype=torch.float32).reshape(1, 1, 1, 4, 4)
        out, calls = run_wrapper(x, tile=3, overlap=1)
        self.assertEqual(len(calls), 4)
        torch.testing.assert_close(out, x * 2)

    def test_av_list_keeps_audio_global_and_fuses_video(self):
        video = torch.arange(16, dtype=torch.float32).reshape(1, 1, 1, 4, 4)
        audio = torch.tensor([[1.0, 2.0]])
        out, calls = run_wrapper([video, audio])
        self.assertEqual(len(calls), 4)
        self.assertIsInstance(out, list)
        torch.testing.assert_close(out[0], video * 2)
        torch.testing.assert_close(out[1], audio * 3)

    def test_packed_av_latent_is_unpacked_tiled_and_repacked(self):
        video = torch.arange(5 * 4 * 4 * 3, dtype=torch.float32).reshape(1, 5, 4, 4, 3)
        audio = torch.tensor([[1.0, 2.0]])
        packed, shapes = comfy_utils.pack_latents([video, audio])
        conds = [[{"model_conds": {"latent_shapes": comfy_conds.CONDConstant(shapes)}}]]
        runtime = ContextWindowRuntime()

        def executor(inner_model, tile_conds, x_in, timestep, model_options):
            tile_shapes = tile_conds[0][0]["model_conds"]["latent_shapes"].cond
            streams = comfy_utils.unpack_latents(x_in, tile_shapes)
            return [comfy_utils.pack_latents([streams[0] * 2, streams[1] * 3])[0]]

        out = context_window_calc_cond_batch(
            executor,
            object(),
            conds,
            packed,
            torch.tensor([1.0]),
            {},
            tile_height=2,
            tile_width=2,
            overlap_height=0,
            overlap_width=0,
            blend_profile="cosine",
            runtime=runtime,
        )[0]
        streams = comfy_utils.unpack_latents(out, shapes)
        torch.testing.assert_close(streams[0], video * 2)
        torch.testing.assert_close(streams[1], audio * 3)
        self.assertEqual(runtime.tiled_calls, 1)
        self.assertEqual(runtime.tiles, 4)

    def test_runtime_proves_attention_pair_reduction(self):
        runtime = ContextWindowRuntime()
        x = torch.ones(1, 1, 1, 4, 4)
        _, calls = run_wrapper(x, runtime=runtime)
        self.assertEqual(len(calls), 4)
        self.assertEqual(runtime.tiled_calls, 1)
        self.assertEqual(runtime.tiles, 4)
        self.assertEqual(runtime.full_pairs, 256)
        self.assertEqual(runtime.processed_pairs, 64)
        self.assertAlmostEqual(runtime.reduction, 0.75)

    def test_single_window_bypasses_tiling(self):
        x = torch.arange(16, dtype=torch.float32).reshape(1, 1, 1, 4, 4)
        out, calls = run_wrapper(x, tile=8)
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(out, x * 2)


if __name__ == "__main__":
    unittest.main()
