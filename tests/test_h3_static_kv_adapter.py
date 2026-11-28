from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, r"I:\ComfyUI")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

import adapters.h3_static_kv as h3_adapter
from adapters.h3_static_kv import H3StaticKVAdapter, layout_boundaries, reference_segment_bounds


class FakeH3Blocks:
    def __init__(self):
        self.blocks = [lambda x: x + 1, lambda x: x * 2]

    def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
        result = h
        replacements = (transformer_options.get("patches_replace") or {}).get("dit", {})
        for index, block in enumerate(self.blocks):
            transformer_options["block_index"] = index

            def original_block(args, block=block):
                return {"img": block(args["img"])}

            args = {
                "img": result,
                "t_emb": t_emb,
                "mod_segments": mod_segments,
                "rope_freqs": None,
                "layout": layout,
                "transformer_options": transformer_options,
            }
            wrapper = replacements.get(("double_block", index))
            if wrapper is None:
                result = block(result)
            else:
                result = wrapper(args, {"original_block": original_block})["img"]
        return result


class FakePatchModel:
    def __init__(self):
        self.model_options = {}
        self.diffusion_model = FakeH3Blocks()

    def clone(self):
        clone = FakePatchModel()
        clone.model_options = dict(self.model_options)
        return clone

    def get_model_object(self, name):
        if name == "diffusion_model":
            return self.diffusion_model
        if name == "diffusion_model._run_blocks":
            return self.diffusion_model._run_blocks
        raise KeyError(name)

    def add_object_patch(self, name, value):
        if name != "diffusion_model._run_blocks":
            raise KeyError(name)
        self.diffusion_model._run_blocks = value


class FakeActiveH3:
    def __init__(self):
        self.blocks = [object(), object()]
        self.attention_override = None
        self.seen_rows = []

    def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
        result = h
        self.seen_rows.append(h.shape[0])
        for index in range(len(self.blocks)):
            transformer_options["block_index"] = index
            q = result.unsqueeze(0)
            result = self.attention_override(q, q, q, 2, transformer_options=transformer_options).squeeze(0) + 1
        return result


class FakeActivePatchModel:
    def __init__(self):
        self.model_options = {}
        self.diffusion_model = FakeActiveH3()

    def clone(self):
        clone = FakeActivePatchModel()
        clone.model_options = dict(self.model_options)
        return clone

    def get_model_object(self, name):
        if name == "diffusion_model":
            return self.diffusion_model
        if name == "diffusion_model._run_blocks":
            return self.diffusion_model._run_blocks
        raise KeyError(name)

    def set_model_optimized_attention(self, override):
        self.diffusion_model.attention_override = override

    def add_object_patch(self, name, value):
        if name != "diffusion_model._run_blocks":
            raise KeyError(name)
        self.diffusion_model._run_blocks = value


class H3StaticKVAdapterTests(unittest.TestCase):
    def test_reference_segment_excludes_dynamic_text(self):
        layout = SimpleNamespace(
            segments=[
                (0, 2, "text"),
                (2, 4, "ref_img"),
                (4, 6, "ref_audio"),
                (6, 8, "audio"),
                (8, 12, "video"),
            ]
        )

        self.assertEqual(reference_segment_bounds(layout), (2, 6))

    def test_layout_boundaries_identify_static_prefix_and_active_targets(self):
        layout = SimpleNamespace(
            segments=[
                (0, 2, "text"),
                (2, 4, "ref_img"),
                (4, 6, "audio"),
                (6, 10, "video"),
            ]
        )

        static_rows, active_rows = layout_boundaries(layout)

        self.assertEqual((static_rows, active_rows), (4, 6))

    def test_instrumented_blocks_preserve_output_and_record_layout(self):
        model = FakeH3Blocks()
        layout = SimpleNamespace(
            segments=[
                (0, 2, "text"),
                (2, 4, "ref_img"),
                (4, 6, "audio"),
                (6, 10, "video"),
            ]
        )
        h = torch.randn(10, 8)
        options = {
            "sigmas": torch.tensor([1.0]),
            "sample_sigmas": torch.tensor([1.0, 0.5, 0.0]),
        }
        adapter = H3StaticKVAdapter()
        wrapped = adapter.wrap_run_blocks(FakeH3Blocks._run_blocks)

        out = wrapped(model, h, None, None, layout, options)

        torch.testing.assert_close(out, (h + 1) * 2)
        runtime = adapter.runtime
        self.assertEqual(runtime.calls, 1)
        self.assertEqual(runtime.blocks, 2)
        self.assertEqual(runtime.seq_len, 10)
        self.assertEqual(runtime.static_rows, 4)
        self.assertEqual(runtime.active_rows, 6)
        self.assertEqual(runtime.last_status, "instrumented")
        self.assertNotIn("patches_replace", options)

    def test_cfg_batch_does_not_change_layout_boundaries(self):
        model = FakeH3Blocks()
        layout = SimpleNamespace(segments=[(0, 2, "text"), (2, 4, "ref_img"), (4, 6, "audio"), (6, 10, "video")])
        options = {"sigmas": torch.tensor([1.0]), "sample_sigmas": torch.tensor([1.0, 0.0])}
        adapter = H3StaticKVAdapter()
        wrapped = adapter.wrap_run_blocks(FakeH3Blocks._run_blocks)
        h = torch.randn(2, 10, 8)

        out = wrapped(model, h, None, None, layout, options)

        self.assertEqual(tuple(out.shape), (2, 10, 8))
        self.assertEqual((adapter.runtime.static_rows, adapter.runtime.active_rows), (4, 6))
        self.assertEqual(adapter.runtime.calls, 1)
        self.assertEqual(adapter.runtime.blocks, 2)

    def test_new_sigma_resets_runtime_and_recomputes_layout(self):
        model = FakeH3Blocks()
        layout = SimpleNamespace(segments=[(0, 2, "text"), (2, 4, "ref_img"), (4, 6, "audio"), (6, 10, "video")])
        options = {"sigmas": torch.tensor([1.0]), "sample_sigmas": torch.tensor([1.0, 0.5, 0.0])}
        adapter = H3StaticKVAdapter()
        wrapped = adapter.wrap_run_blocks(FakeH3Blocks._run_blocks)
        h = torch.randn(10, 8)
        wrapped(model, h, None, None, layout, options)
        options["sigmas"][0] = 0.5
        wrapped(model, h, None, None, layout, options)
        options["sigmas"][0] = 1.0
        new_layout = SimpleNamespace(segments=[(0, 2, "text"), (2, 6, "ref_img"), (6, 8, "audio"), (8, 10, "video")])

        wrapped(model, h, None, None, new_layout, options)

        runtime = adapter.runtime
        self.assertEqual(runtime.calls, 1)
        self.assertEqual(runtime.blocks, 2)
        self.assertEqual(runtime.step_index, 0)
        self.assertEqual((runtime.static_rows, runtime.active_rows), (6, 4))

    def test_patch_clones_and_installs_instrumented_run_blocks(self):
        model = FakePatchModel()
        adapter = H3StaticKVAdapter()
        layout = SimpleNamespace(segments=[(0, 2, "text"), (2, 4, "ref_img"), (4, 6, "audio"), (6, 10, "video")])
        options = {"sigmas": torch.tensor([1.0]), "sample_sigmas": torch.tensor([1.0, 0.0])}
        h = torch.randn(10, 8)

        patched = adapter.patch(model, mode="instrument")
        out = patched.diffusion_model._run_blocks(h, None, None, layout, options)

        self.assertIsNot(patched, model)
        torch.testing.assert_close(out, (h + 1) * 2)
        self.assertIs(patched.model_options["h3_static_kv_runtime"], adapter.runtime)
        self.assertEqual(adapter.runtime.blocks, 2)

    def test_reuse_step_runs_only_active_rows_and_records_cache_hits(self):
        model = FakeActivePatchModel()
        layout = SimpleNamespace(
            segments=[(0, 2, "text"), (2, 4, "ref_img"), (4, 6, "audio"), (6, 10, "video")],
            position_ids=torch.arange(30, dtype=torch.float32).reshape(10, 3),
        )
        options = {"sigmas": torch.tensor([1.0]), "sample_sigmas": torch.tensor([1.0, 0.5, 0.0])}
        h = torch.randn(10, 8)

        def exact(q, k, v, heads, **kwargs):
            return q.clone()

        with patch.object(h3_adapter, "get_exact_backend", return_value=exact):
            adapter = H3StaticKVAdapter(mode="reuse", refresh_every=2)
            patched = adapter.patch(model, mode="reuse")
        out0 = patched.diffusion_model._run_blocks(h, None, None, layout, options)
        options["sigmas"][0] = 0.5
        active = torch.randn(6, 8)
        next_h = torch.cat((h[:4], active), dim=0)
        out1 = patched.diffusion_model._run_blocks(next_h, None, None, layout, options)

        torch.testing.assert_close(out0, h + 2)
        torch.testing.assert_close(out1, torch.cat((h[:4], active + 2), dim=0))
        self.assertEqual(patched.diffusion_model.seen_rows, [10, 6])
        self.assertEqual(adapter.runtime.cache_hits, 2)
        self.assertEqual(adapter.runtime.cache_misses, 2)
        self.assertEqual(adapter.runtime.last_status, "active_reuse")

    def test_reference_reuse_keeps_text_dynamic(self):
        model = FakeActivePatchModel()
        layout = SimpleNamespace(
            segments=[
                (0, 2, "text"),
                (2, 4, "ref_img"),
                (4, 6, "ref_audio"),
                (6, 8, "audio"),
                (8, 10, "video"),
            ],
            position_ids=torch.arange(30, dtype=torch.float32).reshape(10, 3),
        )
        options = {"sigmas": torch.tensor([1.0]), "sample_sigmas": torch.tensor([1.0, 0.5, 0.0])}
        h = torch.randn(10, 8)

        def exact(q, k, v, heads, **kwargs):
            return q.clone()

        with patch.object(h3_adapter, "get_exact_backend", return_value=exact):
            adapter = H3StaticKVAdapter(mode="reference_reuse", refresh_every=2)
            patched = adapter.patch(model, mode="reference_reuse")
        patched.diffusion_model._run_blocks(h, None, None, layout, options)
        options["sigmas"][0] = 0.5
        next_h = h.clone()
        next_h[:2] = torch.randn_like(next_h[:2])
        next_h[6:] = torch.randn_like(next_h[6:])
        out = patched.diffusion_model._run_blocks(next_h, None, None, layout, options)

        expected = next_h.clone()
        expected[:2] += 2
        expected[6:] += 2
        torch.testing.assert_close(out, expected)
        self.assertEqual(patched.diffusion_model.seen_rows, [10, 6])
        self.assertEqual(adapter.runtime.cache_hits, 2)
        self.assertEqual(adapter.runtime.cache_misses, 2)
        self.assertEqual(adapter.runtime.last_status, "reference_reuse")

    def test_reference_change_forces_full_refresh(self):
        model = FakeActivePatchModel()
        layout = SimpleNamespace(
            segments=[(0, 2, "text"), (2, 4, "ref_img"), (4, 6, "ref_audio"), (6, 8, "audio"), (8, 10, "video")],
            position_ids=torch.arange(30, dtype=torch.float32).reshape(10, 3),
        )
        options = {"sigmas": torch.tensor([1.0]), "sample_sigmas": torch.tensor([1.0, 0.5, 0.0])}
        h = torch.randn(10, 8)

        def exact(q, k, v, heads, **kwargs):
            return q.clone()

        with patch.object(h3_adapter, "get_exact_backend", return_value=exact):
            adapter = H3StaticKVAdapter(mode="reference_reuse", refresh_every=2)
            patched = adapter.patch(model, mode="reference_reuse")
        patched.diffusion_model._run_blocks(h, None, None, layout, options)
        options["sigmas"][0] = 0.5
        changed = h.clone()
        changed[2:6] += 1
        patched.diffusion_model._run_blocks(changed, None, None, layout, options)

        self.assertEqual(patched.diffusion_model.seen_rows, [10, 10])
        self.assertEqual(adapter.runtime.last_status, "full_refresh")

    def test_prefix_change_forces_full_refresh(self):
        model = FakeActivePatchModel()
        layout = SimpleNamespace(
            segments=[(0, 2, "text"), (2, 4, "ref_img"), (4, 6, "audio"), (6, 10, "video")],
            position_ids=torch.arange(30, dtype=torch.float32).reshape(10, 3),
        )
        options = {"sigmas": torch.tensor([1.0]), "sample_sigmas": torch.tensor([1.0, 0.5, 0.0])}
        h = torch.randn(10, 8)

        def exact(q, k, v, heads, **kwargs):
            return q.clone()

        with patch.object(h3_adapter, "get_exact_backend", return_value=exact):
            adapter = H3StaticKVAdapter(mode="reuse", refresh_every=2)
            patched = adapter.patch(model, mode="reuse")
        patched.diffusion_model._run_blocks(h, None, None, layout, options)
        options["sigmas"][0] = 0.5
        patched.diffusion_model._run_blocks(h, None, None, layout, options)
        changed = h.clone()
        changed[0] += 1
        patched.diffusion_model._run_blocks(changed, None, None, layout, options)

        self.assertEqual(patched.diffusion_model.seen_rows, [10, 6, 10])
        self.assertEqual(adapter.runtime.last_status, "full_refresh")

    def test_missing_cache_due_to_budget_falls_back_to_full(self):
        model = FakeActivePatchModel()
        layout = SimpleNamespace(
            segments=[(0, 2, "text"), (2, 4, "ref_img"), (4, 6, "audio"), (6, 10, "video")],
            position_ids=torch.arange(30, dtype=torch.float32).reshape(10, 3),
        )
        options = {"sigmas": torch.tensor([1.0]), "sample_sigmas": torch.tensor([1.0, 0.5, 0.0])}
        h = torch.randn(10, 8)

        def exact(q, k, v, heads, **kwargs):
            return q.clone()

        with patch.object(h3_adapter, "get_exact_backend", return_value=exact):
            adapter = H3StaticKVAdapter(mode="reuse", refresh_every=2, max_bytes=1)
            patched = adapter.patch(model, mode="reuse")
        patched.diffusion_model._run_blocks(h, None, None, layout, options)
        options["sigmas"][0] = 0.5
        out = patched.diffusion_model._run_blocks(h, None, None, layout, options)

        torch.testing.assert_close(out, h + 2)
        self.assertEqual(patched.diffusion_model.seen_rows, [10, 6, 10])
        self.assertEqual(adapter.runtime.last_status, "fallback_full_missing_cache")
        self.assertEqual(adapter.runtime.cache_hits, 0)

    def test_unsupported_layout_bypasses_without_changing_output(self):
        model = FakeH3Blocks()
        layout = SimpleNamespace(segments=[(0, 2, "video"), (2, 4, "text")])
        options = {"sigmas": torch.tensor([1.0]), "sample_sigmas": torch.tensor([1.0, 0.0])}
        adapter = H3StaticKVAdapter()
        wrapped = adapter.wrap_run_blocks(FakeH3Blocks._run_blocks)
        h = torch.randn(4, 8)

        out = wrapped(model, h, None, None, layout, options)

        torch.testing.assert_close(out, (h + 1) * 2)
        self.assertEqual(adapter.runtime.last_status, "unsupported_layout")
        self.assertEqual(adapter.runtime.blocks, 0)

    def test_existing_block_replacement_is_preserved(self):
        model = FakeH3Blocks()
        layout = SimpleNamespace(segments=[(0, 2, "text"), (2, 4, "ref_img"), (4, 6, "audio"), (6, 10, "video")])
        seen = []

        def existing(args, original_block):
            seen.append(args["layout"])
            return original_block["original_block"](args)

        options = {
            "sigmas": torch.tensor([1.0]),
            "sample_sigmas": torch.tensor([1.0, 0.0]),
            "patches_replace": {"dit": {("double_block", 0): existing}},
        }
        adapter = H3StaticKVAdapter()
        wrapped = adapter.wrap_run_blocks(FakeH3Blocks._run_blocks)
        h = torch.randn(10, 8)

        out = wrapped(model, h, None, None, layout, options)

        torch.testing.assert_close(out, (h + 1) * 2)
        self.assertEqual(seen, [layout])
        self.assertIs(options["patches_replace"]["dit"][("double_block", 0)], existing)


if __name__ == "__main__":
    unittest.main()
