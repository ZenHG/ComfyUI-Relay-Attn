from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, r"I:\ComfyUI")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import importlib.util

spec = importlib.util.spec_from_file_location(
    "collaborative_nodes", Path(__file__).resolve().parents[1] / "nodes.py"
)
nodes = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(nodes)


class FakeModel:
    def __init__(self):
        self.model_options = {}
        self.override = None
        self.wrappers = {}

    def clone(self):
        clone = FakeModel()
        clone.model_options = {**self.model_options}
        return clone

    def set_model_optimized_attention(self, override):
        self.override = override

    def remove_wrappers_with_key(self, wrapper_type, key):
        self.wrappers.pop((wrapper_type, key), None)

    def add_wrapper_with_key(self, wrapper_type, key, wrapper):
        self.wrappers[(wrapper_type, key)] = wrapper


class FakeDiffusion:
    def __init__(self):
        self.blocks = [object(), object()]

    def _forward(self, x, timestep, context, transformer_options=None, **kwargs):
        return x


class FakeCalibrationModel(FakeModel):
    def __init__(self):
        super().__init__()
        self.diffusion_model = FakeDiffusion()

    def clone(self):
        clone = FakeCalibrationModel()
        clone.model_options = {**self.model_options}
        return clone

    def get_model_object(self, name):
        if name == "diffusion_model":
            return self.diffusion_model
        if name == "diffusion_model._forward":
            return self.diffusion_model._forward
        raise KeyError(name)

    def add_object_patch(self, name, value):
        if name != "diffusion_model._forward":
            raise KeyError(name)
        self.diffusion_model._forward = value


class NodeTests(unittest.TestCase):
    def test_context_window_patch_registers_forward_wrapper(self):
        model = FakeModel()
        patched = nodes.ContextWindowPatch().patch(
            model,
            tile_width=32,
            tile_height=32,
            overlap_width=4,
            overlap_height=4,
            blend_profile="cosine",
        )[0]
        self.assertIsNot(patched, model)
        self.assertEqual(len(patched.wrappers), 1)
        self.assertTrue(callable(next(iter(patched.wrappers.values()))))

    def test_patch_clones_and_installs_override(self):
        model = FakeModel()
        exact_calls = []

        def exact(q, k, v, heads, **kwargs):
            exact_calls.append(1)
            return q + k + v

        with patch.object(nodes, "get_exact_backend", return_value=exact):
            patched = nodes.DiTFastAttnPatch().patch(
                model,
                exact_backend="sdpa",
                approximate_backend="sparge",
                topk=0.5,
            )[0]
        self.assertIsNot(patched, model)
        self.assertIsNotNone(patched.override)
        q = torch.zeros(1, 8, 256, dtype=torch.bfloat16)
        out = patched.override(q, q, q, 2, transformer_options={})
        torch.testing.assert_close(out, q)
        self.assertEqual(len(exact_calls), 1)
        runtime = patched.model_options[nodes.RUNTIME_KEY]
        self.assertEqual(runtime.exact, 1)
        self.assertEqual(runtime.approximate, 0)

    def test_ditfastattn_patch_uses_full_then_residual_window(self):
        model = FakeModel()
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approximate = lambda q, k, v, heads, **kwargs: q
        with patch.object(nodes, "get_exact_backend", return_value=exact):
            with patch.object(nodes, "get_approximate_backend", return_value=approximate):
                patched = nodes.DiTFastAttnPatch().patch(
                    model,
                    exact_backend="sdpa",
                    approximate_backend="window_sparse",
                    topk=0.7,
                    window_size=128,
                    tau=1.0,
                    exact_layers="",
                    min_tokens=128,
                    probe_count=0,
                    quality_threshold=0.02,
                    strict=True,
                )[0]
        q = torch.randn(1, 256, 256, dtype=torch.bfloat16)
        schedule = torch.tensor([1.0, 0.7, 0.3, 0.0])
        current = torch.tensor([1.0])
        options = {"sigmas": current, "sample_sigmas": schedule, "block_index": 0}
        first = patched.override(q, q, q, 2, transformer_options=options)
        current[0] = 0.7
        second = patched.override(q, q, q, 2, transformer_options=options)
        torch.testing.assert_close(first, q * 2)
        torch.testing.assert_close(second, q * 2)
        runtime = patched.model_options[nodes.RUNTIME_KEY]
        self.assertEqual(runtime.exact, 1)
        self.assertEqual(runtime.approximate, 1)
        self.assertEqual(runtime.residual_window, 1)

    def test_plan_json_drives_per_block_residual_schedule(self):
        model = FakeModel()
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approximate = lambda q, k, v, heads, **kwargs: q
        plan = '{"block_methods": {"0": ["full", "residual_window", "full"]}}'
        with patch.object(nodes, "get_exact_backend", return_value=exact):
            with patch.object(nodes, "get_approximate_backend", return_value=approximate):
                patched = nodes.DiTFastAttnPatch().patch(
                    model,
                    exact_backend="sdpa",
                    approximate_backend="window_sparse",
                    topk=0.25,
                    plan_json=plan,
                )[0]
        q = torch.randn(1, 256, 256, dtype=torch.bfloat16)
        schedule = torch.tensor([1.0, 0.7, 0.3, 0.0])
        current = torch.tensor([1.0])
        options = {"sigmas": current, "sample_sigmas": schedule, "block_index": 0}
        for sigma in (1.0, 0.7, 0.3):
            current[0] = sigma
            out = patched.override(q, q, q, 2, transformer_options=options)
            torch.testing.assert_close(out, q * 2)
        runtime = patched.model_options[nodes.RUNTIME_KEY]
        self.assertEqual(runtime.approximate, 1)
        self.assertEqual(runtime.residual_window, 1)

    def test_calibration_mode_installs_forward_wrapper_and_writes_plan(self):
        model = FakeCalibrationModel()
        exact = lambda q, k, v, heads, **kwargs: q
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plan.json"
            with patch.object(nodes, "get_exact_backend", return_value=exact):
                patched = nodes.DiTFastAttnPatch().patch(
                    model,
                    exact_backend="sdpa",
                    approximate_backend="window_sparse",
                    topk=0.25,
                    calibrate=True,
                    calibration_output=str(output),
                )[0]
            x = torch.ones(1, 2, 3)
            schedule = torch.tensor([1.0, 0.5, 0.0])
            current = torch.tensor([1.0])
            options = {"sigmas": current, "sample_sigmas": schedule}
            first = patched.diffusion_model._forward(x, torch.tensor([1.0]), x, options)
            current[0] = 0.5
            second = patched.diffusion_model._forward(x, torch.tensor([0.5]), x, options)
            torch.testing.assert_close(first, x)
            torch.testing.assert_close(second, x)
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["block_methods"]["0"], ["full", "full"])
            self.assertEqual(payload["block_methods"]["1"], ["full", "full"])

    def test_preview_mode_disables_probe_gate(self):
        model = FakeModel()
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approximate = lambda q, k, v, heads, **kwargs: q * 3
        with patch.object(nodes, "get_exact_backend", return_value=exact):
            with patch.object(nodes, "get_approximate_backend", return_value=approximate):
                patched = nodes.DiTFastAttnPatch().patch(
                    model,
                    exact_backend="sdpa",
                    approximate_backend="window_sparse",
                    topk=0.25,
                    window_size=128,
                    tau=1.0,
                    exact_layers="",
                    min_tokens=128,
                    probe_count=8,
                    quality_threshold=0.02,
                    strict=True,
                    quality_mode="preview",
                )[0]
        q = torch.randn(1, 256, 256, dtype=torch.bfloat16)
        schedule = torch.tensor([1.0, 0.7, 0.3, 0.0])
        current = torch.tensor([1.0])
        options = {"sigmas": current, "sample_sigmas": schedule, "block_index": 0}
        patched.override(q, q, q, 2, transformer_options=options)
        current[0] = 0.7
        patched.override(q, q, q, 2, transformer_options=options)
        runtime = patched.model_options[nodes.RUNTIME_KEY]
        self.assertEqual(runtime.probe, 0)
        self.assertEqual(runtime.quality_fallback, 0)
        self.assertEqual(runtime.quality_mode, "preview")

    def test_custom_threshold_can_allow_a_small_approximation(self):
        model = FakeModel()
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approximate_calls = 0

        def approximate(q, k, v, heads, **kwargs):
            nonlocal approximate_calls
            approximate_calls += 1
            return q * 1.01 if approximate_calls == 1 else q * 1.07

        with patch.object(nodes, "get_exact_backend", return_value=exact):
            with patch.object(nodes, "get_approximate_backend", return_value=approximate):
                patched = nodes.DiTFastAttnPatch().patch(
                    model,
                    exact_backend="sdpa",
                    approximate_backend="window_sparse",
                    topk=0.25,
                    quality_mode="custom",
                    probe_count=4,
                    quality_threshold=0.05,
                )[0]
        q = torch.randn(1, 256, 256, dtype=torch.bfloat16)
        schedule = torch.tensor([1.0, 0.7, 0.3, 0.0])
        current = torch.tensor([1.0])
        options = {"sigmas": current, "sample_sigmas": schedule, "block_index": 0}
        patched.override(q, q, q, 2, transformer_options=options)
        current[0] = 0.7
        patched.override(q, q, q, 2, transformer_options=options)
        runtime = patched.model_options[nodes.RUNTIME_KEY]
        self.assertEqual(runtime.quality_pass, 1)
        self.assertEqual(runtime.quality_fallback, 0)
        self.assertEqual(runtime.approximate, 1)
        self.assertEqual(runtime.quality_mode, "custom")

    def test_calibrated_mode_disables_runtime_probe_but_keeps_plan_methods(self):
        model = FakeModel()
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approximate = lambda q, k, v, heads, **kwargs: q
        plan = '{"block_methods": {"0": ["full", "residual_window", "full"]}}'
        with patch.object(nodes, "get_exact_backend", return_value=exact):
            with patch.object(nodes, "get_approximate_backend", return_value=approximate):
                patched = nodes.DiTFastAttnPatch().patch(
                    model,
                    exact_backend="sdpa",
                    approximate_backend="window_sparse",
                    topk=0.25,
                    plan_json=plan,
                    quality_mode="calibrated",
                )[0]
        q = torch.randn(1, 256, 256, dtype=torch.bfloat16)
        schedule = torch.tensor([1.0, 0.7, 0.3, 0.0])
        current = torch.tensor([1.0])
        options = {"sigmas": current, "sample_sigmas": schedule, "block_index": 0}
        patched.override(q, q, q, 2, transformer_options=options)
        current[0] = 0.7
        patched.override(q, q, q, 2, transformer_options=options)
        runtime = patched.model_options[nodes.RUNTIME_KEY]
        self.assertEqual(runtime.probe, 0)
        self.assertEqual(runtime.residual_window, 1)
        self.assertEqual(runtime.quality_mode, "calibrated")

    def test_backend_ineligible_shape_falls_back_to_exact_even_when_strict(self):
        model = FakeModel()
        exact = lambda q, k, v, heads, **kwargs: q * 2

        def ineligible(q, k, v, heads, **kwargs):
            raise nodes.BackendIneligibleError("unsupported token grid")

        with patch.object(nodes, "get_exact_backend", return_value=exact):
            with patch.object(nodes, "get_approximate_backend", return_value=ineligible):
                patched = nodes.DiTFastAttnPatch().patch(
                    model,
                    exact_backend="sdpa",
                    approximate_backend="tome",
                    topk=0.25,
                    window_size=128,
                    tau=1.0,
                    exact_layers="",
                    min_tokens=128,
                    probe_count=0,
                    quality_threshold=0.02,
                    strict=True,
                    token_ratio=0.5,
                )[0]
        q = torch.randn(1, 256, 256, dtype=torch.bfloat16)
        schedule = torch.tensor([1.0, 0.7, 0.3, 0.0])
        current = torch.tensor([1.0])
        options = {"sigmas": current, "sample_sigmas": schedule, "block_index": 0}
        patched.override(q, q, q, 2, transformer_options=options)
        current[0] = 0.7
        out = patched.override(q, q, q, 2, transformer_options=options)
        torch.testing.assert_close(out, q * 2)
        runtime = patched.model_options[nodes.RUNTIME_KEY]
        self.assertEqual(runtime.fallback, 1)
        self.assertEqual(runtime.kernel_error, 0)
        self.assertEqual(runtime.exact, 2)

    def test_progress_band_limits_residual_to_one_middle_step(self):
        model = FakeModel()
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approximate = lambda q, k, v, heads, **kwargs: q
        with patch.object(nodes, "get_exact_backend", return_value=exact):
            with patch.object(nodes, "get_approximate_backend", return_value=approximate):
                patched = nodes.DiTFastAttnPatch().patch(
                    model,
                    exact_backend="sdpa",
                    approximate_backend="window_sparse",
                    topk=0.25,
                    window_size=128,
                    tau=1.0,
                    exact_layers="",
                    min_tokens=128,
                    probe_count=0,
                    quality_threshold=0.02,
                    strict=True,
                    approx_start=0.15,
                    approx_end=0.25,
                )[0]
        q = torch.randn(1, 256, 256, dtype=torch.bfloat16)
        sigmas = [1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.0]
        schedule = torch.tensor(sigmas)
        current = torch.tensor([sigmas[0]])
        options = {"sigmas": current, "sample_sigmas": schedule, "block_index": 0}
        for sigma in sigmas[:-1]:
            current[0] = sigma
            out = patched.override(q, q, q, 2, transformer_options=options)
            torch.testing.assert_close(out, q * 2)
        runtime = patched.model_options[nodes.RUNTIME_KEY]
        self.assertEqual(runtime.exact, 5)
        self.assertEqual(runtime.approximate, 1)
        self.assertEqual(runtime.residual_window, 1)

    def test_quality_fallback_refreshes_residual_for_the_next_step(self):
        model = FakeModel()
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approximate_calls = 0

        def approximate(q, k, v, heads, **kwargs):
            nonlocal approximate_calls
            approximate_calls += 1
            return q if approximate_calls == 1 else q * 3

        with patch.object(nodes, "get_exact_backend", return_value=exact):
            with patch.object(nodes, "get_approximate_backend", return_value=approximate):
                patched = nodes.DiTFastAttnPatch().patch(
                    model,
                    exact_backend="sdpa",
                    approximate_backend="window_sparse",
                    topk=0.25,
                    window_size=128,
                    tau=1.0,
                    exact_layers="",
                    min_tokens=128,
                    probe_count=4,
                    quality_threshold=0.01,
                    strict=True,
                )[0]
        q = torch.randn(1, 256, 256, dtype=torch.bfloat16)
        schedule = torch.tensor([1.0, 0.8, 0.6, 0.3, 0.0])
        current = torch.tensor([1.0])
        options = {"sigmas": current, "sample_sigmas": schedule, "block_index": 0}
        patched.override(q, q, q, 2, transformer_options=options)
        current[0] = 0.8
        second = patched.override(q, q, q, 2, transformer_options=options)
        current[0] = 0.6
        third = patched.override(q, q, q, 2, transformer_options=options)
        torch.testing.assert_close(second, q * 2)
        torch.testing.assert_close(third, q * 2)
        runtime = patched.model_options[nodes.RUNTIME_KEY]
        self.assertEqual(runtime.exact, 2)
        self.assertEqual(runtime.approximate, 1)
        self.assertEqual(runtime.quality_fallback, 1)
        self.assertEqual(runtime.quality_pass, 1)
        self.assertEqual(runtime.residual_cache, 2)

    def test_ditfastattn_quality_gate_returns_full_exact_on_bad_probe(self):
        model = FakeModel()
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approximate_calls = 0

        def approximate(q, k, v, heads, **kwargs):
            nonlocal approximate_calls
            approximate_calls += 1
            return q if approximate_calls == 1 else q * 3

        with patch.object(nodes, "get_exact_backend", return_value=exact):
            with patch.object(nodes, "get_approximate_backend", return_value=approximate):
                patched = nodes.DiTFastAttnPatch().patch(
                    model,
                    exact_backend="sdpa",
                    approximate_backend="window_sparse",
                    topk=0.7,
                    window_size=128,
                    tau=1.0,
                    exact_layers="",
                    min_tokens=128,
                    probe_count=4,
                    quality_threshold=0.01,
                    strict=True,
                )[0]
        q = torch.randn(1, 256, 256, dtype=torch.bfloat16)
        schedule = torch.tensor([1.0, 0.7, 0.3, 0.0])
        current = torch.tensor([1.0])
        options = {"sigmas": current, "sample_sigmas": schedule, "block_index": 0}
        patched.override(q, q, q, 2, transformer_options=options)
        current[0] = 0.7
        out = patched.override(q, q, q, 2, transformer_options=options)
        torch.testing.assert_close(out, q * 2)
        runtime = patched.model_options[nodes.RUNTIME_KEY]
        self.assertEqual(runtime.exact, 2)
        self.assertEqual(runtime.approximate, 0)
        self.assertEqual(runtime.quality_fallback, 1)
        self.assertEqual(runtime.fallback, 1)
        self.assertEqual(runtime.last_reason, "quality_gate")

    def test_static_kv_node_delegates_to_adapter_registry(self):
        model = FakeModel()

        class FakeAdapter:
            def patch(self, received_model, mode):
                self.received_model = received_model
                self.mode = mode
                return received_model

        adapter = FakeAdapter()
        with patch.object(nodes, "get_model_adapter", return_value=adapter) as get_adapter:
            patched = nodes.StaticKVPatch().patch(model, adapter="h3", mode="instrument")[0]

        self.assertIs(patched, model)
        self.assertIs(adapter.received_model, model)
        self.assertEqual(adapter.mode, "instrument")
        get_adapter.assert_called_once_with("h3", mode="instrument")
        self.assertIn("StaticKVPatch", nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("StaticKVStats", nodes.NODE_CLASS_MAPPINGS)

    def test_static_kv_stats_reads_and_resets_adapter_runtime(self):
        class Runtime:
            calls = 3
            blocks = 150
            static_rows = 128
            active_rows = 4096
            cache_hits = 0
            cache_misses = 0
            cache_bytes = 0
            step_index = 2
            last_status = "instrumented"
            reset_called = False

            def reset(self):
                self.reset_called = True

        model = FakeModel()
        runtime = Runtime()
        model.model_options[nodes.STATIC_KV_RUNTIME_KEY] = runtime

        values = nodes.StaticKVStats().read(model, reset=True)

        self.assertEqual(values[:7], (3, 150, 128, 4096, 0, 0, 0))
        self.assertIn("static_rows=128", values[7])
        self.assertIn("status=instrumented", values[7])
        self.assertTrue(runtime.reset_called)

    def test_cache_mode_none_fallback_skips_second_approx_and_residual_cache(self):
        model = FakeModel()
        exact = lambda q, k, v, heads, **kwargs: q * 2
        approx_calls = 0

        def approximate(q, k, v, heads, **kwargs):
            nonlocal approx_calls
            approx_calls += 1
            return q * 3

        with patch.object(nodes, "get_exact_backend", return_value=exact):
            with patch.object(nodes, "get_approximate_backend", return_value=approximate):
                patched = nodes.DiTFastAttnPatch().patch(
                    model,
                    exact_backend="sdpa",
                    approximate_backend="window_sparse",
                    topk=0.25,
                    window_size=128,
                    tau=1.0,
                    exact_layers="",
                    min_tokens=128,
                    probe_count=4,
                    quality_threshold=0.01,
                    strict=True,
                    cache_mode="none",
                )[0]
        q = torch.randn(1, 256, 256, dtype=torch.bfloat16)
        schedule = torch.tensor([1.0, 0.7, 0.3, 0.0])
        current = torch.tensor([1.0])
        options = {"sigmas": current, "sample_sigmas": schedule, "block_index": 0}
        patched.override(q, q, q, 2, transformer_options=options)
        current[0] = 0.7
        out = patched.override(q, q, q, 2, transformer_options=options)
        torch.testing.assert_close(out, q * 2)
        runtime = patched.model_options[nodes.RUNTIME_KEY]
        self.assertEqual(approx_calls, 1)
        self.assertEqual(runtime.residual_cache, 0)
        self.assertEqual(runtime.quality_fallback, 1)

    def test_unet_step_wrapper_caches_step_for_all_blocks(self):
        class WrapperModel(FakeModel):
            def __init__(self):
                super().__init__()
                self.unet_wrapper = None

            def clone(self):
                c = WrapperModel()
                c.model_options = {**self.model_options}
                return c

            def set_model_unet_function_wrapper(self, wrapper):
                self.unet_wrapper = wrapper

        model = WrapperModel()
        exact = lambda q, k, v, heads, **kwargs: q
        with patch.object(nodes, "get_exact_backend", return_value=exact):
            with patch.object(nodes, "get_approximate_backend", return_value=exact):
                patched = nodes.DiTFastAttnPatch().patch(
                    model,
                    exact_backend="sdpa",
                    approximate_backend="window_sparse",
                    topk=0.25,
                )[0]
        self.assertIsNotNone(patched.unet_wrapper)
        q = torch.randn(1, 256, 256, dtype=torch.bfloat16)
        schedule = torch.tensor([1.0, 0.5, 0.0])
        options = {"sigmas": torch.tensor([1.0]), "sample_sigmas": schedule}

        def fake_model_fn(x, t, **c):
            for blk in range(3):
                c["transformer_options"]["block_index"] = blk
                patched.override(q, q, q, 2, transformer_options=c["transformer_options"])
            return x

        patched.unet_wrapper(fake_model_fn, {"input": q, "timestep": None, "c": {"transformer_options": options}})
        self.assertEqual(options["_collab_step"], (0, 2))
        self.assertEqual(patched.model_options[nodes.RUNTIME_KEY].total, 3)


    def test_step_backends_selects_per_step_exact_backend(self):
        model = FakeModel()
        sdpa = lambda q, k, v, heads, **kwargs: q + 1
        kitchen = lambda q, k, v, heads, **kwargs: q + 2

        def fake_backend(name):
            return {"sdpa": sdpa, "kitchen": kitchen}[name]

        with patch.object(nodes, "get_exact_backend", side_effect=fake_backend):
            with patch.object(nodes, "get_approximate_backend", return_value=sdpa):
                patched = nodes.DiTFastAttnPatch().patch(
                    model,
                    exact_backend="sdpa",
                    approximate_backend="window_sparse",
                    topk=0.25,
                    min_tokens=1048576,
                    cache_mode="none",
                    probe_count=0,
                    step_backends="sdpa,kitchen,kitchen,sdpa",
                )[0]
        q = torch.zeros(1, 256, 256, dtype=torch.bfloat16)
        schedule = torch.tensor([1.0, 0.8, 0.6, 0.4, 0.0])
        results = []
        for step, sig in enumerate([1.0, 0.8, 0.6, 0.4]):
            options = {"sigmas": torch.tensor([sig]), "sample_sigmas": schedule, "block_index": 0}
            results.append(patched.override(q, q, q, 2, transformer_options=options))
        torch.testing.assert_close(results[0], q + 1)  # step0 sdpa
        torch.testing.assert_close(results[1], q + 2)  # step1 kitchen
        torch.testing.assert_close(results[2], q + 2)  # step2 kitchen
        torch.testing.assert_close(results[3], q + 1)  # step3 sdpa


if __name__ == "__main__":
    unittest.main()
