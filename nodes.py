# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""ComfyUI nodes for model-agnostic Relay-Attn."""

from __future__ import annotations

import re
import types

try:
    from .adapters import RUNTIME_KEY as STATIC_KV_RUNTIME_KEY
    from .adapters import adapter_names, get_model_adapter
    from .adapters import BLOCK_SPARSE_RUNTIME_KEY, block_sparse_adapter_names, build_block_sparse_patcher
    from .core.block_sparse_policy import CanonicalSparsePolicy, parse_layer_indices, parse_step_topk_overrides
    from .lib.anchors import AnchorCapture
    from .lib.backends import BackendIneligibleError, get_approximate_backend, get_exact_backend
    from .lib.calibration import OfflineCalibrator, normalize_plan, parse_plan_text
    from .lib.context_patch import RUNTIME_KEY as CONTEXT_RUNTIME_KEY
    from .lib.context_patch import ContextWindowRuntime, patch_context_windows
    from .lib.ditfastattn import ResidualSchedule
    from .lib.policy import AttentionPolicy, PolicyContext, should_use_exact
    from .lib.profiler import StageProfiler
    from .lib.residual import probe_relative_error
    from .lib.runtime import AttentionRuntime, StepTracker
    from .core.layer_precision import LayerPrecisionPolicy, parse_index_set
    from .lib.layer_precision_patcher import install_layer_precision_patch, LAYER_PRECISION_RUNTIME_KEY
    from .adapters import reblock_reuse_adapter_names, build_reblock_reuse_patcher
    from .core.reblock_schedule import SpatiotemporalReusePolicy, parse_step_or_layer_set
    from .core.post_cfg_cache import PostCFGCachePolicy
    from .lib.post_cfg_cache_patcher import PostCFGCachePatcher, POST_CFG_CACHE_RUNTIME_KEY
    from .core.progressive_lift import ProgressiveLiftConfig
    from .lib.progressive_lift_sampler import install_resolution_gated_attention_patch, run_progressive_lift_sampling
    from .lib.lcm_progressive_sampler import sample_lcm_progressive
    from .lib.chunked_qkv_reuse import (
        CHUNKED_QKV_REUSE_RUNTIME_KEY,
        ChunkedQKVReusePatcher,
        ChunkedQKVReuseStats as ChunkedQKVReuseRuntimeStats,
    )
except ImportError:  # standalone source-tree tests
    from adapters import RUNTIME_KEY as STATIC_KV_RUNTIME_KEY
    from adapters import adapter_names, get_model_adapter
    from adapters import BLOCK_SPARSE_RUNTIME_KEY, block_sparse_adapter_names, build_block_sparse_patcher
    from core.block_sparse_policy import CanonicalSparsePolicy, parse_layer_indices, parse_step_topk_overrides
    from lib.anchors import AnchorCapture
    from lib.backends import BackendIneligibleError, get_approximate_backend, get_exact_backend
    from lib.calibration import OfflineCalibrator, normalize_plan, parse_plan_text
    from lib.context_patch import RUNTIME_KEY as CONTEXT_RUNTIME_KEY
    from lib.context_patch import ContextWindowRuntime, patch_context_windows
    from lib.ditfastattn import ResidualSchedule
    from lib.policy import AttentionPolicy, PolicyContext, should_use_exact
    from lib.profiler import StageProfiler
    from lib.residual import probe_relative_error
    from lib.runtime import AttentionRuntime, StepTracker
    from core.layer_precision import LayerPrecisionPolicy, parse_index_set
    from lib.layer_precision_patcher import install_layer_precision_patch, LAYER_PRECISION_RUNTIME_KEY
    from adapters import reblock_reuse_adapter_names, build_reblock_reuse_patcher
    from core.reblock_schedule import SpatiotemporalReusePolicy, parse_step_or_layer_set
    from core.post_cfg_cache import PostCFGCachePolicy
    from lib.post_cfg_cache_patcher import PostCFGCachePatcher, POST_CFG_CACHE_RUNTIME_KEY
    from core.progressive_lift import ProgressiveLiftConfig
    from lib.progressive_lift_sampler import install_resolution_gated_attention_patch, run_progressive_lift_sampling
    from lib.lcm_progressive_sampler import sample_lcm_progressive
    from lib.chunked_qkv_reuse import (
        CHUNKED_QKV_REUSE_RUNTIME_KEY,
        ChunkedQKVReusePatcher,
        ChunkedQKVReuseStats as ChunkedQKVReuseRuntimeStats,
    )

RUNTIME_KEY = "relay_attn_runtime"
PROFILE_RUNTIME_KEY = "relay_attn_profile"
WEB_DIRECTORY = "./web"


def _parse_layers(text):
    return tuple(int(value) for value in re.findall(r"\d+", text or ""))


def _unwrap(value):
    if hasattr(value, "tensor") and callable(getattr(value, "take", None)):
        return value.take()
    return value


def _options_from_call(args, kwargs):
    if len(args) > 3:
        return args[3]
    return kwargs.get("transformer_options", {})


def _block_count(diffusion_model):
    for name in ("transformer_blocks", "layers", "blocks"):
        value = getattr(diffusion_model, name, None)
        if value is not None:
            try:
                return len(value)
            except TypeError:
                pass
    raise ValueError("Cannot infer transformer block count for offline calibration")


class DiTFastAttnPatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "exact_backend": (["sdpa", "kitchen", "sage", "flash4"],),
                "approximate_backend": (["window_sparse", "sparge", "sol", "tome"],),
                "quality_mode": (["strict", "balanced", "preview", "h3_video", "custom"],),
            },
            "optional": {
                "topk": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 1.0, "step": 0.05}),
                "token_ratio": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05}),
                "extra_tokens": ("INT", {"default": 256, "min": 0, "max": 256, "step": 64}),
                "window_size": ("INT", {"default": 128, "min": -1, "max": 4096, "step": 64, "tooltip": "局部窗口；-1=auto(按 token 1/4 自适应)，0=dense(无窗口)"}),
                "tau": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05}),
                "approx_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "approx_end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "exact_layers": ("STRING", {"default": ""}),
                "min_tokens": ("INT", {"default": 128, "min": 0, "max": 1048576, "step": 128}),
                "probe_count": ("INT", {"default": 8, "min": 0, "max": 256, "step": 1}),
                "quality_threshold": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 1.0, "step": 0.005}),
                "strict": ("BOOLEAN", {"default": True}),
                "plan_json": ("STRING", {"default": "", "multiline": True}),
                "calibrate": ("BOOLEAN", {"default": False}),
                "calibration_threshold": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.005}),
                "calibration_output": ("STRING", {"default": ""}),
                "calibration_metric": (["relative_l1"],),
                "calibration_candidates": ("STRING", {"default": "output_share,residual_window"}),
                "calibration_blocks": ("STRING", {"default": ""}),
                "calibration_steps": ("STRING", {"default": ""}),
                "cache_mode": (["residual", "none"],),
                "cache_budget_mb": ("INT", {"default": 4096, "min": 0, "max": 1048576, "step": 256}),
                "profile": ("BOOLEAN", {"default": False}),
                "profile_output": ("STRING", {"default": ""}),
                "step_backends": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/attention"
    DESCRIPTION = (
        "Model-agnostic DiTFastAttn residual scheduling with pluggable sparse/token "
        "backends. strict is default; preview disables gates; h3_video is a preset tuned "
        "for H3 video progressive sampling. Offline calibration is driven by calibrate=True, "
        "not quality_mode."
    )

    def patch(
        self,
        model,
        exact_backend,
        approximate_backend,
        topk=0.25,
        token_ratio=0.3,
        extra_tokens=256,
        window_size=128,
        tau=1.0,
        approx_start=0.0,
        approx_end=1.0,
        exact_layers="",
        min_tokens=128,
        quality_mode="strict",
        probe_count=8,
        quality_threshold=0.02,
        strict=True,
        plan_json="",
        calibrate=False,
        calibration_threshold=0.05,
        calibration_output="",
        calibration_metric="relative_l1",
        calibration_candidates="output_share,residual_window",
        calibration_blocks="",
        calibration_steps="",
        cache_mode="residual",
        cache_budget_mb=4096,
        cache_budget_max_fraction=0.25,
        profile=False,
        profile_output="",
        step_backends="",
    ):
        quality_mode = str(quality_mode)
        presets = {
            "strict": dict(probe_count=8, quality_threshold=0.02),
            "balanced": dict(probe_count=4, quality_threshold=0.05),
            "preview": dict(probe_count=0, quality_threshold=0.0),
            "h3_video": dict(
                exact_backend="kitchen",
                approximate_backend="window_sparse",
                topk=0.25,
                window_size=-1,
                cache_mode="residual",
                cache_budget_mb=0,              # 0 = auto
                cache_budget_max_fraction=0.25, # 残差缓存 ≤ 可用显存 25%
                approx_start=0.0,
                approx_end=0.8,
                min_tokens=12288,
                probe_count=4,
                quality_threshold=0.05,
            ),
            "custom": {},
        }
        ov = presets.get(quality_mode)
        if ov is None:
            raise ValueError(f"Unsupported quality_mode: {quality_mode}")
        probe_count = int(ov.get("probe_count", probe_count))
        quality_threshold = float(ov.get("quality_threshold", quality_threshold))
        exact_backend = str(ov.get("exact_backend", exact_backend))
        approximate_backend = str(ov.get("approximate_backend", approximate_backend))
        window_size = int(ov.get("window_size", window_size))
        cache_mode = str(ov.get("cache_mode", cache_mode))
        cache_budget_mb = int(ov.get("cache_budget_mb", cache_budget_mb))
        cache_budget_max_fraction = float(ov.get("cache_budget_max_fraction", 0.25))
        approx_start = float(ov.get("approx_start", approx_start))
        approx_end = float(ov.get("approx_end", approx_end))
        min_tokens = int(ov.get("min_tokens", min_tokens))
        probe_count = int(probe_count)
        quality_threshold = float(quality_threshold)
        approx_start = float(approx_start)
        approx_end = float(approx_end)
        if not 0.0 <= approx_start <= approx_end <= 1.0:
            raise ValueError("approx_start/approx_end must satisfy 0 <= start <= end <= 1")
        calibrate = bool(calibrate)
        cache_mode = str(cache_mode)
        if cache_mode not in {"residual", "none"}:
            raise ValueError(f"Unsupported cache_mode: {cache_mode}")
        if calibrate and cache_mode != "residual":
            raise ValueError("Offline calibration requires cache_mode='residual'")
        if calibration_metric != "relative_l1":
            raise ValueError(f"Unsupported calibration metric: {calibration_metric}")
        if calibrate and not str(calibration_output).strip():
            raise ValueError("calibration_output is required when calibrate=True")
        raw_plan = parse_plan_text(str(plan_json)) if not calibrate else {}

        exact_fn = get_exact_backend(exact_backend)
        step_backend_names = [s.strip() for s in str(step_backends).split(",") if s.strip()]
        step_backend_fns = {name: get_exact_backend(name) for name in dict.fromkeys(step_backend_names)}
        approximate_fn = get_approximate_backend(
            approximate_backend,
            topk=float(topk),
            window_size=int(window_size),
            tau=float(tau),
            token_ratio=float(token_ratio),
            extra_tokens=int(extra_tokens),
        )
        policy = AttentionPolicy(
            exact_layers=_parse_layers(exact_layers),
            min_tokens=max(int(min_tokens), 12288) if int(window_size) < 0 else int(min_tokens),
            supported_devices=("cuda", "cpu"),
        )
        runtime = AttentionRuntime(quality_mode=quality_mode)
        tracker = StepTracker()
        schedule = None
        calibrator = None
        auto_block_bytes = None
        calibrating = False

        def ensure_schedule(total_steps):
            nonlocal schedule, calibrator, auto_block_bytes
            if schedule is None:
                if calibrate:
                    schedule = ResidualSchedule(["full"] * total_steps)
                    calibrator = OfflineCalibrator(
                        schedule,
                        threshold=float(calibration_threshold),
                        metric=str(calibration_metric),
                        output_path=str(calibration_output),
                        blocks=_parse_layers(calibration_blocks) if str(calibration_blocks).strip() else None,
                        steps=_parse_layers(calibration_steps) if str(calibration_steps).strip() else None,
                        candidates=[value.strip() for value in str(calibration_candidates).split(",") if value.strip()],
                    )
                elif raw_plan:
                    schedule = ResidualSchedule.from_plan(normalize_plan(raw_plan, total_steps), total_steps)
                else:
                    methods = []
                    denominator = max(total_steps - 1, 1)
                    for index in range(total_steps):
                        progress = index / denominator
                        in_band = approx_start <= progress <= approx_end
                        approximate_method = "residual_window" if cache_mode == "residual" else "residual_window_without_residual"
                        methods.append(approximate_method if in_band else "full")
                    if methods:
                        methods[0] = "full"
                        methods[-1] = "full"
                    schedule = ResidualSchedule(methods)
            if int(cache_budget_mb) > 0:
                schedule.cache_budget_bytes = int(cache_budget_mb) * 1024 * 1024
            elif auto_block_bytes is not None:
                schedule.set_auto_budget(
                    per_block_bytes=auto_block_bytes,
                    max_fraction=float(cache_budget_max_fraction),
                )
            # else: auto_block_bytes 尚未观测到（首次 step），budget 保持 None = 不限制
            return schedule

        def measured_approximate(q, k, v, heads, **kwargs):
            runtime.approximate_calls += 1
            return approximate_fn(q, k, v, heads, **kwargs)

        def override(q, k, v, heads, mask=None, **kwargs):
            nonlocal schedule, calibrating, auto_block_bytes
            q, k, v = _unwrap(q), _unwrap(k), _unwrap(v)
            transformer_options = kwargs.get("transformer_options") or {}
            tracked = tracker.read_in_block(transformer_options)
            if tracked is None:
                runtime.total += 1
                runtime.exact += 1
                runtime.last_reason = "no_schedule"
                return exact_fn(q, k, v, heads, mask=mask, **kwargs)
            step_index, total_steps = tracked
            if auto_block_bytes is None and q.numel() > 0:
                auto_block_bytes = q.numel() * q.element_size()
            exact_fn_step = (
                step_backend_fns[step_backend_names[step_index]]
                if 0 <= step_index < len(step_backend_names)
                else exact_fn
            )
            ensure_schedule(total_steps)
            if tracker.just_reset:
                schedule.reset()
                tracker.just_reset = False

            block_index = transformer_options.get("block_index")
            tokens = q.shape[2] if q.ndim == 4 else q.shape[1]
            head_dim = q.shape[-1] if q.ndim == 4 else q.shape[-1] // heads
            decision = should_use_exact(
                policy,
                PolicyContext(
                    tokens=tokens,
                    heads=heads,
                    head_dim=head_dim,
                    dtype=q.dtype,
                    device_type=q.device.type,
                    has_mask=mask is not None,
                    gqa=k.shape != q.shape,
                    step_index=step_index,
                    total_steps=total_steps,
                    block_index=block_index,
                ),
            )
            force_full = decision.exact
            method = schedule.method_for(block_index, step_index)
            missing_cache = (
                method == "residual_window" and not schedule.has_residual(block_index)
            ) or (method == "output_share" and not schedule.has_output(block_index))
            if missing_cache:
                force_full = True
                runtime.last_reason = "missing_cache"
            elif force_full:
                runtime.last_reason = decision.reason
            else:
                runtime.last_reason = method
            runtime.total += 1

            try:
                out = schedule.run(
                    q,
                    k,
                    v,
                    heads,
                    exact_fn_step,
                    measured_approximate,
                    block_index=block_index,
                    step_index=step_index,
                    mask=mask,
                    force_full=force_full,
                    **kwargs,
                )
            except BackendIneligibleError:
                runtime.fallback += 1
                runtime.exact += 1
                runtime.last_reason = "backend_ineligible"
                return exact_fn_step(q, k, v, heads, mask=mask, **kwargs)
            except Exception:
                runtime.kernel_error += 1
                if strict:
                    raise
                runtime.fallback += 1
                runtime.exact += 1
                runtime.last_reason = "kernel_error"
                return exact_fn_step(q, k, v, heads, mask=mask, **kwargs)

            if not calibrating and not force_full and "residual_window" in method and probe_count > 0:
                error, probes = probe_relative_error(
                    q,
                    k,
                    v,
                    heads,
                    out,
                    exact_fn_step,
                    probe_count,
                    mask=None,
                    **kwargs,
                )
                runtime.probe += probes
                runtime.last_error = error
                if error > quality_threshold:
                    runtime.quality_fallback += 1
                    runtime.fallback += 1
                    runtime.exact += 1
                    runtime.last_reason = "quality_gate"
                    exact_out = exact_fn_step(q, k, v, heads, mask=mask, **kwargs)
                    if cache_mode == "residual" and method == "residual_window":
                        try:
                            window = measured_approximate(q, k, v, heads, mask=None, **kwargs)
                            schedule.cache_residual(block_index, exact_out, window)
                            runtime.residual_cache += 1
                        except Exception:
                            runtime.kernel_error += 1
                            if strict:
                                raise
                    return exact_out
                runtime.quality_pass += 1

            if force_full or "full" in method:
                runtime.exact += 1
                if not force_full and schedule.needs_residual(block_index, step_index):
                    runtime.residual_cache += 1
            else:
                runtime.approximate += 1
                if "residual_window" in method:
                    runtime.residual_window += 1
                elif method == "output_share":
                    runtime.output_share += 1
            return out

        def container_function(q, k, v, heads, **kwargs):
            return override(q, k, v, heads, **kwargs)

        override.container_function = container_function
        patched = model.clone()
        patched.set_model_optimized_attention(override)
        profiler = None
        if profile:
            profiler = StageProfiler(profile_output or None)
            diffusion_model = patched.get_model_object("diffusion_model")
            profiler.install_blocks(diffusion_model)
            profiler.install_model(diffusion_model)
            # M4A-0: time prefetch_queue_pop (PCIe wait) via perf_counter (CPU-side)
            try:
                import comfy.model_prefetch as _mp
                _orig_pop = _mp.prefetch_queue_pop
                def _timed_pop(*a, **k):
                    import time as _t
                    t0 = _t.perf_counter()
                    try:
                        return _orig_pop(*a, **k)
                    finally:
                        profiler.totals["prefetch_s"] = profiler.totals.get("prefetch_s", 0.0) + (_t.perf_counter() - t0)
                _mp.prefetch_queue_pop = _timed_pop
            except Exception:
                pass
        if hasattr(patched, "set_model_unet_function_wrapper"):
            def unet_step_wrapper(model_function, params):
                c = params.get("c") or {}
                options = c.get("transformer_options")
                if isinstance(options, dict):
                    tracker.on_step_begin(options)
                out = model_function(params["input"], params["timestep"], **c)
                if profiler is not None and tracker.step_index >= 0:
                    tracked = tracker.read_in_block(options) if isinstance(options, dict) else None
                    if tracked is not None and tracked[0] >= tracked[1] - 1:
                        profiler.dump()
                        print(
                            f"[DiTFastAttn runtime] quality_mode={runtime.quality_mode} "
                            f"total={runtime.total} exact={runtime.exact} "
                            f"approximate={runtime.approximate} probe={runtime.probe} "
                            f"fallback={runtime.fallback} kernel_error={runtime.kernel_error} "
                            f"approx_calls={runtime.approximate_calls} "
                            f"residual_cache={runtime.residual_cache} residual_window={runtime.residual_window} "
                            f"output_share={runtime.output_share} quality_pass={runtime.quality_pass} "
                            f"quality_fallback={runtime.quality_fallback} last_error={runtime.last_error:.6f} "
                            f"reason={runtime.last_reason}",
                            flush=True,
                        )
                return out

            patched.set_model_unet_function_wrapper(unet_step_wrapper)
        patched.model_options[RUNTIME_KEY] = runtime
        if profiler is not None:
            patched.model_options[PROFILE_RUNTIME_KEY] = profiler
        if calibrate:
            diffusion_model = patched.get_model_object("diffusion_model")
            original_forward = patched.get_model_object("diffusion_model._forward")
            block_count = _block_count(diffusion_model)

            def calibrated_forward(self, *args, **kwargs):
                nonlocal calibrating
                options = _options_from_call(args, kwargs)
                tracked = tracker.update(options)
                if tracked is None:
                    return original_forward(*args, **kwargs)
                step_index, total_steps = tracked
                ensure_schedule(total_steps)
                calibrating = True
                try:
                    return calibrator.calibrate_step(
                        original_forward,
                        args,
                        kwargs,
                        step_index,
                        total_steps,
                        block_count,
                    )
                finally:
                    calibrating = False

            patched.add_object_patch(
                "diffusion_model._forward",
                types.MethodType(calibrated_forward, diffusion_model),
            )
        return (patched,)


class ContextWindowPatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "tile_width": ("INT", {"default": 32, "min": 1, "max": 4096, "step": 1}),
                "tile_height": ("INT", {"default": 32, "min": 1, "max": 4096, "step": 1}),
                "overlap_width": ("INT", {"default": 4, "min": 0, "max": 4096, "step": 1}),
                "overlap_height": ("INT", {"default": 4, "min": 0, "max": 4096, "step": 1}),
                "blend_profile": (["cosine", "linear"],),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/context"
    DESCRIPTION = "Model-agnostic overlapping spatial context windows at the ComfyUI model-forward boundary."

    def patch(self, model, tile_width, tile_height, overlap_width, overlap_height, blend_profile):
        return (
            patch_context_windows(
                model,
                tile_height=tile_height,
                tile_width=tile_width,
                overlap_height=overlap_height,
                overlap_width=overlap_width,
                blend_profile=blend_profile,
            ),
        )


class ContextWindowStats:
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "reset": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "after_sampling": ("LATENT",),
            }
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "INT", "FLOAT", "STRING")
    FUNCTION = "read"
    CATEGORY = "model_patches/context"

    def read(self, model, reset, after_sampling=None):
        runtime = model.model_options.get(CONTEXT_RUNTIME_KEY)
        if runtime is None:
            runtime = ContextWindowRuntime()
        summary = (
            f"calls={runtime.calls} tiled_calls={runtime.tiled_calls} tiles={runtime.tiles} "
            f"full_cells={runtime.full_cells} processed_cells={runtime.processed_cells} "
            f"full_pairs={runtime.full_pairs} processed_pairs={runtime.processed_pairs} "
            f"reduction={runtime.reduction:.4f} last_shape={runtime.last_shape} "
            f"status={runtime.last_status}"
        )
        values = (
            runtime.calls,
            runtime.tiled_calls,
            runtime.tiles,
            runtime.full_cells,
            runtime.processed_cells,
            runtime.reduction,
            summary,
        )
        if reset:
            runtime.calls = runtime.tiled_calls = runtime.tiles = 0
            runtime.full_cells = runtime.processed_cells = 0
            runtime.full_pairs = runtime.processed_pairs = 0
            runtime.last_shape = runtime.last_status = ""
        return values


class RelayAttnStats:
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "reset": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "after_sampling": ("LATENT",),
            }
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "INT", "INT", "FLOAT", "STRING")
    FUNCTION = "read"
    CATEGORY = "model_patches/attention"

    def read(self, model, reset, after_sampling=None):
        runtime = model.model_options.get(RUNTIME_KEY)
        if runtime is None:
            runtime = AttentionRuntime()
        line = (
            f"quality_mode={runtime.quality_mode} total={runtime.total} exact={runtime.exact} "
            f"approximate={runtime.approximate} probe={runtime.probe} fallback={runtime.fallback} "
            f"kernel_error={runtime.kernel_error} approx_calls={runtime.approximate_calls} "
            f"residual_cache={runtime.residual_cache} residual_window={runtime.residual_window} "
            f"output_share={runtime.output_share} quality_pass={runtime.quality_pass} "
            f"quality_fallback={runtime.quality_fallback} last_error={runtime.last_error:.6f} "
            f"reason={runtime.last_reason}"
        )
        values = (
            runtime.total,
            runtime.exact,
            runtime.approximate,
            runtime.probe,
            runtime.fallback,
            runtime.kernel_error,
            runtime.last_error,
            line,
        )
        if reset:
            runtime.reset()
        return values


class ModelAnchorCapture:
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "capture_dir": ("STRING", {"default": ""}),
                "steps": ("STRING", {"default": "0,3,5,7"}),
            },
            "optional": {
                "replay_dir": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/attention"
    DESCRIPTION = "Capture/replay frozen model input x_t and velocity v at anchor steps (L2 track-A)."

    def patch(self, model, capture_dir, steps, replay_dir=""):
        capture = AnchorCapture(capture_dir or None, steps, replay_dir or None)
        patched = model.clone()
        capture.install(patched)
        return (patched,)


class StaticKVPatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "adapter": (list(adapter_names()),),
                "mode": (["instrument"],),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/attention"
    DESCRIPTION = "Model-adapter static K/V instrumentation; output is unchanged."

    def patch(self, model, adapter, mode):
        return (get_model_adapter(adapter, mode=mode).patch(model, mode=mode),)


class StaticKVStats:
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "reset": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "after_sampling": ("LATENT",),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "INT", "INT", "INT", "STRING")
    FUNCTION = "read"
    CATEGORY = "model_patches/attention"

    def read(self, model, reset, after_sampling=None):
        runtime = model.model_options.get(STATIC_KV_RUNTIME_KEY)
        values = tuple(
            int(getattr(runtime, name, 0))
            for name in ("calls", "blocks", "static_rows", "active_rows", "cache_hits", "cache_misses", "cache_bytes")
        )
        line = (
            f"calls={values[0]} blocks={values[1]} static_rows={values[2]} active_rows={values[3]} "
            f"cache_hits={values[4]} cache_misses={values[5]} cache_bytes={values[6]} "
            f"step={getattr(runtime, 'step_index', -1)} status={getattr(runtime, 'last_status', '')} "
            f"layout={getattr(runtime, 'last_layout', '')}"
        )
        if reset and runtime is not None:
            runtime.reset()
        return (*values, line)


class CanonicalBlockSparsePatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "adapter": (list(block_sparse_adapter_names()),),
                "exact_first_steps": ("INT", {"default": 1, "min": 0, "max": 64, "step": 1}),
                "exact_last_steps": ("INT", {"default": 0, "min": 0, "max": 64, "step": 1}),
                "exact_layers": ("STRING", {"default": ""}),
                "exact_backend": (["sdpa", "kitchen", "inherit"],),
                "min_tokens": ("INT", {"default": 12288, "min": 256, "max": 262144, "step": 256}),
                "topk_ratio": ("FLOAT", {"default": 0.20, "min": 0.05, "max": 1.0, "step": 0.05}),
                "step_topk_overrides": ("STRING", {"default": ""}),
                "tau": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 4.0, "step": 0.05}),
                "reweight": ("BOOLEAN", {"default": True}),
                "tail_granularity": (["query", "block"],),
                "anchor_dtype": (["float32", "bfloat16"],),
                "layout_mode": (["content_reblock", "raster_direct", "morton3d", "raster_invperm"],),
                "reblock_layout": (["q_reuse_k", "independent"],),
                "reblock_reuse_layers": ("INT", {"default": 2, "min": 1, "max": 8, "step": 1}),
                "reblock_reuse_start_layer": ("INT", {"default": 1, "min": 0, "max": 50, "step": 1}),
                "producer_chunk": ("INT", {"default": 16384, "min": 64, "max": 65536, "step": 64}),
                "strict": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/attention"
    DESCRIPTION = "Model-agnostic canonical block-sparse patch (content_reblock) with exact-BF16 sink protection."

    def patch(self, model, adapter, exact_first_steps, exact_last_steps, exact_layers,
              exact_backend, min_tokens, topk_ratio, step_topk_overrides, tau, reweight,
              tail_granularity, anchor_dtype, layout_mode, reblock_layout,
              reblock_reuse_layers, reblock_reuse_start_layer, producer_chunk, strict):
        policy = CanonicalSparsePolicy(
            exact_first_steps=int(exact_first_steps),
            exact_last_steps=int(exact_last_steps),
            exact_layers=parse_layer_indices(exact_layers),
            exact_backend=str(exact_backend),
            min_tokens=int(min_tokens),
            default_topk_ratio=float(topk_ratio),
            step_topk_overrides=parse_step_topk_overrides(step_topk_overrides),
            tau=float(tau), reweight=bool(reweight),
            tail_granularity=str(tail_granularity), anchor_dtype=str(anchor_dtype),
            layout_mode=str(layout_mode), reblock_layout=str(reblock_layout),
            reblock_reuse_layers=int(reblock_reuse_layers),
            reblock_reuse_start_layer=int(reblock_reuse_start_layer), strict=bool(strict),
        )
        patcher = build_block_sparse_patcher(str(adapter), policy, producer_chunk=int(producer_chunk))
        return (patcher.patch(model),)


class CanonicalBlockSparseStats:
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"model": ("MODEL",), "reset": ("BOOLEAN", {"default": False})},
            "optional": {"after_sampling": ("LATENT",)},
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "INT", "STRING")
    FUNCTION = "read"
    CATEGORY = "model_patches/attention"

    def read(self, model, reset, after_sampling=None):
        sink = model.model_options.get(BLOCK_SPARSE_RUNTIME_KEY)
        if sink is None:
            return (0, 0, 0, 0, 0, "no_runtime")
        summary = (f"total={sink.total} exact={sink.exact} approximate={sink.approximate} "
                   f"fallback={sink.fallback} kernel_error={sink.kernel_error} reason={sink.last_reason} "
                   f"reblock_builds={getattr(sink,'reblock_builds',0)} reblock_reuses={getattr(sink,'reblock_reuses',0)}")
        values = (sink.total, sink.exact, sink.approximate, sink.fallback, sink.kernel_error, summary)
        if reset:
            sink.reset()
        return values


class LayerSelectivePrecisionPatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "exact_backend": (["sdpa", "kitchen", "sage", "flash4"],),
                "fast_backend": (["kitchen", "sage", "sdpa"],),
                "target_steps": ("STRING", {"default": "0"}),
                "exact_layers": ("STRING", {"default": "0,1,45,48,49"}),
                "min_tokens": ("INT", {"default": 12288, "min": 0, "max": 262144, "step": 256}),
            },
            "optional": {"probe_mode": ("BOOLEAN", {"default": False})},
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/attention"
    DESCRIPTION = (
        "Model-agnostic zero-copy layer-selective mixed-precision attention scheduler. "
        "Composes directly with sparse attention nodes via dense_backend='inherit'."
    )

    def patch(self, model, exact_backend, fast_backend, target_steps, exact_layers, min_tokens, probe_mode=False):
        policy = LayerPrecisionPolicy(
            target_steps=parse_index_set(target_steps),
            exact_layers=parse_index_set(exact_layers),
            exact_backend=str(exact_backend),
            fast_backend=str(fast_backend),
            min_tokens=int(min_tokens),
        )
        patched = install_layer_precision_patch(
            model, policy,
            exact_fn=get_exact_backend(exact_backend),
            fast_fn=get_exact_backend(fast_backend),
            probe_mode=bool(probe_mode),
        )
        return (patched,)


class LayerSelectivePrecisionStats:
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"model": ("MODEL",), "reset": ("BOOLEAN", {"default": False})},
            "optional": {"after_sampling": ("LATENT",)},
        }

    RETURN_TYPES = ("INT", "INT", "INT", "STRING")
    FUNCTION = "read"
    CATEGORY = "model_patches/attention"

    def read(self, model, reset, after_sampling=None):
        rt = model.model_options.get(LAYER_PRECISION_RUNTIME_KEY)
        if rt is None:
            return (0, 0, 0, "no_runtime")
        top = ""
        if rt.probe_records:
            try:
                from .core.layer_precision import select_exact_layers_from_profile
            except ImportError:
                from core.layer_precision import select_exact_layers_from_profile
            sel = select_exact_layers_from_profile(rt.probe_records, budget_k=10, always_exact=(0, 49))
            top = " top10=" + ",".join(str(i) for i in sel)
        summary = f"total={rt.total} exact={rt.exact_calls} fast={rt.fast_calls} reason={rt.last_reason}{top}"
        print(f"[LAYER-PROBE] {summary}", flush=True)
        values = (rt.total, rt.exact_calls, rt.fast_calls, summary)
        if reset:
            rt.reset()
        return values


class SpatiotemporalReblockReusePatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "adapter": (list(reblock_reuse_adapter_names()),),
                "reuse_layers": ("INT", {"default": 2, "min": 1, "max": 8, "step": 1}),
                "reuse_start_layer": ("INT", {"default": 0, "min": 0, "max": 50, "step": 1}),
                "cross_step_mode": (["off", "fixed", "adaptive_coherence"],),
                "reuse_steps": ("STRING", {"default": "2,4,6"}),
                "always_refresh_steps": ("STRING", {"default": "1,7"}),
                "coherence_drop_tol": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "storage_mode": (["gpu_compact", "gpu_direct", "cpu_pinned"],),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/attention"
    DESCRIPTION = "Model-agnostic spatiotemporal Landmark-Tree permutation reuse (0-VRAM) over Spark-H3."

    def patch(self, model, adapter, reuse_layers, reuse_start_layer, cross_step_mode,
              reuse_steps, always_refresh_steps, coherence_drop_tol, storage_mode):
        policy = SpatiotemporalReusePolicy(
            reuse_layers=int(reuse_layers),
            reuse_start_layer=int(reuse_start_layer),
            cross_step_mode=str(cross_step_mode),
            reuse_steps=parse_step_or_layer_set(reuse_steps),
            always_refresh_steps=parse_step_or_layer_set(always_refresh_steps),
            coherence_drop_tol=float(coherence_drop_tol),
            storage_mode=str(storage_mode),
        )
        patcher = build_reblock_reuse_patcher(str(adapter), policy)
        return (patcher.patch(model),)


class SpatiotemporalReblockReuseStats:
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"model": ("MODEL",), "reset": ("BOOLEAN", {"default": False})},
            "optional": {"after_sampling": ("LATENT",)},
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "INT", "STRING")
    FUNCTION = "read"
    CATEGORY = "model_patches/attention"

    def read(self, model, reset, after_sampling=None):
        st = model.model_options.get("spatiotemporal_reblock_reuse_runtime")
        if st is None:
            return (0, 0, 0, 0, 0, "no_runtime")
        summary = (f"calls={st.total_calls} builds={st.builds} layer_reuse={st.layer_reuses} "
                   f"step_reuse={st.step_reuses} hit={st.hit_rate:.3f} action={st.last_action}")
        values = (st.total_calls, st.builds, st.layer_reuses, st.step_reuses, st.cache_entries, summary)
        if reset:
            st.reset()
        return values


class PostCFGCachePatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "preset": (["strict_lossless", "balanced_odd", "fast_turbo", "custom"],),
                "predict_space": (["denoised", "velocity", "residual"],),
                "order": ("INT", {"default": 2, "min": 0, "max": 2, "step": 1}),
                "gamma": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.05}),
                "reuse_threshold": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 1.0, "step": 0.01}),
                "start_percent": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 0.9, "step": 0.05}),
                "end_percent": ("FLOAT", {"default": 0.95, "min": 0.1, "max": 1.0, "step": 0.05}),
                "warmup_steps": ("INT", {"default": 5, "min": 0, "max": 12, "step": 1}),
                "tail_exact_steps": ("INT", {"default": 2, "min": 0, "max": 10, "step": 1}),
                "max_consecutive_skips": ("INT", {"default": 1, "min": 0, "max": 6, "step": 1}),
                "max_rel_delta": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/acceleration"
    DESCRIPTION = (
        "WrappersMP PREDICT_NOISE post-guidance 2nd-order damped Newton cache "
        "(zero CFG error amplification, <4 MB VRAM, model-agnostic)."
    )

    def patch(
        self,
        model,
        preset,
        predict_space,
        order,
        gamma,
        reuse_threshold,
        start_percent,
        end_percent,
        warmup_steps,
        tail_exact_steps,
        max_consecutive_skips,
        max_rel_delta,
    ):
        presets = {
            "strict_lossless": dict(
                predict_space="denoised", order=2, gamma=0.75, reuse_threshold=0.12,
                start_percent=0.15, end_percent=0.95, warmup_steps=5, tail_exact_steps=2,
                max_consecutive_skips=1,
            ),
            "balanced_odd": dict(
                predict_space="denoised", order=2, gamma=0.85, reuse_threshold=0.25,
                start_percent=0.15, end_percent=0.97, warmup_steps=5, tail_exact_steps=1,
                max_consecutive_skips=1,
            ),
            "fast_turbo": dict(
                predict_space="denoised", order=2, gamma=0.80, reuse_threshold=0.28,
                start_percent=0.15, end_percent=0.95, warmup_steps=3, tail_exact_steps=2,
                max_consecutive_skips=3,
            ),
        }
        ov = presets.get(preset, {})
        policy = PostCFGCachePolicy(
            predict_space=str(ov.get("predict_space", predict_space)),
            order=int(ov.get("order", order)),
            gamma=float(ov.get("gamma", gamma)),
            reuse_threshold=float(ov.get("reuse_threshold", reuse_threshold)),
            start_percent=float(ov.get("start_percent", start_percent)),
            end_percent=float(ov.get("end_percent", end_percent)),
            warmup_steps=int(ov.get("warmup_steps", warmup_steps)),
            tail_exact_steps=int(ov.get("tail_exact_steps", tail_exact_steps)),
            max_consecutive_skips=int(ov.get("max_consecutive_skips", max_consecutive_skips)),
            max_rel_delta=float(max_rel_delta),
        )
        return (PostCFGCachePatcher(policy).patch(model),)

class PostCFGCacheStats:
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"model": ("MODEL",), "reset": ("BOOLEAN", {"default": False})},
            "optional": {"after_sampling": ("LATENT",)},
        }

    RETURN_TYPES = ("INT", "INT", "INT", "FLOAT", "FLOAT", "STRING")
    FUNCTION = "read"
    CATEGORY = "model_patches/acceleration"

    def read(self, model, reset, after_sampling=None):
        st = model.model_options.get(POST_CFG_CACHE_RUNTIME_KEY)
        if st is None:
            return (0, 0, 0, 1.0, 1.0, "no_runtime")
        summary = (
            f"computed={st.steps_computed}/{st.steps_seen} skipped={st.steps_skipped} "
            f"pass_thru={st.passthrough_calls} theo_dit_x={st.theoretical_dit_speedup:.2f}x "
            f"weighted_x={st.weighted_dit_speedup:.2f}x "
            f"skipped_steps={list(st.skipped_step_indices)}"
        )
        vals = (st.steps_computed, st.steps_seen, st.steps_skipped, st.theoretical_dit_speedup, st.weighted_dit_speedup, summary)
        if reset:
            st.reset()
        return vals


class ChunkedQKVReusePatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "reuse_qkv_cast": ("BOOLEAN", {"default": True}),
                "reuse_cross_res_stats": ("BOOLEAN", {"default": True}),
                "log_diagnostics": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/acceleration"
    DESCRIPTION = (
        "Reuses single-block qkv_proj cast/LoRA/requant results across chunked "
        "sparse attention slices and seeds cross-resolution (kmean, vscale) stats."
    )

    def patch(self, model, reuse_qkv_cast, reuse_cross_res_stats, log_diagnostics):
        patcher = ChunkedQKVReusePatcher(
            reuse_qkv_cast=bool(reuse_qkv_cast),
            reuse_cross_res_stats=bool(reuse_cross_res_stats),
            log_diagnostics=bool(log_diagnostics),
        )
        return (patcher.patch(model),)


class ChunkedQKVReuseStats:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("summary",)
    FUNCTION = "summarize"
    CATEGORY = "model_patches/acceleration"

    def summarize(self, model):
        st = (model.model_options or {}).get(CHUNKED_QKV_REUSE_RUNTIME_KEY)
        if not isinstance(st, ChunkedQKVReuseRuntimeStats):
            return ("no_runtime",)
        return (st.format_summary(),)


class ProgressiveLiftSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "noise": ("NOISE",),
                "guider": ("GUIDER",),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS",),
                "latent_image": ("LATENT",),
                "vae": ("VAE",),
                "transition_step": ("INT", {"default": 4, "min": 0, "max": 64, "step": 1}),
                "lowres_scale": ("FLOAT", {"default": 0.5, "min": 0.25, "max": 1.0, "step": 0.05}),
                "align_multiple": ("INT", {"default": 4, "min": 1, "max": 16, "step": 1}),
                "rho": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05}),
                "w_min": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "w_max": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "frequency_decoupled": ("BOOLEAN", {"default": True}),
                "hf_preserve_ratio": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "sampling/custom_sampling"

    def sample(
        self, noise, guider, sampler, sigmas, latent_image, vae,
        transition_step, lowres_scale, align_multiple, rho, w_min, w_max,
        frequency_decoupled, hf_preserve_ratio,
    ):
        import latent_preview

        cfg = ProgressiveLiftConfig(
            transition_step=int(transition_step),
            lowres_scale=float(lowres_scale),
            align_multiple=int(align_multiple),
            rho=float(rho),
            w_min=float(w_min),
            w_max=float(w_max),
            frequency_decoupled=bool(frequency_decoupled),
            hf_preserve_ratio=float(hf_preserve_ratio),
        )
        cb = latent_preview.prepare_callback(guider.model_patcher, int(sigmas.numel()) - 1)
        out = run_progressive_lift_sampling(
            guider, noise, sigmas, latent_image, vae, cfg, sampler=sampler, callback=cb
        )
        return (out,)

class ResolutionGatedAttentionPatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "lowres_backend": (["sdpa", "kitchen", "sage", "flash4"],),
                "highres_backend": (["kitchen", "sage", "sdpa", "flash4"],),
                "highres_min_tokens": ("INT", {"default": 10000, "min": 1024, "max": 262144, "step": 512}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/attention"

    def patch(self, model, lowres_backend, highres_backend, highres_min_tokens):
        patched = install_resolution_gated_attention_patch(
            model,
            exact_fn=get_exact_backend(lowres_backend),
            fast_fn=get_exact_backend(highres_backend),
            highres_min_tokens=int(highres_min_tokens),
        )
        return (patched,)

class SamplerLCMProgressiveLift:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "s_noise": ("FLOAT", {"default": 1.1, "min": 0.0, "max": 10.0, "step": 0.01}),
                "s_noise_end": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 10.0, "step": 0.01}),
                "noise_clip_std": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                "transition_step": ("INT", {"default": 4, "min": 0, "max": 64, "step": 1}),
                "lowres_scale": ("FLOAT", {"default": 0.5, "min": 0.25, "max": 1.0, "step": 0.05}),
                "align_multiple": ("INT", {"default": 2, "min": 1, "max": 16, "step": 1}),
                "rho": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05}),
                "w_min": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.05}),
                "w_max": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "frequency_decoupled": ("BOOLEAN", {"default": True}),
                "hf_preserve_ratio": ("FLOAT", {"default": 0.30, "min": 0.0, "max": 1.0, "step": 0.05}),
                "tile_size": ("INT", {"default": 512, "min": 256, "max": 1024, "step": 64}),
            }
        }

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get_sampler"
    CATEGORY = "sampling/custom_sampling/samplers"
    DESCRIPTION = (
        "Single-pass progressive-resolution LCM sampler (drop-in replacement for SamplerLCM). "
        "Preserves s_noise->s_noise_end schedule with tiled pixel-VAE anchoring."
    )

    def get_sampler(
        self,
        vae,
        s_noise,
        s_noise_end,
        noise_clip_std,
        transition_step,
        lowres_scale,
        align_multiple,
        rho,
        w_min,
        w_max,
        frequency_decoupled,
        hf_preserve_ratio,
        tile_size,
    ):
        import comfy.samplers

        cfg = ProgressiveLiftConfig(
            transition_step=int(transition_step),
            lowres_scale=float(lowres_scale),
            align_multiple=int(align_multiple),
            rho=float(rho),
            w_min=float(w_min),
            w_max=float(w_max),
            frequency_decoupled=bool(frequency_decoupled),
            hf_preserve_ratio=float(hf_preserve_ratio),
        )
        sampler = comfy.samplers.KSAMPLER(
            sample_lcm_progressive,
            extra_options={
                "s_noise": float(s_noise),
                "s_noise_end": float(s_noise_end),
                "noise_clip_std": float(noise_clip_std),
                "vae": vae,
                "lift_config": cfg,
                "tile_size": int(tile_size),
                "tile_overlap": 64,
            },
        )
        return (sampler,)

# Research paths stay importable for local A/B, but are hidden from the normal node menu.
for _research_node in (
    SamplerLCMProgressiveLift,
    ProgressiveLiftSampler,
    ModelAnchorCapture,
    LayerSelectivePrecisionPatch,
    LayerSelectivePrecisionStats,
    SpatiotemporalReblockReusePatch,
    SpatiotemporalReblockReuseStats,
    StaticKVPatch,
    StaticKVStats,
    CanonicalBlockSparsePatch,
    CanonicalBlockSparseStats,
):
    _research_node.EXPERIMENTAL = True
    _research_node.DEV_ONLY = True


NODE_CLASS_MAPPINGS = {
    "SamplerLCMProgressiveLift": SamplerLCMProgressiveLift,
    "ProgressiveLiftSampler": ProgressiveLiftSampler,
    "ResolutionGatedAttentionPatch": ResolutionGatedAttentionPatch,
    "PostCFGCachePatch": PostCFGCachePatch,
    "PostCFGCacheStats": PostCFGCacheStats,
    "ChunkedQKVReusePatch": ChunkedQKVReusePatch,
    "ChunkedQKVReuseStats": ChunkedQKVReuseStats,
    "DiTFastAttnPatch": DiTFastAttnPatch,
    "ContextWindowPatch": ContextWindowPatch,
    "ContextWindowStats": ContextWindowStats,
    "RelayAttnStats": RelayAttnStats,
    "ModelAnchorCapture": ModelAnchorCapture,
    "LayerSelectivePrecisionPatch": LayerSelectivePrecisionPatch,
    "LayerSelectivePrecisionStats": LayerSelectivePrecisionStats,
    "SpatiotemporalReblockReusePatch": SpatiotemporalReblockReusePatch,
    "SpatiotemporalReblockReuseStats": SpatiotemporalReblockReuseStats,
    "StaticKVPatch": StaticKVPatch,
    "CanonicalBlockSparsePatch": CanonicalBlockSparsePatch,
    "CanonicalBlockSparseStats": CanonicalBlockSparseStats,
    "StaticKVStats": StaticKVStats,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SamplerLCMProgressiveLift": "LCM Progressive Lift (drop-in SamplerLCM)",
    "ProgressiveLiftSampler": "Progressive Lift Sampler (4D/5D)",
    "ResolutionGatedAttentionPatch": "Resolution-Gated Attention (Stage2 fast)",
    "PostCFGCachePatch": "Post-CFG 2nd-Order Cache (MOSS target)",
    "PostCFGCacheStats": "Post-CFG Cache Stats",
    "ChunkedQKVReusePatch": "Relay-Attn Chunked QKV Reuse (Fix 1A/1B)",
    "ChunkedQKVReuseStats": "Relay-Attn Chunked QKV Reuse Stats",
    "DiTFastAttnPatch": "Relay-Attn · Residual Cache",
    "ContextWindowPatch": "Relay-Attn Context Windows",
    "ContextWindowStats": "Relay-Attn Context Window Stats",
    "RelayAttnStats": "Relay-Attn Stats",
    "ModelAnchorCapture": "Relay-Attn Anchor Capture (L2)",
    "LayerSelectivePrecisionPatch": "Relay-Attn Layer-Selective Precision (M4A-1)",
    "LayerSelectivePrecisionStats": "Relay-Attn Layer-Selective Precision Stats",
    "SpatiotemporalReblockReusePatch": "Relay-Attn Spatiotemporal Reblock Reuse (M4A-2)",
    "SpatiotemporalReblockReuseStats": "Relay-Attn Spatiotemporal Reblock Reuse Stats",
    "StaticKVPatch": "Relay-Attn Static K/V · Instrument",
    "CanonicalBlockSparsePatch": "Relay-Attn Canonical Block-Sparse (M2A)",
    "CanonicalBlockSparseStats": "Relay-Attn Canonical Block-Sparse Stats",
    "StaticKVStats": "Relay-Attn Static K/V Stats",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "RUNTIME_KEY"]
