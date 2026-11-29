# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-forward spatial context windows for ComfyUI."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from comfy import conds as comfy_conds
from comfy import patcher_extension
from comfy import utils as comfy_utils

try:
    from lib.context_window import fuse_grid, plan_grid
except ImportError:  # standalone source-tree tests
    from lib.context_window import fuse_grid, plan_grid

WRAPPER_KEY = "collaborative_context_windows"
RUNTIME_KEY = "collaborative_context_runtime"


@dataclass
class ContextWindowRuntime:
    calls: int = 0
    tiled_calls: int = 0
    tiles: int = 0
    full_cells: int = 0
    processed_cells: int = 0
    full_pairs: int = 0
    processed_pairs: int = 0
    last_shape: str = ""
    last_status: str = ""

    @property
    def reduction(self):
        return 1.0 - self.processed_pairs / self.full_pairs if self.full_pairs else 0.0


def _split_input(value):
    if isinstance(value, (list, tuple)):
        if not value or not isinstance(value[0], torch.Tensor):
            return None
        video, extras = value[0], list(value[1:])
        is_list = True
    elif isinstance(value, torch.Tensor):
        video, extras, is_list = value, [], False
    else:
        return None
    if video.ndim == 5:
        return video, extras, is_list, False
    if video.ndim == 4:
        return video.unsqueeze(2), extras, is_list, True
    return None


def _find_latent_shapes(conds):
    for cond_list in conds:
        for cond in cond_list or []:
            shapes = cond.get("model_conds", {}).get("latent_shapes")
            if shapes is not None:
                values = getattr(shapes, "cond", shapes)
                if values:
                    return list(values)
    return None


def _replace_latent_shapes(conds, tile_shapes):
    replaced = []
    for cond_list in conds:
        new_list = []
        for cond in cond_list or []:
            new_cond = dict(cond)
            model_conds = dict(new_cond.get("model_conds", {}))
            shapes = model_conds.get("latent_shapes")
            if shapes is not None:
                model_conds["latent_shapes"] = (
                    shapes._copy_with(tile_shapes)
                    if hasattr(shapes, "_copy_with")
                    else comfy_conds.CONDConstant(tile_shapes)
                )
            new_cond["model_conds"] = model_conds
            new_list.append(new_cond)
        replaced.append(new_list)
    return replaced


def _video_layout(video):
    if video.ndim == 5 and video.shape[1] > video.shape[-1] and video.shape[-1] <= 64:
        return "BTHWC"
    return "BCTHW"


def _video_hw(video, layout):
    return (video.shape[2], video.shape[3]) if layout == "BTHWC" else (video.shape[3], video.shape[4])


def _crop_video(video, window, layout):
    if layout == "BTHWC":
        return video[:, :, window.y : window.y + window.height, window.x : window.x + window.width, :].contiguous()
    return video[..., window.y : window.y + window.height, window.x : window.x + window.width].contiguous()


def _crop_input(value, window, packed_shapes=None):
    if packed_shapes is not None:
        streams = comfy_utils.unpack_latents(value, packed_shapes)
        video = streams[0]
        tile = _crop_video(video, window, _video_layout(video))
        return comfy_utils.pack_latents([tile, *streams[1:]])
    split = _split_input(value)
    if split is None:
        return None
    video, extras, is_list, was_4d = split
    tile = _crop_video(video, window, _video_layout(video))
    if was_4d:
        tile = tile.squeeze(2)
    return [tile, *extras] if is_list else tile


def _split_output(value):
    if isinstance(value, (list, tuple)):
        if not value or not isinstance(value[0], torch.Tensor):
            return None
        return value[0], list(value[1:])
    if isinstance(value, torch.Tensor):
        return value, []
    return None


def _fuse_video(outputs, windows, height, width, layout=None):
    first = outputs[0]
    if first.ndim == 4:
        first = first.unsqueeze(2)
        was_4d = True
    elif first.ndim == 5:
        was_4d = False
    else:
        raise ValueError(f"Context-window output must be 4D/5D, got {tuple(first.shape)}")
    layout = layout or _video_layout(first)
    if layout == "BTHWC":
        first = first.permute(0, 4, 1, 2, 3)
    batch, channels, frames, _, _ = first.shape
    flattened = []
    for output in outputs:
        tensor = output.unsqueeze(2) if output.ndim == 4 else output
        flattened.append(tensor.permute(0, 4, 1, 2, 3) if layout == "BTHWC" else tensor)
    bncs = [
        output.permute(0, 2, 3, 4, 1).reshape(batch, frames * window.height * window.width, channels)
        for output, window in zip(flattened, windows, strict=True)
    ]
    fused = torch.empty(batch, frames * height * width, channels, device=first.device, dtype=first.dtype)
    for frame in range(frames):
        frame_tiles = [
            tensor[:, frame * window.height * window.width : (frame + 1) * window.height * window.width, :]
            for tensor, window in zip(bncs, windows, strict=True)
        ]
        fused[:, frame * height * width : (frame + 1) * height * width, :] = fuse_grid(
            frame_tiles,
            windows,
            height,
            width,
        )
    fused = fused.reshape(batch, frames, height, width, channels).permute(0, 4, 1, 2, 3).contiguous()
    if layout == "BTHWC":
        fused = fused.permute(0, 2, 3, 4, 1).contiguous()
    return fused.squeeze(2) if was_4d else fused


def context_window_calc_cond_batch(
    executor,
    inner_model,
    conds,
    x_in,
    timestep,
    model_options,
    *,
    tile_height,
    tile_width,
    overlap_height,
    overlap_width,
    blend_profile,
    runtime=None,
):
    if runtime is not None:
        runtime.calls += 1
        runtime.last_shape = str(getattr(x_in, "shape", type(x_in).__name__))
    packed_shapes = None
    split = _split_input(x_in)
    if split is None:
        candidate_shapes = _find_latent_shapes(conds)
        if isinstance(x_in, torch.Tensor) and candidate_shapes:
            streams = comfy_utils.unpack_latents(x_in, candidate_shapes)
            if streams and isinstance(streams[0], torch.Tensor) and streams[0].ndim == 5:
                video = streams[0]
                packed_shapes = candidate_shapes
                was_4d = False
            else:
                video = None
        else:
            video = None
        if video is None:
            if runtime is not None:
                runtime.last_status = "unsupported_input"
            return executor(inner_model, conds, x_in, timestep, model_options)
    else:
        video, _, _, was_4d = split
    layout = _video_layout(video)
    height, width = _video_hw(video, layout)
    windows = plan_grid(
        height,
        width,
        tile_height,
        tile_width,
        overlap_height,
        overlap_width,
    )
    if len(windows) == 1:
        if runtime is not None:
            runtime.last_status = "single_window"
        return executor(inner_model, conds, x_in, timestep, model_options)
    if runtime is not None:
        runtime.tiled_calls += 1
        runtime.tiles += len(windows)
        runtime.full_cells += height * width
        runtime.processed_cells += sum(window.height * window.width for window in windows)
        runtime.full_pairs += (height * width) ** 2
        runtime.processed_pairs += sum((window.height * window.width) ** 2 for window in windows)
        runtime.last_status = "tiled"

    branch_outputs = [[] for _ in conds]
    extra_accumulators = [[] for _ in conds]
    extra_dtypes = [[] for _ in conds]
    total_area = 0
    for window in windows:
        if packed_shapes is not None:
            tile_x, tile_shapes = _crop_input(x_in, window, packed_shapes)
            tile_conds = _replace_latent_shapes(conds, tile_shapes)
        else:
            tile_x = _crop_input(x_in, window)
            tile_conds = conds
        tile_options = dict(model_options)
        transformer_options = dict(tile_options.get("transformer_options", {}))
        transformer_options["collaborative_context_window"] = (
            window.x,
            window.y,
            window.width,
            window.height,
        )
        tile_options["transformer_options"] = transformer_options
        tile_outputs = executor(inner_model, tile_conds, tile_x, timestep, tile_options)
        area = window.width * window.height
        total_area += area
        for branch, output in enumerate(tile_outputs):
            if packed_shapes is not None:
                streams = comfy_utils.unpack_latents(output, tile_shapes)
                branch_video, extras = streams[0], streams[1:]
            else:
                parsed = _split_output(output)
                if parsed is None:
                    raise ValueError("Unsupported context-window branch output")
                branch_video, extras = parsed
            branch_outputs[branch].append(branch_video)
            for index, extra in enumerate(extras):
                while len(extra_accumulators[branch]) <= index:
                    extra_accumulators[branch].append(None)
                    extra_dtypes[branch].append(extra.dtype)
                if extra_accumulators[branch][index] is None:
                    extra_accumulators[branch][index] = torch.zeros_like(extra, dtype=torch.float32)
                extra_accumulators[branch][index].add_(extra.float(), alpha=area)

    results = []
    for branch, outputs in enumerate(branch_outputs):
        fused_video = _fuse_video(outputs, windows, height, width, layout)
        if was_4d:
            fused_video = fused_video.squeeze(2)
        extras = [
            (accumulator / total_area).to(dtype)
            for accumulator, dtype in zip(extra_accumulators[branch], extra_dtypes[branch], strict=True)
        ]
        if packed_shapes is not None:
            packed, _ = comfy_utils.pack_latents([fused_video, *extras])
            results.append(packed)
        else:
            results.append([fused_video, *extras] if extras else fused_video)
    return results


def patch_context_windows(
    model,
    *,
    tile_height,
    tile_width,
    overlap_height,
    overlap_width,
    blend_profile,
):
    tile_height, tile_width = int(tile_height), int(tile_width)
    overlap_height, overlap_width = int(overlap_height), int(overlap_width)
    if tile_height <= 0 or tile_width <= 0:
        raise ValueError("Context tile dimensions must be positive")
    if not 0 <= overlap_height < tile_height or not 0 <= overlap_width < tile_width:
        raise ValueError("Context overlap must satisfy 0 <= overlap < tile size")
    if blend_profile not in {"cosine", "linear"}:
        raise ValueError(f"Unsupported blend profile: {blend_profile}")

    runtime = ContextWindowRuntime()
    patched = model.clone()
    patched.model_options[RUNTIME_KEY] = runtime

    def wrapper(executor, inner_model, conds, x_in, timestep, model_options):
        return context_window_calc_cond_batch(
            executor,
            inner_model,
            conds,
            x_in,
            timestep,
            model_options,
            tile_height=tile_height,
            tile_width=tile_width,
            overlap_height=overlap_height,
            overlap_width=overlap_width,
            blend_profile=blend_profile,
            runtime=runtime,
        )

    wrapper_type = patcher_extension.WrappersMP.CALC_COND_BATCH
    patched.remove_wrappers_with_key(wrapper_type, WRAPPER_KEY)
    patched.add_wrapper_with_key(wrapper_type, WRAPPER_KEY, wrapper)
    return patched


__all__ = [
    "RUNTIME_KEY",
    "WRAPPER_KEY",
    "ContextWindowRuntime",
    "context_window_calc_cond_batch",
    "patch_context_windows",
]
