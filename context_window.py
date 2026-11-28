# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic overlapping context-window planning and fusion."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AxisWindow:
    start: int
    length: int
    lead_overlap: int = 0
    tail_overlap: int = 0


@dataclass(frozen=True)
class GridWindow:
    x: int
    y: int
    width: int
    height: int
    left_overlap: int = 0
    right_overlap: int = 0
    top_overlap: int = 0
    bottom_overlap: int = 0


def plan_axis(size: int, window: int, overlap: int = 0, min_tile: int = 1) -> list[AxisWindow]:
    size, window, overlap, min_tile = int(size), int(window), int(overlap), int(min_tile)
    if size <= 0 or window <= 0 or min_tile <= 0:
        raise ValueError("size/window/min_tile must be positive")
    if not 0 <= overlap < window:
        raise ValueError("overlap must satisfy 0 <= overlap < window")
    if size <= window:
        return [AxisWindow(0, size)]
    stride = window - overlap
    starts = [start for start in range(0, size, stride) if overlap == 0 or start <= size - window]
    if overlap > 0 and starts[-1] != size - window:
        starts.append(size - window)
    windows = []
    for index, start in enumerate(starts):
        length = min(window, size - start)
        lead = max(0, starts[index - 1] + min(window, size - starts[index - 1]) - start) if index else 0
        tail = max(0, start + length - starts[index + 1]) if index + 1 < len(starts) else 0
        windows.append(AxisWindow(start, length, lead, tail))
    if min_tile > 1 and len(windows) >= 2:
        last = windows[-1]
        if last.length < min_tile:
            previous = windows[-2]
            new_start = max(previous.start + 1, size - min_tile)
            new_length = size - new_start
            windows[-2:] = [
                AxisWindow(
                    previous.start,
                    new_start - previous.start,
                    previous.lead_overlap,
                    previous.start + previous.length - new_start,
                ),
                AxisWindow(new_start, new_length, previous.start + previous.length - new_start, 0),
            ]
    return windows


def plan_grid(
    height: int,
    width: int,
    tile_height: int,
    tile_width: int,
    overlap_height: int = 0,
    overlap_width: int = 0,
    min_tile_height: int = 1,
    min_tile_width: int = 1,
) -> list[GridWindow]:
    rows = plan_axis(height, tile_height, overlap_height, min_tile_height)
    cols = plan_axis(width, tile_width, overlap_width, min_tile_width)
    return [
        GridWindow(
            x=col.start,
            y=row.start,
            width=col.length,
            height=row.length,
            left_overlap=col.lead_overlap,
            right_overlap=col.tail_overlap,
            top_overlap=row.lead_overlap,
            bottom_overlap=row.tail_overlap,
        )
        for row in rows
        for col in cols
    ]


def axis_weights(length: int, lead: int, tail: int, profile: str = "cosine") -> torch.Tensor:
    weights = torch.ones(length, dtype=torch.float32)
    if profile not in {"cosine", "linear"}:
        raise ValueError(f"Unsupported blend profile: {profile}")
    for count, reverse in ((lead, False), (tail, True)):
        count = min(max(int(count), 0), length)
        if not count:
            continue
        positions = torch.arange(1, count + 1, dtype=torch.float32)
        ramp = positions / (count + 1)
        if profile == "cosine":
            ramp = 0.5 * (1.0 - torch.cos(math.pi * ramp))
        if reverse:
            weights[-count:] = torch.minimum(weights[-count:], ramp.flip(0))
        else:
            weights[:count] = torch.minimum(weights[:count], ramp)
    return weights.clamp_min(1e-4)


def fuse_axis(outputs, windows: list[AxisWindow], total_length: int, dim: int, profile="cosine"):
    if len(outputs) != len(windows):
        raise ValueError("output/window count mismatch")
    first = outputs[0]
    shape = list(first.shape)
    shape[dim] = total_length
    accumulator = torch.zeros(shape, device=first.device, dtype=torch.float32)
    weight_sum = torch.zeros(shape, device=first.device, dtype=torch.float32)
    for output, window in zip(outputs, windows, strict=True):
        weights = axis_weights(window.length, window.lead_overlap, window.tail_overlap, profile).to(first.device)
        view = [1] * first.ndim
        view[dim] = window.length
        weights = weights.view(view)
        accumulator.narrow(dim, window.start, window.length).add_(output.float() * weights)
        weight_sum.narrow(dim, window.start, window.length).add_(weights)
    return (accumulator / weight_sum.clamp_min(1e-6)).to(first.dtype)


def fuse_grid(outputs, windows: list[GridWindow], height: int, width: int, profile="cosine"):
    if len(outputs) != len(windows):
        raise ValueError("output/window count mismatch")
    first = outputs[0]
    if first.ndim != 3:
        raise ValueError(f"grid fusion expects BNC tensors, got {tuple(first.shape)}")
    accumulator = torch.zeros(first.shape[0], height, width, first.shape[-1], device=first.device, dtype=torch.float32)
    weight_sum = torch.zeros(height, width, device=first.device, dtype=torch.float32)
    for output, window in zip(outputs, windows, strict=True):
        if output.shape != (first.shape[0], window.height * window.width, first.shape[-1]):
            raise ValueError(f"tile output shape mismatch: {tuple(output.shape)}")
        weights = axis_weights(window.height, window.top_overlap, window.bottom_overlap, profile).to(first.device)
        weights = weights[:, None] * axis_weights(window.width, window.left_overlap, window.right_overlap, profile).to(first.device)[None, :]
        tile = output.float().reshape(first.shape[0], window.height, window.width, first.shape[-1])
        accumulator[:, window.y : window.y + window.height, window.x : window.x + window.width, :].add_(tile * weights[None, :, :, None])
        weight_sum[window.y : window.y + window.height, window.x : window.x + window.width].add_(weights)
    result = accumulator / weight_sum[None, :, :, None].clamp_min(1e-6)
    return result.reshape(first.shape[0], height * width, first.shape[-1]).to(first.dtype)


__all__ = [
    "AxisWindow",
    "GridWindow",
    "axis_weights",
    "fuse_axis",
    "fuse_grid",
    "plan_axis",
    "plan_grid",
]
