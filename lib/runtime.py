# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Runtime state for collaborative attention."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class AttentionRuntime:
    total: int = 0
    exact: int = 0
    approximate: int = 0
    probe: int = 0
    fallback: int = 0
    kernel_error: int = 0
    approximate_calls: int = 0
    residual_cache: int = 0
    residual_window: int = 0
    output_share: int = 0
    quality_pass: int = 0
    quality_fallback: int = 0
    last_error: float = 0.0
    last_reason: str = ""
    quality_mode: str = "strict"

    def reset(self):
        self.total = self.exact = self.approximate = 0
        self.probe = self.fallback = self.kernel_error = 0
        self.approximate_calls = self.residual_cache = self.residual_window = 0
        self.output_share = self.quality_pass = self.quality_fallback = 0
        self.last_error = 0.0
        self.last_reason = ""
        self.quality_mode = "strict"


class StepTracker:
    def __init__(self):
        self.step_index = -1
        self.last_sigma = None
        self.just_reset = False

    def on_step_begin(self, transformer_options):
        """Update step state once per denoising step outside hot block loops."""
        result = self.update(transformer_options)
        if isinstance(transformer_options, dict):
            transformer_options["_collab_step"] = result
        return result

    def read_in_block(self, transformer_options):
        """O(1) zero-sync step lookup inside transformer block loops."""
        if isinstance(transformer_options, dict) and "_collab_step" in transformer_options:
            return transformer_options["_collab_step"]
        return self.update(transformer_options)

    def update(self, transformer_options):
        self.just_reset = False
        if not transformer_options:
            return None
        current = transformer_options.get("sigmas")
        schedule = transformer_options.get("sample_sigmas")
        if current is None or schedule is None:
            return None
        try:
            sigma = float(torch.as_tensor(current).reshape(-1)[0].item())
            schedule_values = torch.as_tensor(schedule).reshape(-1)
            total_steps = max(int(schedule_values.numel()) - 1, 1)
        except Exception:
            return None
        if schedule_values.numel() >= 2:
            step_index = int(torch.argmin((schedule_values.float() - sigma).abs()).item())
        else:
            step_index = 0 if self.last_sigma is None else self.step_index
        if self.last_sigma is None or sigma > self.last_sigma or step_index < self.step_index:
            self.just_reset = True
        elif sigma != self.last_sigma and schedule_values.numel() < 2:
            step_index += 1
        self.step_index = step_index
        self.last_sigma = sigma
        return self.step_index, total_steps


__all__ = ["AttentionRuntime", "StepTracker"]
