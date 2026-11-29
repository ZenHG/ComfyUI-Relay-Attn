# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Pure helpers for DiTFastAttn-style offline calibration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch


def output_tensors(value):
    if isinstance(value, torch.Tensor):
        return [value]
    found = []
    if isinstance(value, dict):
        for item in value.values():
            found.extend(output_tensors(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.extend(output_tensors(item))
    return found


def first_output_tensor(value):
    tensors = output_tensors(value)
    return tensors[0] if tensors else None


def whole_transformer_loss(reference, candidate, metric: str = "relative_l1") -> float:
    """Match DiTFastAttn's default whole-transformer compression loss."""
    reference_tensors = output_tensors(reference)
    candidate_tensors = output_tensors(candidate)
    if not reference_tensors or not candidate_tensors:
        raise ValueError("Calibration requires at least one tensor in each transformer output")
    if len(reference_tensors) != len(candidate_tensors):
        raise ValueError("Calibration output tensor count mismatch")
    if metric != "relative_l1":
        raise ValueError(f"Unsupported calibration metric: {metric}")
    losses = []
    for reference_tensor, candidate_tensor in zip(reference_tensors, candidate_tensors, strict=True):
        if reference_tensor.shape != candidate_tensor.shape:
            raise ValueError(
                "Calibration output shape mismatch: "
                f"reference={tuple(reference_tensor.shape)}, candidate={tuple(candidate_tensor.shape)}"
            )
        denominator = torch.maximum(reference_tensor, candidate_tensor) + 1e-6
        losses.append(((reference_tensor.float() - candidate_tensor.float()) / denominator).abs().clamp(0, 10).mean())
    return torch.stack(losses).mean().item()


def block_threshold(block_index: int, block_count: int, threshold: float) -> float:
    if block_count <= 0:
        raise ValueError("block_count must be positive")
    return (block_index + 1) / block_count * float(threshold)


@dataclass(frozen=True)
class CandidateLoss:
    method: str
    loss: float


def choose_candidate(candidates: list[CandidateLoss], threshold: float) -> str:
    for candidate in candidates:
        if candidate.loss < threshold:
            return candidate.method
    return "full"


def normalize_plan(plan: dict, total_steps: int) -> dict[int, list[str]]:
    normalized: dict[int, list[str]] = {}
    for raw_block, raw_methods in plan.items():
        block = int(raw_block)
        methods = list(raw_methods)
        if len(methods) != total_steps:
            raise ValueError(
                f"Calibration plan block {block} has {len(methods)} methods, expected {total_steps}"
            )
        if any(method not in {"full", "residual_window", "output_share"} for method in methods):
            raise ValueError(f"Calibration plan block {block} contains an unsupported method")
        normalized[block] = methods
    return normalized


def parse_plan_text(text: str) -> dict:
    if not text.strip():
        return {}
    stripped = text.strip()
    if stripped.startswith("{"):
        payload = json.loads(stripped)
    else:
        payload = json.loads(Path(stripped).read_text(encoding="utf-8"))
    return payload.get("block_methods", payload)


def _replace_transformer_options(args, kwargs, options):
    call_args = list(args)
    call_kwargs = dict(kwargs)
    if len(call_args) > 3:
        call_args[3] = options
    else:
        call_kwargs["transformer_options"] = options
    return call_args, call_kwargs


class OfflineCalibrator:
    """Re-run the whole transformer for one block/step candidate at a time."""

    def __init__(
        self,
        schedule,
        threshold: float,
        metric: str,
        output_path: str,
        blocks=None,
        steps=None,
        candidates=None,
    ):
        self.schedule = schedule
        self.threshold = float(threshold)
        self.metric = str(metric)
        self.output_path = Path(output_path)
        self.blocks = None if blocks is None else {int(value) for value in blocks}
        self.steps = None if steps is None else {int(value) for value in steps}
        self.candidates = list(candidates or ["output_share", "residual_window"])
        if any(method not in {"output_share", "residual_window"} for method in self.candidates):
            raise ValueError("Calibration candidates must be output_share and/or residual_window")
        self.decisions = []

    def _save(self):
        payload = {
            "metric": self.metric,
            "threshold": self.threshold,
            "block_methods": self.schedule.to_plan(),
            "decisions": self.decisions,
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def calibrate_step(self, original_forward, args, kwargs, step_index, total_steps, block_count):
        for block in range(block_count):
            self.schedule.ensure_block(block, total_steps, default="full")
            self.schedule.set_method(block, step_index, "full")
        needs_future_cache = self.steps is None or any(step > step_index for step in self.steps)
        self.schedule.capture_all_residuals = needs_future_cache
        self.schedule.store_outputs = needs_future_cache
        self.schedule.freeze_cache = False
        previous_outputs = dict(self.schedule.outputs)
        previous_residuals = dict(self.schedule.residuals)

        raw_options = dict(args[3]) if len(args) > 3 else dict(kwargs.get("transformer_options", {}))
        raw_args, raw_kwargs = _replace_transformer_options(args, kwargs, raw_options)
        raw_output = original_forward(*raw_args, **raw_kwargs)
        current_outputs = dict(self.schedule.outputs)
        current_residuals = dict(self.schedule.residuals)
        self.schedule.outputs = previous_outputs
        self.schedule.residuals = previous_residuals

        selected_blocks = [
            block for block in range(block_count)
            if self.blocks is None or block in self.blocks
        ]
        if step_index > 0 and (self.steps is None or step_index in self.steps):
            for block in selected_blocks:
                candidates = []
                if "output_share" in self.candidates and self.schedule.has_output(block):
                    candidates.append("output_share")
                if "residual_window" in self.candidates and self.schedule.has_residual(block):
                    candidates.append("residual_window")
                selected = "full"
                for method in candidates:
                    self.schedule.set_method(block, step_index, method)
                    trial_options = dict(raw_options)
                    trial_options["_collaborative_calibration_trial"] = (block, method)
                    trial_args, trial_kwargs = _replace_transformer_options(args, kwargs, trial_options)
                    self.schedule.freeze_cache = True
                    try:
                        trial_output = original_forward(*trial_args, **trial_kwargs)
                        loss = whole_transformer_loss(raw_output, trial_output, self.metric)
                    except Exception:
                        loss = float("inf")
                    finally:
                        self.schedule.freeze_cache = False
                    threshold = block_threshold(block, block_count, self.threshold)
                    self.decisions.append(
                        {
                            "block": block,
                            "step": step_index,
                            "method": method,
                            "loss": loss,
                            "threshold": threshold,
                            "selected": loss < threshold,
                        }
                    )
                    if loss < threshold:
                        selected = method
                        break
                self.schedule.set_method(block, step_index, selected)
        self.schedule.outputs = current_outputs
        self.schedule.residuals = current_residuals
        self._save()
        return raw_output


__all__ = [
    "CandidateLoss",
    "OfflineCalibrator",
    "block_threshold",
    "choose_candidate",
    "first_output_tensor",
    "normalize_plan",
    "output_tensors",
    "parse_plan_text",
    "whole_transformer_loss",
]
