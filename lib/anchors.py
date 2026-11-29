# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic anchor capture / teacher-forced replay for L2 track-A gates.

Wraps ``diffusion_model._forward`` so that, at a chosen set of denoising steps,
the exact model input ``x_t`` and predicted velocity ``v`` are dumped to disk
(frozen Ref2V snapshots). In replay mode the frozen ``x_t`` is injected before
the candidate forward, giving a clean single-step ``v`` / ``x0`` comparison that
is independent of upstream trajectory drift (RD_PLAN §5 / §5.0).

The wrapper is topology-agnostic: it captures whatever positional ``x`` the host
model receives (H3 passes ``[video, audio]``) and never branches on model names.
"""

from __future__ import annotations

import types
from pathlib import Path

import torch

try:
    from lib.runtime import StepTracker
except ImportError:  # standalone source-tree tests
    from lib.runtime import StepTracker


def _parse_steps(text: str) -> tuple[int, ...]:
    return tuple(int(v) for v in str(text).replace(",", " ").split() if v.strip())


def _sigma_from_timestep(timestep) -> float:
    try:
        return float((timestep.flatten()[0] / 1000.0).item())
    except Exception:
        return 0.0


def _clone_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().to("cpu").clone()
    if isinstance(x, (list, tuple)):
        return type(x)(_clone_cpu(v) for v in x)
    return x


def _to_device(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, (list, tuple)):
        return type(x)(_to_device(v, device) for v in x)
    return x


class AnchorCapture:
    """Capture (and optionally replay) model input/velocity at frozen steps."""

    def __init__(self, capture_dir: str | None, steps: str, replay_dir: str | None = None):
        self.capture_dir = Path(capture_dir) if capture_dir else None
        self.steps = _parse_steps(steps)
        self.replay_dir = Path(replay_dir) if replay_dir else None
        self.tracker = StepTracker()
        self.records: list[dict] = []
        if self.capture_dir:
            self.capture_dir.mkdir(parents=True, exist_ok=True)

    def install(self, model) -> "AnchorCapture":
        diffusion_model = model.get_model_object("diffusion_model")
        original_forward = diffusion_model._forward
        capture = self
        self._model = model

        def capturing_forward(self, x, timestep, context, transformer_options={}, *args, **kwargs):
            tracked = capture.tracker.update(transformer_options)
            step = tracked[0] if tracked else None
            if step in capture.steps and capture.replay_dir is not None:
                snap = capture._load_snapshot(step)
                if snap is not None and "input" in snap:
                    x = _to_device(snap["input"], x[0].device if isinstance(x, (list, tuple)) else x.device)
            out = original_forward(x, timestep, context, transformer_options, *args, **kwargs)
            if step in capture.steps:
                capture._record(step, x, out, _sigma_from_timestep(timestep))
            return out

        diffusion_model._forward = types.MethodType(capturing_forward, diffusion_model)
        return self

    def _load_snapshot(self, step: int):
        path = self.replay_dir / f"step{step}.pt"
        if not path.exists():
            return None
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            return None

    def _record(self, step: int, x, out, sigma: float):
        rec = {"step": step, "sigma": sigma, "input": _clone_cpu(x), "output": _clone_cpu(out)}
        model = getattr(self, "_model", None)
        options = getattr(model, "model_options", None) if model is not None else None
        if options is not None:
            sink = options.get("canonical_block_sparse_runtime")
            if sink is not None:
                rec["telemetry"] = {"total": sink.total, "exact": sink.exact,
                                    "approximate": sink.approximate, "fallback": sink.fallback,
                                    "kernel_error": sink.kernel_error, "reason": sink.last_reason}
        self.records.append(rec)
        if self.capture_dir is not None:
            torch.save(rec, self.capture_dir / f"step{step}.pt")


__all__ = ["AnchorCapture", "_parse_steps"]
