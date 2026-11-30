# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""ComfyUI port of DiTFastAttn's official residual-window scheduling.

Algorithm source: thu-nics/DiTFastAttn (MIT), modules/fast_attn_processor.py.
Only the ComfyUI tensor/backend adapter is implemented here; the residual
caching policy follows the official full/window/output-share state machine.
"""

from __future__ import annotations


def compute_need_residual(methods):
    need = []
    for index, method in enumerate(methods):
        required = False
        if "full" in method:
            for later in methods[index + 1 :]:
                if "residual_window" in later and "without_residual" not in later:
                    required = True
                if "full" in later:
                    break
        need.append(required)
    return need


class ResidualSchedule:
    def __init__(self, methods, plan=None):
        default_methods = list(methods)
        self.methods = {0: default_methods}
        if plan:
            self.methods.update({int(block): list(values) for block, values in plan.items()})
        self.need_residual = {
            block: compute_need_residual(values) for block, values in self.methods.items()
        }
        self.residuals = {}
        self.outputs = {}
        self.cache_bytes = 0
        self.cache_budget_bytes = None
        self.capture_all_residuals = False
        self.store_outputs = False
        self.freeze_cache = False

    @classmethod
    def from_plan(cls, plan, total_steps):
        return cls(["full"] * total_steps, plan=plan)

    def ensure_block(self, block_index, total_steps, default="full"):
        if block_index not in self.methods:
            self.methods[block_index] = [default] * total_steps
            self.need_residual[block_index] = compute_need_residual(self.methods[block_index])

    def set_method(self, block_index, step_index, method):
        if method not in {"full", "residual_window", "output_share"}:
            raise ValueError(f"Unsupported residual method: {method}")
        self.ensure_block(block_index, step_index + 1)
        self.methods[block_index][step_index] = method
        self.need_residual[block_index] = compute_need_residual(self.methods[block_index])

    def to_plan(self):
        return {block: list(methods) for block, methods in self.methods.items()}

    def _methods(self, block_index):
        return self.methods.get(block_index, self.methods[0])

    def _need_residual(self, block_index):
        return self.need_residual.get(block_index, self.need_residual[0])

    def method_for(self, block_index, step_index):
        methods = self._methods(block_index)
        return methods[step_index] if 0 <= step_index < len(methods) else "full"

    def needs_residual(self, block_index, step_index):
        methods = self._methods(block_index)
        if not 0 <= step_index < len(methods):
            return False
        return self._need_residual(block_index)[step_index]

    def has_residual(self, block_index):
        return block_index in self.residuals

    def has_output(self, block_index):
        return block_index in self.outputs

    def set_auto_budget(self, per_block_bytes: float, max_fraction: float = 0.25):
        """按『每块残差大小 × 块数 × 比例』动态设预算，长序列自动降块转 exact，防 OOM。

        per_block_bytes: 单块残差占用的估算字节（可从首次真实调用 q shape 推出）。
        max_fraction: 残差缓存占全量预算的比例上限，跨显存通用（8GB 卡自动收紧）。
        """
        n_blocks = max(len(self.methods), 1)
        self.cache_budget_bytes = int(per_block_bytes * n_blocks * max_fraction)
    def cache_residual(self, block_index, full_output, window_output):
        if self.freeze_cache:
            return False
        residual = full_output - window_output
        size = residual.numel() * residual.element_size()
        previous = self.residuals.get(block_index)
        previous_size = previous.numel() * previous.element_size() if previous is not None else 0
        if self.cache_budget_bytes is not None and self.cache_bytes - previous_size + size > self.cache_budget_bytes:
            return False
        self.residuals[block_index] = residual
        self.cache_bytes = self.cache_bytes - previous_size + size
        return True

    def reset(self):
        self.residuals.clear()
        self.outputs.clear()
        self.cache_bytes = 0

    def run(
        self,
        q,
        k,
        v,
        heads,
        exact_fn,
        approximate_fn,
        block_index,
        step_index,
        mask=None,
        force_full=False,
        **kwargs,
    ):
        methods = self._methods(block_index)
        method = methods[step_index] if 0 <= step_index < len(methods) else "full"
        if mask is not None or force_full:
            method = "full"

        if method == "output_share" and block_index in self.outputs:
            cached = self.outputs[block_index]
            if cached.shape == q.shape and cached.dtype == q.dtype and cached.device == q.device:
                return cached

        if "full" in method:
            out = exact_fn(q, k, v, heads, mask=mask, **kwargs)
            if (
                0 <= step_index < len(self._methods(block_index))
                and (self.capture_all_residuals or self._need_residual(block_index)[step_index])
                and mask is None
                and not force_full
                and not self.freeze_cache
            ):
                window = approximate_fn(q, k, v, heads, mask=None, **kwargs)
                self.cache_residual(block_index, out, window)
        elif "residual_window" in method:
            window = approximate_fn(q, k, v, heads, mask=None, **kwargs)
            if "without_residual" in method:
                out = window
            else:
                residual = self.residuals.get(block_index)
                if residual is None:
                    out = exact_fn(q, k, v, heads, mask=mask, **kwargs)
                else:
                    if residual.device != window.device or residual.dtype != window.dtype:
                        residual = residual.to(device=window.device, dtype=window.dtype)
                    if residual.shape != window.shape:
                        out = exact_fn(q, k, v, heads, mask=mask, **kwargs)
                    else:
                        out = window + residual
        else:
            out = exact_fn(q, k, v, heads, mask=mask, **kwargs)

        if not self.freeze_cache and (self.store_outputs or "output_share" in self._methods(block_index)):
            self.outputs[block_index] = out.clone()
        return out


__all__ = ["ResidualSchedule", "compute_need_residual"]
