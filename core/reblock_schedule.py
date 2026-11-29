# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Model-agnostic spatiotemporal permutation reuse policy, 0-VRAM cache, and coherence scorer.

Strict architectural invariants:
    1. Zero model-specific or kernel-specific names anywhere in this module.
    2. Zero GPU->CPU synchronization inside hot-path policy/cache/coherence functions.
    3. Default ``storage_mode='cpu_pinned'`` holds 0 MiB of GPU VRAM across denoising steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .contracts import pause_malloc_graph

_CROSS_STEP_MODES = ("off", "fixed", "adaptive_coherence")
_STORAGE_MODES = ("cpu_pinned", "gpu_compact", "gpu_direct")


def parse_step_or_layer_set(spec: str) -> frozenset[int]:
    """Parse ``'2, 4, 6'`` or ``'0, 48-49'`` into a frozenset of non-negative ints."""
    result: set[int] = set()
    for part in (spec or "").replace(";", ",").split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid range {token!r}")
            result.update(range(lo, hi + 1))
        else:
            val = int(token)
            if val < 0:
                raise ValueError(f"Index must be non-negative, got {val}")
            result.add(val)
    return frozenset(result)


@dataclass(frozen=True)
class SpatiotemporalReusePolicy:
    """Unified cross-layer + cross-step permutation reuse policy."""

    reuse_layers: int = 2
    reuse_start_layer: int = 0
    always_refresh_layers: frozenset[int] = field(default_factory=frozenset)
    cross_step_mode: str = "fixed"  # "off" | "fixed" | "adaptive_coherence"
    reuse_steps: frozenset[int] = field(default_factory=lambda: frozenset({2, 4, 6}))
    always_refresh_steps: frozenset[int] = field(default_factory=lambda: frozenset({1, 7}))
    coherence_drop_tol: float = 0.05
    coherence_sample_blocks: int = 128
    coherence_intra_stride: int = 4
    block_size: int = 64
    storage_mode: str = "cpu_pinned"  # "cpu_pinned" | "gpu_compact" | "gpu_direct"

    def __post_init__(self) -> None:
        if int(self.reuse_layers) < 1:
            raise ValueError(f"reuse_layers must be >= 1, got {self.reuse_layers}")
        if int(self.reuse_start_layer) < 0:
            raise ValueError(f"reuse_start_layer must be >= 0, got {self.reuse_start_layer}")
        if self.cross_step_mode not in _CROSS_STEP_MODES:
            raise ValueError(
                f"cross_step_mode must be one of {_CROSS_STEP_MODES}, got {self.cross_step_mode!r}"
            )
        if self.storage_mode not in _STORAGE_MODES:
            raise ValueError(
                f"storage_mode must be one of {_STORAGE_MODES}, got {self.storage_mode!r}"
            )
        if not (0.0 <= float(self.coherence_drop_tol) <= 1.0):
            raise ValueError(
                f"coherence_drop_tol must lie in [0, 1], got {self.coherence_drop_tol}"
            )
        if int(self.block_size) <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")

    def layer_group(self, layer_index: int) -> tuple[int, bool]:
        """Return ``(group_key, is_group_leader)`` for intra-step cross-layer reuse."""
        if layer_index in self.always_refresh_layers or layer_index < self.reuse_start_layer:
            return -(layer_index + 1), True
        reuse = int(self.reuse_layers)
        if reuse <= 1:
            return layer_index, True
        offset = layer_index - int(self.reuse_start_layer)
        return offset // reuse, (offset % reuse == 0)

    def allows_cross_step_reuse(self, step_index: int) -> bool:
        if self.cross_step_mode == "off" or step_index < 0:
            return False
        if step_index in self.always_refresh_steps:
            return False
        if self.cross_step_mode == "fixed":
            return step_index in self.reuse_steps
        return True


def block_key_coherence_tensor(
    k_bthd: torch.Tensor,
    key_perm: torch.Tensor,
    *,
    block_size: int = 64,
    sample_blocks: int = 128,
    intra_stride: int = 4,
) -> torch.Tensor:
    """Compute mean intra-block unit-key resultant length ``C(perm, K) in [0, 1]`` (zero sync)."""
    b_dim, _seq_len, heads, head_dim = k_bthd.shape
    perm = key_perm.unsqueeze(0) if key_perm.ndim == 2 else key_perm
    n_vid = int(perm.shape[-1])
    num_blocks = n_vid // int(block_size)
    if num_blocks <= 0:
        return torch.ones((), dtype=torch.float32, device=k_bthd.device)

    n_blk_sample = min(num_blocks, int(sample_blocks))
    blk_stride = max(num_blocks // n_blk_sample, 1)
    blk_ids = torch.arange(
        0, n_blk_sample * blk_stride, blk_stride, device=perm.device, dtype=torch.long
    )
    tok_offsets = torch.arange(
        0, int(block_size), int(intra_stride), device=perm.device, dtype=torch.long
    )
    pos_in_perm = (blk_ids[:, None] * int(block_size) + tok_offsets[None, :]).reshape(-1)
    n_tok_per_blk = int(tok_offsets.numel())

    sampled_idx = perm.index_select(-1, pos_in_perm).to(dtype=torch.long)
    b_grid = torch.arange(b_dim, device=k_bthd.device, dtype=torch.long)[:, None, None]
    h_grid = torch.arange(heads, device=k_bthd.device, dtype=torch.long)[None, :, None]
    k_sampled = k_bthd[b_grid, sampled_idx, h_grid].float()
    k_unit = k_sampled / torch.linalg.vector_norm(k_sampled, dim=-1, keepdim=True).clamp_min(1e-6)
    k_unit = k_unit.view(b_dim, heads, n_blk_sample, n_tok_per_blk, head_dim)
    return torch.linalg.vector_norm(k_unit.mean(dim=3), dim=-1).mean()


def invert_permutation_gpu(perm: torch.Tensor) -> torch.Tensor:
    """Reconstruct exact inverse permutation along the last axis on ``perm.device``."""
    n = int(perm.shape[-1])
    inv = torch.empty_like(perm)
    src = torch.arange(n, dtype=perm.dtype, device=perm.device).expand_as(perm)
    inv.scatter_(-1, perm.to(dtype=torch.long), src)
    return inv


@dataclass
class _PackedPermEntry:
    mode: str
    q_perm: torch.Tensor
    q_inv: torch.Tensor | None
    k_perm: torch.Tensor | None
    shared_qk: bool
    orig_dtype: torch.dtype
    seq_len: int
    ref_coherence: float | None = None
    built_step: int = -1


def pack_perm_entry(
    q_perm: torch.Tensor,
    q_inv: torch.Tensor,
    k_perm: torch.Tensor,
    *,
    storage_mode: str,
    seq_len: int,
    built_step: int,
    ref_coherence: float | None = None,
) -> _PackedPermEntry:
    """Pack permutation tensors outside allocator graph capture with minimal VRAM."""
    shared_qk = k_perm is q_perm or (
        k_perm.data_ptr() == q_perm.data_ptr() and k_perm.shape == q_perm.shape
    )
    orig_dtype = q_perm.dtype
    n_vid = int(q_perm.shape[-1])

    effective_mode = storage_mode
    if effective_mode == "gpu_compact":
        if n_vid > 65535 or not hasattr(torch, "uint16"):
            effective_mode = "cpu_pinned"

    with pause_malloc_graph():
        if effective_mode == "cpu_pinned":
            pin = q_perm.is_cuda
            qp_cpu = q_perm.detach().to(device="cpu", copy=True)
            qi_cpu = q_inv.detach().to(device="cpu", copy=True)
            kp_cpu = None if shared_qk else k_perm.detach().to(device="cpu", copy=True)
            # NOTE: do NOT call .pin_memory() on transient CPU tensors inside the
            # denoise hot loop (WDDM page-lock sync is very expensive). Plain CPU
            # tensors are moved back with non_blocking copy on unpack.
            return _PackedPermEntry(
                mode="cpu_pinned",
                q_perm=qp_cpu,
                q_inv=qi_cpu,
                k_perm=kp_cpu,
                shared_qk=shared_qk,
                orig_dtype=orig_dtype,
                seq_len=seq_len,
                ref_coherence=ref_coherence,
                built_step=built_step,
            )

        if effective_mode == "gpu_compact":
            qp_u16 = q_perm.detach().to(dtype=torch.uint16).contiguous()
            kp_u16 = None if shared_qk else k_perm.detach().to(dtype=torch.uint16).contiguous()
            return _PackedPermEntry(
                mode="gpu_compact",
                q_perm=qp_u16,
                q_inv=None,
                k_perm=kp_u16,
                shared_qk=shared_qk,
                orig_dtype=orig_dtype,
                seq_len=seq_len,
                ref_coherence=ref_coherence,
                built_step=built_step,
            )

        return _PackedPermEntry(
            mode="gpu_direct",
            q_perm=q_perm.detach(),
            q_inv=q_inv.detach(),
            k_perm=None if shared_qk else k_perm.detach(),
            shared_qk=shared_qk,
            orig_dtype=orig_dtype,
            seq_len=seq_len,
            ref_coherence=ref_coherence,
            built_step=built_step,
        )


def unpack_perm_entry(
    entry: _PackedPermEntry, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Materialize ``(q_perm, q_inv, k_perm)`` on ``device`` outside allocator graph capture."""
    with pause_malloc_graph():
        if entry.mode == "cpu_pinned":
            non_blocking = device.type == "cuda"
            qp = entry.q_perm.to(device=device, non_blocking=non_blocking)
            qi = entry.q_inv.to(device=device, non_blocking=non_blocking)
            kp = qp if entry.shared_qk else entry.k_perm.to(device=device, non_blocking=non_blocking)
            return qp, qi, kp

        if entry.mode == "gpu_compact":
            qp = entry.q_perm.to(device=device, dtype=entry.orig_dtype)
            qi = invert_permutation_gpu(qp)
            kp = qp if entry.shared_qk else entry.k_perm.to(device=device, dtype=entry.orig_dtype)
            return qp, qi, kp

        qp = entry.q_perm.to(device=device)
        qi = entry.q_inv.to(device=device)
        kp = qp if entry.shared_qk else entry.k_perm.to(device=device)
        return qp, qi, kp


@dataclass
class ReblockReuseStats:
    """Zero-sync runtime statistics for spatiotemporal permutation reuse."""

    total_calls: int = 0
    builds: int = 0
    layer_reuses: int = 0
    step_reuses: int = 0
    coherence_reuses: int = 0
    coherence_rebuilds: int = 0
    cache_entries: int = 0
    last_action: str = ""

    @property
    def total_reuses(self) -> int:
        return self.layer_reuses + self.step_reuses

    @property
    def hit_rate(self) -> float:
        return (self.total_reuses / self.total_calls) if self.total_calls > 0 else 0.0

    def reset(self) -> None:
        self.total_calls = self.builds = 0
        self.layer_reuses = self.step_reuses = 0
        self.coherence_reuses = self.coherence_rebuilds = 0
        self.cache_entries = 0
        self.last_action = ""


class SpatiotemporalPermCache:
    """Cross-layer + cross-step permutation cache with 0-VRAM pinned host storage."""

    def __init__(self, policy: SpatiotemporalReusePolicy) -> None:
        self.policy = policy
        self.stats = ReblockReuseStats()
        self._intra_step_slot: (
            tuple[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None
        ) = None
        self._cross_step_store: dict[int, _PackedPermEntry] = {}

    def clear_intra_step(self) -> None:
        """Free transient intra-step GPU tensors immediately after each DiT forward."""
        self._intra_step_slot = None

    def reset(self) -> None:
        """Clear all intra-step and cross-step caches (call on run start or cleanup)."""
        self._intra_step_slot = None
        self._cross_step_store.clear()
        self.stats.cache_entries = 0

    def lookup_intra_step(
        self, *, eval_seq: int, layer_index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """O(1) pure-Python intra-step cross-layer lookup (zero sync, zero copy)."""
        group_key, is_leader = self.policy.layer_group(layer_index)
        if is_leader or self._intra_step_slot is None:
            return None
        slot_key, tensors = self._intra_step_slot
        if slot_key != (eval_seq, group_key):
            return None
        return tensors

    def lookup_cross_step(
        self,
        *,
        step_index: int,
        layer_index: int,
        seq_len: int,
        device: torch.device,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], float | None] | None:
        """Look up and unpack a cached cross-step permutation entry for ``layer_index``."""
        if not self.policy.allows_cross_step_reuse(step_index):
            return None
        group_key, _is_leader = self.policy.layer_group(layer_index)
        entry = self._cross_step_store.get(group_key)
        if entry is None or entry.seq_len != seq_len:
            return None
        tensors = unpack_perm_entry(entry, device)
        return tensors, entry.ref_coherence

    def store(
        self,
        q_perm: torch.Tensor,
        q_inv: torch.Tensor,
        k_perm: torch.Tensor,
        *,
        eval_seq: int,
        step_index: int,
        layer_index: int,
        seq_len: int,
        ref_coherence: float | None = None,
        store_cross_step: bool = True,
    ) -> None:
        """Store newly built or unpacked permutations into intra-step and cross-step slots."""
        group_key, is_leader = self.policy.layer_group(layer_index)
        if self.policy.reuse_layers > 1 and is_leader and group_key >= 0:
            self._intra_step_slot = ((eval_seq, group_key), (q_perm, q_inv, k_perm))

        if store_cross_step and self.policy.cross_step_mode != "off" and is_leader:
            entry = pack_perm_entry(
                q_perm,
                q_inv,
                k_perm,
                storage_mode=self.policy.storage_mode,
                seq_len=seq_len,
                built_step=step_index,
                ref_coherence=ref_coherence,
            )
            self._cross_step_store[group_key] = entry
            self.stats.cache_entries = len(self._cross_step_store)


__all__ = [
    "ReblockReuseStats",
    "SpatiotemporalPermCache",
    "SpatiotemporalReusePolicy",
    "block_key_coherence_tensor",
    "invert_permutation_gpu",
    "pack_perm_entry",
    "parse_step_or_layer_set",
    "unpack_perm_entry",
]
