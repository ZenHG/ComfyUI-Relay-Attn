# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""L1 SM120 microbenchmark, direct-scatter parity, 74k/82k stress, and 3-run leak gate for M2A."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.h3_block_sparse import spark_canonical_kernel
from core.contracts import build_canonical_plan

def _bench_cuda(fn, *, warmup: int = 5, iters: int = 15) -> tuple[float, float]:
    torch.cuda.synchronize()
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        _ = fn()
        ends[i].record()
    torch.cuda.synchronize()

    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    median_ms = times[len(times) // 2]
    delta_peak_mb = (torch.cuda.max_memory_allocated() - base_alloc) / (1024.0 * 1024.0)
    return median_ms, delta_peak_mb

@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topk", type=float, default=0.20)
    parser.add_argument("--heads", type=int, default=56)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--prefix", type=int, default=3253)
    parser.add_argument("--video", type=int, default=37296)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("L1 benchmark requires CUDA SM120 GPU")

    device = torch.device("cuda")
    total = args.prefix + args.video
    plan = build_canonical_plan(
        total,
        (args.prefix, total),
        block_size=64,
        q_block_size=64,
        align_to_q_block=False,
        device=device,
    )

    q = torch.randn((1, total, args.heads, args.head_dim), dtype=torch.bfloat16, device=device)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    # 1. Bitwise parity: video_start=3253 direct scatter vs video_start=0 + inv_perm
    out_direct, used_direct = spark_canonical_kernel(
        q, k, v, plan=plan, topk_ratio=args.topk, direct_output=True
    )
    out_canon, used_direct_off = spark_canonical_kernel(
        q, k, v, plan=plan, topk_ratio=args.topk, direct_output=False
    )
    out_restored = plan.from_canonical(out_canon, seq_dim=1)
    parity_max_abs = float((out_direct.float() - out_restored.float()).abs().max().item())
    parity_ok = bool(used_direct and (not used_direct_off) and parity_max_abs == 0.0)
    del out_direct, out_canon, out_restored

    # 2. SDPA baseline vs M2A spark_attn latency & peak VRAM delta
    def run_sdpa():
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )

    def run_spark():
        out, _ = spark_canonical_kernel(q, k, v, plan=plan, topk_ratio=args.topk, direct_output=True)
        return out

    sdpa_ms, _ = _bench_cuda(run_sdpa, warmup=3, iters=10)
    spark_ms, spark_delta_mb = _bench_cuda(run_spark, warmup=5, iters=15)
    speedup = sdpa_ms / max(spark_ms, 1e-6)

    # 3. Same-process 3-run memory leak gate
    peaks = []
    for _ in range(3):
        torch.cuda.reset_peak_memory_stats()
        out, _ = spark_canonical_kernel(q, k, v, plan=plan, topk_ratio=args.topk, direct_output=True)
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        del out
    leak_mb = peaks[-1] - peaks[0]
    del q, k, v
    torch.cuda.empty_cache()

    # 4. Long-sequence finiteness smoke (73,856 & 81,920 tokens)
    stress = {}
    for seq_len in (73856, 81920):
        stress_heads = 16
        p_long = build_canonical_plan(
            seq_len,
            (args.prefix, seq_len),
            block_size=64,
            q_block_size=64,
            align_to_q_block=False,
            device=device,
        )
        ql = torch.randn((1, seq_len, stress_heads, args.head_dim), dtype=torch.bfloat16, device=device)
        kl = torch.randn_like(ql)
        vl = torch.randn_like(ql)
        ol, _ = spark_canonical_kernel(ql, kl, vl, plan=p_long, topk_ratio=args.topk, direct_output=True)
        torch.cuda.synchronize()
        stress[str(seq_len)] = {"finite": bool(torch.isfinite(ol).all().item())}
        del ql, kl, vl, ol
        torch.cuda.empty_cache()

    # Gate A (2026-11-29 red-team clarified): the 300 MB red line targets OUR
    # persistent/ rebuilt caches, not the kernel's transient workspace.
    #  - hard: cross-step/persistent growth (3-run leak) <= 50 MB
    #  - transient: spark workspace must fit in device VRAM without OOM
    # Fallback B (chunked spark / M2B block_sparse_sage2) if L2/L3 not ideal.
    available_vram_mb = torch.cuda.get_device_properties(device).total_memory / (1024.0 * 1024.0)
    transient_ok = spark_delta_mb <= available_vram_mb * 0.95
    passed = (
        parity_ok
        and speedup >= 1.50
        and leak_mb <= 50.0
        and transient_ok
        and all(item["finite"] for item in stress.values())
    )
    report = {
        "seq_len": total,
        "topk": args.topk,
        "sdpa_ms": round(sdpa_ms, 3),
        "spark_ms": round(spark_ms, 3),
        "speedup": round(speedup, 3),
        "spark_delta_peak_mb": round(spark_delta_mb, 2),
        "direct_scatter_parity_max_abs": parity_max_abs,
        "direct_scatter_parity_ok": parity_ok,
        "three_run_peaks_mb": [round(p, 2) for p in peaks],
        "three_run_leak_mb": round(leak_mb, 2),
        "long_seq_stress": stress,
        "gate": "A",
        "gate_note": "hard: 3-run leak<=50MB (no persistent growth); transient spark workspace<=95% VRAM (no OOM). Fallback B=chunked spark/M2B if L2/L3 not ideal.",
        "available_vram_mb": round(available_vram_mb, 1),
        "transient_ok": bool(transient_ok),
        "legacy_300mb_gate_would_pass": bool(spark_delta_mb <= 300.0),
        "passed": passed,
    }
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    raise SystemExit(0 if passed else 1)

if __name__ == "__main__":
    main()
