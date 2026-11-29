# -*- coding: utf-8 -*-
"""Controlled attention microbenchmark for the collaborative backend candidates."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, r"I:\ComfyUI")

from core.backends import (
    attention_sol,
    attention_sparge,
    attention_tome,
    attention_window_sparse,
    get_exact_backend,
)
from core.residual import relative_l2, select_probe_indices


def timed(fn, warmup: int, iterations: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument("--heads", type=int, default=24)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--topk", type=float, default=0.7)
    parser.add_argument("--token-ratio", type=float, default=0.3)
    parser.add_argument("--extra-tokens", type=int, default=256)
    parser.add_argument("--probe", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA")
    device = torch.device("cuda")
    dtype = torch.bfloat16
    width = args.heads * args.dim
    q = torch.randn(args.batch, args.seq, width, device=device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    exact = get_exact_backend("sdpa")
    indices = select_probe_indices(args.seq, args.probe).to(device)

    def exact_fn():
        return exact(q, k, v, args.heads)

    def sparge_fn():
        return attention_sparge(q, k, v, args.heads, topk=args.topk)

    def window_sparse_fn():
        return attention_window_sparse(q, k, v, args.heads, window_size=args.window)

    def sol_fn():
        return attention_sol(
            q,
            k,
            v,
            args.heads,
            tau=1.3,
            topk_ratio=args.topk,
            extra_tokens=args.extra_tokens,
        )

    def tome_fn():
        side = int(round(args.seq ** 0.5))
        if side * side != args.seq:
            raise ValueError("ToMe benchmark currently requires a square token grid")
        return attention_tome(
            q,
            k,
            v,
            args.heads,
            token_ratio=args.token_ratio,
            transformer_options={"original_shape": (args.batch, 16, side, side)},
        )

    def sparge_probe_fn():
        approximate = attention_sparge(q, k, v, args.heads, topk=args.topk)
        exact(q.index_select(1, indices), k, v, args.heads)
        return approximate

    exact_out = exact_fn()
    functions = {
        "exact_sdpa": exact_fn,
        "sparge": sparge_fn,
        "sparge_plus_probe": sparge_probe_fn,
        "window_sparse": window_sparse_fn,
        "sol": sol_fn,
        "tome": tome_fn,
    }
    results = {}
    for name, fn in functions.items():
        torch.cuda.empty_cache()
        results[name] = timed(fn, args.warmup, args.iterations)
        if name != "exact_sdpa":
            results[name]["relative_l2"] = relative_l2(exact_out, fn())
        results[name]["speedup_vs_exact"] = results["exact_sdpa"]["median_ms"] / results[name]["median_ms"]
        print(
            f"{name:26s} median={results[name]['median_ms']:9.3f} ms "
            f"speedup={results[name]['speedup_vs_exact']:6.3f}x "
            f"rel_l2={results[name].get('relative_l2', 0.0):.6f}"
        )
    payload = {
        "config": vars(args) | {"output": str(args.output) if args.output else None},
        "device": torch.cuda.get_device_name(),
        "results": results,
    }
    if args.output:
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
