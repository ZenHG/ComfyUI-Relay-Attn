# -*- coding: utf-8 -*-
"""Submit ComfyUI API prompts, persist results, and emit a ``.manifest.json``.

Supports single runs and same-process ABA sandwiches (``Baseline -> Candidate ->
Baseline``) per RD_PLAN §1.2/§6.1. Every formal run records git provenance, GPU
clock/VRAM telemetry, workflow hash and stage timings so an A/B verdict is fully
traceable without a ComfyUI process restart (which perturbs the numeric path).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def request_json(url: str, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} from {url}: {detail}") from error


def _git(*args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=10
        )
        return out.stdout.strip()
    except Exception:
        return ""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def _comfyui_pid(port: int = 8188) -> int | None:
    try:
        out = subprocess.run(
            ["netstat", "-ano", "-p", "TCP"], stdout=subprocess.PIPE, text=True, timeout=10
        ).stdout
        for line in out.splitlines():
            if f":{port}" in line and "LISTENING" in line:
                return int(line.split()[-1])
    except Exception:
        pass
    return None


class GpuSampler:
    """Background nvidia-smi poller for GPU clock + VRAM during a run."""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.clocks: list[float] = []
        self.vram: list[float] = []

    def _poll(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=clocks.sm,memory.used",
                     "--format=csv,noheader,nounits"],
                    stdout=subprocess.PIPE, text=True, timeout=5,
                ).stdout.strip()
                if out:
                    clock, mem = out.splitlines()[0].split(",")
                    self.clocks.append(float(clock))
                    self.vram.append(float(mem))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    @property
    def clock_median(self) -> float | None:
        return statistics.median(self.clocks) if self.clocks else None

    @property
    def peak_vram_mb(self) -> float | None:
        return max(self.vram) if self.vram else None


def _free(base: str):
    request_json(base + "/free", {"unload_models": True, "free_memory": True})


# The ComfyUI worker processes the free_memory flag only after its blocking
# queue.get() returns (i.e. after a task finishes or the GC timeout elapses).
# Wait for that to happen before submitting so e.reset() actually clears the
# node-output cache and the run is a true cold compute (not a cache hit).
_FREE_SETTLE_S = 12.0


def run_once(base: str, prompt_path: Path, timeout: float, free_before: bool, free_after: bool,
             gpu: GpuSampler) -> dict:
    if free_before:
        _free(base)
        time.sleep(_FREE_SETTLE_S)
    prompt = json.loads(prompt_path.read_text(encoding="utf-8"))
    submitted = request_json(
        base + "/prompt", {"prompt": prompt, "client_id": "collaborative-ab"}, timeout=60
    )
    prompt_id = submitted["prompt_id"]
    start = time.monotonic()
    item = None
    while time.monotonic() - start < timeout:
        try:
            history = request_json(base + f"/history/{prompt_id}", timeout=30)
            item = history.get(prompt_id)
            if item and item.get("status", {}).get("status_str") in ("success", "error"):
                break
        except Exception:
            pass
        time.sleep(2)
    elapsed = time.monotonic() - start
    if free_after:
        _free(base)
    if item is None:
        raise TimeoutError(f"prompt {prompt_id} did not finish within {timeout}s")
    return {
        "prompt_id": prompt_id,
        "elapsed_seconds": elapsed,
        "status": item.get("status"),
        "outputs": item.get("outputs"),
        "clock_median_mhz": gpu.clock_median,
        "peak_vram_mb": gpu.peak_vram_mb,
    }


def _profile_stage_timings(profile_path: Path | None) -> dict | None:
    if profile_path is None or not Path(profile_path).exists():
        return None
    try:
        data = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        return data.get("stage_timings_s", data)
    except Exception:
        return None


def build_manifest(
    prompt_path: Path, result: dict, base: str, profile_path: Path | None
) -> dict:
    stats = request_json(base + "/system_stats", timeout=15).get("system", {})
    return {
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "comfyui_version": stats.get("comfyui_version"),
        "comfyui_pid": _comfyui_pid(),
        "gpu_clock_mhz_median": result.get("clock_median_mhz"),
        "workflow_sha256": _sha256(prompt_path),
        "workflow": str(prompt_path),
        "stage_timings_s": _profile_stage_timings(profile_path)
        or {"total_wall": result["elapsed_seconds"]},
        "peak_vram_mb": result.get("peak_vram_mb"),
        "l2_metrics": None,
        "l3_metrics": None,
        "verdict": (result.get("status") or {}).get("status_str"),
    }


def _write(path: Path, payload: dict):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_aba(base: str, baseline: Path, candidate: Path, out_dir: Path, timeout: float,
            profile_path: Path | None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    order = [("baseline_1", baseline), ("candidate", candidate), ("baseline_2", baseline)]
    runs = {}
    with GpuSampler() as gpu:
        for label, path in order:
            print(f"[ABA] {label}: {path.name}", flush=True)
            result = run_once(base, path, timeout, free_before=True, free_after=True, gpu=gpu)
            result["label"] = label
            manifest = build_manifest(path, result, base, profile_path)
            _write(out_dir / f"{label}.result.json", result)
            _write(out_dir / f"{label}.manifest.json", manifest)
            runs[label] = result
            print(f"[ABA] {label} elapsed={result['elapsed_seconds']:.3f}s "
                  f"status={result['status'].get('status_str')}", flush=True)

    base_times = [runs["baseline_1"]["elapsed_seconds"], runs["baseline_2"]["elapsed_seconds"]]
    cand_time = runs["candidate"]["elapsed_seconds"]
    base_mean = statistics.mean(base_times)
    drift = abs(base_times[1] - base_times[0]) / base_mean if base_mean else 0.0
    summary = {
        "baseline_seconds": base_times,
        "baseline_mean_seconds": base_mean,
        "candidate_seconds": cand_time,
        "speedup": base_mean / cand_time if cand_time else None,
        "baseline_drift_pct": drift * 100.0,
        "within_lock_band": drift <= 0.05,
        "candidate_status": runs["candidate"]["status"].get("status_str"),
        "runs": {k: {"prompt_id": v["prompt_id"], "elapsed_seconds": v["elapsed_seconds"]}
                 for k, v in runs.items()},
    }
    _write(out_dir / "aba_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", type=Path, help="candidate API prompt JSON")
    parser.add_argument("output", type=Path, help="result JSON output path (single mode)")
    parser.add_argument("--base", default="http://127.0.0.1:8188")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--free-before", action="store_true")
    parser.add_argument("--free-after", action="store_true")
    parser.add_argument("--manifest", action="store_true", help="emit <output>.manifest.json")
    parser.add_argument("--profile", type=Path, default=None, help="profile JSON to merge stage timings")
    parser.add_argument("--aba", type=Path, default=None,
                        help="baseline API prompt JSON; enables Baseline->Candidate->Baseline sandwich")
    args = parser.parse_args()

    if args.aba is not None:
        out_dir = args.output.parent / args.output.stem
        summary = run_aba(args.base, args.aba, args.prompt, out_dir, args.timeout, args.profile)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    with GpuSampler() as gpu:
        result = run_once(args.base, args.prompt, args.timeout,
                          args.free_before, args.free_after, gpu)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write(args.output, result)
    if args.manifest:
        manifest = build_manifest(args.prompt, result, args.base, args.profile)
        _write(args.output.with_suffix(".manifest.json"), manifest)
    print(f"prompt_id={result['prompt_id']} elapsed={result['elapsed_seconds']:.3f}s "
          f"status={result['status'].get('status_str')}")
    print(f"outputs={json.dumps(result['outputs'], ensure_ascii=False)[:4000]}")
    if result["status"].get("status_str") == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
