# -*- coding: utf-8 -*-
"""L2 track-A four-anchor gate (RD_PLAN §5 / §5.0).

Two phases:

  capture  Inject ``ModelAnchorCapture`` into an API workflow and run it to freeze
           the real Ref2V ``x_t`` / ``v`` at steps 0/3/5/7 (teacher-forcing source).
  compare  Offline, < 60 s: load a candidate snapshot set (optionally produced with
           ``--replay`` so the candidate sees the frozen ``x_t``) and evaluate the
           segmented ``v`` / ``x0`` gates against the baseline snapshots.

Self-control (``compare`` a snapshot dir against itself) must yield
``CosSim = 1.000, RelL2 = 0.000`` — the M0 acceptance criterion.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_prompt import GpuSampler, request_json, run_once  # noqa: E402

BASE = "http://127.0.0.1:8188"


# --------------------------------------------------------------------------- #
# injection
# --------------------------------------------------------------------------- #
def _inject_capture(api: dict, capture_dir: Path, steps: str, replay_dir: Path | None) -> str:
    # find the model source feeding BasicGuider (or SamplerCustomAdvanced)
    consumer = None
    for nid, node in api.items():
        if node.get("class_type") in ("BasicGuider", "SamplerCustomAdvanced"):
            consumer = nid
            break
    if consumer is None:
        raise RuntimeError("cannot find BasicGuider/SamplerCustomAdvanced to insert capture before")
    model_src = api[consumer]["inputs"].get("model")
    if not (isinstance(model_src, list) and len(model_src) == 2):
        raise RuntimeError("consumer has no model input to wrap")
    cap_id = "anchor_capture"
    while cap_id in api:
        cap_id += "_"
    api[cap_id] = {
        "class_type": "ModelAnchorCapture",
        "inputs": {
            "model": list(model_src),
            "capture_dir": str(capture_dir),
            "steps": steps,
            "replay_dir": str(replay_dir) if replay_dir else "",
        },
    }
    api[consumer]["inputs"]["model"] = [cap_id, 0]
    return cap_id


def capture(api_path: Path, out_dir: Path, steps: str, backend: str, replay: Path | None,
            timeout: float) -> dict:
    api = json.loads(api_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    _inject_capture(api, out_dir, steps, replay)
    with GpuSampler() as gpu:
        result = run_once(BASE, _dump(api, out_dir / "_capture_api.json"), timeout,
                          free_before=True, free_after=True, gpu=gpu)
    result["backend"] = backend
    result["steps"] = steps
    result["snapshots"] = sorted(p.name for p in out_dir.glob("step*.pt"))
    (out_dir / "_capture_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def _dump(api: dict, path: Path):
    path.write_text(json.dumps(api, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# comparison + gates
# --------------------------------------------------------------------------- #
def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(a.float() - b.float())
                 / torch.linalg.vector_norm(a.float()).clamp_min(1e-30))


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().flatten(), b.float().flatten()
    return float(torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-30))


def _step_gates(step: int) -> dict:
    if step == 0:
        return {"v_rel_l2": 0.015, "x0_rel_l2": 0.025, "cos": 0.9995, "band": "step0"}
    if 1 <= step <= 5:
        return {"v_rel_l2": 0.045, "x0_rel_l2": 0.080, "cos": 0.997, "band": "mid",
                "audio_v_rel_l2": 0.030, "audio_x0_rel_l2": 0.045}
    return {"v_rel_l2": 0.020, "x0_rel_l2": 0.020, "cos": 0.999, "band": "tail"}


def _metrics_for_stream(ref_x, ref_v, cand_v, sigma: float) -> dict:
    x0_ref = ref_x - sigma * ref_v
    x0_cand = ref_x - sigma * cand_v
    return {
        "v_rel_l2": _rel_l2(cand_v, ref_v),
        "x0_rel_l2": _rel_l2(x0_cand, x0_ref),
        "cos": _cos(cand_v, ref_v),
    }


def compare(ref_dir: Path, cand_dir: Path, out_path: Path | None) -> dict:
    steps = sorted(int(p.stem.replace("step", "")) for p in ref_dir.glob("step*.pt"))
    per_step = {}
    all_pass = True
    for step in steps:
        ref = torch.load(ref_dir / f"step{step}.pt", map_location="cpu")
        cand_path = cand_dir / f"step{step}.pt"
        if not cand_path.exists():
            per_step[step] = {"missing": True}
            all_pass = False
            continue
        cand = torch.load(cand_path, map_location="cpu")
        sigma = float(ref["sigma"])
        gates = _step_gates(step)
        # H3 input/output are [video, audio] lists
        ref_in, ref_out = ref["input"], ref["output"]
        cand_out = cand["output"]
        streams = {}
        for idx, name in ((0, "video"), (1, "audio")):
            if idx >= len(ref_out) or idx >= len(cand_out):
                continue
            m = _metrics_for_stream(ref_in[idx], ref_out[idx], cand_out[idx], sigma)
            if name == "audio" and "audio_v_rel_l2" in gates:
                m["pass"] = (m["v_rel_l2"] <= gates["audio_v_rel_l2"]
                             and m["x0_rel_l2"] <= gates["audio_x0_rel_l2"]
                             and m["cos"] >= gates["cos"])
            else:
                m["pass"] = (m["v_rel_l2"] <= gates["v_rel_l2"]
                             and m["x0_rel_l2"] <= gates["x0_rel_l2"]
                             and m["cos"] >= gates["cos"])
            streams[name] = m
            all_pass = all_pass and m["pass"]
        per_step[step] = {"sigma": sigma, "band": gates["band"], "streams": streams}
    report = {"ref": str(ref_dir), "candidate": str(cand_dir),
              "steps": steps, "per_step": per_step, "passed": all_pass}
    if out_path:
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _print_report(report: dict):
    print(f"L2 track-A: {'PASS' if report['passed'] else 'FAIL'}  "
          f"ref={report['ref']} cand={report['candidate']}")
    for step, info in report["per_step"].items():
        if info.get("missing"):
            print(f"  step {step}: MISSING candidate snapshot")
            continue
        for name, m in info["streams"].items():
            print(f"  step {step} [{info['band']}] {name}: "
                  f"v_rel_l2={m['v_rel_l2']:.5f} x0_rel_l2={m['x0_rel_l2']:.5f} "
                  f"cos={m['cos']:.6f} -> {'pass' if m['pass'] else 'FAIL'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("capture")
    c.add_argument("api", type=Path)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--steps", default="0,3,5,7")
    c.add_argument("--backend", default="sdpa")
    c.add_argument("--replay", type=Path, default=None)
    c.add_argument("--timeout", type=float, default=1200.0)

    m = sub.add_parser("compare")
    m.add_argument("--ref", type=Path, required=True)
    m.add_argument("--cand", type=Path, required=True)
    m.add_argument("--out", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "capture":
        res = capture(args.api, args.out, args.steps, args.backend, args.replay, args.timeout)
        print(json.dumps({k: res[k] for k in ("backend", "steps", "snapshots", "elapsed_seconds")},
                         ensure_ascii=False, indent=2))
        raise SystemExit(0 if res["status"].get("status_str") == "success" else 1)
    report = compare(args.ref, args.cand, args.out)
    _print_report(report)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()