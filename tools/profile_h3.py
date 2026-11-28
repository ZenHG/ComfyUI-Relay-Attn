# -*- coding: utf-8 -*-
"""H3 end-to-end stage profiler (WebSocket per-node timing + in-process DiTBlock CUDA events).

Submits a ComfyUI API workflow with the ``DiTFastAttnPatch`` profiler enabled,
records per-node wall time over the ComfyUI WebSocket (background collector
thread), and merges the in-process ``attn / linear_offload / norm_adaln``
CUDA-event split into a single waterfall:

    text_encode | model_load_or_offload | dit_sampling (attn/linear/norm) | vae_decode | total_wall

Completion is detected by polling ``/history/<prompt_id>`` (deterministic, no
cross-prompt WS ambiguity); the WebSocket is used only for per-node timing.

Usage:
    python tools/profile_h3.py <api.json> --backend sdpa --out profile_sdpa.json
    python tools/profile_h3.py <kitchen_api.json> --backend kitchen --out profile_kitchen.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

BASE = "http://127.0.0.1:8188"
_WS = "ws://127.0.0.1:8188/ws"

_NODE_STAGE = {
    "UNETLoader": "model_load_or_offload",
    "CLIPLoader": "model_load_or_offload",
    "VAELoader": "model_load_or_offload",
    "LoraLoaderModelOnly": "model_load_or_offload",
    "MiniMaxH3ReferenceToVideo": "text_encode",
    "SamplerCustomAdvanced": "dit_sampling",
    "VAEDecode": "vae_decode",
    "VAEDecodeAudio": "vae_decode",
}


def _post(url: str, payload, timeout=60):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} from {url}: {detail}") from error


def _get(url: str, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        body = resp.read()
        return json.loads(body) if body else {}


def _inject_profiler(api: dict, backend: str, profile_output: Path) -> str:
    """Enable profiling on the model chain; return the profile node id."""
    patch_id = None
    for nid, node in api.items():
        if node.get("class_type") == "DiTFastAttnPatch":
            patch_id = nid
            break
    if patch_id is not None:
        node = api[patch_id]
        node.setdefault("inputs", {})
        node["inputs"]["profile"] = True
        node["inputs"]["profile_output"] = str(profile_output)
        node["inputs"]["cache_mode"] = "none"
        return patch_id

    backend_node = None
    for nid, node in api.items():
        if node.get("class_type") == "ModelAttentionBackend":
            backend_node = nid
            break
    if backend_node is None:
        raise RuntimeError("cannot find ModelAttentionBackend to insert profiler after")
    new_id = "profile_patch"
    while new_id in api:
        new_id += "_"
    api[new_id] = {
        "class_type": "DiTFastAttnPatch",
        "inputs": {
            "model": [backend_node, 0], "exact_backend": backend,
            "approximate_backend": "window_sparse", "topk": 0.25, "token_ratio": 0.3,
            "extra_tokens": 256, "window_size": 128, "tau": 1.0, "approx_start": 0.0,
            "approx_end": 1.0, "exact_layers": "", "min_tokens": 1048576,
            "quality_mode": "strict", "probe_count": 8, "quality_threshold": 0.02,
            "strict": True, "plan_json": "", "calibrate": False, "calibration_threshold": 0.05,
            "calibration_output": "", "calibration_metric": "relative_l1",
            "calibration_candidates": "output_share,residual_window", "calibration_blocks": "",
            "calibration_steps": "", "cache_mode": "none", "cache_budget_mb": 4096,
            "profile": True, "profile_output": str(profile_output),
        },
    }
    for node in api.values():
        if node is api[new_id]:
            continue
        for key, val in list(node.get("inputs", {}).items()):
            if isinstance(val, list) and len(val) == 2 and str(val[0]) == backend_node:
                node["inputs"][key] = [new_id, val[1]]
    return new_id


def _ws_collector(prompt_id, client_id, durations, order, done_evt, state, timeout):
    """Background thread: record per-node wall time from the ComfyUI WebSocket.

    Must connect with the SAME client_id used to submit, because ComfyUI sends
    ``executing`` messages only to that client (execution.add_message).
    """

    async def run():
        import aiohttp
        try:
            async with aiohttp.ClientSession() as sess:
                async with sess.ws_connect(f"{_WS}?clientId={client_id}", timeout=30) as ws:
                    last = None
                    last_t = time.monotonic()
                    deadline = last_t + timeout
                    while not done_evt.is_set() and time.monotonic() < deadline:
                        try:
                            msg = await ws.receive(timeout=2.0)
                        except asyncio.TimeoutError:
                            continue
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        try:
                            payload = json.loads(msg.data)
                        except Exception:
                            continue
                        data = payload.get("data", {})
                        if data.get("prompt_id") not in (None, prompt_id):
                            continue
                        mtype = payload.get("type")
                        if mtype == "executing":
                            node = data.get("node")
                            now = time.monotonic()
                            if last is not None:
                                durations[last] = durations.get(last, 0.0) + (now - last_t)
                            last = node
                            last_t = now
                            if node is not None and node not in order:
                                order.append(node)
                        elif mtype in ("execution_success", "execution_cached", "execution_error"):
                            now = time.monotonic()
                            if last is not None:
                                durations[last] = durations.get(last, 0.0) + (now - last_t)
                            state["ws_final"] = mtype
                            break
        except Exception as exc:  # noqa: BLE001
            state["ws_error"] = repr(exc)

    try:
        asyncio.run(run())
    except Exception as exc:  # noqa: BLE001
        state["ws_error"] = repr(exc)


def _poll_history(prompt_id, timeout):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        try:
            hist = _get(f"{BASE}/history/{prompt_id}", timeout=20)
            item = hist.get(prompt_id)
            if item:
                status = item.get("status", {})
                if status.get("status_str") in ("success", "error"):
                    msgs = status.get("messages", [])
                    t0 = t1 = None
                    for m in msgs:
                        if m[0] == "execution_start":
                            t0 = m[1].get("timestamp")
                        elif m[0] in ("execution_success", "execution_error"):
                            t1 = m[1].get("timestamp")
                    wall = (t1 - t0) / 1000.0 if (t0 and t1) else None
                    return status, wall, msgs
        except Exception:
            pass
        time.sleep(2)
    return None, None, []


def _assemble(state, profile, api_path, backend, total_wall):
    durations = state["durations"]
    node_class = state["node_class"]
    stage_wall = {"text_encode": 0.0, "model_load_or_offload": 0.0,
                  "dit_sampling": 0.0, "vae_decode": 0.0}
    for nid, cls in node_class.items():
        stage = _NODE_STAGE.get(cls)
        if stage and nid in durations:
            stage_wall[stage] += durations[nid]
    prof_stage = profile.get("stage_timings_s", {}) if profile else {}
    stage_timings = {
        "text_encode": stage_wall["text_encode"],
        "model_load_or_offload": stage_wall["model_load_or_offload"],
        "dit_sampling": stage_wall["dit_sampling"] or prof_stage.get("dit_sampling", 0.0),
        "attn_s": prof_stage.get("attn_s"),
        "linear_offload_s": prof_stage.get("linear_offload_s"),
        "norm_adaln_s": prof_stage.get("norm_adaln_s"),
        "vae_decode": stage_wall["vae_decode"],
        "total_wall": total_wall,
    }
    return {
        "backend": backend, "workflow": str(api_path), "prompt_id": state.get("prompt_id"),
        "node_wall_s": durations, "stage_timings_s": stage_timings, "profile": profile,
        "ws_final": state.get("ws_final"), "ws_error": state.get("ws_error"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("api", type=Path)
    parser.add_argument("--backend", choices=["sdpa", "kitchen"], default="sdpa")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=1200.0)
    parser.add_argument("--no-free", action="store_true")
    args = parser.parse_args()

    api = json.loads(args.api.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    profile_path = args.out.with_suffix(".blocks.json")
    if profile_path.exists():
        profile_path.unlink()
    _inject_profiler(api, args.backend, profile_path)

    if not args.no_free:
        try:
            _post(BASE + "/free", {"unload_models": True, "free_memory": True})
            time.sleep(12.0)  # let the worker process free_memory (e.reset clears cache)
        except Exception:
            pass

    durations: dict[str, float] = {}
    order: list[str] = []
    state = {"durations": durations, "node_class": {n: d.get("class_type") for n, d in api.items()}}
    done_evt = threading.Event()
    # submit first so the collector knows the prompt_id, then start it
    client_id = "profile-h3"
    submitted = _post(BASE + "/prompt", {"prompt": api, "client_id": client_id})
    prompt_id = submitted["prompt_id"]
    state["prompt_id"] = prompt_id
    print(f"[profile] submitted prompt_id={prompt_id}", flush=True)
    collector = threading.Thread(
        target=_ws_collector, args=(prompt_id, client_id, durations, order, done_evt, state, args.timeout),
        daemon=True,
    )
    collector.start()

    status, wall, _ = _poll_history(prompt_id, args.timeout)
    done_evt.set()
    collector.join(timeout=5)
    if status is None:
        print(f"[profile] TIMEOUT waiting for {prompt_id}", flush=True)
        raise SystemExit(1)
    total_wall = wall if wall is not None else 0.0
    profile = json.loads(profile_path.read_text(encoding="utf-8")) if profile_path.exists() else None
    report = _assemble(state, profile, args.api, args.backend, total_wall)
    if status.get("status_str") == "error":
        report["error"] = status
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    st = report["stage_timings_s"]
    print(f"backend={args.backend} status={status.get('status_str')} total_wall={st['total_wall']:.3f}s")
    print(f"  text_encode      = {st['text_encode']:.3f}s")
    print(f"  model_load       = {st['model_load_or_offload']:.3f}s")
    print(f"  dit_sampling     = {st['dit_sampling']:.3f}s")
    print(f"    attn_s         = {st['attn_s']}")
    print(f"    linear_offload = {st['linear_offload_s']}")
    print(f"    norm_adaln     = {st['norm_adaln_s']}")
    print(f"  vae_decode       = {st['vae_decode']:.3f}s")
    print(f"  node_wall_s      = {json.dumps(durations, ensure_ascii=False)}")
    if report.get("error"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()