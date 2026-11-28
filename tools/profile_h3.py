# -*- coding: utf-8 -*-
"""H3 end-to-end stage profiler (WebSocket + in-process DiTBlock CUDA events).

Submits a ComfyUI API workflow with the ``DiTFastAttnPatch`` profiler enabled,
records per-node wall time over the ComfyUI WebSocket, and merges the in-process
``attn / linear_offload / norm_adaln`` CUDA-event split into a single waterfall:

    text_encode | model_load_or_offload | dit_sampling (attn/linear/norm) | vae_decode | total_wall

Usage:
    python tools/profile_h3.py <api.json> --backend sdpa --out profile_sdpa.json
    python tools/profile_h3.py <kitchen_api.json> --backend kitchen --out profile_kitchen.json

The profiler synchronizes per stage (offline diagnostic only); it is injected as
a ``profile=True`` model patch and never touches the production hot path.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

BASE = "http://127.0.0.1:8188"
_WS = "ws://127.0.0.1:8188/ws"

# node class -> human stage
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
        # a re-profiled run must not reuse a stale cache
        node["inputs"]["cache_mode"] = "none"
        return patch_id

    # No patch node yet (pure SDPA baseline): insert one after ModelAttentionBackend.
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
            "model": [backend_node, 0],
            "exact_backend": backend,
            "approximate_backend": "window_sparse",
            "topk": 0.25, "token_ratio": 0.3, "extra_tokens": 256, "window_size": 128,
            "tau": 1.0, "approx_start": 0.0, "approx_end": 1.0, "exact_layers": "",
            "min_tokens": 1048576, "quality_mode": "strict", "probe_count": 8,
            "quality_threshold": 0.02, "strict": True, "plan_json": "", "calibrate": False,
            "calibration_threshold": 0.05, "calibration_output": "", "calibration_metric": "relative_l1",
            "calibration_candidates": "output_share,residual_window", "calibration_blocks": "",
            "calibration_steps": "", "cache_mode": "none", "cache_budget_mb": 4096,
            "profile": True, "profile_output": str(profile_output),
        },
    }
    # redirect the model consumer of the backend node to the profiler
    for node in api.values():
        if node is api[new_id]:
            continue
        inputs = node.get("inputs", {})
        for key, val in list(inputs.items()):
            if isinstance(val, list) and len(val) == 2 and str(val[0]) == backend_node:
                inputs[key] = [new_id, val[1]]
    return new_id


async def _run(api: dict, timeout: float) -> dict:
    import aiohttp

    client_id = str(uuid.uuid4())
    node_class = {nid: n.get("class_type") for nid, n in api.items()}
    durations: dict[str, float] = {}
    order: list[str] = []
    state = {"start": None, "last": None, "last_t": None, "done": False, "error": None}

    async with aiohttp.ClientSession() as sess:
        async with sess.ws_connect(f"{_WS}?clientId={client_id}", timeout=60) as ws:
            submitted = _post(BASE + "/prompt", {"prompt": api, "client_id": client_id})
            prompt_id = submitted["prompt_id"]
            state["start"] = time.monotonic()
            state["last_t"] = state["start"]
            deadline = state["start"] + timeout
            while time.monotonic() < deadline:
                msg = await ws.receive(timeout=max(deadline - time.monotonic(), 1.0))
                if msg.type not in (0,):  # 0 == TEXT
                    continue
                try:
                    payload = json.loads(msg.data)
                except Exception:
                    continue
                mtype = payload.get("type")
                data = payload.get("data", {})
                if data.get("prompt_id") not in (None, prompt_id):
                    continue
                if mtype == "executing":
                    node = data.get("node")
                    now = time.monotonic()
                    if state["last"] is not None:
                        durations[state["last"]] = durations.get(state["last"], 0.0) + (now - state["last_t"])
                    state["last"] = node
                    state["last_t"] = now
                    if node is not None and node not in order:
                        order.append(node)
                elif mtype in ("execution_success", "execution_cached"):
                    now = time.monotonic()
                    if state["last"] is not None:
                        durations[state["last"]] = durations.get(state["last"], 0.0) + (now - state["last_t"])
                    state["last"] = None
                    state["done"] = True
                    break
                elif mtype == "execution_error":
                    state["error"] = data
                    break
    state["total_wall"] = time.monotonic() - state["start"]
    state["durations"] = durations
    state["node_class"] = node_class
    state["order"] = order
    state["prompt_id"] = prompt_id
    return state


def _assemble(state: dict, profile: dict, api_path: Path, backend: str) -> dict:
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
        "total_wall": state["total_wall"],
    }
    return {
        "backend": backend,
        "workflow": str(api_path),
        "prompt_id": state.get("prompt_id"),
        "error": state.get("error"),
        "node_wall_s": durations,
        "stage_timings_s": stage_timings,
        "profile": profile,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("api", type=Path)
    parser.add_argument("--backend", choices=["sdpa", "kitchen"], default="sdpa")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=1200.0)
    parser.add_argument("--free-before", action="store_true", default=True)
    args = parser.parse_args()

    api = json.loads(args.api.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    profile_path = args.out.with_suffix(".blocks.json")
    if profile_path.exists():
        profile_path.unlink()
    _inject_profiler(api, args.backend, profile_path)

    if args.free_before:
        try:
            _post(BASE + "/free", {"unload_models": True, "free_memory": True})
        except Exception:
            pass

    state = asyncio.run(_run(api, args.timeout))
    profile = json.loads(profile_path.read_text(encoding="utf-8")) if profile_path.exists() else None
    report = _assemble(state, profile, args.api, args.backend)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    st = report["stage_timings_s"]
    print(f"backend={args.backend} total_wall={st['total_wall']:.3f}s")
    print(f"  text_encode      = {st['text_encode']:.3f}s")
    print(f"  model_load       = {st['model_load_or_offload']:.3f}s")
    print(f"  dit_sampling     = {st['dit_sampling']:.3f}s")
    print(f"    attn_s         = {st['attn_s']}")
    print(f"    linear_offload = {st['linear_offload_s']}")
    print(f"    norm_adaln     = {st['norm_adaln_s']}")
    print(f"  vae_decode       = {st['vae_decode']:.3f}s")
    if report["error"]:
        print(f"  ERROR: {report['error']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()