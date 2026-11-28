# -*- coding: utf-8 -*-
"""Submit one ComfyUI API prompt and persist its complete execution result."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def request_json(url: str, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} from {url}: {detail}") from error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", default="http://127.0.0.1:8188")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--free-before", action="store_true")
    parser.add_argument("--free-after", action="store_true")
    args = parser.parse_args()

    if args.free_before:
        request_json(args.base + "/free", {"unload_models": True, "free_memory": True})
    prompt = json.loads(args.prompt.read_text(encoding="utf-8"))
    submitted = request_json(
        args.base + "/prompt",
        {"prompt": prompt, "client_id": "collaborative-ab"},
        timeout=60,
    )
    prompt_id = submitted["prompt_id"]
    start = time.monotonic()
    item = None
    while time.monotonic() - start < args.timeout:
        try:
            history = request_json(args.base + f"/history/{prompt_id}", timeout=30)
            item = history.get(prompt_id)
            if item and item.get("status", {}).get("status_str") in ("success", "error"):
                break
        except Exception:
            pass
        time.sleep(2)
    elapsed = time.monotonic() - start
    if item is None:
        raise TimeoutError(f"prompt {prompt_id} did not finish within {args.timeout}s")
    if args.free_after:
        request_json(args.base + "/free", {"unload_models": True, "free_memory": True})
    result = {
        "prompt_id": prompt_id,
        "elapsed_seconds": elapsed,
        "status": item.get("status"),
        "outputs": item.get("outputs"),
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"prompt_id={prompt_id} elapsed={elapsed:.3f}s status={result['status'].get('status_str')}")
    print(f"outputs={json.dumps(result['outputs'], ensure_ascii=False)[:4000]}")
    if result["status"].get("status_str") == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
