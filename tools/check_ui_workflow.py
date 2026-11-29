# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""UI 工作流机检：连线一致 + widgets_values 槽位对得上 INPUT_TYPES()。

为什么需要：UI 的 widgets_values 按位置存，插错一位不报错、静默串位
（KSampler 少 control_after_generate → sampler 名被挤）。人工数槽必错，让机器数。

跑法：PYTHONPATH=<ComfyUI> python tools/check_ui_workflow.py examples/*.json
退出码 0=全过，1=有红。
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import sys
import urllib.request

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LINK_TYPES = {"MODEL", "CLIP", "VAE", "IMAGE", "LATENT", "CONDITIONING", "MASK",
              "SIGMAS", "SAMPLER", "NOISE", "GUIDER", "AUDIO", "VIDEO", "STYLE_MODEL"}
# 内置节点在 seed 后藏一个 control_after_generate（object_info 不列），按类型补。
HIDDEN_WIDGETS = {"KSampler": 1, "KSamplerAdvanced": 1}


def load_mappings():
    loader = importlib.machinery.SourceFileLoader("collab_attn_wf", os.path.join(PKG_DIR, "__init__.py"))
    spec = importlib.util.spec_from_loader("collab_attn_wf", loader,
                                           origin=os.path.join(PKG_DIR, "__init__.py"), is_package=True)
    mod = importlib.util.module_from_spec(spec)
    mod.__path__ = [PKG_DIR]
    mod.__file__ = os.path.join(PKG_DIR, "__init__.py")
    sys.modules["collab_attn_wf"] = mod
    loader.exec_module(mod)
    from collab_attn_wf import nodes as N
    return dict(N.NODE_CLASS_MAPPINGS)


def fetch_object_info():
    try:
        return json.load(urllib.request.urlopen("http://127.0.0.1:8188/object_info", timeout=10))
    except Exception:
        return None


def widget_count(ct, mappings, oi):
    """返回该类型应占的 widgets_values 槽位数（非 link 输入 + 隐藏）。"""
    if ct in mappings:
        spec = mappings[ct].INPUT_TYPES()
        req = spec.get("required", {})
        opt = spec.get("optional", {})
        n = 0
        for k, v in list(req.items()) + list(opt.items()):
            t = v[0] if isinstance(v, (list, tuple)) else v
            if not (isinstance(t, str) and t in LINK_TYPES):
                n += 1
        return n + HIDDEN_WIDGETS.get(ct, 0)
    if oi and ct in oi:
        inp = oi[ct].get("input", {})
        n = 0
        for k, v in list(inp.get("required", {}).items()) + list(inp.get("optional", {}).items()):
            t = v[0] if isinstance(v, (list, tuple)) else v
            if not (isinstance(t, str) and t in LINK_TYPES):
                n += 1
        return n + HIDDEN_WIDGETS.get(ct, 0)
    return None  # 未知类型，跳过槽位检查


def check(path, mappings, oi):
    ui = json.loads(open(path, encoding="utf-8").read())
    nodes = {n["id"]: n for n in ui["nodes"]}
    links = ui.get("links", [])
    lm = {l[0]: l for l in links}
    fails = []
    # 1) 连线一致
    for l in links:
        if l[1] not in nodes or l[3] not in nodes:
            fails.append(f"悬空 link {l[0]}: {l[1]}->{l[3]}")
    # 2) 槽位对齐
    for nid, n in nodes.items():
        exp = widget_count(n["type"], mappings, oi)
        if exp is None:
            continue
        got = len(n.get("widgets_values", []))
        # 有 link 的 widget 会少占一格（link 不算 widget），用输入 link 数修正
        n_link = sum(1 for i in n.get("inputs", []) if i.get("link") is not None)
        # exp 已是非 link 输入数；got 应 == exp（link 输入不在 widgets 里）
        if got != exp:
            fails.append(f"节点 {nid}({n['type']}) widgets={got} 期望={exp}")
    return fails


def main():
    mappings = load_mappings()
    oi = fetch_object_info()
    if oi is None:
        print("（object_info 不可用，内置节点槽位跳过；本包节点仍核）")
    files = sys.argv[1:]
    if not files:
        files = [os.path.join(PKG_DIR, "examples", f) for f in os.listdir(os.path.join(PKG_DIR, "examples")) if f.endswith(".json")]
    total_fail = 0
    for f in files:
        fails = check(f, mappings, oi)
        total_fail += len(fails)
        print(f"[{'FAIL' if fails else 'OK'}] {os.path.basename(f)}")
        for x in fails:
            print("   -", x)
    print(f"\n{'ALL PASS' if total_fail == 0 else str(total_fail)+' 处红'}")
    sys.exit(0 if total_fail == 0 else 1)


if __name__ == "__main__":
    main()