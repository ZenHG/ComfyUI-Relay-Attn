// SPDX-License-Identifier: MIT
// ComfyUI-CollaborativeAttention · 画布侧中英切换（单文件：纯逻辑 + DOM 按钮 + 启动）。
// 结构学 MOSS Storyboard web/moss_sb_i18n*.js：只处理本包节点，外来节点一字不动；
// 按钮做成节点内 DOM widget（CSS 伪元素文字，不被翻译插件碰）；跟随宿主语言，点击才覆盖。
// 任何异常都不掀画布（全 try/catch，失败只是"没翻译"）。

import { app } from "../../scripts/app.js";

const LANG_KEY = "collab_attn_lang";
const LANG_EVENT = "collabattn:lang-changed";
const TAG = "[CollabAttn] i18n";
const BTN_CLASS = "collab-i18n-btn";

const NODES = {
    PostCFGCachePatch: { zh: "🚀 轨迹缓存·二阶", en: "🚀 PostCFG Cache", legacy: "PostCFGCachePatch" },
    PostCFGCacheStats: { zh: "🚀 轨迹缓存·统计", en: "🚀 PostCFG Stats", legacy: "PostCFGCacheStats" },
    DiTFastAttnPatch: { zh: "⚡ 快速注意力·残差窗口", en: "⚡ DiTFastAttn", legacy: "DiTFastAttnPatch" },
    LayerSelectivePrecisionPatch: { zh: "🎚 分层精度", en: "🎚 Layer Precision", legacy: "LayerSelectivePrecisionPatch" },
    ModelAnchorCapture: { zh: "📸 锚点捕获", en: "📸 Anchor Capture", legacy: "ModelAnchorCapture" },
    SpatiotemporalReblockReusePatch: { zh: "🧩 时空复用", en: "🧩 Reblock Reuse", legacy: "SpatiotemporalReblockReusePatch" },
    StaticKVPatch: { zh: "🗂 静态KV", en: "🗂 Static KV", legacy: "StaticKVPatch" },
    CanonicalBlockSparsePatch: { zh: "🔲 块稀疏", en: "🔲 Block Sparse", legacy: "CanonicalBlockSparsePatch" },
    ProgressiveLiftSampler: { zh: "🔼 渐进升采样", en: "🔼 Progressive Lift", legacy: "ProgressiveLiftSampler" },
    ResolutionGatedAttentionPatch: { zh: "🔳 分辨率门控注意力", en: "🔳 Resolution-Gated Attn", legacy: "ResolutionGatedAttentionPatch" },
    SamplerLCMProgressiveLift: { zh: "🔼 LCM渐进采样", en: "🔼 LCM Progressive", legacy: "SamplerLCMProgressiveLift" },
    CollaborativeAttentionStats: { zh: "📊 协同注意力统计", en: "📊 Coll. Attention Stats", legacy: "CollaborativeAttentionStats" },
};

// 通用 widget 名 zh/en（只对本包节点生效）
const LABELS = {
    model: "模型", clip: "文本编码器", vae: "VAE", positive: "正向", negative: "负向",
    width: "宽", height: "高", steps: "步数", cfg: "CFG", sampler_name: "采样器", scheduler: "调度器",
    denoise: "去噪", seed: "种子", preset: "预设", reuse_threshold: "重用阈值", start_percent: "起始%",
    end_percent: "结束%", warmup_steps: "预热步", tail_exact_steps: "末精确步", max_consecutive_skips: "最大连跳",
    predict_space: "预测空间", order: "阶数", gamma: "收缩系数", max_rel_delta: "限幅", exact_backend: "精确后端",
    approximate_backend: "近似后端", window_size: "窗口", topk: "TopK", token_ratio: "Token比", extra_tokens: "额外Token",
    tau: "Tau", min_tokens: "最小Token", quality_mode: "质量档", transition_step: "转段步", lowres_scale: "低分比",
    align_multiple: "对齐倍数", rho: "混合比", tile_size: "分块", overlap: "重叠", strength: "强度", placement: "位置",
};
const LABELS_EN = {
    model: "model", clip: "CLIP", vae: "VAE", positive: "positive", negative: "negative",
    width: "width", height: "height", steps: "steps", cfg: "CFG", sampler_name: "sampler", scheduler: "scheduler",
    denoise: "denoise", seed: "seed", preset: "preset", reuse_threshold: "reuse_threshold", start_percent: "start_percent",
    end_percent: "end_percent", warmup_steps: "warmup_steps", tail_exact_steps: "tail_exact_steps", max_consecutive_skips: "max_consecutive_skips",
    predict_space: "predict_space", order: "order", gamma: "gamma", max_rel_delta: "max_rel_delta", exact_backend: "exact_backend",
    approximate_backend: "approximate_backend", window_size: "window_size", topk: "topk", token_ratio: "token_ratio", extra_tokens: "extra_tokens",
    tau: "tau", min_tokens: "min_tokens", quality_mode: "quality_mode", transition_step: "transition_step", lowres_scale: "lowres_scale",
    align_multiple: "align_multiple", rho: "rho", tile_size: "tile_size", overlap: "overlap", strength: "strength", placement: "placement",
};

function normLang(v) {
    const s = String(v == null ? "" : v).trim().toLowerCase();
    return (s === "zh" || s.startsWith("zh-") || s.startsWith("zh_")) ? "zh" : "en";
}
function readHostLang() {
    try { const l = document.documentElement.getAttribute("lang"); if (l) return l; } catch (e) {}
    try { if (globalThis.Comfy && Comfy.Locale) return Comfy.Locale; } catch (e) {}
    return "";
}
let _lang = null;
function currentLang() {
    if (_lang) return _lang;
    try { const s = localStorage.getItem(LANG_KEY); if (s) return normLang(s); } catch (e) {}
    return normLang(readHostLang() || (globalThis.navigator && navigator.language) || "en");
}
function setLang(v) { _lang = normLang(v); try { localStorage.setItem(LANG_KEY, _lang); } catch (e) {} window.dispatchEvent(new CustomEvent(LANG_EVENT)); }
function toggleLang() { setLang(currentLang() === "zh" ? "en" : "zh"); }
function clearLangOverride() { _lang = null; try { localStorage.removeItem(LANG_KEY); } catch (e) {} window.dispatchEvent(new CustomEvent(LANG_EVENT)); }

function ownNodes(nodes) { return (nodes || []).filter(n => NODES[String(n?.type || "")]); }

function swapTitle(title, type, lang) {
    const L = NODES[type]; if (!L) return title;
    return lang === "zh" ? L.zh : L.en;
}

function applyLang(node, lang) {
    if (!node || !NODES[String(node.type || "")]) return;
    const L = normLang(lang);
    try { const t = swapTitle(node.title, node.type, L); if (t !== node.title) node.title = t; } catch (e) {}
    for (const w of (node.widgets || [])) {
        const name = w && w.name; if (!name) continue;
        const zh = LABELS[name];
        const want = L === "zh" ? (zh || name) : (LABELS_EN[name] || name);
        if (w.label !== want) { w.label = want; w.__collabWant = want; }
    }
}
function applyAll() { for (const n of ownNodes(app?.graph?._nodes)) applyLang(n, currentLang()); }

// --- 中/EN DOM 按钮（节点内，CSS 伪元素文字）---
const _BTNS = new Set();
function mountBtn(node) {
    if (!node || !NODES[String(node.type||"")]) return;
    if (node.__collabBar) return;
    try {
        const btn = document.createElement("button");
        btn.className = BTN_CLASS;
        btn.setAttribute("translate", "no");
        btn.title = "中文 / English";
        btn.onclick = (e) => { e.stopPropagation(); toggleLang(); };
        node.addDOMWidget("collab_lang", "collab-lang", btn, {});
        node.__collabBar = true;
        _BTNS.add(node);
    } catch (e) {}
}
function mountAllBtns() { for (const n of ownNodes(app?.graph?._nodes)) mountBtn(n); }

// --- 启动（不等 setup，轮询兜底）---
let booted = false, tries = 0;
function bootstrap(why) {
    if (booted) return;
    try {
        if (!document.body || !app || !app.graph) { if (tries++ < 60) setTimeout(() => bootstrap("retry"), 500); return; }
        booted = true;
        applyAll(); mountAllBtns();
        setInterval(() => { try { applyAll(); mountAllBtns(); } catch (e) {} }, 1500);
        console.info("%s: 就绪 lang=%s 本包节点=%d (%s)", TAG, currentLang(), ownNodes(app?.graph?._nodes).length, why);
    } catch (e) { console.error(TAG, "启动异常", e); }
}
app.registerExtension({
    name: "collabattn.i18n",
    async setup() { bootstrap("setup"); },
    nodeCreated(node) { try { if (!NODES[String(node?.type||"")]) return; applyLang(node, currentLang()); mountBtn(node); } catch (e) {} },
});
bootstrap("module");
try {
    globalThis.COLLAB_LANG = { get: currentLang, set: setLang, toggle: toggleLang, clear: clearLangOverride, apply: applyAll, nodes: NODES,
        graph: () => app?.graph, where: () => ({ booted, lang: currentLang(), nodes: ownNodes(app?.graph?._nodes).length, buttons: _BTNS.size }) };
} catch (e) {}