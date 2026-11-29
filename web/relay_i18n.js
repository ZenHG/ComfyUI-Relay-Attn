// SPDX-License-Identifier: MIT
// ComfyUI-Relay-Attn · 中英切换纯逻辑层（结构学 MOSS Storyboard）。
// 只处理本包节点：外来节点（官方/别人的）一个字节都不动。

export const LANG_KEY = "relay_attn_lang";
export const LANG_EVENT = "relay-attn:lang-changed";

export const NODES = {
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
    RelayAttnStats: { zh: "📊 Relay-Attn 统计", en: "📊 Relay-Attn Stats", legacy: "RelayAttnStats" },
    ContextWindowPatch: { zh: "🪟 Relay-Attn 上下文窗口", en: "🪟 Relay-Attn Context Windows", legacy: "ContextWindowPatch" },
    ContextWindowStats: { zh: "📊 Relay-Attn 上下文窗口统计", en: "📊 Relay-Attn Context Stats", legacy: "ContextWindowStats" },
    LayerSelectivePrecisionStats: { zh: "📊 Relay-Attn 分层精度统计", en: "📊 Relay-Attn Layer Precision Stats", legacy: "LayerSelectivePrecisionStats" },
    SpatiotemporalReblockReuseStats: { zh: "📊 Relay-Attn 时空复用统计", en: "📊 Relay-Attn Reblock Reuse Stats", legacy: "SpatiotemporalReblockReuseStats" },
    CanonicalBlockSparseStats: { zh: "📊 Relay-Attn 块稀疏统计", en: "📊 Relay-Attn Block Sparse Stats", legacy: "CanonicalBlockSparseStats" },
    StaticKVStats: { zh: "📊 Relay-Attn 静态KV统计", en: "📊 Relay-Attn Static KV Stats", legacy: "StaticKVStats" },
};

// widget 名：中文取 LABELS，英文取 LABELS_EN；只对本包节点生效。
export const LABELS = {
    model: "模型", clip: "文本编码器", vae: "VAE", positive: "正向", negative: "负向",
    width: "宽", height: "高", steps: "步数", cfg: "CFG", sampler_name: "采样器", scheduler: "调度器",
    denoise: "去噪", seed: "种子", noise_seed: "噪声种子", preset: "预设", reuse_threshold: "重用阈值",
    start_percent: "起始%", end_percent: "结束%", warmup_steps: "预热步", tail_exact_steps: "末全量步",
    max_consecutive_skips: "最大连跳", predict_space: "预测空间", order: "阶数", gamma: "收缩系数",
    max_rel_delta: "限幅", exact_backend: "全量注意力后端", approximate_backend: "近似后端", window_size: "窗口",
    topk: "TopK", token_ratio: "Token比", extra_tokens: "额外Token", tau: "Tau", min_tokens: "最小Token",
    quality_mode: "质量档", transition_step: "转段步", lowres_scale: "低分比", align_multiple: "对齐倍数",
    rho: "混合比", tile_size: "分块", overlap: "重叠", strength: "强度", placement: "位置",
    frequency_decoupled: "频域解耦", hf_preserve_ratio: "高频保留", s_noise: "起始噪声", s_noise_end: "终止噪声",
    calibration_threshold: "校准阈值", cache_budget_mb: "缓存预算MB", probe_count: "探针数",
    approx_start: "近似起始", approx_end: "近似结束", exact_layers: "全量注意力层", quality_threshold: "质量阈值",
    strict: "严格模式", plan_json: "计划JSON", calibrate: "校准", calibration_output: "校准输出",
    calibration_metric: "校准指标", calibration_candidates: "校准候选", calibration_blocks: "校准块",
    calibration_steps: "校准步", cache_mode: "缓存模式", profile: "剖检", profile_output: "剖检输出",
    step_backends: "分步后端", reset: "重置", after_sampling: "采样后", capture_dir: "捕获目录",
    replay_dir: "回放目录", adapter: "适配器", mode: "模式", exact_first_steps: "首全量步",
    exact_last_steps: "末全量步", topk_ratio: "TopK比例", step_topk_overrides: "分步TopK覆盖",
    reweight: "重加权", tail_granularity: "尾部粒度", anchor_dtype: "锚点精度", layout_mode: "布局模式",
    reblock_layout: "重排布局", reblock_reuse_layers: "复用层", reblock_reuse_start_layer: "复用起始层",
    producer_chunk: "生产块", fast_backend: "快速后端", target_steps: "目标步", probe_mode: "探针模式",
    reuse_layers: "复用层", reuse_start_layer: "复用起始层", cross_step_mode: "跨步模式",
    reuse_steps: "复用步", always_refresh_steps: "总是刷新步", coherence_drop_tol: "一致性下降容限",
    storage_mode: "存储模式", noise: "噪声", guider: "引导器", sampler: "采样器", sigmas: "Sigma表",
    latent_image: "潜图", w_min: "最小权重", w_max: "最大权重", lowres_backend: "低分后端",
    highres_backend: "高分后端", highres_min_tokens: "高分最小Token", noise_clip_std: "噪声裁剪",
};
export const LABELS_EN = {
    model: "model", clip: "CLIP", vae: "VAE", positive: "positive", negative: "negative",
    width: "width", height: "height", steps: "steps", cfg: "CFG", sampler_name: "sampler", scheduler: "scheduler",
    denoise: "denoise", seed: "seed", noise_seed: "noise_seed", preset: "preset", reuse_threshold: "reuse_threshold",
    start_percent: "start_percent", end_percent: "end_percent", warmup_steps: "warmup_steps", tail_exact_steps: "tail_exact_steps",
    max_consecutive_skips: "max_consecutive_skips", predict_space: "predict_space", order: "order", gamma: "gamma",
    max_rel_delta: "max_rel_delta", exact_backend: "full-attention backend", approximate_backend: "approximate_backend", window_size: "window_size",
    topk: "topk", token_ratio: "token_ratio", extra_tokens: "extra_tokens", tau: "tau", min_tokens: "min_tokens",
    quality_mode: "quality_mode", transition_step: "transition_step", lowres_scale: "lowres_scale", align_multiple: "align_multiple",
    rho: "rho", tile_size: "tile_size", overlap: "overlap", strength: "strength", placement: "placement",
    frequency_decoupled: "frequency_decoupled", hf_preserve_ratio: "hf_preserve_ratio", s_noise: "s_noise", s_noise_end: "s_noise_end",
    calibration_threshold: "calibration_threshold", cache_budget_mb: "cache_budget_mb", probe_count: "probe_count",
    approx_start: "approx_start", approx_end: "approx_end", exact_layers: "full-attention layers", quality_threshold: "quality_threshold",
    strict: "strict", plan_json: "plan_json", calibrate: "calibrate", calibration_output: "calibration_output",
    calibration_metric: "calibration_metric", calibration_candidates: "calibration_candidates", calibration_blocks: "calibration_blocks",
    calibration_steps: "calibration_steps", cache_mode: "cache_mode", profile: "profile", profile_output: "profile_output",
    step_backends: "step_backends", reset: "reset", after_sampling: "after_sampling", capture_dir: "capture_dir",
    replay_dir: "replay_dir", adapter: "adapter", mode: "mode", exact_first_steps: "exact_first_steps",
    exact_last_steps: "exact_last_steps", topk_ratio: "topk_ratio", step_topk_overrides: "step_topk_overrides",
    reweight: "reweight", tail_granularity: "tail_granularity", anchor_dtype: "anchor_dtype", layout_mode: "layout_mode",
    reblock_layout: "reblock_layout", reblock_reuse_layers: "reblock_reuse_layers", reblock_reuse_start_layer: "reblock_reuse_start_layer",
    producer_chunk: "producer_chunk", fast_backend: "fast_backend", target_steps: "target_steps", probe_mode: "probe_mode",
    reuse_layers: "reuse_layers", reuse_start_layer: "reuse_start_layer", cross_step_mode: "cross_step_mode",
    reuse_steps: "reuse_steps", always_refresh_steps: "always_refresh_steps", coherence_drop_tol: "coherence_drop_tol",
    storage_mode: "storage_mode", noise: "noise", guider: "guider", sampler: "sampler", sigmas: "sigmas",
    latent_image: "latent_image", w_min: "w_min", w_max: "w_max", lowres_backend: "lowres_backend",
    highres_backend: "highres_backend", highres_min_tokens: "highres_min_tokens", noise_clip_std: "noise_clip_std",
};

export function normLang(v) {
    const s = String(v == null ? "" : v).trim().toLowerCase();
    return (s === "zh" || s.startsWith("zh-") || s.startsWith("zh_")) ? "zh" : "en";
}
export function defaultLang(readHostLang) {
    try { const raw = typeof readHostLang === "function" ? readHostLang() : ""; if (raw) return normLang(raw); } catch (e) {}
    try { if (globalThis.navigator && navigator.language) return normLang(navigator.language); } catch (e) {}
    return "en";
}
export function ownNodes(nodes) { return (nodes || []).filter(n => NODES[String(n?.type || "")]); }
export function swapTitle(title, type, lang) { const L = NODES[type]; return L ? (lang === "zh" ? L.zh : L.en) : title; }

export function applyLang(node, lang) {
    const out = { title: false, labels: 0, tips: 0, placeholders: 0 };
    if (!node || !NODES[String(node.type || "")]) return out;
    const L = normLang(lang);
    try { const t = swapTitle(node.title, node.type, L); if (t !== node.title) { node.title = t; out.title = true; } } catch (e) {}
    for (const w of (node.widgets || [])) {
        const name = w && w.name; if (!name) continue;
        const zh = LABELS[name];
        const want = L === "zh" ? (zh || name) : (LABELS_EN[name] || name);
        if (w.label !== want) { w.label = want; w.__relayWant = want; out.labels += 1; }
    }
    return out;
}
