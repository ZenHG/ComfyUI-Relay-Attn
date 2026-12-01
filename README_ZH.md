# Relay-Attn

[English](README.md) · 中文

<p align="center"><img src="assets/banner.png" width="100%" alt="Relay-Attn"></p>

Relay-Attn 是 ComfyUI 协同加速节点包：轨迹缓存跳过整个去噪步，attention 后端降低剩余步骤的单步成本。核心层零模型名，MOSS 与 H3-Image 只作为验证负载。

| 项目 | 值 |
|---|---|
| 版本 | `1.0.1`（V1.0.1） |
| 仓库 | https://github.com/ZenHG/ComfyUI-Relay-Attn |
| Registry id | `relay-attn` |
| Registry | https://registry.comfy.org/nodes/relay-attn |
| 许可 | MIT，见 `LICENSE` 与 `THIRD-PARTY-NOTICES.md` |
| 宿主 | ComfyUI ≥ 0.45.0 |
| 基础依赖 | 宿主提供 torch / comfy / einops；Kitchen/Sage/FA4/Sparge/Sol 需可选原生包 |

## 快速开始

1. 克隆到 `ComfyUI/custom_nodes/` 并重启：
   ```bash
   git clone https://github.com/ZenHG/ComfyUI-Relay-Attn.git
   ```
2. 从 `examples/` 拖入 UI 工作流，或使用对应 `.api.json`。
3. 按模型选择示例。MOSS 与 H3-Image 使用不同采样器，不能跨模型直接比较绝对耗时。

| 示例 | 用途 |
|---|---|
| `moss_postcfg_strict_lossless` | MOSS 质量优先默认 |
| `moss_postcfg_fast_turbo` | MOSS 感知提速 |
| `moss_ditfastattn_window_sparse` | 稀疏 attention 预览 |
| `h3_image_postcfg` | H3-Image LCM 6-step + Kitchen 速度预览；严格质量门未过 |
| `qwen21_postcfg_strict_lossless` | Qwen 2.1 2K/25-step + PostCFG strict + Kitchen |
| `h3_video_reblock_postcfg/warmup1_postcfg_solprogressive` | H3 Video 8 步主线：BlockSparse sol + SolProgressive + PostCFG + ChunkedQKVReuse（1A+1B） |

模型前置：MOSS 示例需 MOSSImage R4、Qwen3.5 text encoder、Flux2 VAE；H3-Image 示例需 MiniMax H3 Image 模型、CLIP、VAE 与 Kitchen。

## 推荐路线

- **MOSS 生图**：默认 `PostCFGCachePatch(strict_lossless)`；可接受感知漂移时用 `fast_turbo`。
- **H3-Image 严格质量**：暂以 SDPA 为参考；当前没有同时通过严格质量门且有可归因提速的 4K 组合。
- **H3-Image 速度优先**：Kitchen 仅在同 seed A/B 验证后使用。
- **探针**：`preview` 调试、`balanced` 折中、`strict` 最终验收；`h3_video` 是 H3 视频渐进采样专用预设（Kitchen + 自适应窗口 + auto 残差预算）。离线校准由 `calibrate=True` 驱动（不是 quality_mode）。

## 公开节点

| 节点 | 作用 |
|---|---|
| `PostCFGCachePatch` | PREDICT_NOISE 合并后二阶轨迹缓存 |
| `ChunkedQKVReusePatch` | 复用 chunked 稀疏注意力的 QKV cast/LoRA/requant，并跨分辨率播种统计量 |
| `ChunkedQKVReuseStats` | cast 命中 / 跨分辨率命中计数 |
| `DiTFastAttnPatch` | dense/approximate 后端 + 残差窗口调度 |
| `PostCFGCacheStats` | computed/skipped 步数统计 |
| `RelayAttnStats` | exact/approximate/probe/fallback 计数 |
| `ResolutionGatedAttentionPatch` | 按 token 数路由 dense/full-attention |
| `ContextWindowPatch` | 模型无关 1D/2D 重叠窗口 |
| `ContextWindowStats` | context window 覆盖与融合统计 |

两个 patch 正交：缓存跳整步，后端降低剩余步骤成本。

## 后端

- dense/full-attention：`sdpa` / `kitchen` / `sage` / `flash4`。dense 不等于数学无损，Kitchen 和 Sage 仍是量化实现。
- approximate：`window_sparse` / `sparge` / `sol` / `tome`，只用于 preview 或感知验收后。
- 不支持的后端显式回退 SDPA 并计数；无报错不等于后端真跑。

## 质量门

最终图像验收必须同时满足：

```text
SSIM ≥ 0.99
PSNR ≥ 36 dB
LPIPS ≤ 0.02
```

运行时 probe 只是中间误差门，不能替代最终 same-seed 图像 A/B。任何倍率都必须写明参考基线：相对量化后端 PASS 不等于相对 SDPA PASS。

## V1.0.1 边界

- MOSS 1024²：`strict_lossless` 1.23×，3 seed 三线全过；`fast_turbo` 1.51×，快于原生 LazyCache。
- H3-Image 4K：Kitchen 1.11×、FA4 0.83×；Kitchen+PostCFG 1.55×，Sol/Sparge+PostCFG 1.46–1.50× / 1.39–1.44×，但严格质量均 FAIL。
- Qwen 2.1：4-step LoRA 配方下 Kitchen 相对 SDPA 1.50×，我们的节点增量很小；25-step/无 LoRA 下 PostCFG strict + Kitchen 相对 SDPA 在 2K 达 2.41×、4K 达 3.05×，**相对 Kitchen 过严格门，相对 SDPA 不过门**（Kitchen 本身改像素）。fast 档仅 preview。
- ProgressiveLift、M2A/Reblock/Anchor/StaticKV 等研究节点为 `DEV_ONLY + EXPERIMENTAL`。
- `ChunkedQKVReusePatch` **自 2026-12-01 起不再属于研究节点**：它在单次 block 调用内复用 ComfyUI 自己的 chunked `qkv_proj` cast 结果，不改权重、不改 ComfyUI 源码、额外常驻显存 0 MB。凡是「走 ComfyUI 原生 `BlockSparseAttention` chunked producer + 动态显存 + 带 LoRA」的长序列视频模型都能吃到。
- H3-Image seed sweep 复用同一 conditioning 分支，避免重复 VL 编码；`--cache-none` 只用于基准。

### 加速倍率

| 负载 | 配置 | 提速 | 严格门 |
|---|---|---:|---|
| MOSS 1024² / 30-step | PostCFG `strict_lossless` | 1.23× | PASS |
| MOSS 1024² / 30-step | PostCFG `fast_turbo` | 1.51× | FAIL |
| H3-Image 4K / 6-step | Kitchen | 1.11× | FAIL |
| H3-Image 4K / 6-step | Sol + PostCFG | 1.46–1.50× | FAIL |
| H3-Image 4K / 6-step | Sparge + PostCFG | 1.39–1.44× | FAIL |
| H3-Image 4K / 6-step | Kitchen + PostCFG | 1.55× | FAIL |
| Qwen 2.1 2K / 25-step | PostCFG strict + Kitchen | 2.41× vs SDPA | 相对 Kitchen PASS / 相对 SDPA FAIL |
| H3 Video 1504×832 / 8-step | ChunkedQKVReusePatch（1A+1B），稳态 | 1.20×（115.0 → 95.4s） | 同种子 SSIM 0.93–0.97，落在基线噪声地板内 |
| Qwen 2.1 4K / 25-step | PostCFG strict + Kitchen | 3.05× vs SDPA | 相对 Kitchen PASS / 相对 SDPA FAIL |

详细参数、校准说明和负结果保存在本地开发文档，不随节点包分发。
## 致谢
`lib/progressive_lift_sampler.py` 与 `core/progressive_lift.py` 的渐进分辨率采样核心改编自以下一手工作（见 `LICENSES/`）：
- **Fresco**（CVPR 2026，MIT）— 渐进分辨率采样骨架、统一噪声场。`LICENSES/Fresco.txt`
- **DeCo**（CVPR 2026 Highlight，Apache-2.0）— 频率解耦 lift。`LICENSES/DeCo.txt`
- **DemoFusion**（CVPR 2024，MIT）— 渐进上采样 / artifact 感知混合概念。
- **SDXL Hires fix**（Stability AI，MIT）— VAE 像素锚点往返校正。
