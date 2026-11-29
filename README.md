# Relay-Attn

<p align="center"><img src="assets/banner.png" width="100%" alt="Relay-Attn"></p>

Relay-Attn 是 ComfyUI 协同加速节点包：轨迹缓存减少计算步数，attention 后端降低剩余步骤的单步成本。核心层零模型名，MOSS/H3 只作为验证负载。

| 项目 | 值 |
|---|---|
| 版本 | `1.0.0`（V1.0） |
| 仓库 | https://github.com/ZenHG/ComfyUI-Relay-Attn |
| Registry id | `relay-attn` |
| 许可 | MIT，见 `LICENSE` / `THIRD-PARTY-NOTICES.md` |
| 宿主 | ComfyUI ≥ 0.45.0 |
| 基础依赖 | 宿主提供 torch / comfy / einops；Kitchen/Sage/FA4/Sparge/Sol 需可选原生包 |

## 快速开始

1. 在 `ComfyUI/custom_nodes/` 执行：
   ```bash
   git clone https://github.com/ZenHG/ComfyUI-Relay-Attn.git
   ```
   重启 ComfyUI。
2. 从 `examples/` 拖入 UI 工作流，或使用对应 `.api.json`。
3. 按模型选择示例；MOSS 与 H3-Image 的采样器不同，不能跨模型直接比较绝对耗时。

| 示例 | 用途 |
|---|---|
| `moss_postcfg_strict_lossless` | MOSS 生图无损默认 |
| `moss_postcfg_fast_turbo` | MOSS 感知提速 |
| `moss_ditfastattn_window_sparse` | attention 级稀疏小样 |
| `h3_image_postcfg` | H3-Image LCM 6-step + Kitchen 速度预览（严格质量未过） |

模型前置：MOSS 需 MOSSImage R4、Qwen3.5 text encoder、Flux2 VAE；H3-Image 需 MiniMax H3 Image 模型/CLIP/VAE 与 Kitchen。

## 推荐路线

- **MOSS 生图**：`PostCFGCachePatch(strict_lossless)` 为默认；需要速度用 `fast_turbo`，不承诺像素对齐。
- **H3-Image 严格质量**：暂以 SDPA 为参考；当前 4K 没有同时通过严格质量门且有可归因提速的组合。
- **H3-Image 速度优先**：可用 Kitchen，但必须先做同 seed A/B。
- **探针**：调试用 `preview`，折中用 `balanced`，最终验收用 `strict`；重复生成优先离线 `calibrated` 计划。

## 节点

| 节点 | 作用 |
|---|---|
| `PostCFGCachePatch` | PREDICT_NOISE 合并后二阶轨迹缓存与跳步 |
| `DiTFastAttnPatch` | dense/approximate backend + 残差窗口调度 |
| `PostCFGCacheStats` | 读取缓存 computed/skipped |
| `RelayAttnStats` | 读取 exact/approximate/probe/fallback 计数 |
| `ResolutionGatedAttentionPatch` | 按 token 数切换 dense/full-attention 后端 |
| `ContextWindowPatch` | 模型无关 1D/2D 重叠窗口 |
| `ContextWindowStats` | 读取 context window 覆盖与融合统计 |

两个 patch 正交：缓存跳整步，后端降低剩余步骤成本。

## 后端选择

- dense/full-attention：`sdpa` / `kitchen` / `sage` / `flash4`。dense 不等于数学无损，Kitchen/Sage 仍是量化实现。
- approximate：`window_sparse` / `sparge` / `sol` / `tome`，只用于 preview 或感知验收后。
- 不支持的后端显式回退 SDPA 并计数；无报错不等于后端真跑。

## 质量门

最终图像验收固定为三条同时满足：

```text
SSIM ≥ 0.99
PSNR ≥ 36 dB
LPIPS ≤ 0.02
```

运行时 probe 只是中间误差门，不能替代最终 same-seed 图像 A/B。

## V1.0 边界

- MOSS 1024²：`strict_lossless` 1.23×，3 seed 严格三线全过；`fast_turbo` 1.51×，快于原生 LazyCache。
- H3-Image 4K：Kitchen 1.11×、FA4 0.83×；Kitchen+PostCFG 1.55×、Sol/Sparge+PostCFG 1.46–1.50× / 1.39–1.44×，但严格质量均 FAIL。
- ProgressiveLift、M2A/Reblock/Anchor/StaticKV 等研究节点为 `DEV_ONLY + EXPERIMENTAL`，普通菜单不显示。
- H3-Image seed sweep 复用同一 conditioning 分支，避免重复 VL 编码；`--cache-none` 只用于基准。

详细参数、校准方法和完整负结果保存在本地开发文档，不随节点包分发。
