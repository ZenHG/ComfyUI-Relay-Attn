# ComfyUI-CollaborativeAttention

通用 ComfyUI 协同加速器（零模型名内核）。完整说明见 [README.md](README.md)。

## 快速开始
1. 克隆到 `ComfyUI/custom_nodes/`，重启 ComfyUI。SDPA/ToMe 只需宿主提供 torch/comfy/einops；Kitchen/Sage/FA4/Sparge/Sol 需要可选原生包。
2. 加载 `examples/` 中的 UI 工作流；示例提示词留空，自行填写。MOSS 示例需 MOSSImage R4/Qwen3.5/Flux2 VAE；H3-Image 示例需 MiniMax H3 Image 模型/CLIP/VAE 与 Kitchen。
3. 生图优先 `PostCFGCachePatch(strict_lossless)`；需要速度用 `fast_turbo`（不承诺像素对齐）。MOSS 是 Euler 30-step/CFG3+SLG，H3-Image 是 LCM 6-step/CFG1，不能跨模型直接比较绝对耗时。

## 两条主线
- `PostCFGCachePatch`：PREDICT_NOISE 合并后二阶轨迹缓存，减少整步计算。
- `DiTFastAttnPatch`：attention 级残差窗口 + 稀疏/token 后端，降低每个计算步成本。

两者正交：缓存减少步数，后端降低单步成本。

## 后端选择
- dense/full attention：`sdpa` / `kitchen` / `sage` / `flash4`。
- approximate：`window_sparse` / `sparge` / `sol` / `tome`。
- `sage3`、`flash`、`xformers` 本机未注册，默认不暴露；不可用后端必须显式回退 SDPA。

## 质量与实测
- 严格门：SSIM ≥ 0.99 / PSNR ≥ 36 dB / LPIPS ≤ 0.02，三条同时满足。
- MOSS 1024²：strict_lossless 1.23× 且三线全过；fast_turbo 1.51×，快于原生 LazyCache。
- MOSS 2048²：全加速 357.8→188.6s（1.90×），SSIM 0.979，未过严格三线。
- H3-Image 4K warmed/bookend：Kitchen 1.11×、FA4 0.83×，两者单独都未过严格门；Kitchen+PostCFG 1.55× 但 SSIM 0.833，FA4+PostCFG 0.93× 且 SSIM 0.832。
- H3-Image 4K 的 Sol/Sparge + 激进 PostCFG 干净复测达 1.46–1.50× / 1.39–1.44×，但 SSIM 仅 0.809/0.778；PostCFG 单独也未过严格门，只作 preview，不作质量推荐。
- 完整后端约束、适用场景和负结果见 [README.md](README.md)；本地开发账本另存 `VALIDATION.md`（不随用户包分发）。
