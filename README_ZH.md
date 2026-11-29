# ComfyUI-CollaborativeAttention

通用 ComfyUI 协同加速器（零模型名内核）。English: [README.md](README.md)。

## 快速开始
1. 克隆到 `ComfyUI/custom_nodes/`，重启 ComfyUI。Base SDPA/ToMe 无额外 pip 依赖；Kitchen/Sage/FA4/Sparge/Sol 需要可选原生包。
2. 加载 `examples/` 中的 UI 工作流；示例提示词留空，自行填写。
3. 生图优先 `PostCFGCachePatch(strict_lossless)`；需要速度用 `fast_turbo`（不承诺像素对齐）。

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
- H3-Image 4K：Kitchen 1.30×；FA4 近无损但在 H3 视频实测慢于 Kitchen。
- H3-Image 4K 的 Sol/Sparge + 激进 PostCFG 虽达 1.69×/1.72×，但 SSIM 仅 0.806/0.775；PostCFG 单独也未过严格门，只作 preview，不作质量推荐。
- 完整后端约束、适用场景和负结果已在英文 README 的后端矩阵中说明；本地开发账本另存 `docs/VALIDATION.md`（不随用户包分发）。
