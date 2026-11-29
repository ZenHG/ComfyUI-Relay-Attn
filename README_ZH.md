# Relay-Attn

[English](README.md) · 中文

ComfyUI 协同加速节点包：`PostCFGCachePatch` 减少计算步数，`DiTFastAttnPatch` 降低剩余步骤的单步成本。

- 版本：`1.0.0`（V1.0）
- 仓库：https://github.com/ZenHG/ComfyUI-Relay-Attn
- Registry id：`relay-attn`
- Registry：https://registry.comfy.org/nodes/relay-attn
- 许可：MIT

## 快速开始

1. 克隆到 `ComfyUI/custom_nodes/` 并重启：
   ```bash
   git clone https://github.com/ZenHG/ComfyUI-Relay-Attn.git
   ```
2. 加载 `examples/` 中的 UI 或 API 工作流。
3. MOSS 用 Euler 30-step/CFG3+SLG；H3-Image 用 LCM 6-step/CFG1，不能跨模型直接比较耗时。

## 推荐

- MOSS：默认 `strict_lossless`；速度档 `fast_turbo`。
- H3-Image 严格质量：暂以 SDPA 为参考；速度优先可用 Kitchen，但必须同 seed A/B。
- 探针：`preview` 调试、`balanced` 折中、`strict` 验收、`calibrated` 免运行时探针。

## 后端与质量

- dense/full-attention：`sdpa` / `kitchen` / `sage` / `flash4`。
- approximate：`window_sparse` / `sparge` / `sol` / `tome`。
- 最终质量门：SSIM ≥ 0.99、PSNR ≥ 36 dB、LPIPS ≤ 0.02，三条同时满足。

## V1.0 边界

- MOSS 1024²：`strict_lossless` 1.23× 且三线全过；`fast_turbo` 1.51×。
- H3-Image 4K：Kitchen 1.11×、FA4 0.83×；叠加 PostCFG 虽更快，但严格质量均 FAIL。
- Qwen-Image 2.1 PE 2K：`strict_lossless` 1.32×，但 SSIM 0.980 / LPIPS 0.026，严格门 FAIL；`fast_turbo` 1.44×，质量损失更大。
- 研究节点均为 `DEV_ONLY + EXPERIMENTAL`。

完整说明见 [README.md](README.md)；详细参数与负结果在本地开发文档，不随节点包分发。
