# ComfyUI-CollaborativeAttention

通用 ComfyUI 协同 attention 加速器（零模型名内核）。英文说明见 [README.md](README.md)。

## 主线
- **DiTFastAttnPatch**：残差窗口 attention 调度（full → residual-window → output-share，首末步 full）。
- **PostCFGCachePatch**：PREDICT_NOISE 合并后二阶轨迹缓存（strict_lossless / fast_turbo 预设）。
- **LayerSelectivePrecisionPatch**：Step0 分层混合精度。
- 实验性：`SamplerLCMProgressiveLift`（单趟 LCM 渐进升采样，H3-Image/MOSS 均证伪，默认不启用）。

## 质量红线
SSIM ≥ 0.99 / PSNR ≥ 36 dB / LPIPS ≤ 0.02，三条同时满足；同进程 ABA；不伪造绿。

## 开发
见 [CONTRIBUTING.md](CONTRIBUTING.md)。改 agent 读 [AGENTS.md](AGENTS.md)。
