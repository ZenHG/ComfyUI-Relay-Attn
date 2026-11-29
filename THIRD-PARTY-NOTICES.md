# THIRD-PARTY NOTICES

本包直接/间接依赖以下开源项目，版权归各自作者。

## 直接算法来源
- **DiTFastAttn**（`thu-nics/DiTFastAttn`）— `DiTFastAttnPatch` 的残差窗口调度（full → residual-window → output-share）数学与状态机来自该项目。MIT License；完整版权与许可文本见 `LICENSES/DiTFastAttn.txt`。
- **ComfyUI**（`comfyanonymous/ComfyUI`）— 宿主；`WrappersMP` / `CFGGuider` / `ModelPatcher` / VAEDecode 等由宿主提供。GPL-3.0.
- **einops** — `lib/backends.py` 的 tensor reshape 辅助；通常由 ComfyUI 宿主提供，MIT License。
- **PyTorch**（`pytorch/pytorch`）— torch 由宿主按 CUDA 版本提供。BSD-3-Clause.

## 间接（经宿主/适配器调用，不重分发）
- SageAttention / Kitchen Attention / FlashAttention / xformers / ToMe / SpargeAttn / Sol-Attn — 由各 backend 适配器在宿主环境调用，本包不打包其代码。
- ComfyUI-Spark-H3 — 仅 dev-only M2A/Reblock 研究节点需要；通过宿主路径或 `H3_SPARK_CUSTOM_NODE_DIR` 调用，本包不打包其代码。

## 说明
本包核心（core/）零模型名、不内嵌任何第三方模型权重；所有模型/权重由用户自备。
