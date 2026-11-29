# CHANGES

## 0.1.0（未发布）
- 轨迹级 `PostCFGCachePatch`（PREDICT_NOISE 合并后二阶阻尼牛顿缓存 + 锚点门控）：`strict_lossless`（跨 seed 无损）/ `balanced_odd` / `fast_turbo`（感知提速）三档。
- 注意力级 `DiTFastAttnPatch`（残差窗口调度）+ `LayerSelectivePrecisionPatch` + `ModelAnchorCapture`。
- 实验性 `SamplerLCMProgressiveLift`（单趟 LCM 渐进升采样，默认不启用；H3-Image/MOSS 均证伪）。
- 质量门 `quality_gate.py`（SSIM/PSNR/LPIPS）+ `run_prompt.py`（同进程 ABA）+ `tools/profile_h3.py` / `tools/l2_eval.py`。
- OSS 卫生：LICENSE / .comfyignore / requirements / AGENTS / CONTRIBUTING / examples（UI+api）。
- 负结果全账见 `VALIDATION.md`。
