# HANDOFF · ComfyUI-CollaborativeAttention（2026-11-29）

## 0. 环境 / 重启
- 仓库: `H:\ComfyUI-CollaborativeAttention`（Junction → `I:\ComfyUI\custom_nodes\ComfyUI-CollaborativeAttention`）
- ComfyUI: `I:\ComfyUI`，python `I:\python\python.exe`，端口 8188
- 重启命令:
  `I:\python\python.exe -s I:\ComfyUI\main.py --listen 127.0.0.1 --port 8188 --reserve-vram 1 --disable-smart-memory --fast`
- 跑 L0: `$env:PYTHONPATH="I:\ComfyUI"; I:\python\python.exe -m unittest discover -s tests -p "test_*.py"`（当前 120 绿, 2 skip）
- 提交 prompt: `I:\python\python.exe tools/run_prompt.py <api.json> <out.json> [--aba <baseline.json>] [--manifest]`
- 质量门: `I:\python\python.exe tools/quality_gate.py <ref> <cand> --track image|audio`
- L2: `I:\python\python.exe tools/l2_eval.py capture|compare ...`
- 剖检: `I:\python\python.exe tools/profile_h3.py <api> --backend sdpa --out ...`

## 1. 关键节点（nodes.py, 零模型名）
- PostCFGCachePatch（PREDICT_NOISE 合并后 2nd-order 缓存，预设 strict_lossless/balanced_odd/fast_turbo）+ PostCFGCacheStats
- DiTFastAttnPatch（residual-window, profile=, step_backends=）
- ModelAnchorCapture（L2 快照/replay）
- LayerSelectivePrecisionPatch（Step0 分层混合精度）
- SpatiotemporalReblockReusePatch（默认 off/gpu_compact, 不接主线）
- CanonicalBlockSparsePatch（M2A, 失败）
- StaticKVPatch / CollaborativeAttentionStats
- 已删: HiCacheBranchPatch（CALC_COND_BATCH 预合并 CFG3 放大→SSIM0.50）、TriAxisTrajectoryForecastPatch（attention 级跳步无效）

## 2. 关键文件
- `tools/profile_h3.py` `tools/l2_eval.py` `run_prompt.py` `quality_gate.py`
- `core/contracts.py contracts.py block_sparse_policy.py layer_precision.py reblock_schedule.py`
- `adapters/h3_layout.py h3_block_sparse.py h3_reblock_reuse.py`
- `profiler.py anchors.py layer_precision_patcher.py`
- 计划: `docs/RD_PLAN.md`（v2.2.1）, `VALIDATION.md`

## 3. 工作流 / API
- UI 工作流: `I:\ComfyUI\user\default\workflows\All-WF-As-Shown-In-The-Video.json`（LazyCache 节点209: reuse0.2/start0.15/end0.95, 位置=UNETLoader→LazyCache→SLG）
- H3 video api: `I:\tmp\nosession-20261125\h3_video_co_ref2v_lora8_exact_rerun_{baseline,kitchen}.api.json`
- MOSS api: `I:\tmp\nosession-20261125\moss_ditfastattn_baseline.api.json`（SDPA）, `moss_ditfastattn_window_sparse.api.json`（strict）
- 我生成的: `runs/moss_lazycache2_0.2.api.json`（正确位置）, `runs/h3_m2a_official_warmup1.api.json`, `runs/h3_m2a_m4a1_top10.api.json`

## 4. 实测账本
### MOSS image 30-step/CFG3/1024²（node101 真 VAEDecode 输出，同进程 ABA，ref=SDPA）
- SDPA baseline 70.4s / SSIM1.0
- **PostCFGCache strict_lossless 57.9s / 1.23× / SSIM 0.9953 / PSNR 42.8 / LPIPS 0.0029（3 seed 全过三线，seed 无关）← 无损交付档**
- PostCFGCache balanced_odd 51.8s / 1.37× / SSIM 0.9807（seed 敏感，奇相位过拟合 seed42）
- PostCFGCache fast_turbo 47.6s / 1.51× / SSIM 0.9786（seed 敏感；双杀 LazyCache 49.3s/0.907）
- LazyCache reuse0.2 正确位置 49.3s / SSIM 0.907 / LPIPS 0.132（靶子，已被 fast_turbo 双杀）
- 跨模型 Qwen-Image 2.1 8-step：PREDICT_NOISE 钩子零模型名通用（skip1/8，无报错）
- 已删：HiCacheBranch（CALC_COND_BATCH 预合并 CFG3 放大 3×→SSIM0.50）、tri_axis（attention 级跳步无效）
- KSampler(DiT) 63.2s/30步=2.1s/步(含CFG3+SLG); VAE 7.7s; TE 0.58s

### H3 video (corrected Ref2V 8-step)
- SDPA 446.7s / warmup1(官方) 237s / 1.97× / 轨B四维全过（唯一计划验收通过）
- M2A 我方 0.148 FAIL; 官方 0.083; M4A-1 无净提速; Reblock reuse 净慢

### H3-Image 6-step/1024²
- SDPA 62.4s / window2048 58.2s SSIM0.997 / 多数稀疏 FAIL（6-step大sigma）

## 5. 当前焦点 / 下一步
- MOSS 生图已封板：PostCFGCache strict_lossless（0.995 无损/1.23×）+ fast_turbo（1.51× 双杀 LazyCache）。v1.1 发布收口完成（泛化 3 seed + Qwen 跨模型冒烟 + README/VALIDATION）。
- 下一步可选：攻 25-30s（2.3-2.8×）需切正交空间/Token 轴（降分辨率升采样 / 静态 Token MLP 跳过），评测尺改感知保真（LPIPS/DINOv2+盲测）。
- 红线: SSIM≥0.99/PSNR≥36/LPIPS≤0.02; 同进程 ABA; 不伪造绿; 真实运行=execution_start→success 时间戳; 质量比较用 node101 真输出（非 node21 FilmV2 颗粒）。

## 6. 自审已修正
- 跨进程漂移(红线#5)→同进程+漂移门(l2_eval --live-ref <1e-4)
- AV延迟伪峰→±5帧窗
- EasyCache 414s→真实49-74s(剔排队, 用 history 时间戳)
- LazyCache 位置(必须 SLG 之前)
- run_prompt elapsed 含排队, 真实运行=execution_start→success 时间戳