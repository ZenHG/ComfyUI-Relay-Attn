# HANDOFF · ComfyUI-CollaborativeAttention（2026-11-29）

## 0. 环境 / 重启
- 仓库: `H:\ComfyUI-CollaborativeAttention`（Junction → `I:\ComfyUI\custom_nodes\ComfyUI-CollaborativeAttention`）
- ComfyUI: `I:\ComfyUI`，python `I:\python\python.exe`，端口 8188
- 重启命令:
  `I:\python\python.exe -s I:\ComfyUI\main.py --listen 127.0.0.1 --port 8188 --reserve-vram 1 --disable-smart-memory --fast`
- 跑 L0: `$env:PYTHONPATH="I:\ComfyUI"; I:\python\python.exe -m unittest discover -s tests -p "test_*.py"`（当前 120 绿, 2 skip）
- 提交 prompt: `I:\python\python.exe run_prompt.py <api.json> <out.json> [--aba <baseline.json>] [--manifest]`
- 质量门: `I:\python\python.exe quality_gate.py <ref> <cand> --track image|audio`
- L2: `I:\python\python.exe tools/l2_eval.py capture|compare ...`
- 剖检: `I:\python\python.exe tools/profile_h3.py <api> --backend sdpa --out ...`

## 1. 关键节点（nodes.py, 零模型名）
- DiTFastAttnPatch（residual-window, profile=, step_backends=）
- ModelAnchorCapture（L2 快照/replay）
- LayerSelectivePrecisionPatch（Step0 分层混合精度）
- SpatiotemporalReblockReusePatch（默认 off/gpu_compact, 不接主线）
- CanonicalBlockSparsePatch（M2A, 失败）
- StaticKVPatch / CollaborativeAttentionStats
- 已删: TriAxisTrajectoryForecastPatch（tri_axis_patcher.py 已删, attention 级跳步无效）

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
### H3 video (corrected Ref2V 8-step)
- SDPA 446.7s / Kitchen 241.8s / Sage 260.6s
- warmup1(官方 Step0 SDPA+Steps1..7 Reblock) 237s / 1.97× / 轨B四维全过（唯一计划验收通过）
- s0kitchen(Step0 Kitchen) 207.6s / 2.04× / 运动1.129 FAIL
- M4A-1(Step0分层) 235.2s / 1.83× / 无净提速(step0=6.8s非41s)
- Reblock reuse cpu_pinned 267s / gpu_compact 262s / 净慢
- M2A 我方 content_reblock=0.148 FAIL; 官方=0.083
- 桶5(dit_other): prefetch 20.9s + Reblock build ~100s(8步) + glue 6s

### MOSS image 30-step/CFG3/1024²
- SDPA 70.4s / strict residual-window 84.5s SSIM1.0
- LazyCache reuse0.2 正确位置(UNETLoader→LazyCache→SLG) = 49.3s / 1.43× / SSIM<0.99 FAIL ← 当前第一级靶子
- LazyCache 错误位置(ModelAttentionBackend后)=71.9s 无效
- EasyCache 0.15/0.25 = 74.3/72.6s 无增益
- Kitchen 67.3s SSIM0.979 / Sage 67.1s SSIM0.9896（略跌破0.99）
- KSampler(DiT) 63.2s/30步=2.1s/步(含CFG3+SLG); VAE 7.7s; TE 0.58s

### H3-Image 6-step/1024²
- SDPA 62.4s / window2048 58.2s SSIM0.997 / 多数稀疏 FAIL（6-step大sigma）

## 5. 当前焦点 / 下一步
- 攻生图 MOSS。第一级靶子 = LazyCache 49.3s/1.43×（SSIM<0.99 待救）。
- 下一步: 在 LazyCache 49.3s 基础上做 LayerSelective 首末3步锁 SDPA + 中间27步 LazyCache/Sage → 救 SSIM≥0.99 → L3 ABA + quality_gate。
- 或攻 I-2 CFG/SLG 分支差分复用（需在 sampler/guider 级跳整 pass, 非 attention 级; tri_axis_patcher 已删因 attention 级无效）。
- 红线: SSIM≥0.99/PSNR≥36/LPIPS≤0.02; 同进程 ABA; 不伪造绿。

## 6. 自审已修正
- 跨进程漂移(红线#5)→同进程+漂移门(l2_eval --live-ref <1e-4)
- AV延迟伪峰→±5帧窗
- EasyCache 414s→真实49-74s(剔排队, 用 history 时间戳)
- LazyCache 位置(必须 SLG 之前)
- run_prompt elapsed 含排队, 真实运行=execution_start→success 时间戳