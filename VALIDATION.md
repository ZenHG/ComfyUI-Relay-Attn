# Validation record

日期：2026-11-25。所有数字来自本机 ComfyUI API A/B 或 CUDA 微基准。

## 代码门

- `python -m unittest discover -s tests -v`：**46/46 通过**。
- `python -m ruff check .`：**All checks passed**。
- 宿主 `/object_info/DiTFastAttnPatch`：已注册；旧 `CollaborativeAttentionPatch` 实验节点已移除。

## Kernel 微基准（RTX 5070 / SM120）

| seq | backend | median ms | vs exact SDPA |
|---:|---|---:|---:|
| 4096 | exact SDPA | 3.496 | 1.00× |
| 4096 | SpargeAttn | 2.313 | 1.51× |
| 4096 | SpargeAttn + probe | 2.486 | 1.41× |
| 4096 | window-SDPA | 4.009 | 0.87× |
| 8192 | exact SDPA | 14.188 | 1.00× |
| 8192 | SpargeAttn | 3.622 | 3.92× |
| 8192 | SpargeAttn + probe | 4.297 | 3.30× |
| 8192 | window-SDPA | 17.242 | 0.82× |
| 8192 | window-sparse Sage | 2.192 | 6.47× |
| 8192 | Sol-Attn | 3.333 | 4.26× |
| 4096 | ToMe ratio 0.3 | 3.708 | 1.03× |
| 4096 | ToMe ratio 0.5 | 3.090 | 1.16× |
| 4096 | window-sparse window 2048 | 1.926 | 1.84× |

结论：dense window-SDPA 淘汰；window-sparse/Sparge/Sol 有 kernel 速度，但端到端质量由 A/B 决定；ToMe 在 4k token 下 matching 开销过大。

## MOSSImage 官方 30-step / CFG 3 / 1024²

Baseline：SDPA，112.516s。

| 配置 | elapsed | SSIM | PSNR | LPIPS | 严格质量门 |
|---|---:|---:|---:|---:|---|
| window-sparse 128，旧版 strict | 94.422s | 0.99227 | 39.26dB | 0.00628 | PASS |
| window-sparse 128，清理后 strict | 104.500s | 1.00000 | inf | 0.00000 | PASS |
| custom probe4 / threshold0.05 | 86.140s | 0.98191 | 34.58dB | 0.01559 | FAIL |
| balanced probe4 / threshold0.10 | 88.141s | 0.97776 | 32.08dB | 0.02582 | FAIL |
| ToMe ratio0.5，strict | 106.219s | 0.99791 | 52.20dB | 0.00057 | PASS，但无端到端提速 |

清理后 strict 统计：

`total=2610 exact=1462 approximate=1148 probe=19040 fallback=1232 kernel_error=0 approx_calls=3697 residual_cache=1317 residual_window=1148 quality_pass=1148 quality_fallback=1232`

## H3 Image 官方 6-step / 1024²

Baseline：SDPA，62.390s。

| 配置 | elapsed | SSIM | PSNR | LPIPS | 严格质量门 |
|---|---:|---:|---:|---:|---|
| window-sparse 2048，strict | 58.172s | 0.99677 | 46.46dB | 0.00218 | PASS，但 200 次仅 1 次放行，无有意义提速 |
| Sol 10% + extra256，strict | 65.313s | 未单独放行 | - | - | 200 次全部回退 |
| Sol threshold0.35 + 残差刷新 | 58.891s | 0.73769 | 14.41dB | 0.36819 | FAIL |
| preview window-sparse 128 | 57.281s | 0.60091 | 15.09dB | 0.51649 | FAIL，只能小样 |
| LazyCache threshold0.01 | 51.281s | 0.87791 | 19.88dB | 0.13316 | FAIL |
| H3 spatial tile 768 / overlap25% | 77.516s | 0.55764 | 11.98dB | 0.55866 | FAIL，且更慢 |

H3 结论：统一 runtime residual 配置无法兼顾速度和质量；strict 自动回退 exact 是正确行为。官方离线校准 tracer 已打开新的可行路径。

### 官方离线校准 tracer

- step 0 tracer：66.610s，生成 50-block 全 full 计划，验证 forward 钩子。
- step 1 tracer（block 0）：67.188s，整段输出 loss 将 block0/step1 选为 `output_share`，其余 full。
- tracer 计划正式 strict A/B：**52.641s vs 62.390s**，**SSIM 0.999831 / PSNR 65.70dB / LPIPS 0.0000327，PASS**。
- 首轮全量计划出现 250 个 output-share，定位为 raw forward 覆盖当前步 cache 导致候选 loss 恒 0；该计划已作废。
- 已修复为 trial 使用上一步 cache、校准后更新当前步 cache，并加回归测试。
- 修正后全量 output-share 计划画质 PASS（SSIM 0.999860 / PSNR 66.54dB / LPIPS 0.0000273），但采样节点 29s vs baseline 23–27s，无提速，淘汰。
- residual-only 全量校准完成，保存 250 条候选 loss；默认 0.05 阈值选中 0 个 residual。
- GPU 0.5s 采样：utilization 中位数 87.0%、P90 97.0%、SM 2887MHz、显存 14001MHz；功率中位数 89.5W、P90 91.9W、最大 94.3W（上限 250W）。GPU 利用率高但功率低，属于低数学强度/访存型负载，不是调度没喂满。
- 从 loss 分布离线生成 0.10 计划（16/250）：44.766s，SSIM 0.98366 / PSNR 35.76dB / LPIPS 0.01595，严格门 FAIL，且无提速。
- 0.20 计划（77/250）：51.875s，SSIM 0.88539 / PSNR 23.36dB / LPIPS 0.13446，严格门 FAIL，且无提速。
- H3 Image 4k/6-step 路线收口为负结果：当前没有同时满足严格画质与 measurable speedup 的配置。

### 自己的 CO Ref2V 路线

- Baseline：391.297s。
- 自己的 window-sparse128/no-cache：243.438s，SSIM 0.702 / LPIPS 0.491，FAIL。
- 自己的 window-sparse2048/no-cache：229.063s，SSIM 0.766 / LPIPS 0.372，FAIL。
- 全量 bf16 residual：OOM；全量 fp8 residual：仍 OOM；CPU residual：AIMDO access violation；mid20/mid5 未形成有效结果。
- 结论：长序列 residual cache 不可扩展，已放弃。新增 `cache_budget_mb` 安全闸，超预算 block 自动 exact，避免 OOM。

### CO + 8-step Turbo LoRA exact-backend A/B

固定条件：CO H3、8-step Turbo LoRA `strength_model=1.0`、DualClock 8 NFE / video shift 12 / audio shift 3、seed 42、两张参考图、1344×768 / 124 帧。候选图只切 attention backend、输出前缀并增加统计节点。

| 臂 | elapsed | SSIM | PSNR | LPIPS | attention 统计 | 结论 |
|---|---:|---:|---:|---:|---|---|
| SDPA baseline | 398.875s | 1.0000 | inf | 0 | — | 基线 |
| Kitchen exact | 212.688s | 0.8667 | 25.52dB | 0.1133 | total=400 exact=400 fallback=0 | FAIL |
| Sage exact | 208.688s | 0.8136 | 23.53dB | 0.1573 | total=400 exact=400 fallback=0 | FAIL |

结论：两个 exact backend 都有约 47% 提速，但均不满足 SSIM≥0.99 / PSNR≥36dB / LPIPS≤0.02。H3 exact-backend 主线保留 SDPA，不放宽门槛。

质量日志：`I:\tmp\nosession-20261125\lora8_baseline_kitchen.quality.txt`、`I:\tmp\nosession-20261125\lora8_baseline_sage.quality.txt`。

### H3 StaticKV instrumentation-only

- 固定条件同上，只增加 `StaticKVPatch(mode=instrument)` 与统计节点。
- elapsed：385.922s；统计：`calls=8 blocks=400 static_rows=37 active_rows=37710 cache_hits=0 cache_misses=0 cache_bytes=0 step=7 status=instrumented`。
- 视频验收：baseline 与候选均为 124 帧，逐帧 framemd5 完全一致，hash 差异 0 行。
- 音频：压缩 AAC 字节不同；解码 PCM `mean_abs=0.000113 / max_abs=0.00114`，量级为编码噪声。instrumentation wrapper 单测证明 block output 逐元素不变。
- 结论：instrumentation-only 真机接线通过，可进入 active-only static K/V reuse；本轮不宣称提速。

### H3 active-only static K/V reuse（失败）

- 固定条件同上，只切 `StaticKVPatch(mode=reuse, refresh_every=2)`。
- elapsed：375.890s，相对 SDPA baseline 398.875s 快约 5.8%。
- 统计：`calls=8 blocks=400 static_rows=37 active_rows=37710 cache_hits=200 cache_misses=200 cache_bytes=53043200 step=7 status=active_reuse`。
- 画质：SSIM 0.8008 / PSNR 23.31dB / LPIPS 0.1701，严格门 FAIL。
- 结论：跨步复用静态 K/V 会改变 H3 输出，不能作为近无损路线。ComfyUI 节点恢复 instrumentation-only；active-only 实现仅保留为实验代码，不对外暴露。

### H3 modulation profiling

- 当前宿主真实 forward，8 calls：`forward_ms=318080.750`、`time_embedding_ms=132.903`、`adaln_ms=46.883`、`modulation_ms=179.785`、`ratio=0.000565`。
- time embedding / AdaLN 合计占比 **0.0565%**，低于 3% 门槛，跳过 modulation cache。
- profiling 输出与新 SDPA baseline 的 124 帧哈希完全一致。

### H3 VAE tiling A/B

- 新 SDPA baseline：365.062s，文件 `baseline_sdpa_00002-audio.mp4`。
- `VAEDecodeTiled(tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8)`：366.328s。
- 124 帧哈希完全一致；SSIM 1.0000 / PSNR inf / LPIPS 0.0000。
- 无端到端提速，不保留。源码 `MiniMaxH3VideoVAE.decode_tiled()` 直接调用 `decode()`，节点参数不改变 H3 VAE 实现。
- 旧 `baseline_sdpa_00001` 与当前宿主数值路径漂移，后续 A/B 不再使用。

### H3 Ref2V 接线修正与 reference-only K/V（失败）

- 发现 ComfyUI v3 Autogrow API 必须使用扁平 dotted key：`ref_images.ref_image_0/1`。嵌套 `ref_images` dict 会被忽略，旧 CO Ref2V 基线实际只跑 text/audio/video。
- 修正后真实 Ref2V baseline：419.734s；layout：text 1446 / ref_img 1393 / audio 414 / video 37296。
- reference-only candidate：408.140s，快约 2.8%；`cache_hits=200 cache_misses=200 cache_bytes=1997004800 status=reference_reuse`。
- 画质：SSIM 0.7127 / PSNR 18.15dB / LPIPS 0.2815，严格门 FAIL。
- 结论：跨步缓存 pinned reference K/V 仍会显著改变 H3 输出。ComfyUI 节点恢复 instrumentation-only；reference-only 实现仅保留为实验代码。

### H3 dynamic VBAR weight streaming（无可靠提速）

- 同进程、同 free/reload 顺序，唯一变量 `prefetch_dynamic_vbars`。
- Pair 1：baseline 420.172s，candidate 411.329s；124 帧哈希一致，SSIM 1 / PSNR inf / LPIPS 0。
- Pair 2：baseline 411.719s，candidate 412.031s；124 帧哈希一致，SSIM 1 / PSNR inf / LPIPS 0。
- 结论：输出质量保持，但 2.1% 的首轮提速在反向顺序复跑中消失，属于运行时噪声，无可归因提速。临时 `WeightStreamingPatch` 已删除。
- 跨进程 async-offload 2/4 对照存在宿主重启数值漂移，未采用为结论；后续实验必须同进程对照。

### 修正 Ref2V 同进程 Kitchen/Sage 重测

- 固定 corrected Ref2V、CO H3、8-step Turbo LoRA、DualClock 8/12/3、seed 42、两张真实 DiT reference 图。
- SDPA baseline：446.734s。
- Kitchen exact：241.765s，约 1.85×；SSIM 0.7534 / PSNR 19.75dB / LPIPS 0.2323，FAIL。
- Sage exact：260.594s，约 1.71×；SSIM 0.7259 / PSNR 18.83dB / LPIPS 0.2578，FAIL。
- 两者统计均 `total=400 exact=400 fallback=0 kernel_error=0`。结论：即使修正 reference 接线，Kitchen/Sage 仍不能过严格画质门，H3 exact-backend 主线保留 SDPA。

### CodecOPSD H3 LoRA + H.264 pruning

- LoRA 转换为 ComfyUI fused QKV（rank384 block-diagonal、alpha384、SwiGLU gate/value swap），可加载到 CO H3。
- Windows H.264 reader 与 pruning patch 成功加载；两张参考图 kept 24.6% / 41.7%，drop 75.4% / 58.3%。
- elapsed：464.125s，相对 corrected baseline 419.734s 更慢。
- 画质：SSIM 0.5772 / PSNR 14.06dB / LPIPS 0.4934，严格门 FAIL。
- 当前组合未剪 VLM vision tokens，并叠加 Turbo LoRA；官方推荐组合是 CodecOPSD LoRA + FastH3-Omni，后续应先消除 LoRA 冲突再判断方法本身。
- 去 Turbo 消融：candidate 412.578s，同条件无 LoRA baseline 413.969s；SSIM 0.6141 / PSNR 14.59dB / LPIPS 0.4408，仍 FAIL。结论：不是双 LoRA 冲突，而是 CO Hybrid/8-step/缺少 VLM pruning 与官方 CodecOPSD 训练配置不兼容。

## 论文/本地节点复核结论

- DiTFastAttn 正式校准不是 attention probe：它对每个 block、每个 step 试候选方法，用**整段 transformer 输出**与 raw full 输出比较，再保存逐层逐步计划。
- ComfyUI 核心 `BlockSparseAttention` 默认 `min_tokens=12288`、`extra_tokens=256`；之前漏掉这些安全余量。
- 本地加速节点分四类：token merge/prune（ToMe/Veda）、block routing（SLA/Sol/Spark/FlashVSR）、时空上下文切块（ContextWindows/H3 Tiled/FlashVSR tile）、step/block cache（H3 Cache/TeaCache）。不能混为一谈。
- ToMe 确实减少 Q/K/V token，但 MOSS 无 `original_shape`，且 4k token 下 matching 吃掉收益。
- H3 spatial tile 是成熟 token 切块实现，但该 6-step 图像负载实测画质失败，不能因“行业共识”直接采用。

## 质量门文件

- `moss_window_sparse.quality.json`
- `moss_window_sparse_clean.quality.json`
- `moss_custom_t005.quality.json`
- `moss_balanced.quality.json`
- `moss_tome05.quality.json`
- `h3_safe_fallback.quality.json`
- `h3_sol_t035_failed.quality.json`
- `h3_preview_failed.quality.json`
- `h3_calibration_tracer_plan.quality.json`
- `h3_calibration_full_plan.quality.json`
- `h3_calibration_full_plan_noclone.quality.json`

---

## M4A-1 与 Reblock 复用 负结果台账（2026-11-29 实测）

| 实验 | 配置 | 耗时 | 提速 | 轨B | 结论 |
|---|---|---|---:|---|---|
| warmup1（基准） | Step0 SDPA + Steps1..7 Reblock | 237s | 1.97× | 全过 | 主线基准 |
| M4A-1 | warmup1 + Step0 分层混合精度(top10 SDPA+40 Kitchen) | 235.2s | 1.83× | — | **无净提速**（step0=6.8s 非 41s，分层省 ~3s 噪声级）|
| Reblock reuse cpu_pinned | reuse_layers=2, cross off, cpu_pinned | 267s | — | — | **净慢 30s**（pack/unpack PCIe 搬运 > 建树节省）|
| Reblock reuse gpu_compact | reuse_layers=2, cross off, gpu_compact | 262s | — | — | **净慢 25s**（uint16 pack/scatter 开销 > 建树节省）|

**根因**：Reblock 建树（reblock_permutation_build_total）单步占比小（~12.5s/步），真正耗时是 `sparse_attention`（实际注意力）+ `output_unpack`——复用排列省不到它们；reuse 的 pack/unpack 开销 > 建树节省。
**止损**：Reblock 复用路线终止（build×7<15s 判据）。reuse 节点默认 `cross_step_mode="off"`、`storage_mode="gpu_compact"`，为独立节点，不接入主线 warmup1 工作流 → **不干扰主线**。
**回退**：主线 = warmup1（1.97×，轨B四维全过）；真提速转 M4A-2（NVFP4 瘦身攻 57.7s prefetch+linear）。

---

## PostCFGCache（MOSSImage R4 生图）帕累托定版 + CALC_COND_BATCH 负结果（2026-11-29 同进程 ABA）

环境：MOSS 30-step / CFG3 / 1024² / ref=SDPA seed42；真实运行取 history execution_start→success（剔排队）。

### 定版三档预设（nodes.py PostCFGCachePatch，predict_space=denoised order=2）
| 预设 | 参数 | 耗时 | 提速 | SSIM | PSNR | LPIPS | 定位 |
|---|---|---:|---:|---:|---:|---:|---|
| strict_lossless | thr0.12 g0.75 maxc1 wu5 | 57.2s | 1.23× | 0.9950 | 41.7 | 0.0033 | **唯一跨 seed 稳态无损默认档**（3 seed 全过）|
| balanced_odd | thr0.25 g0.85 maxc1 wu5 | 51.5s | 1.37× | 0.9883 | 37.1 | 0.0118 | seed 敏感（不承诺，123456789 掉 0.022）|
| fast_turbo | thr0.28 g0.80 maxc3 wu3 | 46.6s | 1.51× | 0.9821 | 34.1 | 0.016 | **感知提速档**（双杀 LazyCache，不承诺像素对齐）|

### 对标 ComfyUI 原生 LazyCache（reuse0.2 正确位置 UNETLoader→LazyCache→SLG）
| | 耗时 | SSIM | PSNR | LPIPS |
|---|---:|---:|---:|---:|
| LazyCache | 49.3s | 0.907 | 30.9 | 0.132 |
| fast_turbo | 46.6s | 0.9821 | 34.1 | 0.016 |

fast_turbo 比 LazyCache 快 2.7s，SSIM +0.0751、PSNR +3.2dB、LPIPS 8.25× 优。

### 相位锚定规律（可入文档）
同为 11 次孤立跳、耗时几乎一致（51.5 vs 51.6s）：奇相位(7,9,..27) 避开高曲率早步8 → SSIM 0.9883/PSNR 37.1；偶相位(8,10,..28) 命中早步8 → 0.9835/34.4（差 +0.0048 SSIM / +2.7dB）。允许连跳2步则触发 2³=8× 截断误差断崖（strict thr0.20 含连跳对 20-21/23-24/26-27 → 0.9835）。

### 负结果：CALC_COND_BATCH 预合并分支解耦（HiCacheBranch，已删）
在 CALC_COND_BATCH 层缓存 cond/uncond（CFG 合并前），CFG=3 把 cond 预测误差放大 3× → 全部 basis/space/uncond 率变体 SSIM≈0.50（LPIPS≈0.58）。与 basis(denoised/zero_order)、predict_space、uncond 解耦率无关。根因=错层（预合并）。已删 hicache_branch_patcher.py / core/hicache_branch.py，仅留此负结果。

### 泛化核验（3 seeds: 837557963393489 / 42 / 123456789，node101 真 VAEDecode 输出，同 prompt）
| 预设 | 均值耗时 | SSIM 逐 seed | 均值 SSIM | 均值 PSNR | 均值 LPIPS | 判定 |
|---|---:|---|---:|---:|---:|---|
| strict_lossless | 57.9s | 0.9950/0.9954/0.9955 | 0.9953 | 42.8 | 0.0029 | 三线全过·seed 无关极稳 |
| balanced_odd | 51.8s | 0.9883/0.9880/0.9659 | 0.9807 | 33.0 | 0.0204 | seed 敏感（123456789 掉 0.022）|
| fast_turbo | 47.6s | 0.9821/0.9891/0.9644 | 0.9786 | 32.7 | 0.0218 | seed 敏感（仍 ≫ LazyCache 0.907）|

**结论**：strict_lossless 跨 seed 稳定三线全过（0.995±0.0003），为可靠无损交付档；balanced_odd/fast_turbo 的「奇相位/低阈」甜点对 seed 837557963393489 过拟合，seed 123456789 跌破 0.99（但速度/画质仍全面超 LazyCache 0.907）。奇相位规律非通用，仅 strict_lossless 可无条件定版。

### 跨模型冒烟（Qwen-Image 2.1，8-step/cfg1，不同 DiT）
PostCFGCachePatch 挂 UNETLoader→PostCFG→ModelAttentionBackend，PREDICT_NOISE 钩子正常触发：`total_steps=8 x=(1,64,36,64) space=denoised order=2 thr=0.12`，computed 7/8 skipped 1（step5），无模型名/钩子报错 → 零模型名通用性成立。qwen VAEDecode IndexError 为 qwen api 自身 VAE 问题（baseline 同样报），与 PostCFGCache 无关。

### 负结果：strict_lossless + Sage（MOSS node101 真输出，seed 837557963393489）
| 配置 | 真实运行 | 跳 | SSIM | PSNR | LPIPS |
|---|---:|---:|---:|---:|---:|
| strict_lossless 单独 | 57.2s | 8 | 0.9950 | 41.7 | 0.0033 |
| strict_lossless + Sage(auto) | 57.9s | 7 | 0.9885 | 37.1 | 0.0107 |

**证伪**：Sage 加挂无提速（57.9≈57.2s，轨迹缓存已砍贵步，剩余计算步 Sage int8 省的不抵 patch 开销），且画质反降（0.995→0.9885，Sage int8 注意力误差叠加缓存误差 + gate rate_k 变化少跳 1 步）。此前「Sage 67.1s/0.9896」为 node21（含 FilmV2 颗粒）所测，不可比。Sage 在 H3 视频长序列有效，MOSS 短序列 DiT 上无效（轨迹缓存已吃主要收益）→ 不纳入交付。

### H3-Image 原生分辨率曲线 + ProgressiveLift 负结果（2026-11-29，LCM6步/kitchen/无LoRA/VAEDecodeTiled，11.91GiB）
| 分辨率 | latent/tokens | 真实运行 | OOM |
|---|---|---:|---|
| 1MP 2048² | 128×128/4096 | 13.3s | 否 |
| 8MP 3840×2176 | 240×136/8160 | 41.3s | 否 |
| 33MP 7680×4320 | 480×270/32400 | 120.9s | 否 |

- H3-Image 原生直出到 8K 不 OOM；2048² 已 13.3s 无需加速；TiledUpscale 接力点 >8K。
- ProgressiveLift 像素锚 rho1.0 在 2048² = 51.1s（vs baseline 13.3s，净亏 37.8s）——像素 VAE 往返成本 > 低分步节省，H3-Image 不做加速。
- 单趟 SamplerLCMProgressiveLift（s_noise 连续 + tiled 像素锚）已修双段废图（lift mean/std 同量级、s_noise 1.1→0.9 不重置），但速度无收益。

## H3-Image 高分辨率加速验证（v1.2 负结果收口）

### 测试环境与基线
- **硬件**：RTX 5070（11.91 GiB VRAM），Windows 11，ComfyUI 0.46.0
- **工作流**：`minimax_h3_image_pruned_int8_w4a8_hybrid` + `KOOK-Minimax-H3-image-尘星`（4-step Turbo LoRA）+ `comfy kitchen attention` + `SamplerLCM (1.1 → 0.9)` + `minimax_h3_image_vae_fp16` + `VAEDecodeTiled`
- **分辨率**：`2048×2048`（4 MP；16× 图像 VAE 下采样，潜空间 `128×128`，约 `4,096` tokens）

### 3 轮 ProgressiveLift（像素锚渐进升采样）实测

| 轮次 | 任务与配置 | 耗时 | 画质表现 | 结论 |
|---|---|---:|---|---|
| 第 1 枪 | 文生图 · 6 步渐进（`4 低 + 2 高`, `rho=1.0` 纯像素锚） | `51.1s` | 质量下降过多 | ❌ 弃用 |
| 第 2 枪（基线） | 文生图 · **4 步满分辨率** | **`35.2s`** | 基准清晰 | ✅ 保留 |
| 第 2 枪（候选） | 文生图 · 4 步渐进（`2 低 + 2 高`, `rho=0.65`） | 37.4s | 质量下降过多且反慢 `+2.2s` | ❌ 弃用 |
| 第 3 枪（基线） | 参考图编辑 · **4 步满分辨率** | **`33.5s`** | 基准清晰 | ✅ 保留 |
| 第 3 枪（候选） | 参考图编辑 · 4 步渐进（`2 低 + 2 高`, `rho=0.65`） | `32.1s` | 质量下降过多 | ❌ 弃用 |

### 根因与工程结论
1. **ProgressiveLift 在 H3-Image 上证伪**：16× 图像 VAE 叠加 4–6 步随机 LCM 调度下，低分阶段损失的高频与参考细节无法由剩余 2 步高分去噪恢复；同时 `2048²` 仅约 `4,096` tokens，中间分块像素锚回环（decode → bicubic → encode）叠加换层开销吃掉了低分步节省的时间（4 步渐进反比 4 步满分辨率慢 `2.2s`）。
2. **H3-Image 推荐方案**：直接采用 **4-step Turbo LoRA 满分辨率 + Kitchen Attention + `VAEDecodeTiled`**（文生图 `35.2s` / 编辑 `33.5s`）。单趟 `SamplerLCMProgressiveLift` 保留于仓库作为实验性通用采样器（已验证 `s_noise` 线性衰减连续且无缩放废图），**默认不对 H3-Image 启用**。
3. **超高分辨率显存边界与多配置适配**：
   - 本机 `11.91 GiB + W4A8 Hybrid` 下，原生直出至 `4K / 8K` 均未 OOM（实测阶梯耗时 `13.3s / 41.3s / 120.9s`），`TiledUpscale` 接力点位于 **`> 8K`**。
   - **BF16 / 纯 INT8 开源用户提示**：全精度 BF16 与纯 INT8 权重的显存与动态换层压力远高于 W4A8 Hybrid，建议默认启用 `VAEDecodeTiled`，保持 `NoPinnedMemory` 关闭（避免拖慢换层），并按各自显存余量将 `TiledUpscale` 接力点前移至 `> 2K–4K`。

### MOSS ProgressiveLift 负结果（4D/8×/30-step，2026-11-29，同进程 ABA ref=SDPA seed42）
- 配置：UNETLoader→SLG→ModelAttentionBackend→CFGGuider(cfg3) + ProgressiveLiftSampler(rho0.35, transition_step=20=20低512²+10高1024², lowres_scale0.5, freq解耦)
- 真实运行 53.1s（elapsed 54.5，含排队）；SSIM 0.66 / PSNR 11.9 / LPIPS 0.448 / relL2 0.395 —— 全崩。
- 日志：`[ProgressiveLift] plan shape=(1,128,64,64) low_hw=(32,32)->target(64,64) steps=20+10=30 sigma_k=0.7173`。
- 结论：0.5× lowres Stage1（512²）损失不可逆，剩余 10 高分步 + 像素锚 rho0.35 救不回；53.1s 未破 30s 且反慢于 PostCFG fast_turbo(46.6s)。ProgressiveLift 在 H3-Image(16×/4步) 与 MOSS(4D/8×/30步) 双模型证伪，主线仍 = MOSS PostCFGCache（strict_lossless 0.995 / fast_turbo 1.51×）。

### MOSS 枪1 负结果：20步高阶求解器（2026-11-29，同进程 ref=30步 Euler 75.2s）
- res_multistep+sgm_uniform 20步：真实 59.3s（1.27×），SSIM 0.859 / PSNR 22.9 / LPIPS 0.199 —— 颗粒感太强，目检劣化。
- dpmpp_2m+sgm_uniform 20步：真实 57.9s（1.30×）。
- 结论：20步 vs 30步像素差大且颗粒明显，步数减到 20 不可用；枪1 证伪 → 按止损门不跑枪2/3、不写 v1.3（Limited-Interval CFG × Cache 联动）。主线仍 = PostCFGCache（strict_lossless 0.995 / fast_turbo 1.51×）。

---

## 封账：MOSS 加速最终 2 条负结果（v1.2 收口）

- **MOSS ProgressiveLift（4D 8× VAE / 30-step，20 低 512² + 10 高 1024²，rho=0.35）**：`53.1s`（反慢于 `PostCFGCache fast_turbo 46.6s`），`SSIM 0.66 / LPIPS 0.448 / PSNR 11.9` → **FAIL**。与 H3-Image 同源证伪：0.5× Stage 1 高频损失不可逆，且 12 GB 换层场景下低分步无法省掉权重搬运，像素锚回环吃平算力收益。
- **MOSS 高阶求解器减步（20-step `res_multistep` / `dpmpp_2m`）**：成图颗粒感过重（`SSIM 0.859`）→ **FAIL**。按止损门取消 Limited-Interval CFG × Cache（v1.3）联动研发，保持 30-step 原生求解器 + `PostCFGCache` 主线。

### ModelAttentionBackend 两选项对比（MOSS 30-step/1024²，同 seed，真实运行，2026-11-30）
| 后端 | 真实 | SSIM | PSNR | LPIPS | relL2 |
|---|---:|---:|---:|---:|---:|
| pytorch attention (SDPA) | 70.4s | 1.0 | — | 0 | 0（ref）|
| comfy kitchen attention (int8) | 70.6s | 0.9789 | 34.0 | 0.018 | 0.031 |

- kitchen 在 MOSS 1024² 无提速（70.6≈70.4，4096 token attention 非瓶颈，DiT 线性层主导），且 int8 量化误差致画质降（SSIM 0.979<0.99）。
- 结论：MOSS 1024² 用 pytorch attention（SDPA）最优；kitchen 适合高 token（H3-Image 2K-4K/视频）attention 占比高时。
