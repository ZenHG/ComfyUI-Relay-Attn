# **第三部分：完整无删减 RD_PLAN.md（v2.2 封版总纲）**

Markdown
# ComfyUI-CollaborativeAttention · 通天之路工业级研发、测试与验收总计划（RD*_PLAN v2.2）*

*> *版本*：*v2.2.1（2026-11-29 口径严审校准：实测/推导/假设剥离）**
*> *文档性质*：唯一工程实施与验收总纲（Single Source of Truth）。*
*> *代码真源*：`H:\ComfyUI-CollaborativeAttention`（ComfyUI 通过 NTFS Directory Junction `I:\ComfyUI\custom_*nodes\ComfyUI-CollaborativeAttention` 挂载）。
> *历史全账*：`H:\DSH\Wiki\ComfyUI协同加速器-H3探索路线与实测全账.md`（92 张图 / 97 次实测 / 31 份质量报告完整归档）。
> *证据口径*：`[资料]` 外部论文/源码；`[实测]` 本机已复跑观测值；`[推导·待实测]` 数学/代码推算；`[待验假设]` 尚未证伪的根因假说；`[目标·待验]` 阶段预期指标。


---

## §0 · v2.2.1 口径裁决（2026-11-29，覆盖全文）

1. **Drift 根因降级为 [待验假设]**：`--disable-smart-memory` 下 Qwen3-VL 与 H3 分阶段加载/卸载，简单体积求和（20.97+18=39GB>32GB）不成立。+22s→+41s 单调变慢列 3 候选待证伪：①Windows Standby/分页；②磁盘预读抖动；③分配器/AIMDO 碎片。待 run_prompt `sample_host_memory_mb()` 与 M4A-0 实测判定，测前不做归因。
2. **身份门定为硬性双过（AND）**：正式档必须 DINOv2 掉幅≤0.02 AND CLIP-I 掉幅≤0.02（人像+场景均达标）。依据：全稀疏 CLIP-I(-0.0019) 没抓出 DINOv2 scene(+0.0262) 的结构漂移；warmup1 已实测双过，证明双过必要且可达。
3. **验收基准锁死 warmup1（1.97×，轨B全过）为唯一正式档（Standard Tier）**；全稀疏（2.25×）因运动 0.839 + DINOv2 scene 0.026 FAIL，仅归 Speed/Preview 非交付档。
4. **未实测收益全部打标 [目标·待验]/[推导·待实测]**：M2A ~195-220s、Step0-Kitchen 省24.5s、reblock reuse2 省6-10s、chunked del 降672MiB、M4A-1 省4-8s、M4A-2 省50-80s。
5. **M2A 状态改为「L0 绿 · 待 L1/L2/L3 真机过门才封板」**：官方 warmup1 已过轨B ≠ 我方 content_reblock 已过门（仅 L0 绿）。封板前置 5 硬门：L0全绿→L1峰值/泄漏→L2乱序step3→7→0+锚点→我方L3 ABA(身份AND)+MOSS回归。

---

## §1 项目目标、范围与核心红线

### 1.1 终局目标

构建一个*模型无关（Model-Agnostic）、可组合多层注意力与系统后端、以双轨科学质量门控为底线*的通用 ComfyUI 协同加速器，并在至少两个异构模型家族上同时证明可复现加速与可验收画质：

1. *图像高步数家族（MOSSImage R4 / 30-step / CFG 3 / 1024²）*：
   - `[实测]` 当前基线 `112.516s` → 自研 strict residual-window `104.500s`（`SSIM 1.000 / PSNR inf / LPIPS 0.000`）。
   - *回归红线*：任何核心重构与新特性合入，严禁破坏 MOSS 严格像素闭环。
2. *音视频单流长序列家族（MiniMax H3 corrected Ref2V / 8-step DualClock + Turbo LoRA / 1344×768 / 124 帧）*：
   - `[实测]` 同进程无插桩基线 `446.734s`（M0 带事件插桩 `456.4s`；Kitchen exact `241.765s / 插桩 255.6s`）。
   - *阶段状态与目标（v2.2 实测标定）*：
     - *M0（工程基建 + 瀑布剖检 + L0/L2/音频门）*：*已完成 ✅*（105+ 单测全绿，L2 自对照 `0.00000`）。
     - *M1（Step-Adaptive Kitchen INT8）*：*收口为稠密备选 ✅/⏸*（真实同进程音频 `x0=0.054/0.033` 优于已过门锚点，但 `284s / 1.52×` 已被 M2A 速度领先 ~50–90s 取代；其 *Step 0 稠密 Kitchen* 能力并入 M2A S0-A 提速消融）。
     - *M2A（Video-First Exact Sink + Content Reblock + `reuse2` + 步级 Top-K 旗舰主线）*：
       - *已实测锚点（`warmup1`, Step 0 SDPA + Steps 1..7 Reblock）*：*`1.97×`（`237s vs 466s`），轨 B 四维全过 ✅*（运动 `1.025` / 身份双 PASS / 音频 4/4 PASS / 盲测 PASS）；
       - *M2A 我方封板目标（合入 `reuse2` + S0-A Step 0 稠密 Kitchen 或 `0:0.50` + 非对称步级 Top-K）*：冲击 *`~195–220s`（`2.05×–2.25×`）*。
     - *B1（核 `sink*_q`）/ B2（M2B `block_*sparse*_sage2`）/ M3（SparsePR）**：**正式终止并归档 ⛔**（`1b` 证 `sink_q` 清白，M2A 已过真实 L3 四维门，短路直奔 M4）。
     - **M4（非 Attention `~129s` + 宿主机分页漂移歼灭战）**：先拆解 `37.6s dit_other`（M4A-0）→ 融合核（M4A-1）→ NVFP4/W4A8 压至 `≤ 12 GB` 消除 PCIe 与 32 GB RAM 分页（M4A-2）→ Coarse-to-Fine / LIPAR / Step 2,4 预测，冲击 **`~95–145s`（`3.1×–4.7×`）**。
     - **Stage 4（v2.0 长期）**：Training-Aware On-Policy LoRA Co-Adaptation，冲击 `6×–10×`。

### 1.2 不可违背的工程红线

1. **核心层绝对模型无关**：`core/` 与核心模块（`backends.py` / `policy.py` / `residual.py` / `runtime.py` / `nodes.py`）**禁止出现** `minimax`、`h3`、`moss`、`qwen`、`wan`、`spark` 等模型/专属内核名分支；所有模型拓扑与专属内核封装严格隔离在 `adapters/` 下。
2. **RTX 5070 11.91 GiB 显存硬约束**：任何新建模块新增常驻 + 瞬时峰值显存增量必须 `≤ 300 MB`；严禁出现随层数 $L$ 线性增长的全序列缓存；长序列必须走块级 `double_block` + 分块 QKV Producer（且每 chunk 末尾立即 `del` 释放 `704 MB` 投影缓冲）。
3. **热路径零隐式同步**：50 层 `DiTBlock` 热路径内禁止调用 `.item()`、`.cpu()`、`.tolist()`、`.unique()`、`.equal()` 或无保护 `print()`。
4. **负结果永久保留**：所有失败与被取代实验明细永久保留在台账中，严禁删改或放水。
5. **同进程 ABA 与现场基线纪律**：正式 L3 必须在**同一 ComfyUI 进程**按 `Baseline → Candidate → Baseline` 执行（每轮 `--free-before --free-after` + `12s` settle + 建议 `30s` 冷却并记录宿主机 RAM/Pagefile）；L2 强制以**当前进程现场 `all_exact`** 为参考，禁止跨进程比对磁盘输出。

---

## §2 第一性原理物理账本与 6 条已证否禁区

### 2.1 H3 corrected Ref2V 真实实测瀑布账本（M0 2026-11-28 `[实测]`）

- **模型参数规格（`MiniMaxH3Model`）**：`hidden=5376`，`layers=50`，`heads=56`，`head_dim=128`（`inner=7168`），`ffn=14336`，总计 **19.27B**（INT8 权重 **20.97 GB** > 11.91 GiB VRAM），8 NFE = `400` 次 `DiTBlock` 调用。
- **主负载序列分布（1344×768 / 124 帧 / 2 张参考图）**：`text 1446` + `ref_img 1393 (3.44%)` + `audio 414` + `video 37296` = **`S = 40,549` tokens**（非视频前缀 `3,253` = 8.02%；目标视频 `37,296` 严格对应 `(T=37, H=24, W=42)` 且 $37,296=582\times 64+48=291\times 128+48$）。

| 阶段 | SDPA `[实测]` | Kitchen `[实测]` | 占 SDPA 比例 | 关键归因 |
|---|---:|---:|---:|---|
| **`total_wall`** | **456.4s** | **255.6s** | 100.0% | 无插桩基线 `446.7s / 241.8s` |
| `↳ text_encode` | 17.8s | 14.9s | 3.9% | Qwen3-VL 32B 编码 |
| `↳ dit_sampling` | **402.2s** | **208.0s** | **88.1%** | 8 NFE × 50 blocks |
|   `↳ attn` | **327.0s** | **131.7s** | **71.6%** | Attention 2.48×；M2A 主靶心 |
|   `↳ linear_offload` | 37.7s | 38.6s | 8.3% | 线性计算墙 |
|   `↳ norm_adaln` | 0.04s | 0.04s | 0.01% | 可忽略 |
|   **`↳ dit_other（未归因）`** | **37.5s** | **37.7s** | **8.2%** | PCIe `prefetch_queue_pop` + QKV/Out 外溢 + `FinalLayer` + AIMDO 拷贝（M4A-0 首拆目标） |
| `↳ vae_decode` | 31.0s | 27.3s | 6.8% | Video + Audio VAE 解码 |
| `↳ host_load_save` | 5.4s | 5.4s | 1.2% | 节点调度 / 写盘 |

### 2.2 为什么 `SSIM ≥ 0.99` 在 H3 8-step 上是“伪死刑尺”

| 对照组 | 耗时/提速 | 族 1：像素对齐（SSIM / PSNR / LPIPS） | 族 2/3：视频物理运动与连贯性 |
|---|---|---|---|
| **同为 100% 精确 SDPA**（跨进程，`ref2v_async2_vs_async4.quality.txt`） | `1.00×` | `SSIM 0.8333` / `PSNR 23.16 dB` / `LPIPS 0.1420` | 帧间 MAD `1.001×` · 抖动 `1.001×` · 光流残差 `0.997×` · 残差/运动量 `0.968×` |
| **同进程 Kitchen INT8 vs SDPA**（`ref2v_exact_rerun_baseline_kitchen.quality.txt`） | `1.85×` (`446.7s→241.8s`) | `SSIM 0.7534` / `PSNR 19.75 dB` / `LPIPS 0.2323` | 帧间 MAD `1.007×` · 抖动 `1.008×` · 光流残差 `1.008×` · 运动量 `0.935×` · 残差/运动量 `1.061×` |

### 2.3 锁死的 6 条已证否禁区（严禁重踩）

1. 禁止用像素 `SSIM ≥ 0.99` 一票否决 H3 8-step 跨核方案（已被同 SDPA 漂移 `0.8333` 证否）。
2. 禁止在 12GB 卡上做 H3 50 层全量跨步 Residual Cache（`29.07 GB` BF16 / `14.5 GB` FP8 必 OOM）。
3. 禁止对 H3 单流双向 `text/ref` 做跨步静态 K/V Cache（`SSIM 0.7127`；CodecOPSD Appendix C.2.3 证 ref attend noise）。
4. 禁止用 1D 序列索引窗跑 3D 展平视频（window128/2048 SSIM `0.702/0.766`）。
5. 禁止在 2 图 Ref2V（ref 仅占 3.44%）+ CO Hybrid 上死磕 CodecOPSD。
6. 禁止在 20.97 GB INT8 模型 + 12GB VRAM 下移除 `--disable-smart-memory`（曾倒退 `-11%`；仅模型瘦身至 `≤ 12 GB` 后重测）。

> **说明（v2.2 平反更正）**：v2.1 曾将“Kitchen INT8 音频超标”列为禁区 #7；经第 1.5 步去跨进程漂移复测及第 2 步真实音频门验证，Kitchen 音频误差（`x0=0.054/0.033`）实际优于已过 4/4 音频门的 `spark` 锚点（`0.070/0.054`），故撤销禁区 #7；M1 退出主线的真实原因是速度落后 M2A ~50–90s。

---

## §3 置信度矩阵与风险登记册（v2.2）

### 3.1 阶段状态与置信度

| 里程碑 | 状态 / 核心目标 | 置信度 | 关键判断 |
|---|---|---:|---|
| **M0** | ✅ 已完成（基建 / 真实剖检 / 105+ 单测 / L2 / 4 维音频门） | **100%** | 完整交付，奠定全部度量地基。 |
| **M1** | ⏸ 稠密备选（`284s / 1.52×`，Step 0 Kitchen 能力并入 M2A） | **已评估** | 音频平反，但整片速度被 M2A 碾压。 |
| **M2A** | 🚀 当前封板（`warmup1` 轨 B 全过 `1.97×`，合入 `reuse2` + S0-A 冲 `2.15×`） | **95%** | 真机已过轨 B 四维门；整合代码通过全部 L0 回归。 |
| **B1/B2/M3** | ⛔ 正式短路关闭（`sink_q` 清白，不再投入 M2B/SparsePR） | **已止损** | 零沉没成本，把全部精力转向 M4。 |
| **M4A** | M4A-0 拆 `37.6s dit_other` → M4A-1 融合核 → M4A-2 瘦身进 12GB | **75%** | 瘦身至 `≤ 12 GB` 同步消灭 PCIe 搬运与 32 GB RAM 换页 `+41s` 漂移。 |
| **M4B/C/D** | Coarse-to-Fine / LIPAR 静态块合并 / Step 2,4 特征预测 | **60%** | 正交分支；严禁触碰 Step 6/7（$\Delta \sigma =0.168/0.632$）。 |
| **M5** | Dev + 3 盲测集 ABA + MOSS 30-step 回归 + v1.0 封版 | **90%** | M2A 已具备可发布基准。 |

### 3.2 关键风险闭环记录（R1–R13）

- **R1–R11**：全部由 M0 与 v2.2 整合代码关闭（含链式 `unet_wrapper` & `double_block`、末层释放 `last_reblock`、懒加载 `comfyui_reblock_plan` 零重复模块）。
- **R12（v2.2 新增 · 已关闭）**：直接回放时 `id(sigmas)` 地址复用导致步号卡死 → 已改为纯布尔消费位 `updated_by_wrapper`。
- **R13（v2.2 新增 · 已关闭）**：`chunked_qkv_produce` 循环变量滞留造成 `+704 MB` 尖峰 → 已在循环末尾显式 `del` 释放。
- **R14（v2.2 新增 · M4 监控）**：32 GB 宿主机 RAM 承载 `20.97 GB H3 + 18 GB Qwen3-VL` 造成多轮单调分页漂移（`424s → 447s → 466s`） → 已在 `run_prompt.py` 增加 Win32 `MEMORYSTATUSEX` 采点与 30s 冷却，根本解法在 M4A-2 瘦身。

---

## §4 架构契约与已验证内核规范

- **核心层（100% 模型无关，AST 门禁锁死）**：`core/contracts.py`（`SegmentSpec`, `CanonicalBlockPlan`, `morton_order_3d`, `pause_malloc_graph`, `resolve_step_index_cold`, `TelemetrySink`）+ `core/block_sparse_policy.py`（`CanonicalSparsePolicy`, 后端注册表）。
- **适配层（隔离全部 H3 / `spark_attn` / Landmark-Tree 依赖）**：`adapters/h3_layout.py`（零重叠分块 QKV Producer）+ `adapters/h3_block_sparse.py`（`H3BlockSparsePatcher`，支持 `content_reblock + reuse2 + exact_backend(sdpa/kitchen/inherit) + step_topk_overrides`）。
- **`spark_attn` 实测内核事实**：底层含 INT8/FP8 量化（单层随机地板 `relL2 = 0.015`，50 层全精确地板 `video 0.038 / audio 0.0245`）；`sink_blocks / sink_q = [582, 634]` 实测精准保护 414-token 音频稠密交互（非稀疏泄漏仅 `+0.0007`）；`video_start=3253` 直写与 `inv_perm` 逐位等价（`max_abs = 0.0`）。

---

## §5 四级漏斗验证体系与重标定双轨质量门（v2.2）

### 5.0 L0–L3 总览与重标定轨 A 门槛（以真实 L3 过门锚点标定）

| 层级 | 耗时 | 验收内容与硬门槛 |
|---|---:|---|
| **L0** | `< 5s` | 全部 `unittest`（`111+`）+ `ruff` + 非 64 对齐 + 直接回放/CFG=2/链式包装测试 + AST 零模型名/零同步扫描 |
| **L1** | `< 30s` | `40549×56×128` 净提速 `≥ 1.50×`、直写 `max_abs=0.0`、峰值增量 `≤ 300 MB`、3-Run 泄漏 `≤ 50 MB`、`74k/82k` 全有限（M2A 已过：`15.66×`, parity `0`, leak `0`） |
| **L2（轨 A · v2.2 重标定）** | `< 60s` | **强制同进程现场 `all_exact` 作为 `v_ref_live`**（禁止跨进程比磁盘 ref），以 `v_RelL2` 为主门、`x0` 按实测放大比联动：<br>• **Step 3** (\$\sigma_v=0.952, \sigma_a=0.833\$)：Video `v ≤ 0.088 / x0 ≤ 0.115`；Audio `v ≤ 0.030 / x0 ≤ 0.075`<br>• **Step 5** (\$\sigma_v=0.878, \sigma_a=0.643\$)：Video `v ≤ 0.055 / x0 ≤ 0.068`；Audio `v ≤ 0.030 / x0 ≤ 0.058` |
| **L3（轨 B · 同进程 ABA）** | `~15 min` | 同进程 `Baseline → Candidate → Baseline`（轮间 `30s` 冷却 + 宿主机 RAM/Pagefile 采点） |

### 5.1 轨 B 端到端四维验收门（v2.2 校准版）

1. **时序连贯与运动量门**（`_qab_ab.py` 族 2/3）：`残差 / 运动量 ∈ [0.95, 1.08]`；`|flow| ≥ 0.90 × Baseline`。
2. **Ref2V 身份与场景遵循门**：DINOv2 与 CLIP-I 对 `anchor_portrait.png` / `anchor_scene_s1.png` 掉幅均 `≤ 0.02`。
3. **H3 立体声音频四维门（纯 CPU `< 0.2s`，已校准）**：
   - 相位/声场：`|ΔMS_dB| ≤ 3.0 dB`、无单声道塌缩、反相帧 (`ICC < -0.2`) 增幅 `≤ 2%`；
   - 金属音：4–16 kHz `|ΔHFR| ≤ 2.5 dB`、`|ΔSFM| ≤ 0.15`、Log-Mel 相关性 `≥ 0.95`；
   - 瞬态爆音/滴声：1 kHz 高通 20 ms 局部波峰因数超阈且 **`peak > -24 dBFS`** 新增 `= 0`（已排除 `-24.35 dBFS` 安静段假阳性）；窄带滴声 `> 25 dB` 新增 `= 0`；峰值 `≤ 0 dBFS`；
   - 音画微延迟：24 fps 音频起始包络在 **`±5 frames` 搜索窗**内互相关峰值滞后 `|Δτ_aud| ≤ 2 frames`（`≈ 83 ms`）。
4. **匿名盲测目检**：随机编号/左右分屏盲审五问签字通过。
5. **跨模型回归红线（MOSS 30-step）**：`SSIM ≥ 0.99`、`PSNR ≥ 36 dB`、`LPIPS ≤ 0.02`（基线 `104.500s / SSIM 1.000`）。

---

## §6 实验计量学与数据集规范

- **强制 `.manifest.json`**：记录 `git_sha`, `git_dirty`, `comfyui_version`, `comfyui_pid`, `gpu_clock_mhz_median`, `workflow_sha256`, `host_memory_before/after`（`ram_load_pct / ram_avail_mb / pagefile_used_mb`）, `stage_timings_s`, `peak_vram_mb`, `l2_metrics`, `l3_metrics`, `verdict`。
- **Dev Set（1 条）**：`seed 42`，`anchor_portrait.png + anchor_scene_s1.png`，1344×768 / 124 帧，CO Hybrid + 8-step Turbo LoRA。
- **Frozen Eval Set（3 条盲测，调参期严禁特调）**：`Eval-Motion`（大动作）、`Eval-Audio`（强人声/口型）、`Eval-Long`（243–277 帧 `~70k+ tokens`）。

---

## §7 分阶段研发、实测台账与执行任务书

### Milestone 0 · 工程基建与黑盒剖检 — **已完成 ✅**
- [x] 独立仓 + Junction + `core/contracts.py` + `adapters/h3_layout.py` + 零热路径同步重构 + `cache_mode="none"` 双算修复。
- [x] 真实瀑布图（`456.4s` SDPA：`attn 327.0s / linear 37.7s / norm 0.04s / dit_other 37.5s / TE 17.8s / VAE 31.0s`；`255.6s` Kitchen：`attn 131.7s / linear 38.6s / dit_other 37.7s`）。
- [x] `run_prompt.py` ABA+manifest（12s settle）+ `runs/snap_sdpa/step{0,3,5,7}.pt` + `tools/l2_eval.py`（自对照 `0.00000`）+ `quality_gate.py` 4 维 CPU 音频门 + 105 单测全绿。

### Milestone 1 · Step-Adaptive Kitchen INT8 — **评估收口 ⏸**
- `[实测 · 干净同进程]` Step 3：`video v=0.0444 / x0=0.0586`、`audio v=0.0199 / x0=0.0542`；Step 5：`video v=0.0234 / x0=0.0286`、`audio v=0.0166 / x0=0.0330`；整片 `284s`（`1.52×`）。
- `[结论]` 音频质量优于已过门 M2A 锚点，但速度落后 M2A ~50–90s，退出主线；其 **Step 0 稠密 Kitchen** 复用为 M2A 的 `S0-A` 提速消融。

### Milestone 2A · Video-First Exact Sink + Content Reblock — **封板收口 🚀**
- **已验证真机台账**：
  - L1 Gate A：`15.66×` 提速、直写 `parity=0.0`、3-Run `leak=0`、`74k/82k` 全有限 ✅。
  - 第 1.5 步同进程干净 L2：`all_exact=0.00000`；`1b` 单层 `block 49` 音频 `v=0.0138/x0=0.0383` 证 `sink_q` 干净；`1a` 全精确地板 `video 0.0383 / audio 0.0245`；官方 `Reblock q_reuse_k (0.20)` `video 0.0832/0.0506`（相对无 Reblock `0.143` 纯稀疏误差腰斩 50%）。
  - 第 2 步同进程 L3：
    - 官方全稀疏（`warmup=0`）：`194.1s vs 435.9s (2.25×)`，音频 4/4 PASS、盲测 PASS，但运动 `0.839 FAIL`、DINOv2 scene `+0.0262 FAIL`；
    - **`warmup1`（Step 0 精确 SDPA + Steps 1..7 Reblock）**：**`237s vs 466s (1.97×)`，运动 `1.025 PASS`、身份 DINOv2+CLIP-I 双 PASS、校准后音频 4/4 PASS（transient `0`）、盲测 PASS → 轨 B 全过 ✅！**
- **本阶段封板执行清单（预计 0.5 天）**：
  1. 落盘本文第二部分全部整合代码，跑通 **L0**（`111+` 单测全绿 + `ruff` + `test_audio_gate_calibration`）。
  2. 跑 **L2 同进程消融**（强制现场 `v_ref_live`，约 5 分钟）：
     - ① `content_reblock + reuse=1`（验证与官方 Reblock 对齐）；
     - ② `content_reblock + reuse=2`（验收复用增损 `Δv_RelL2 ≤ 0.005`）；
     - ③ **高 ROI 试探 S0-A / S0-B**：`Step 0 exact_backend="kitchen"`（预期再省 `~24.5s`）与 `step_topk_overrides="0:0.50,6:0.20,7:0.25"`（配 `default_topk=0.15`）。
  3. 挑最优过门配置跑 **1 轮同进程 L3 ABA**（轮间 `30s` 冷却 + 宿主机 RAM/Pagefile 采点）+ **MOSS 30-step strict 回归**，正式封版 M2A。

### Milestone 2B + 3 · `block_sparse_sage2` & SparsePR — **正式短路止损 ⛔**
- 鉴于 M2A 已达 `~2.0×–2.2×` 且过全部轨 B 四维门，不再消耗 0.5–1 天啃无 Reblock 的 `block_sparse_sage2` 与 SparsePR，全员火力转入 M4。

### Milestone 4 · 非 Attention `~129s` 与 32 GB 分页漂移歼灭战（下一主战场）
1. **M4A-0（前置 15 分钟诊断）**：在 `tools/profile_h3.py` 补测 `qkv_proj` / `out_proj` / `prefetch_queue_pop` / `FinalLayer` / `SwiGLU` 耗时，彻底拆清 **`37.6s dit_other`** 黑洞并对照宿主机 RAM 换页指标。
2. **M4A-1（免费午餐）**：对 `video` 切片（92%）接入 `comfy_kitchen.int8_linear_rms_modulated` 与 `rms_gated_residual`（无损省 `~4–8s`）。
3. **M4A-2（主攻 129s 墙 + 分页漂移）**：将 `mlp.fc1/fc2`（或全量）切至 `scaled_mm_nvfp4 / w4a8_int8_linear`，把模型压至 `≤ 12 GB` 后重评关闭 `--disable-smart-memory` + TE 驱逐（目标省 `~50–80s`，总耗时冲 `~125–155s`）。
4. **M4B / M4C / M4D（正交极限分支）**：Coarse-to-Fine 两段隐空间（`~95–125s`）/ LIPAR 中间层静态块合并（`12–18s`）/ **仅限 Step 2, 4** 的 FoCa/Spectrum 视频流预测（严禁触碰 Step 6/7！）。

### Milestone 5 & Stage 4
- Dev + 3 盲测集（`Eval-Motion / Eval-Audio / Eval-Long`）全量 ABA + MOSS 30-step strict 回归 + 只读审计封版 v1.0；Stage 4 推进 On-Policy Sparse LoRA / RT-Lynx / SVDQuant-LoRA。

---

## §8 防跑偏治理与停车场

1. **正交变量隔离**：每次正式 L3 只动 1 个变量，填写瀑布归因增量表。
2. **停车场**：SageAttention3 (NVFP4)、CodecOPSD 官方全栈 / 6-ref / VLM pruning、VDN-H3 / FastH3-Omni 权重下载、FA4 / ncnn Vulkan、已止损的 M2B (`block_sparse_sage2`) 与 M3 (SparsePR)。

---

## §9 附录：关键一手文献与本地证据索引

- **本地全账**：`H:\DSH\Wiki\ComfyUI协同加速器-H3探索路线与实测全账.md`
- **H3 底模与参考源码**：`I:\ComfyUI\comfy\ldm\minimax\model.py`、`I:\ComfyUI\custom_nodes\ComfyUI-Spark-H3\comfyui_backend.py`
- **关键论文**：SparsePR (`arXiv:2608.18484`) · MC-Sparse (`arXiv:2610.06801`) · DecoupAttn (`arXiv:2611.05917`) · CodecOPSD (`arXiv:2611.31184`) · Spectrum (`arXiv:2603.01623`) · FoCa (`arXiv:2508.16211`) · LIPAR (`arXiv:2603.05811`) · PCRG (`arXiv:2611.22717`) · RT-Lynx (`arXiv:2605.26632`) · Sol-Attn (`arXiv:2607.24027`) · BLADE (`arXiv:2508.10774`) · VideoDeltaNet (`arXiv:2609.20744`)[cite: 2, 3, 6]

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
