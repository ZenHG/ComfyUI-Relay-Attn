# ComfyUI-CollaborativeAttention · 通天之路工业级研发、测试与验收总计划（RD_PLAN v2.0）

> **版本**：**v2.0（2026-11-28 红队审校校准版）**
> **文档性质**：唯一工程实施与验收总纲（Single Source of Truth）。
> **代码真源**：`H:\ComfyUI-CollaborativeAttention`（ComfyUI 通过 NTFS Directory Junction `I:\ComfyUI\custom_nodes\ComfyUI-CollaborativeAttention` 挂载）。
> **历史全账**：`H:\DSH\Wiki\ComfyUI协同加速器-H3探索路线与实测全账.md`（92 张图 / 97 次实测 / 31 份质量报告完整归档）。
> **证据口径**：`[资料]` 外部论文/源码；`[实测]` 本机可复跑观测值；`[综合]` / `[推导]` 基于前两者的工程推导。

---

## §1 项目目标、范围与核心红线

### 1.1 终局目标

构建一个**模型无关（Model-Agnostic）、可组合多层注意力与系统后端、以双轨科学质量门控为底线**的通用 ComfyUI 协同加速器，并在至少两个异构模型家族上同时证明可复现加速与可验收画质：

1. **图像高步数家族（MOSSImage R4 / 30-step / CFG 3 / 1024²）**：
   - `[实测]` 当前基线 `112.516s` → 自研 strict residual-window `104.500s`（`SSIM 1.000 / PSNR inf / LPIPS 0.000`）。
   - **回归红线**：任何核心重构与新特性合入，严禁破坏 MOSS 严格像素闭环。
2. **音视频单流长序列家族（MiniMax H3 corrected Ref2V / 8-step DualClock + Turbo LoRA / 1344×768 / 124 帧）**：
   - `[实测]` 当前 SDPA 基线 `446.734s`（同进程 Kitchen exact `241.765s = 1.85×`，Sage exact `260.594s = 1.71×`）。
   - **阶段目标（v2.0 物理下界校准）**：
     - **M1（混合精度诊断与基线）**：`446.7s → ~288–305s`（`1.46×–1.55×`，Step 0/7 SDPA + Step 1..6 Kitchen，受 $241.8 + \frac{2}{8}\times 204.9 = 293.0\text{s}$ 物理下界锁定），仅跑 **1 臂** L3 验证首末步锁死假设。
     - **M2A（Video-First Exact Sink + `spark_attn` 主线）**：`446.7s → ~175–218s`（`2.05×–2.55×`，视 Step 0/7 选 SDPA 或 Kitchen 而定）。
     - **M2B + M3（`block_sparse_sage2` + 块级 SparsePR 联合离线证伪）**：仅在 L1+L2 同时优于 M2A 时合入；目标 `~165–195s`（`0 MB` 跨步显存）。
     - **M4（NVFP4/W4A8 瘦身 + 融合算子 / Step 2,4 预测 / 两段隐空间）**：`~95–145s`（`3.1×–4.7×` Training-Free 极值）。
     - **Stage 4（v2.0 长期）**：Training-Aware On-Policy LoRA Co-Adaptation，冲击 `6×–10×`。

### 1.2 不可违背的工程红线

1. **核心层绝对模型无关**：`core/` 与核心模块（`backends.py` / `policy.py` / `residual.py` / `runtime.py` / `nodes.py`）**禁止出现** `minimax`、`h3`、`moss`、`qwen`、`wan`、`spark` 等模型名分支；所有模型专属拓扑（如 `MiniMaxH3Layout`）必须隔离在 `adapters/` 下，通过标准契约向核心提供元数据。
2. **RTX 5070 11.91 GiB 显存硬约束**：任何新建优化器/缓存/重建器，新增常驻 + 瞬时峰值显存增量必须 `≤ 300 MB`；严禁出现任何与层数 $L$ 线性增长的全序列缓存，严禁在 `override()` 中持有 1.74 GB 双份 QKV 副本。
3. **热路径零隐式同步**：`override()` 及单步前向热路径内禁止调用 `.item()`、`.cpu()`、`.tolist()`、`.unique()`、`.equal()` 或无保护 `print()` 触发 GPU→CPU 流水线同步。
4. **负结果永久保留**：所有失败实验、回退率、OOM、降速记录必须写入台账，严禁删改负数据或放水门禁以换取“假绿”。
5. **同进程 ABA 实测纪律**：ComfyUI 进程重启会改变数值路径（`[实测]` 同 SDPA 跨进程可产生 `SSIM 0.8333` 漂移）。所有正式端到端 A/B 必须在**同一 ComfyUI 进程**内按 `Baseline → Candidate → Baseline` 顺序执行，每次前后 `--free-before --free-after`。

---

## §2 第一性原理物理账本与 6 条已证否禁区

### 2.1 H3 corrected Ref2V 真实计算与显存账本（v2.0 修正）

依据 `I:\ComfyUI\comfy\ldm\minimax\model.py` 源码与 `[实测]` packed layout：

- **模型参数规格（`MiniMaxH3Model`）**：
  - `hidden_size = 5376`，`num_layers = 50`，`num_attention_heads = 56`，`attention_head_dim = 128`（`inner = 7168`），`ffn_hidden_size = 14336`（SwiGLU `fc1` 升维 `2×14336` + `fc2` 降维）。
  - 单层线性层参数量：`qkv(5376×21504) + out(7168×5376) + fc1(5376×28672) + fc2(14336×5376) = 385.35M`，50 层合计 **19.27B**（INT8 权重体积 **20.97 GB** > 11.91 GiB VRAM）。
  - `sigma_shift_video = 12.0`，`sigma_shift_audio = 3.0`，8 NFE = `400` 次 `DiTBlock` 调用。
- **主负载序列分布（1344×768 / 124 帧 / 2 张参考图）**：
  - `[实测]` `text = 1446` + `ref_img = 1393 (3.44%)` + `audio = 414` + `video = 37296` = **总计 `S = 40,549` tokens**。
  - 非视频条件前缀合计 `3,253` tokens（占 `8.02%`），视频生成主体占 `91.98%`（严格对应 3D 网格 `(T=37, H=24, W=42)`，且 $37,296 = 582\times 64 + 48 = 291\times 128 + 48$）。
- **算力与显存硬账（v2.0 修正，待 M0 块级事件剖析最终标定）**：
  1. **Attention ($O(S^2)$)**：单次约 $4 \times 56 \times 40549^2 \times 128 \approx 47.14\text{ TFLOPs}$，400 次合计 **18,856 TFLOPs**。
     - `[推导]` 按 `N=16384` 缩放与同进程实测差值（`446.7s - 241.8s = 204.9s`），**BF16 SDPA Attention 占 `~315–325s`（~71%）**，**Kitchen INT8 Attention 占 `~115–125s`**。
  2. **非 Attention（FFN/QKV Linear + 20.97 GB Offload + TE + VAE）**：
     - 400 次线性计算约 **12,500 TFLOPs** + 20.97 GB 权重搬运 + TE/VAE 合计 **`~120–130s`（~29%）**。M0 必须在 `DiTBlock` 内插桩精确拆分 `attn_s / linear_offload_s / norm_adaln_s`。
  3. **跨步全量残差显存墙**：
     - 单块输出张量 `40,549 × 7,168 × 2B = 581.3 MB`（BF16）。50 层全量跨步缓存需要 **29.07 GB**（FP8 仍需 **14.5 GB** > 11.91 GiB）。

### 2.2 为什么 `SSIM ≥ 0.99` 在 H3 8-step 上是“伪死刑尺”

`[实测]` 来自 `I:\tmp\nosession-20261125\` 两份真实质量日志的铁证：

| 对照组 | 耗时/提速 | 族 1：像素对齐（SSIM / PSNR / LPIPS） | 族 2/3：视频物理运动与连贯性 |
|---|---|---|---|
| **同为 100% 精确 SDPA**（仅 async 2 vs 4 / 跨进程，`ref2v_async2_vs_async4.quality.txt`） | `1.00×` | `SSIM 0.8333` / `PSNR 23.16 dB` / `LPIPS 0.1420` | 帧间 MAD `1.001×` · 抖动 `1.001×` · 光流残差 `0.997×` · 残差/运动量 `0.968×` |
| **同进程 Kitchen INT8 vs SDPA**（`ref2v_exact_rerun_baseline_kitchen.quality.txt`） | `1.85×` (`446.7s→241.8s`) | `SSIM 0.7534` / `PSNR 19.75 dB` / `LPIPS 0.2323` | 帧间 MAD `1.007×` · 抖动 `1.008×` · 光流残差 `1.008×` · 运动量 `0.935×` · 残差/运动量 `1.061×` |

`[综合]` 结论：在 `sigma_shift=12.0` + 8 步大跨度 Euler ODE（终态 $\sigma_7 = 0.6316$）下，50 层非线性会把极微小的算子舍入差异放大为**混沌轨迹分叉**（像素位移几像素，但物理运动/画质完整）。像素 `SSIM ≥ 0.99` 对 MOSS 30-step 图像有效，但在 H3 8-step 上会连完全精确的 SDPA 自己都判死刑，必须升级为**双轨科学质量门**（见 §5）。

### 2.3 锁死的 6 条已证否禁区（严禁重踩）

1. **禁止用像素 `SSIM ≥ 0.99` 一票否决 H3 8-step 跨核方案**（已被同 SDPA 漂移 `0.8333` 证否）。
2. **禁止在 12GB 卡上做 H3 50 层全量跨步 Residual Cache**（`29.07 GB` BF16 / `14.5 GB` FP8 物理必 OOM，且 8 步离线校准选中 `0/250`）。
3. **禁止对 H3 单流双向 `text/ref` 做跨步静态 K/V Cache**（`[实测]` reference-only reuse `SSIM 0.7127` 且仅快 `2.8%`；`[资料]` CodecOPSD Appendix C.2.3 明确指出 ref attend noise）。
4. **禁止用 1D 序列索引窗跑 3D 展平视频**（`[实测]` window128/2048 SSIM `0.702/0.766`，斩断跨帧与前端条件）。
5. **禁止在 2 图 Ref2V（ref 仅占 3.44%）+ CO Hybrid 上继续死磕 CodecOPSD**（分母过小，LoRA 转换与 VLM/底模错配）。
6. **禁止在 20.97 GB INT8 模型 + 12GB VRAM 下移除 `--disable-smart-memory`**（`[实测]` 曾导致 `430s vs 386s` 倒退 `-11%`；仅当模型瘦身至 `≤ 12 GB` 后才允许重测）。

---

## §3 置信度矩阵与自审风险登记册（Risk Register）

### 3.1 阶段置信度评估

| 里程碑 | 核心目标 | 置信度 | 拆分评估与关键不确定性 |
|---|---|---:|---|
| **M0** | 工程迁仓 + Junction + 清 `.item()` + 修双算 Bug + 剖检 + L0–L2 基建 | **95%** | 纯确定性工程工作；核心地基与 AST 门禁已验证。 |
| **M1** | Step-Adaptive 混合精度（1 臂 L3：`Step 0/7 SDPA + Step 1..6 Kitchen`） | **70%** | 速度受下界 `293.0s` 锁定（`~288–305s`）；验证首末步锁死假设是否有效拉回轨迹。 |
| **M2A** | Video-First Exact Sink + 分块 QKV Producer + `spark_attn` | **85%** | `[实测]` `spark_attn` 已验证 SM120 可运行，Video-First 契约已完全对齐。 |
| **M2B + M3** | `block_sparse_sage2`（3D Morton + `<1.1 ms` 路由）+ 块级 Eager SparsePR | **60%** | 需在 L1+L2 联合 PK M2A；不赢即打包止损，零沉没成本。 |
| **M4A** | `int8_linear_rms_modulated`（`4–8s`）+ NVFP4/W4A8 FFN 瘦身进 12GB | **70%** | 融合核为无损甜点；主提速依赖将 20.97 GB 压至 `≤ 12 GB` 并重评 smart-memory。 |
| **M4B/C/D** | Coarse-to-Fine 两段隐空间 / LIPAR 中间层静态块合并 / Step 2,4 特征预测 | **55–65%** | 独立正交分支；严禁在 Step 6/7（$\Delta\sigma=0.168 / 0.632$）做跨步预测。 |
| **M5** | 双家族回归 + 盲测集终验 + v1.0 发布 | **90%** | 只要 M1–M4 任一主线过门即可按规范收口。 |
| **Stage 4** | Training-Aware On-Policy LoRA Co-Adaptation（6×–10×） | **80% / 30%** | 行业方向确定度 `80%`，受限于本地 12GB 训练算力（`30%`），列为长期演进。 |

### 3.2 技术风险与强制缓解措施（R1–R8）

| 编号 | 风险点 | 位置/证据 | 缓解措施（对应里程碑） |
|---|---|---|---|
| **R1** | **热路径 `.item()` / `.unique()` 同步杀手** | `runtime.py:55`、`residual.py:15,22`、`nodes.py:294` | M0 用 `unet_function_wrapper` 每步读 1 次 `sigma`，block 内零 `.item()`；`select_probe_indices` 改为纯整数步长公式；L0 AST 静态拦截。 |
| **R2** | **原序前缀截断破坏 3D 网格与 `spark_attn` 契约** | `model.py` `PackedLayout`（`3253 + 37296`） | 废除原序截断，M2A 采用 **Canonical Video-First** 布局，对齐到 `lcm(64,128)=128`（`37,248`），`sink_blocks=[582, 634]`、`video_start=3253`。 |
| **R3** | **SparsePR 与 `spark_attn(reweight=True)` 误差重叠** | `arXiv:2608.18484` + `spark_attn` 质心重加权 | M3 优先配对无尾部补偿的 `block_sparse_sage2`（M2B）或 `spark(reweight=False)`，在 L2 联合 PK M2A。 |
| **R4** | **AIMDO `malloc_graph` 寿命崩溃** | `model.py:686-700`、历史 `aimdo` 报错 | 所有持久/缓存/分块 QKV 分配必须包裹在 `pause_malloc_graph()` 中；L1 强制跑 3 次同进程重复检验（`Δpeak ≤ 50 MB`）。 |
| **R5** | **Blackwell SM120 Sage 长序列崩点** | `thu-ml/SageAttention#382`（`~73,856 tokens`） | 禁用 Sage3 `per_block_mean=True`；`block_sparse_sage2` 锁死 `pvthreshd=1_000_000.0`；L1 强制覆盖 `S=40549 / 73856 / 81920`。 |
| **R6** | **单 seed (`42`) 过拟合** | 历史全账 §4.5 | M0 起冻结 1 条开发集 + 3 条盲测集（大动作 / 强人声 / 长序列）。 |
| **R7** | **`nodes.py:293` 子串误判导致 `cache_mode="none"` 双算与残差泄漏** | `nodes.py:293,313-315`（`"residual_window" in "residual_window_without_residual"`） | M0 精确判断 `cache_mode == "residual" and method == "residual_window"`，无缓存模式回退直接返回 `exact_out`。 |
| **R8** | **在 `override()` 内转 `BTHD` 引发 `+1.74 GB` QKV 双副本 OOM** | `model.py:173-199` | M2A/M2B 必须在 `adapters/` 层通过 **分块 QKV Producer（`chunk=16384`）+ `pause_malloc_graph()`** 物化重排，严禁在 `override()` 持有双副本。 |

---

## §4 架构契约与代码改造蓝图（Model-Agnostic Core）

### 4.1 冻结核心契约（`core/contracts.py` 与 `adapters/h3_layout.py`）

- **`SegmentSpec` & `CanonicalBlockPlan`**：
  - `SegmentSpec.build_canonical_plan(block_size=64, q_block_size=128, use_morton_3d=False, align_to_q_block=True)` 强制输出 **Canonical Video-First** 排列：`[aligned_sparse (0..37248) | sparse_tail (37248..37296) | non_sparse_sinks (37296..40549)]`，按 `lcm(64, 128)=128` 向下取整确定完整稀疏区，尾部余量与全部条件/音频合并为精确尾块 `sink_block_range = (582, 634)`、`sink_q_block_range = (291, 317)`。
  - `morton_order_3d(t, h, w)`：纯整数 CPU 计算（已全值验证 65,536 16-bit 位交错），仅当 `use_morton_3d=False` 时启用 `direct_sparse_start=3253` 输出直写。
- **`BlockAttentionAdapter` & 分块 QKV Producer**：
  - 长序列稀疏后端（M2A/M2B）在适配层接入块级回调，使用 **分块 QKV Producer（`chunk=16384`）+ `pause_malloc_graph()`** 将重排融合进 QKV 物化，严禁持有 `1.74 GB` 双份 QKV 副本。
- **`DispatchPlan` / `ResidualCorrector` / `TelemetrySink`**：
  - `TelemetrySink` 内部仅用 Python int 与预分配静态 GPU 误差 buffer（`max_error_events=4096`），仅在采样完全结束后的冷路径 `read_errors_cold()` / `last_error_cold()` 读取。

### 4.2 本机已验证 SM120 内核契约（v2.0 修订）

1. **探针引擎锁定为原生 BF16 SDPA**：`P=64/128` 矩形探针属访存受限，原生 BF16 SDPA 仅需 `~2.5 ms` 与 `~5 MB` 瞬时显存且提供无量化误差真值；**禁止用 `comfy_kitchen.int8_attention` 跑探针**（会触发全长 K/V 动态量化，暴增 `+581 MB` 显存与 INT8 噪声）。
2. **`spark_h3_kitchen.backends.cuda.spark_attn` Video-First 契约**：输入必须为 Video-First 连续 `BTHD`（`BF16, head_dim=128`）；H3 传 `video_tokens=37296, sink_blocks=[582, 634], sink_q=[582, 634], video_start=3253`（启用输出直写回原序）。
3. **`spas_sage_attn.block_sparse_sage2_attn_cuda` SM120 防崩契约**：`HND` 布局，`mask_id` 形状 `[1, 56, ceil(N_q/128), ceil(N_k/64)]`（`int8`），锁死 `smooth_k=True, pvthreshd=1_000_000.0, attention_sink=False`；强制校验 `(mask_id.sum(dim=-1) >= 1).all()`；全局禁用 Sage3 `per_block_mean=True`；L1 强制覆盖 `S=40549 / 73856 / 81920`。

---

## §5 四级漏斗式验证体系与双轨质量门（L0 / L1 / L2 / L3）

严禁未经 L0–L2 过滤直接提交 15 分钟的 L3 全片运行。每一级必须硬门放行：

| 层级 | 单次耗时 | 验证范围 | 放行硬门槛（Go Criteria） |
|---|---:|---|---|
| **L0 · 静态与契约门** | `< 5s` | 全部 `unittest` + `py_compile` + 非 64 对齐边界测试 + AST 零模型名/热路径零同步扫描 | `100%` 全绿，0 同步调用 |
| **L1 · 真实形状与 AIMDO 门** | `< 30s` | 锁死真实张量形状 `(1, 56, 40549, 128)` 及长序列 `73856 / 81920`，CUDA Event 计时 + `max_memory_allocated` + **同进程 3 次连续运行** | Attention 净提速 `≥ 1.50×`；峰值增量 `≤ 300 MB`；**3-Run 泄漏 `Δpeak ≤ 50 MB` 且零 AIMDO 报错**；74k/82k 全有限 |
| **L2 · 轨 A 四锚点双指标门** | `< 60s` | 加载冻结的真实 Ref2V **`Step 0 / 3 / 5 / 7`**（$\sigma_v = 1.000 / 0.952 / 0.878 / 0.632$），同时评估速度场 $v$ 与单步预测 $\hat{x}_0 = x_t - \sigma_t v_\theta$ | 见下方分段硬门；**Audio `rel_l2 > 0.035` 独立一票否决** |
| **L3 · 轨 B 同进程 ABA 门** | `~15 min` | 同进程 `Baseline → Candidate → Baseline` 三明治运行（1344×768 / 124 帧 / 24fps），覆盖 Dev + Blind Eval 用例 | 见 §5.1 轨 B 四维门 + 排除 ±5% 锁频抖动 |

### 5.0 轨 A 分段硬门槛（`Step 0 / 3 / 5 / 7`）

- **Step 0 ($\sigma_v = 1.000, \Delta\sigma_0 = 0.0118$)**：M1/M2 默认锁死 SDPA；若被加速，门槛 `v_RelL2 ≤ 0.015`、`x0_RelL2 ≤ 0.025`、`CosSim ≥ 0.9995`。
- **Step 1–5（稀疏主力区）**：
  - Video：`v_CosSim ≥ 0.997`、`v_RelL2 ≤ 0.045`、`x0_RelL2 ≤ 0.080`；
  - Audio：`v_CosSim ≥ 0.998`、`v_RelL2 ≤ 0.030`、`x0_RelL2 ≤ 0.045`（`> 0.035` 独立一票否决）。
- **Step 6–7（大步长终态区，$\sigma_7 = 0.6316, \Delta\sigma_7 = 0.6316$）**：M1/M2 默认 Step 7 锁死 SDPA；若被近似，强制收紧至 `v_RelL2 ≤ 0.020`、`x0_RelL2 ≤ 0.020`、`CosSim ≥ 0.999`。

### 5.1 轨 B 端到端四维验收门（H3 8-step Ref2V）

1. **时序连贯与运动量门**（`_qab_ab.py` 族 2/3）：`残差 / 运动量` $\in [0.95, 1.08]$；`|flow|` $\ge 0.90 \times \text{Baseline}$。
2. **Ref2V 身份与场景遵循门**：抽帧与 `anchor_portrait.png` / `anchor_scene_s1.png` 计算 DINOv2 或 CLIP-I 余弦相似度，相对 Baseline 掉幅 `≤ 0.02`。
3. **H3 立体声音频四维门（纯 CPU `< 0.2s`）**：
   - 相位与声场：`|ΔMS_dB| ≤ 3.0 dB`，无单声道塌缩，反相帧（`ICC < -0.2`）增幅 `≤ 2%`；
   - 金属音检测：4–16 kHz `|ΔHFR| ≤ 2.5 dB`、`|ΔSFM| ≤ 0.15`、Log-Mel 相关性 `≥ 0.95`；
   - 瞬态爆音/滴声：1 kHz 高通 20 ms 局部波峰因数超阈新增 `= 0`，窄带峰中位比 `> 25 dB` 滴声新增 `= 0`，采样峰 `≤ 0 dBFS`（`h3qc.py`）；
   - 音画微延迟：24 fps 音频起始包络互相关峰值滞后 `|Δτ_aud| ≤ 2 frames`（`≈ 83 ms`）。
4. **匿名盲测目检**：自动门全绿后生成左右分屏或随机编号 A/B 视频，盲审五问签字通过。
5. **跨模型回归红线（MOSS 30-step）**：`SSIM ≥ 0.99`、`PSNR ≥ 36 dB`、`LPIPS ≤ 0.02`（`104.500s / SSIM 1.000`）。

---

## §6 实验计量学、显存红线与可追溯契约

### 6.1 强制 `run_manifest.json` 规范

升级 `run_prompt.py`，每次正式测试自动产出 `.manifest.json`（含 `git_sha`, `git_dirty`, `comfyui_version`, `comfyui_pid`, `gpu_clock_mhz_median`, `workflow_sha256`, `stage_timings_s` [`text_encode / model_load_or_offload / dit_sampling (attn_s, linear_offload_s, norm_adaln_s) / vae_decode / total_wall`], `peak_vram_mb`, `l2_metrics`, `l3_metrics`, `verdict`）。

### 6.2 Dev Set 与 Frozen Eval Set

- **Dev Set（1 条）**：`seed 42`，`anchor_portrait.png` + `anchor_scene_s1.png`，1344×768 / 124 帧，CO Hybrid + 8-step Turbo LoRA。
- **Frozen Eval Set（3 条盲测，调参期严禁特调）**：`Eval-Motion`（大动作）、`Eval-Audio`（强人声/口型）、`Eval-Long`（243–277 帧 `~70k+ tokens`）。

---

## §7 分阶段研发、测试与验收任务书（M0 → M5 + Stage 4）

### Milestone 0 · 工程基建与黑盒剖检（预计 0.5 天）

- **目标**：消灭双副本漂移、热路径同步与 `cache_mode="none"` 双算 Bug；拿到 446s/241s 内部瀑布图；建成 L0–L2 基建。
- **交付清单**：
  - [x] 建立独立 Git 仓 `H:\ComfyUI-CollaborativeAttention` 并挂载 Junction 至 ComfyUI。
  - [x] 落盘 `RD_PLAN.md v2.0` 并在 Wiki 挂入口。
  - [x] 落地 `core/contracts.py`、`adapters/h3_layout.py` 与 `tests/test_canonical_alignment.py`（Canonical Video-First + 3D Morton + 分块 QKV Producer + AST 零同步门禁）。
  - [x] 使用 `set_model_unet_function_wrapper` 重构 `runtime.py` `StepTracker`（每步 1 次 `sigma` 读取，block 内零 `.item()`）；修复 `nodes.py` `cache_mode="none"` 回退双算与残差泄漏；`backends.py` 加 `pause_malloc_graph()`；`residual.py` 移除 `.unique()`。
  - [x] 落地 `tools/profile_h3.py`（WebSocket + `DiTBlock` 内 CUDA Event 拆分 `TE / Offload+Linear / Attention / Norm+AdaLN / VAE`），在当前 SDPA（~446s）与 Kitchen（~241s）上跑出真实瀑布图。
      - `[实测 2026-11-28]` SDPA `456.4s`：attn `327.0s` / linear `37.7s` / norm `0.04s` / TE `17.8s` / VAE `31.0s`；Kitchen `255.6s`：attn `131.7s` / linear `38.6s` / TE `14.9s` / VAE `27.3s`（attn 2.48×，linear 不变）。
  - [x] 升级 `run_prompt.py` 支持 ABA 三明治运行与 `.manifest.json` 自动落盘（git/gpu/stage timings；`/free` 后 settle 12s 让 worker 处理 `free_memory` 清执行缓存）。
  - [x] 捕获 Dev Set `Step 0 / 3 / 5 / 7` 真实快照（`runs/snap_sdpa/step{0,3,5,7}.pt`），建成 `tools/l2_eval.py`（轨 A 分段 $\hat{x}_0$ 门）与 `quality_gate.py` 4 维 CPU 音频门。
      - `[实测 2026-11-28]` L2 自对照 `CosSim=1.000000 / RelL2=0.00000`（4 步×视频/音频，秒级）。
- **验收门**：L0 `96+` 单测全绿；`profile_h3.py` 输出无缺失阶段；L2 脚本在 SDPA 自对照下 `CosSim = 1.000, RelL2 = 0.000`（`< 60s`）。

### Milestone 1 · Step-Adaptive 混合精度快速标定（`≤ 45 min`）

- **目标**：验证「轨迹分叉集中在首/末步」假设，拿到第一个双轨全绿的混合精度基线。
- **执行短路**：先跑 3 分钟 L2 四步锚点误差，再只跑 **1 臂 L3 ABA**（`Step 0/7 SDPA + Step 1..6 Kitchen`，预计 `~288–305s`，下界 `293.0s`）。
- **止损线**：若 L2 显示中间步 Kitchen 本身不达标或 L3 轨 B 不通过，立即停止微调，保留最优锚点策略直接切入 M2A。
  - `[实测 2026-11-28 · M1 负结果]` L2 四锚点（replay 冻结 SDPA x_t）：step0/7 SDPA `RelL2=0`（精确）；step3/5 Kitchen video 过门（v_rel_l2 0.0425/0.0224、x0 0.056/0.027、cos 0.9991/0.9998），但 **audio x0_rel_l2=0.0671/0.0568 > 0.045（且 >0.035 独立否决）**。结论：「首末步锁 SDPA 足以救回轨迹」在 414-token 音频流被证伪（Kitchen INT8 音频 x0 误差过大）。**触发止损：跳过 M1 L3，直接切 M2A**。候选耗时 284s（vs SDPA 433s，1.52×）。

### Milestone 2A · Video-First Exact Sink + `spark_attn` 旗舰主线（预计 0.5–1 天）

- **目标**：最快拿到 `2.05×–2.55×`（`~175–218s`）过门旗舰。
- **核心改动**：通过 `H3LayoutAdapter.chunked_qkv_produce()` + `spark_attn(video_tokens=37296, sink_blocks=[582, 634], sink_q=[582, 634], video_start=3253)` 接入块级稀疏；对比 `Step 0/7 SDPA`（`~215s`）与 `Step 0 SDPA / Step 7 Kitchen`（`~180s`）。
- **验收门**：L0 全绿 → L1（含 3-Run AIMDO 泄漏 + 74k 长序列冒烟）→ L2 四锚点过门 → L3 ABA 过轨 B 四维门。
  - `[待建 2026-11-28]` spark_attn 内核环境就绪（`spark_h3_kitchen` / `spas_sage_attn` / `comfy_kitchen` 均可导入），`H3LayoutAdapter.chunked_qkv_produce()` 已就位；待接线：新增 spark_attn 后端 + 在 override 中按 Canonical Video-First 布局分块物化 QKV 并调用 `spark_attn(video_tokens=37296, sink_blocks=[582,634], sink_q=[582,634], video_start=3253)`。**尚未实现，不伪造数字**。

### Milestone 2B + 3 · `block_sparse_sage2` + 块级 SparsePR 联合离线证伪（预计 0.5 天）

- **目标**：在冻结轨迹（L1 + L2，不盲跑 L3）直接 PK `M2A spark_attn`。
- **技术方案**：
  - **M2B 路由**：3D Morton 重排融合进分块 QKV Producer + 4× 步长下采样粗池化 + Tensor-Core 粗打分（单次 `< 1.1 ms`，2 层跨层复用均摊 `~0.55 ms`）；在 L2 对比 `sink_q_precision="sage"` vs `"bf16"`（保护 414 音频 token）。
  - **M3 块级 Eager SparsePR**：`B_v=582` 个 64-token 块 → 2 轮块级 Spherical K-Means（`G=8` 组）→ 分层探针 `P=128` 走 **原生 BF16 SDPA**（`~2.5 ms / ~5 MB`）→ 形式 B 加权岭回归 → 块级原位 `mul_+add_`（单层合计 `~8.3 ms / ~42 MB`）。
  - **L2 三臂消融**：`block_sparse_sage2 + SparsePR` vs `spark(reweight=False) + SparsePR` vs `M2A spark(reweight=True)`。
- **硬止损线**：若 L1+L2 未能在「速度更低 **且** L2 Video/Audio RelL2 不劣于 M2A」上同时击败 M2A，**打包同时终止 M2B 与 M3**，零沉没成本切入 M4。

### Milestone 4 · Attention 之外的 ~120s 歼灭战（按 M0 瀑布图决策）

严格单变量正交推进，区分 **Training-Free** 与 **Stage 4**：
- **M4A-1（立即可测 · 免费午餐）**：对 `video` 切片（92%）接入 `comfy_kitchen.int8_linear_rms_modulated` 与 `rms_gated_residual`（预期无损省 `~4–8s`）。
- **M4A-2（立即可测 · 主攻 120s 墙）**：将占线性算力 60% 的 `mlp.fc1/fc2`（或全量）切至 `scaled_mm_nvfp4 / w4a8_int8_linear`，模型瘦身至 `≤ 12 GB` 后重评关闭 `--disable-smart-memory` + TE 驱逐（预期省 `~40–65s`）。
- **M4B（立即可测 · 极限提速分支）**：Coarse-to-Fine 两段隐空间（`0.5×` 定运动构图 → Latent Upscale → 2–3 步高分精修，目标 `~95–125s`），独立过 Ref2V 身份与音频门。
- **M4C / M4D（立即可测 · 轻量增补）**：仅当 M4A 未达标时，于 L2 测试 **LIPAR 式中间层（blocks 10..39）跨帧静态块合并**（预计省 `12–18s`）或 **仅限 Step 2 / Step 4（$\Delta\sigma=0.015 / 0.029$）的 FoCa/Spectrum 视频流预测**（严禁触碰 Step 6/7！预计省 `20–40s`）。

### Milestone 5 · 跨模型回归与盲测终验发布（预计 0.5 天）

- Dev Set + Frozen Eval Set（`Eval-Motion / Eval-Audio / Eval-Long`）全量 ABA 跑通 + 匿名盲测签字；
- **MOSSImage 30-step strict 回归通过**（`SSIM ≥ 0.99, PSNR ≥ 36 dB, LPIPS ≤ 0.02`）；
- 只读独立审计 + 更新 `VALIDATION.md` 与 Wiki 入口，封版 v1.0。

### Stage 4 · 长期演进（v2.0 Horizon）

- RT-Lynx 2:4 激活稀疏 + LoRA、`scaled_mm_svdquant_w4a4` 量化补偿 LoRA、On-Policy Sparse LoRA Co-Adaptation（BLADE / CodecOPSD 范式），以及跟进 **FastH3-VSA / LightX2V Turbo-SLA / VDN-H3**，冲击 `6×–10×`。

---

## §8 防跑偏治理、正交变量隔离与停车场

1. **正交变量隔离**：每次正式实验只动 1 个变量，必须填写瀑布归因增量表。
2. **停车场（M0–M3 期间严禁触碰）**：SageAttention3 (NVFP4)、CodecOPSD 官方全栈 / 6-ref / VLM pruning、VDN-H3 / FastH3-Omni 权重下载、FA4 / ncnn Vulkan 接入。

---

## §9 附录：关键一手文献与本地证据索引

- **本地全账**：`H:\DSH\Wiki\ComfyUI协同加速器-H3探索路线与实测全账.md`
- **H3 底模源码**：`I:\ComfyUI\comfy\ldm\minimax\model.py`
- **关键论文**：SparsePR (`arXiv:2608.18484`) · MC-Sparse (`arXiv:2610.06801`) · DecoupAttn (`arXiv:2611.05917`) · CodecOPSD (`arXiv:2611.31184`) · Spectrum (`arXiv:2603.01623`) · FoCa (`arXiv:2508.16211`) · LIPAR (`arXiv:2603.05811`) · PCRG (`arXiv:2611.22717`) · RT-Lynx (`arXiv:2605.26632`) · Sol-Attn (`arXiv:2607.24027`) · BLADE (`arXiv:2508.10774`) · VideoDeltaNet (`arXiv:2609.20744`)
