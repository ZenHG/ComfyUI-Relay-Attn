# ComfyUI-CollaborativeAttention · 通天之路工业级研发、测试与验收总计划（RD_PLAN）

> **文档性质**：唯一工程实施与验收总纲（Single Source of Truth）。
> **代码真源**：`H:\ComfyUI-CollaborativeAttention`（ComfyUI 通过 NTFS Directory Junction `I:\ComfyUI\custom_nodes\ComfyUI-CollaborativeAttention` 挂载）。
> **历史全账**：`H:\DSH\Wiki\ComfyUI协同加速器-H3探索路线与实测全账.md`（92 张图 / 97 次实测 / 31 份质量报告完整归档）。
> **证据口径**：`[资料]` 外部论文/源码；`[实测]` 本机可复跑观测值；`[综合]` 基于前两者的工程推导。

---

## §1 项目目标、范围与核心红线

### 1.1 终局目标

构建一个**模型无关（Model-Agnostic）、可组合多层注意力与系统后端、以双轨科学质量门控为底线**的通用 ComfyUI 协同加速器，并在至少两个异构模型家族上同时证明可复现加速与可验收画质：

1. **图像高步数家族（MOSSImage R4 / 30-step / CFG 3 / 1024²）**：
   - `[实测]` 当前基线 `112.516s` → 自研 strict residual-window `104.500s`（`SSIM 1.000 / PSNR inf / LPIPS 0.000`）。
   - **回归红线**：任何核心重构与新特性合入，严禁破坏 MOSS 严格像素闭环。
2. **音视频单流长序列家族（MiniMax H3 corrected Ref2V / 8-step DualClock + Turbo LoRA / 1344×768 / 124 帧）**：
   - `[实测]` 当前 SDPA 基线 `446.734s`（同进程 Kitchen exact `241.765s = 1.85×`，Sage exact `260.594s = 1.71×`）。
   - **阶段目标**：
     - **M1（混合精度调度）**：`446.7s → ~260–290s`（`1.55×–1.70×`），验证首步轨迹锁死假设。
     - **M2（模态保护稀疏核心）**：`446.7s → ~185–215s`（`2.1×–2.4×`），彻底打穿 Attention 算力山头。
     - **M3（SparsePR 瞬时残差重建）**：在 `0 MB` 跨步显存前提下压低稀疏误差 `≥ 30%–60%`，守住双轨门。
     - **M4（系统/量化/多阶段协同）**：冲击 `~95–135s`（`3.3×–4.7×` Training-Free 物理极值）。
     - **Stage 4（v2.0 长期）**：Training-Aware On-Policy LoRA Co-Adaptation，冲击 `6×–10×`。

### 1.2 不可违背的工程红线

1. **核心层绝对模型无关**：`core` 模块（`backends.py` / `policy.py` / `residual.py` / `runtime.py` / `nodes.py`）**禁止出现** `H3`、`MOSS`、`Qwen`、`Wan` 等模型名分支；所有模型专属拓扑（如 `MiniMaxH3Layout`）必须隔离在 `adapters/` 下，通过标准契约向核心提供元数据。
2. **RTX 5070 11.91 GiB 显存硬约束**：任何新建优化器/缓存/重建器，新增常驻 + 瞬时峰值显存增量必须 `≤ 300 MB`；严禁出现任何与层数 $L$ 线性增长的全序列缓存。
3. **热路径零隐式同步**：`override()` 及单步前向热路径内禁止调用 `.item()`、`.cpu()` 或无保护 `print()` 触发 GPU→CPU 流水线同步。
4. **负结果永久保留**：所有失败实验、回退率、OOM、降速记录必须写入台账，严禁删改负数据或放水门禁以换取“假绿”。
5. **同进程 ABA 实测纪律**：ComfyUI 进程重启会改变数值路径（`[实测]` 同 SDPA 跨进程可产生 `SSIM 0.8333` 漂移）。所有正式端到端 A/B 必须在**同一 ComfyUI 进程**内按 `Baseline → Candidate → Baseline` 顺序执行，每次前后 `--free-before --free-after`。

---

## §2 第一性原理物理账本与 6 条已证否禁区

### 2.1 H3 corrected Ref2V 真实计算与显存账本

依据 `I:\ComfyUI\comfy\ldm\minimax\model.py` 源码与 `[实测]` packed layout：

- **模型参数规格（`MiniMaxH3Model`）**：
  - `hidden_size = 5376`，`num_layers = 50`，`num_attention_heads = 56`，`attention_head_dim = 128`（`inner = 7168`），`ffn_hidden_size = 14336`（SwiGLU `fc1` 升维 `2×14336` + `fc2` 降维）。
  - 单层线性层参数量：`qkv(5376×21504) + out(7168×5376) + fc1(5376×28672) + fc2(14336×5376) = 385.35M`，50 层合计 **19.27B**（INT8 权重体积 **20.97 GB** > 11.91 GiB VRAM）。
  - `sigma_shift_video = 12.0`，`sigma_shift_audio = 3.0`，8 NFE = `400` 次 `DiTBlock` 调用。
- **主负载序列分布（1344×768 / 124 帧 / 2 张参考图）**：
  - `[实测]` `text = 1446` + `ref_img = 1393 (3.44%)` + `audio = 414` + `video = 37296` = **总计 `S = 40,549` tokens**。
  - 非视频条件前缀合计 `3,253` tokens（占 `8.02%`），视频生成主体占 `91.98%`。
- **算力与显存硬账**：
  1. **Attention ($O(S^2)$)**：单次约 $4 \times 56 \times 40549^2 \times 128 \approx 47.14\text{ TFLOPs}$，400 次合计 **18,856 TFLOPs**。
     - `[实测]` BF16 SDPA 下约占 `~250–265s`（总耗时 `446.734s` 的 ~58%）；切换 `Kitchen INT8` 后 Attention 被压缩约 205s，总耗时降至 `241.765s`（`1.85×`）。
  2. **FFN/QKV Linear ($O(S \cdot d^2)$) + 12GB Offload + TE + VAE**：
     - 400 次线性计算约 **12,500 TFLOPs** + 20.97 GB 权重反复在 12GB 卡上搬运 + 文本编码/VAE 解码 ≈ **`~170–185s`**。
     - **阿姆达尔定律推论 `[综合]`**：即使把 Attention 压到 `0s`，单靠优化 Attention 的端到端天花板也只有 `~2.2×–2.4×`；要突破 `3×–4×`，M4 必须对 Linear / Offload / 分段步数下手。
  3. **跨步全量残差显存墙**：
     - 单块输出张量 `40,549 × 7,168 × 2B = 581.3 MB`（BF16）。50 层全量跨步缓存需要 **29.07 GB**（FP8 仍需 **14.5 GB** > 11.91 GiB）。

### 2.2 为什么 `SSIM ≥ 0.99` 在 H3 8-step 上是“伪死刑尺”

`[实测]` 来自 `I:\tmp\nosession-20261125\` 两份真实质量日志的铁证：

| 对照组 | 耗时/提速 | 族 1：像素对齐（SSIM / PSNR / LPIPS） | 族 2/3：视频物理运动与连贯性 |
|---|---|---|---|
| **同为 100% 精确 SDPA**（仅 async 2 vs 4 / 跨进程，`ref2v_async2_vs_async4.quality.txt`） | `1.00×` | `SSIM 0.8333` / `PSNR 23.16 dB` / `LPIPS 0.1420` | 帧间 MAD `1.001×` · 抖动 `1.001×` · 光流残差 `0.997×` · 残差/运动量 `0.968×` |
| **同进程 Kitchen INT8 vs SDPA**（`ref2v_exact_rerun_baseline_kitchen.quality.txt`） | `1.85×` (`446.7s→241.8s`) | `SSIM 0.7534` / `PSNR 19.75 dB` / `LPIPS 0.2323` | 帧间 MAD `1.007×` · 抖动 `1.008×` · 光流残差 `1.008×` · 运动量 `0.935×` · 残差/运动量 `1.061×` |

`[综合]` 结论：在 `sigma_shift=12.0` + 8 步大跨度 Euler ODE 下，50 层非线性会把极微小的算子舍入差异放大为**混沌轨迹分叉**（像素位移几像素，但物理运动/画质完整）。像素 `SSIM ≥ 0.99` 对 MOSS 30-step 图像有效，但在 H3 8-step 上会连完全精确的 SDPA 自己都判死刑，必须升级为**双轨科学质量门**（见 §5）。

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
| **M0** | 工程迁仓 + Junction + 清 `.item()` + 分阶段剖析 + L0–L3 基建 | **95%** | 纯确定性工程工作；唯一风险是 `runtime.py` 重构时保持 84 单测全绿。 |
| **M1** | Step-Adaptive 混合精度（首/末步 SDPA + 中间步 Kitchen INT8） | **65%** | 速度必达（`95%`，预计 `~260–290s`）；但单靠首步锁死能把 SSIM 从 `0.75` 拉回到 `0.90+` 属于待证伪假设（`55%`）。 |
| **M2A** | `SegmentSpec` 64-block 对齐 Exact Sink + `spark_attn` 接入 | **85%** | `[实测]` `spark_attn` 已验证 SM120 可运行；主要风险在 ComfyUI 0.46.0 AIMDO `malloc_graph` 交互与边界对齐。 |
| **M2B** | 3D/语义重排 + `block_sparse_sage2`（INT8/FP8 块稀疏） | **60%** | `[实测]` `block_sparse_sage2` SM120 可运行，但需规避 `SageAttention#382` 长序列崩溃与重排耗时。 |
| **M3** | SparsePR 瞬时探针仿射残差重建（0 跨步显存） | **55–60%** | 需完整实现 Response-Coupled 分组 + 加权岭回归；若 Eager Python 分组开销 >5% 或误差降幅 <30% 则触发止损。 |
| **M4A** | W4A8/NVFP4 FFN 瘦身 + 内存/I/O 剖析优化 | **70%** | 依赖盘内兼容 Ref2V 的低比特权重；切底模时必须与 M2/M3 正交隔离。 |
| **M4B** | Coarse-to-Fine 两段隐空间（Latent Upscaler Ref2V） | **55%** | 速度极快（`~90–120s`），但双参考图身份与立体声音画同步在上采样下尚无实测。 |
| **M5** | 双家族回归 + 盲测集终验 + v1.0 发布 | **90%** | 只要 M1–M4 任一主线过门即可按规范收口。 |
| **Stage 4** | Training-Aware On-Policy LoRA Co-Adaptation（6×–10×） | **80% / 30%** | 行业方向确定度 `80%`，但受限于本地 12GB 训练算力（`30%`），列为长期演进。 |

### 3.2 自审暴露的 6 大技术风险与强制缓解措施

| 编号 | 风险点 | 位置/证据 | 缓解措施（对应里程碑） |
|---|---|---|---|
| **R1** | **热路径 `.item()` 同步杀手**：400 次 override 内频繁触发 GPU→CPU 全流水线同步，历史曾虚耗 27% 吞吐 | `runtime.py:55`、`residual.py:22`、`nodes.py:294-307` | M0 改为 step 级缓存 `last_sigma` Tensor 比对或按 step 入口更新一次；L0 增加 AST/正则静态检查禁止热路径 `.item()`/`.cpu()`。 |
| **R2** | **非 64 倍数 Exact Sink 边界错位**：`text+ref+audio = 3253 = 50×64 + 53`，向下取整会把 53 个音频 token 扔进视频稀疏区 | `model.py` `PackedLayout` + `spark_attn` block size 64 | M2A 在 `SegmentSpec` 强制实现 `aligned_sink_block_range()` 向上取整（覆盖至 block 51），并配边界单测锁死。 |
| **R3** | **SparsePR 偷工减料失效**：全局单组仿射无法拟合前景/背景相反方向的残差，且 Eager 聚类易超耗时/显存预算 | `arXiv:2608.18484` 原文 | M3 必须先在 L2 离线脚本对比「全局 vs Response-Coupled 分组」，要求误差降幅 `≥ 30%` 且纯拟合开销 `≤ 5%` 才允许合入。 |
| **R4** | **AIMDO `malloc_graph` 寿命崩溃**：动态申请变长 Mask / Reblock 索引会导致图录制捕获失效 | `model.py:686-700`、历史 `aimdo memory compile error` | M2A/M2B 遵循 `ComfyUI-Spark-H3` 隔离模式，在 L0/L2 强制跑 3 次同进程连续调用验证显存增量 `≤ 50 MB`。 |
| **R5** | **Blackwell SM120 Sage 长序列崩点**：`per_block_mean=True` + 长序列触发 TMA illegal instruction | `thu-ml/SageAttention#382` | M2B 严格使用 `block_sparse_sage2_attn_cuda` 显式传入 `mask_id`，并做 40k/80k tokens 压力冒烟。 |
| **R6** | **单 seed (`42`) 过拟合**：97 次历史实验几乎全部只看同一对参考图和 seed 42 | 历史全账 §4.5 | M0 起冻结 1 条开发集 + 3 条不同场景盲测集（大动作/强人声/长序列），L3 验收必须全过且人工盲审。 |

---

## §4 架构契约与代码改造蓝图（Model-Agnostic Core）

### 4.1 冻结的 4 个核心抽象接口

所有新代码必须遵守以下接口契约，严禁在核心层写死模型判断：

```python
@dataclass(frozen=True)
class SegmentSpec:
    """Model-agnostic sequence layout metadata emitted by adapters/."""
    total_tokens: int
    exact_kv_spans: tuple[tuple[int, int], ...]   # Query 必须精确关注这些 K/V 区间 (如 text/ref/audio)
    exact_q_spans: tuple[tuple[int, int], ...]    # 这些 Query 行必须走全序列 Exact (Pinned Sinks)
    sparse_span: tuple[int, int] | None           # 允许做稀疏/重排的主体区间 (如 target video)
    grid_shape_3d: tuple[int, int, int] | None    # (T, H, W) 用于 3D 空间/Morton 重排
    block_size: int = 64

    def aligned_sink_block_range(self) -> tuple[int, int]:
        """向上对齐覆盖所有非 sparse_span 的连续前缀块 [0, end_block)。"""
        ...

@dataclass(frozen=True)
class DispatchPlan:
    """Per-(step, block) routing decision."""
    exact_backend: str                            # "sdpa" | "kitchen" | "sage" | ...
    approx_backend: str | None                    # None | "spark" | "sparge_reblock" | "window_sparse"
    corrector_mode: str                           # "none" | "cross_step_residual" | "instant_sparse_pr"
    fallback_on_error: bool = True

class ResidualCorrector(Protocol):
    """Pluggable error-correction strategy with explicit VRAM budget."""
    def apply(
        self,
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        heads: int, sparse_out: torch.Tensor, exact_fn: Callable,
        step_idx: int, block_idx: int, spec: SegmentSpec | None,
    ) -> tuple[torch.Tensor, bool]:  # (output, passed_gate)
        ...

@dataclass
class TelemetrySink:
    """Zero-sync runtime telemetry; scalar readout only AFTER sampling finishes."""
    # 计数全部用 Python int 或预分配 GPU buffer；严禁在 block 内调用 .item()
    ...
```

### 4.2 本机已验证 SM120 内核契约（2026-11-28 `[实测]`）

1. **`comfy_kitchen.int8_attention`（Exact INT8 & 低开销 Probe 引擎）**：
   - 签名：`(q, k, v, *, scale=None, attn_mask=None) -> Tensor`，支持 `HND` 布局且**已实测支持矩形 `Q!=K`**（`Q=[1,56,64,128]` × `K,V=[1,56,4096,128]`）。
   - 注意：3D `BSHD` 与 `HND` 头数维度不同，传参前必须确保布局为 `HND`（否则触发 `head count` 校验失败）。
2. **`spark_h3_kitchen.backends.cuda.spark_attn`（SM120 原生稀疏引擎 A）**：
   - 签名：`spark_attn(q, k, v, *, video_tokens, anchor_dtype=torch.float32, topk_ratio=0.1, tau=1.0, ..., sink_blocks=None, sink_q=None, query_permutation=None, key_permutation=None, query_inverse=None, tail_granularity='query', reweight=True, video_start=0)`。
   - 输入布局为 `BTHD`（`[B, S, H, D]`，`BF16`，`head_dim=128`）。
   - **关键契约 `[实测]`**：`sink_blocks` 与 `sink_q` 必须是长度为 2 的区间 `[start_block, end_block)`（例如 `[0, 51]`），而不是逐块列表！且已实测 `video_start > 0` 可正常工作。
3. **`spas_sage_attn.block_sparse_sage2_attn_cuda`（SM120 INT8/FP8 稀疏引擎 B）**：
   - 布局 `HND`，`mask_id` 形状 `[B, H, ceil(S/128), ceil(S/64)]`（`int8`），已实测 SM120 原生可运行。

### 4.3 模块改造清单

- **新增 `core/contracts.py`（或顶层 `contracts.py`）**：定义 `SegmentSpec`、`DispatchPlan`、`ResidualCorrector`、`TelemetrySink`。
- **升级 `adapters/h3_static_kv.py` → `adapters/h3_layout.py`**：从 `transformer_options["minimax_h3_layout"]` 提取 `SegmentSpec` 与 3D `(T, H, W)` 网格坐标，彻底保留无模型名核心边界。
- **重构 `runtime.py` & `residual.py`**：移除热路径 `.item()`；将 `StepTracker` 改为基于张量引用/step 入口更新；`residual.py` 保留 probe 工具并新增 `InstantSparsePRCorrector`。
- **扩展 `backends.py` & `policy.py`**：注册 `"spark"` 与 `"sparge_reblock"` 近似后端；`AttentionPolicy` 支持按 `step_index` 切分 `exact_backend`（用于 M1 混合精度）。
- **新增 `tools/profile_h3.py` & `tools/l2_eval.py`**：WebSocket 逐阶段剖析器 + 轨 A 冻结轨迹单步保真评测器。

---

## §5 四级漏斗式验证体系与双轨质量门（L0 / L1 / L2 / L3）

严禁未经 L0–L2 过滤直接提交 15 分钟的 L3 全片运行。每一级必须硬门放行：

| 层级 | 单次耗时 | 验证范围 | 放行硬门槛（Go Criteria） |
|---|---:|---|---|
| **L0 · 静态与契约门** | `< 5s` | 全部 `unittest` + `ruff` + `py_compile` + 非 64 对齐边界测试 + 热路径零 `.item()`/`.cpu()` 静态扫描 | `100%` 全绿，0 同步调用 |
| **L1 · 真实形状微基准** | `< 30s` | 锁死真实张量形状 `(1, 56, 40549, 128), BF16`（及 HND 等价形状），CUDA Event 10 次预热 + 30 次中位数 + `max_memory_allocated` | Attention 相对当前对应基准净提速 `≥ 1.50×`；额外峰值显存 `≤ 300 MB` |
| **L2 · 轨 A 单步速度场保真门** | `< 60s` | 加载冻结的真实 Ref2V `step 0 / 3 / 7` 输入隐状态 $x_t$（及上下文），跑单次前向，对比精确基线输出速度场 $[v_{\text{video}}, v_{\text{audio}}]$ | **Video 与 Audio 必须分开达标**：`CosSim ≥ 0.998` 且 `RelL2 ≤ 0.04`（严格档 `≤ 0.02`） |
| **L3 · 轨 B 同进程 ABA 端到端门** | `~15 min` | 同进程 `Baseline → Candidate → Baseline` 三明治运行（1344×768 / 124 帧 / 24fps），覆盖 Dev + Blind Eval 用例 | 见下方轨 B 四维硬门 + 排除 ±5% 锁频抖动 |

### 5.1 轨 B 端到端四维验收门（H3 8-step Ref2V）

1. **时序连贯与运动量门**（复用 `_qab_ab.py` 族 2/3）：
   - `残差 / 运动量` 比值 $\in [0.95, 1.08]$；
   - 运动量 `|flow|` $\ge 0.90 \times \text{Baseline}$（防止动作被磨平/变慢）。
2. **Ref2V 身份与场景遵循门**（新增自动判据）：
   - 抽帧与 `anchor_portrait.png` / `anchor_scene_s1.png` 计算 DINOv2 或 CLIP-I 余弦相似度，相对 Baseline 掉幅 `≤ 0.02`。
3. **H3 立体声音频保真门**（新增自动判据）：
   - 解码 WAV 对比 Baseline 的 Log-Mel 谱相关性 $\ge 0.95$；通过 `H:\DSH\.tools\h3instr\h3qc.py` 检查无削波（采样峰 `≤ 0 dBFS`）与异常静音段。
4. **匿名盲测目检（Human Blind Review）**：
   - 自动门全绿后，脚本生成左右分屏或随机编号 A/B 视频，在不知道哪路是 Baseline 的情况下完成五问目检（无闪屏、无撕裂、身份稳、口型/音画自然、想用它出片）。
5. **跨模型回归红线（MOSS 30-step）**：
   - 像素门严格保持：`SSIM ≥ 0.99`、`PSNR ≥ 36 dB`、`LPIPS ≤ 0.02`（当前标准 `104.500s / SSIM 1.000`）。

---

## §6 实验计量学、显存红线与可追溯契约

### 6.1 强制 `run_manifest.json` 规范

升级 `run_prompt.py`，每次正式测试自动产出与结果同名的 `.manifest.json`：

```json
{
  "run_id": "20261128_190000_m1_step_adaptive",
  "milestone": "M1",
  "git_sha": "<40-char-sha>",
  "git_dirty": false,
  "comfyui_version": "0.46.0",
  "comfyui_pid": 23712,
  "gpu_name": "NVIDIA GeForce RTX 5070",
  "gpu_clock_mhz_median": 2887,
  "workflow_sha256": "<sha256>",
  "stage_timings_s": {
    "text_encode": 0.0,
    "model_load_or_offload": 0.0,
    "dit_sampling": 0.0,
    "vae_decode": 0.0,
    "total_wall": 0.0
  },
  "peak_vram_mb": 11400.0,
  "l2_metrics": { "video_cos": 0.0, "video_rel_l2": 0.0, "audio_cos": 0.0, "audio_rel_l2": 0.0 },
  "l3_metrics": { "res_over_flow": 0.0, "flow_ratio": 0.0, "id_sim_drop": 0.0, "audio_mel_corr": 0.0 },
  "verdict": "PASS | FAIL | ABORTED"
}
```

### 6.2 Dev Set 与 Frozen Eval Set

- **Dev Set（快速迭代集，1 条）**：`seed 42`，`anchor_portrait.png` + `anchor_scene_s1.png`，1344×768 / 124 帧，CO Hybrid + 8-step Turbo LoRA（直接对齐历史 446.734s 全账）。
- **Frozen Eval Set（盲测集，3 条，研发调参期严禁针对其特调）**：
  - `Eval-Motion`：快速运镜/大幅度人物动作镜头（专抓稀疏与步数误差导致的运动塌缩）；
  - `Eval-Audio`：强对白/人声/环境音场景（专抓 H3 立体声失真与同步）；
  - `Eval-Long`：243–277 帧长尺序列（验证 `~70k+ tokens` 下 12GB 显存无 OOM 且加速比进一步放大）。

### 6.3 AIMDO 安全与零泄漏测试

所有涉及动态张量或图录制的功能，L2/L3 前必须连续执行 **3 次同进程重复前向**，要求 `peak_vram_mb(run_3) - peak_vram_mb(run_1) ≤ 50 MB`，且无 `aimdo memory compile error`。

---

## §7 分阶段研发、测试与验收任务书（M0 → M5 + Stage 4）

### Milestone 0 · 工程基建与黑盒剖检（预计 0.5 天）

- **目标**：消灭双副本漂移与热路径同步；拿到 446s/241s 精确瀑布图；建成 L0–L3 与轨 A 冻结轨迹门。
- **交付清单**：
  - [x] 建立独立 Git 仓 `H:\ComfyUI-CollaborativeAttention` 并挂载 Junction 至 ComfyUI。
  - [x] 落盘工业级 `docs/RD_PLAN.md` 并在 Wiki 挂入口。
  - [ ] 清理 `runtime.py:55`、`residual.py:22`、`nodes.py:294-307` 热路径 `.item()` 同步，并在 `tests/` 加入静态无同步测试。
  - [ ] 落地 `tools/profile_h3.py`（WebSocket `executing`/`progress` + `gpu_trace.py` 联动），在当前 SDPA（~446s）与 Kitchen（~241s）上跑出逐阶段瀑布图（TE / Offload / Sampling / VAE）。
  - [ ] 升级 `run_prompt.py` 支持 ABA 三明治运行与 `.manifest.json` 自动落盘。
  - [ ] 捕获并冻结 Dev Set 第 `0 / 3 / 7` 步真实输入输出快照，建成 `tools/l2_eval.py`（轨 A）与完整 `quality_gate.py`（轨 B：族 3 + 身份 + Log-Mel 音频）。
- **验收门**：L0 `84+` 单测全绿；`profile_h3.py` 输出无缺失阶段；L2 脚本在 SDPA 自对照下 `CosSim = 1.000, RelL2 = 0.000`（耗时 `< 60s`）。
- **止损线**：若 `StepTracker` 去同步后破坏原有 MOSS 状态机且 2 次修复失败，立即回滚该提交并重审。

---

### Milestone 1 · Step-Adaptive 混合精度首胜（预计 0.5 天）

- **目标**：验证「轨迹分叉集中在首/末步」假设，在不动稀疏的前提下拿到第一个双轨全绿的 H3 加速基线。
- **核心改动**：在 `policy.py` 与 `nodes.py` 中允许 `AttentionPolicy` 按 `step_index` 切分 `exact_backend`（`exact_first_steps` / `exact_last_steps` / `exact_layers` 走 `"sdpa"`，其余步走 `"kitchen"`）。
- **实验矩阵（同进程，严格 3 臂）**：
  - `Arm 1`：`Step 0 = SDPA`，`Steps 1..6 = Kitchen`，`Step 7 = SDPA`（预计 `~275–290s`）。
  - `Arm 2`：`Steps 0..1 = SDPA`，`Steps 2..6 = Kitchen`，`Step 7 = SDPA`（预计 `~305–320s`）。
  - `Arm 3`：`Arm 1` + 首尾块（`blocks 0,1,48,49`）锁死 SDPA。
- **验收门**：L0 全绿 → L2 轨 A `CosSim ≥ 0.998, RelL2 ≤ 0.04` → L3 轨 B 全绿 + 观察像素 SSIM 是否从 `0.7534` 显著回升（`≥ 0.90`）。
- **时间上限与止损线**：最多 3 臂、1.5 小时 GPU。若 L2 显示中间步 Kitchen 本身 `RelL2 > 0.08` 或 L3 轨 B 身份/运动不达标，立即停止微调，保留最佳混合臂作 M2 底座并直接切入 M2A。

---

### Milestone 2 · 模态保护稀疏核心（预计 1–2 天）

#### M2A · SegmentSpec 64-Block 对齐 Exact Sink + `spark_attn` 接入（高置信保底主线）
- **目标**：用 8% 精确条件保护 + 92% 硬件原生 Landmark-Tree 块稀疏，彻底打穿 Attention 算力山头。
- **核心改动**：
  - `contracts.py` 实现 `SegmentSpec` 与 `aligned_sink_block_range()`；
  - `adapters/h3_layout.py` 导出 `text+ref+audio` 精确区间（向上对齐至 51 blocks = `3264` tokens）；
  - `backends.py` 注册 `spark` 后端（`spark_h3_kitchen.backends.cuda.spark_attn`，处理 `BTHD` 与 `sink_blocks=[0, end_blk]` / `sink_q=[0, end_blk]`）；
  - 与 M1 协同：首/末步保留 SDPA，中间步开启 `spark_attn`（`topk_ratio=0.20 → 0.15`）。
- **验收门**：L0 边界对齐单测 + L1 `40549×56×128` 净提速 `≥ 1.5×` & 增量显存 `≤ 300 MB` + L2 轨 A 过门 + L3 端到端冲进 **`~185–215s`（`2.1×–2.4×`）** 且轨 B 全绿。

#### M2B · `Reblock + block_sparse_sage2`（INT8/FP8 块稀疏探索）
- **目标**：测试比 BF16 `spark_attn` 更快的 INT8/FP8 块稀疏路径。
- **核心改动**：复用 3D/Landmark 重排索引生成 block mask，调用 `spas_sage_attn.block_sparse_sage2_attn_cuda`（仅作用于 `sparse_span`），Pinned Sink 走 `ck.int8_attention` 或 SDPA 并拼回。
- **止损线**：先在 L1 + L2 离线脚本验证；若触发 `SageAttention#382` SM120 异常或 L2 `RelL2` 明显劣于 M2A 且无速度净收益，立刻放弃 M2B，锁死 M2A 为稀疏底座。

---

### Milestone 3 · SparsePR 瞬时探针残差重建攻坚（预计 1–2 天）

- **目标**：把 `residual.py` 从「99% 回退的白费开关」升级为 **0 跨步显存的在线仿射误差重建器**（`arXiv:2608.18484`），在更低 `topk`（如 `0.10–0.15`）下保住画质。
- **两步走纪律（严禁直接写节点盲跑）**：
  1. **阶段 3.1（L2 离线证伪实验）**：用冻结的真实 H3 `Q, K, V` 在独立脚本测试：
     - 抽取 `p = 64 / 128` 探针行，用 `ck.int8_attention` 矩形算子算精确参考；
     - 对比「全局仿射」vs「Response-Coupled 分组（如 4–8 组）+ 加权岭回归」。
     - **硬门槛**：相对无修正稀疏，L2 输出 `RelL2` 误差降幅 `≥ 30%`，且附加耗时（探针+分组+回归）占单层耗时 `≤ 5%`，额外峰值显存 `≤ 150 MB`。
  2. **阶段 3.2（合入 `InstantSparsePRCorrector`）**：仅当 3.1 达标后合入核心 `residual.py`，并接入 L0–L3 完整验收（仍保留超阈自动回退 `exact_fn` 安全阀）。
- **止损线**：阶段 3.1 最多 2 轮对比；若无法同时满足「误差降幅 `≥ 30%`」和「开销 `≤ 5%`」，果断放弃仿射重建，仅保留轻量探针熔断。

---

### Milestone 4 · Attention 之外的 170 秒歼灭战（按 M0 瀑布图决策）

在 M0 真实瀑布图出炉后，根据 **Linear / Offload / TE / VAE** 的实际占比，按**单变量正交原则**逐项推进（严禁与 M2/M3 混改）：

- **M4A · W4A8/NVFP4 FFN 瘦身与内存策略重评**：若 M0 显示权重搬运 + Linear 占比 `> 50%`，评估兼容 Ref2V 的 W4A8/NVFP4 权重（目标体积 `≤ 12 GB`）；仅当模型放进单卡后，才测试关闭 `--disable-smart-memory` + TE 用完即驱逐。
- **M4B · Coarse-to-Fine 两段隐空间协同（独立分支）**：`0.5×` 分辨率跑前 5 步定全局物理与身份（可对比 `Base 2 + Turbo 3` 挽回运动量）→ Latent Upscale 到 `1344×768` → 用 M2/M3 跑 2–3 步精修，目标 **`~95–135s`（`3.3×–4.7×`）**，必须独立过 Ref2V 身份门与音频门。
- **M4C · 无 Turbo 高画质档（16–20 步）Spectrum 协同**：仅针对非蒸馏高运动档，叠加 `Spectrum`（`audio_blend_weight=0.0`）与 M2 稀疏。

---

### Milestone 5 · 跨模型回归与盲测终验发布（预计 0.5 天）

- **目标**：全链路封版验收，输出可交付的 `ComfyUI-CollaborativeAttention v1.0`。
- **交付与验收**：
  - [ ] Dev Set（`seed 42`）+ Frozen Eval Set（3 条盲测：大动作 / 强人声 / 243–277f 长序列）全量 ABA 跑通。
  - [ ] 匿名盲测五问人工签字通过。
  - [ ] **MOSSImage 30-step strict 回归通过**（`SSIM ≥ 0.99, PSNR ≥ 36 dB, LPIPS ≤ 0.02`，无性能倒退）。
  - [ ] 只读独立审计：核对无跨进程污染、无热路径 `.item()`、无模型名硬编码、Git 工作区干净。
  - [ ] 更新 `VALIDATION.md` 与 `H:\DSH\Wiki\ComfyUI协同加速器-通天之路研发入口.md`。

---

### Stage 4 · 长期演进（v2.0 Horizon — 突破 Training-Free 物理极限）

当 v1.0 在本地收口后，作为 `Trained-Sparse Tier` 接入：
- **On-Policy LoRA Co-Adaptation**（借鉴 BLADE `arXiv:2508.10774` / CodecOPSD `arXiv:2611.31184`）：固定 M2 稀疏核（如 `topk=10%` + Exact Sink）作为 Student，原生全精确模型作 Teacher，在云端租卡做低成本 LoRA 协同适应。
- **生态兼容跟踪**：跟进接入开源 **FastH3-VSA**、**LightX2V Turbo-SLA**、**VDN-H3** 权重，目标 `6×–10×` 且零画质妥协。

---

## §8 防跑偏治理、正交变量隔离与停车场

### 8.1 正交变量隔离矩阵（Iron Rule）

1. **每次正式实验只能改动 1 个变量**（例如：不能同时换 `NVFP4 底模` 又开 `spark_attn`）。
2. **必须填写瀑布归因增量表**：
   - `M0 SDPA Baseline (446s)` → `+M1 混合精度 (-Δ1s)` → `+M2A 稀疏 (-Δ2s)` → `+M3 SparsePR (误差 -Δ%)` → `+M4 (-Δ3s)`。
3. **里程碑收口独立审计（`AGENTS.md` §7）**：每个 Milestone 结束前，由未参与编码的只读审校检查 `git diff`、L0–L3 日志完整性与 `manifest.json` 真实性。

### 8.2 停车场（Parking Lot — M0–M3 期间严禁触碰）

| 停放项 | 暂缓原因 | 重新评估触发条件 |
|---|---|---|
| **SageAttention3 (NVFP4)** 编译与适配 | 无原生 Windows/SM120 现成稳定包，且官方不保证全视频模型无损 | M2 全部收口且明确需要比 `spas_sage_attn` 更快的注意力内核时 |
| **CodecOPSD 官方全栈 / 6-ref / VLM pruning** | 2-ref 仅占 `3.44%`，且缺官方 Ref2VA 底模与 VLM 剪枝 | 业务切换至 6+ 张高分辨率参考图且官方底模就位时 |
| **VDN-H3 / FastH3-Omni 权重接入** | 需下载专用大模型权重与 12GB 显存重评估 | Stage 4 启动时 |
| **FA4 / ncnn Vulkan 接入** | `[实测]` FA4 在 SM120 慢 1.16–3.09×；ncnn 无 ComfyUI 集成 | 仅作架构参考，不进主线 |

---

## §9 附录：关键一手文献与本地证据索引

- **本地全账**：`H:\DSH\Wiki\ComfyUI协同加速器-H3探索路线与实测全账.md`
- **早期端到端剖检**：`I:\_handover\Spark-H3-端到端实测报告-2026-10-20.md`、`H:\DSH\知识库\01-部署与优化\H3-加速与优化.md`
- **H3 底模源码**：`I:\ComfyUI\comfy\ldm\minimax\model.py`
- **SparsePR** (`arXiv:2608.18484`)：*Partition the Support, Reconstruct the Residual: Training-Free Sparse Attention for Video Generation and World Models*
- **MC-Sparse** (`arXiv:2610.06801`)：*MC-Sparse: Deconstructing and Closing the Dense-Sparse Attention Gap in Diffusion Transformers*
- **DecoupAttn** (`arXiv:2611.05917`)：*DecoupAttn: Decoupled Sparse Attention for Training-Free Acceleration of Video Diffusion*
- **CodecOPSD** (`arXiv:2611.31184`)：*On-Policy Codec Distillation for Efficient All-in-One Video Generation*
- **Spectrum** (`arXiv:2603.01623`)：*Adaptive Spectral Feature Forecasting for Diffusion Sampling Acceleration*
- **Sol-Attn** (`arXiv:2607.24027`) / **BLADE** (`arXiv:2508.10774`) / **VideoDeltaNet** (`arXiv:2609.20744`)
