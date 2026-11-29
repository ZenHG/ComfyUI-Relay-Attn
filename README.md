# Collaborative Attention

通用 ComfyUI 协同加速器开发包。核心层零模型名（不按 MOSS/H3/Flux 分支），模型只作验证负载。

## 快速开始（3 步，任何用户）
1. **安装**：克隆到 `ComfyUI/custom_nodes/`，重启 ComfyUI。SDPA/ToMe 只需要宿主提供 torch/comfy/einops；Kitchen/Sage/FA4/Sparge/Sol 需要各自可选原生包。
2. **加载示例**：`examples/` 里有 UI 工作流（`.json`，直接拖进画布）+ 对应 `.api.json`。
   - `moss_postcfg_strict_lossless` — 生图无损默认（SSIM 0.995）。
   - `moss_postcfg_fast_turbo` — 生图提速（1.5×，不承诺像素对齐）。
   - `moss_ditfastattn_window_sparse` — attention 级稀疏加速。
   - `h3_image_postcfg` — H3-Image LCM 6-step + Kitchen 示例。
3. **跑**：MOSS 示例默认 30 步 / 1024²；H3-Image 示例为 LCM 6-step。MOSS 需自备 MOSSImage R4、Qwen3.5 text encoder、Flux2 VAE；H3-Image 需 MiniMax H3 Image 模型/CLIP/VAE 与 Kitchen。模型名不同，采样器也不同，不能跨模型直接比较绝对耗时。

**两条主线一句话**：
- `PostCFGCachePatch`（轨迹级，生图主力）：合并后二阶缓存跳步 → 无损/提速两档。
- `DiTFastAttnPatch`（注意力级）：残差窗口 + 稀疏/量化 backend → H3 Video 1.97×。

**质量门**：SSIM ≥ 0.99 / PSNR ≥ 36 / LPIPS ≤ 0.02（三条同时满足）。用 `quality_gate.py` 跑同 seed A/B。

> 进阶用户（节点参数 / backend / 校准 / 负结果）看下面各章；本地开发规范与账本不随用户包分发。

## 主线（两条正交加速轴）
1. **轨迹级 · `PostCFGCachePatch`**（生图主力）：挂 `WrappersMP.PREDICT_NOISE`（CFG/SLG 合并后）二阶阻尼牛顿外推 + 锚点门控跳步。MOSSImage R4 实测 `strict_lossless` 0.995 无损 / `fast_turbo` 1.51× 双杀原生 LazyCache。
2. **注意力级 · `DiTFastAttnPatch`**：exact/approximate backend + 残差窗口调度（full → residual-window → output-share，首末步 full）。H3 Video warmup1（Step0 SDPA + Steps1..7 Reblock）1.97× 四维全过。

`DiTFastAttnPatch` 组合三层：

1. **dense/full-attention backend**：本机 UI 提供 SDPA / Kitchen INT8 / Sage v2 / Flash4；后两者仍是量化/近无损，不是数学无损。
2. **approximate backend**：局部 block-window、SpargeAttn、Sol-Attn、ToMe token merge。
3. **DiTFastAttn 残差缓存调度**：full → residual-window → output-share；首末步保持 full。

残差数学来自 `thu-nics/DiTFastAttn` 的官方状态机。质量探针只测量误差并触发 exact 回退，**不做均值/仿射残差修正**。

## 质量档

| 档 | probe | 阈值 | 行为 | 宣称边界 |
|---|---:|---:|---|---|
| `strict`（默认） | 8 | 0.02 | 超阈值返回 exact，并用本次 exact 刷新残差 | 还必须通过 same-seed SSIM/PSNR/LPIPS 才能叫近无损 |
| `balanced` | 4 | 0.05 | 允许更多近似调用 | 非近无损保证，需用户接受画质 |
| `calibrated` | 0 | 关闭 | 信任离线逐层计划 | 必须通过最终 same-seed 图像三门 |
| `preview` | 0 | 关闭 | 最快小样 | 明确不保证质量 |
| `custom` | 用户值 | 用户值 | 高级调参 | 用户负责验收 |

运行时安全策略：

- mask、GQA、非 fp16/bf16、不支持的 head_dim、低于 `min_tokens`、指定 exact layer → exact。
- backend 不适用（例如 ToMe 奇数 token 且无可用网格）→ exact，不当作 kernel 故障。
- 真正的 kernel 故障在 `strict=True` 时抛出；`strict=False` 时回退 exact 并计数。
- token 数/形状跨步变化时不复用旧残差，直接 exact。
- 所有回退都进入 `CollaborativeAttentionStats`，不静默。

## Approximate backend

| backend | 实际减少什么 | 成熟实现 | 主要参数 |
|---|---|---|---|
| `window_sparse` | 每个 query block 的 K/V block 数 | `spas_sage_attn.block_sparse_sage2_attn_cuda` + 标准局部 mask | `window_size` |
| `sparge` | 每个 query block 的 K/V block 数 | 本地 `spas_sage_attn` meansim top-k | `topk` |
| `sol` | routed K/V blocks，并保留 pooled tail | `comfy_kitchen.sol_attn` | `topk`、`tau`、`extra_tokens` |
| `tome` | Q/K/V 序列 token 数 | ComfyUI 自带 ToMe bipartite matcher | `token_ratio` |

注意：

- `sol` 的 `extra_tokens` 只接受 0/64/128/192/256。
- `tome` 优先使用 `transformer_options["original_shape"]`；缺失时使用通用 2×N/2 网格。匹配开销可能吃掉加速收益。
- dense SDPA + mask 的 window 后端已淘汰：8192 tokens 实测只有约 0.82×。

## Token/context 缩减

- `context_window.py` 提供模型无关的 1D/2D 重叠窗口规划与 cosine/linear 融合，接口为 `plan_axis` / `plan_grid` / `fuse_axis` / `fuse_grid`。
- 它只负责 token 划分与融合，不假设模型名；具体模型 adapter 负责提供 grid、调用 block-loop、裁剪 conditioning。
- 静态前缀 output cache 已放弃：双向 self-attention 的前缀 query 会 attend 动态 target K/V，缓存前缀 output 不等价；仅在 attention override 缓存 K/V 又省不了主要计算。

## 离线逐层逐步校准

官方 DiTFastAttn 的质量计划不是 runtime attention probe，而是对每个 block、每个 step：

1. 先跑一次全 full transformer，得到 raw 输出并缓存 residual/output。
2. 依次尝试 `output_share`、`residual_window`，每次重跑**整段 transformer**。
3. 用整段输出 `relative_l1` 与逐层阈值比较，第一个达标的方法写入计划，否则保持 full。
4. 计划保存为 JSON；每个候选的 `loss / threshold / selected` 也写入 `decisions`，正式采样节点通过 `plan_json` 读取。

节点参数：

- `calibrate=True`：开启上述两阶段中的第一轮。
- `calibration_output`：计划 JSON 路径，必填。
- `calibration_threshold`：官方默认 0.05。
- `calibration_blocks` / `calibration_steps`：留空为全量；可限制为 tracer，例如 `0` / `1`。
- `calibration_candidates`：默认官方顺序 `output_share,residual_window`；可设为 `residual_window` 排除没有实测收益的 output-share。
- `plan_json`：正式采样时填计划文件路径或 JSON 文本。
- `quality_mode=calibrated`：关闭 runtime probe，信任离线计划；最终图像 A/B 仍是硬门。
- `cache_mode=none`：不缓存残差，用于显存受限的 preview。
- `cache_budget_mb`：residual cache 显存预算；超预算的 block 不缓存并在下一步回退 exact，不再 OOM。

校准 trial 期间 residual/output cache 都冻结，output cache 使用 clone，避免模型复用 buffer 造成别名污染。

## 使用

把 `DiTFastAttnPatch` 串在模型加载之后、采样器/guider 之前。先跑 strict；只有同 seed A/B 通过质量门后才使用 balanced/preview。需要最高质量时先校准，再用计划跑正式 A/B。

统计节点输出顺序：

`total, exact, approximate, probe, fallback, kernel_error, last_error, summary`。

## PostCFGCache（轨迹级 2nd-order 缓存，生图）

`PostCFGCachePatch` 挂在 `WrappersMP.PREDICT_NOISE`（CFG/SLG 合并后），对合并输出做非均匀 σ 二阶阻尼牛顿外推 + 锚点门控跳步。与 DiTFastAttn（attention 级）正交，零模型名、<4MB 显存、热路径零同步。

- 合并后缓存 → CFG>1 无误差放大（预合并 CALC_COND_BATCH 路线已证伪：CFG=3 放大 3× → SSIM≈0.50，已删）。
- 锚点门控：跳步时 anchor 不覆写（防连跳误差低估）；`max_consecutive_skips=1` 零连跳避开 2³=8× 截断断崖。
- 预设（MOSSImage R4 30-step/CFG3/1024² 实测，node101 真输出，同进程 ABA）：
  - `strict_lossless`（**唯一跨 seed 稳态无损默认档**）：57.9s / 1.23× / SSIM 0.9953 / PSNR 42.8 / LPIPS 0.0029（3 seed 全过三线，seed 无关，可无条件定版）。
  - `balanced_odd`（seed 敏感，不承诺）：51.8s / 1.37× / SSIM 0.9807（奇相位低阈对 seed 837557963393489 过拟合，seed 123456789 掉 0.022）。
  - `fast_turbo`（**感知提速档，双杀 LazyCache，不承诺像素对齐**）：47.6s / 1.51× / SSIM 0.9786（seed 敏感；比原生 LazyCache 49.3s/0.907 快 2.7s 且 LPIPS 优 8×，但 SSIM/PSNR 不过严格像素门）。
- 跨模型：Qwen-Image 2.1（8-step/cfg1，latent 64×36×64）PREDICT_NOISE 钩子正常触发、零模型名通用。

## 安装 / 使用

本包是 ComfyUI 自定义节点：克隆到 `ComfyUI/custom_nodes/`，重启宿主。SDPA/ToMe 无额外 pip 依赖；Kitchen/Sage/FA4/Sparge/Sol 需要各自可选原生包。

- `PostCFGCachePatch`：串在模型加载之后、采样器/guider 之前（如 `UNETLoader → PostCFGCache → SLG → Guider`）。生图首选 `strict_lossless`（无损）；要速度用 `fast_turbo`（不承诺像素对齐）。
- `DiTFastAttnPatch`：串在模型加载之后、采样器之前；先跑 `strict`，同 seed A/B 过质量门再用 `balanced/preview`。
- `PostCFGCacheStats` / `CollaborativeAttentionStats`：接采样后读跳步/回退统计。
- 两个 patch 正交，可叠加（attention 级 + 轨迹级）。

## Attention backend matrix

`DiTFastAttnPatch` separates **dense/full-attention backends** from **approximate sparse/token backends**. Dense does not imply mathematically lossless: Kitchen and Sage are quantized. Both categories are orthogonal to `PostCFGCachePatch`: cache skips whole steps; backends reduce the cost of each remaining step.

| Backend | Type | Local status | Best-fit regime | Caveat |
|---|---|---|---|---|
| SDPA | dense | built-in | baseline / fallback | quality reference |
| Kitchen INT8 | dense | built-in | high-token image/video | MOSS 1024² no gain; warmed H3-Image 4K 1.11× but strict quality FAIL |
| Sage v2 | dense | installed | nearly-lossless dense | H3 video 140.2s vs Kitchen 152s; not pixel-lossless |
| Flash4 | dense plugin | installed/registered `flash4` | quality comparison | warmed H3-Image 4K 0.83× and strict quality FAIL; first-use JIT |
| window_sparse | approximate | installed | symmetric local windows | 4k–16k tokens ~1.00×; can be slower |
| Sol-Attn | approximate | available | high-token, head_dim=128, bf16, no mask | sparse quality risk; same-seed run drift observed |
| SpargeAttn | approximate | installed | high-token top-k, head_dim 64/128, no mask | topk trades quality for sparsity |
| ToMe | approximate | built-in matcher | token-ratio reduction | matching/sort overhead can erase gains |

`Sage3`, `FlashAttention 2`, and `xformers` are intentionally not exposed in the static UI: they are not registered in the verified local host. Install/register them separately before adding them back.

Recommended routing: low-token image → `PostCFGCache`; high-token speed-first → Kitchen/Sage v2, but keep SDPA as the quality reference until the strict gate passes; Sol/Sparge only for preview or after perceptual validation; unsupported backend → explicit SDPA fallback with counters. Never treat “no error” as proof a backend ran.

Measured boundary (H3-Image 4K, 6-step, `--cache-none` same process): Sol/Sparge + aggressive PostCFG reached 1.46–1.50× / 1.39–1.44×, but SSIM fell to 0.809/0.778. FA4 + PostCFG was 0.93× with SSIM 0.832; Kitchen + PostCFG was fastest at 1.55× but SSIM 0.833. PostCFG alone also failed the strict gate, so none of these combinations is a recommended quality path.

## 验证

以下是本地维护者命令；`tests/` 与 `tools/` 按当前分发策略不进入公开仓库或节点包。

```bash
# L0 单测（需宿主 ComfyUI 在 PYTHONPATH 提供 torch/comfy）
PYTHONPATH=/path/to/ComfyUI python -m unittest discover -s tests -p "test_*.py"
python -m ruff check .
python tools/quality_gate.py REFERENCE.png CANDIDATE.png --track image
```

默认质量门：SSIM ≥ 0.99、PSNR ≥ 36 dB、LPIPS ≤ 0.02。三个条件必须同时满足。

## 当前边界

- MOSSImage：PostCFGCache `strict_lossless`（唯一跨 seed 稳态无损默认档）3 seed 稳定三线全过（0.995/42.8/0.003，1.23×）；`fast_turbo`（感知提速档，不承诺像素对齐）1.51× 双杀原生 LazyCache（49.3s/0.907）。2048² 全加速实测 357.8→188.6s（1.90×），SSIM 0.979，未过严格三线。DiTFastAttn strict 亦有近无损记录；balanced 更快但未过严格门。
- H3 Image 6-step/4k-token：runtime 统一 residual 配置无法兼顾速度和质量；官方离线校准 tracer 已通过整段输出选计划。
- H3 tracer 计划（仅 block0/step1 使用 output-share）：52.641s vs 62.390s，SSIM 0.999831 / PSNR 65.70dB / LPIPS 0.0000327，严格质量门通过。
- H3 全量 output-share 计划画质通过，但采样节点 29s vs baseline 23–27s，没有提速；该路线不采用。
- H3 CO Ref2V：自己的 window-sparse 无残存 preview 229.063s vs baseline 391.297s，但 SSIM 0.766 / LPIPS 0.372，质量失败。
- H3 CO Ref2V：全量/部分 residual cache 均触发 OOM 或 AIMDO；CPU cache 触发 access violation；fp8 cache 仍 OOM。该长序列残差路线已放弃，不再用补偿分支硬救。
- 当前 H3 长序列只允许无缓存 backend + 严格质量门，不过就 exact。
- H3-Image 高分辨率：原生直出 8K 不 OOM（1MP 13.3s / 8MP 41.3s / 33MP 120.9s）；ProgressiveLift 像素锚升采样在 H3-Image(16×/4步) 与 MOSS(4D/30步) 双模型证伪（质量崩），不启用；4K-8K 用 4步满分辨率 + Kitchen + VAEDecodeTiled，>8K 交 TiledUpscale。
- 负结果全账保存在本地开发文档 `VALIDATION.md`（不随用户包分发）：CALC_COND_BATCH / tri-axis / M2A / Reblock reuse / ProgressiveLift / 20步求解器 等。
- M2A/Reblock/Anchor/StaticKV/ProgressiveLift 等研究节点已设为 `DEV_ONLY + EXPERIMENTAL`，普通节点菜单不显示；M2A/Reblock 另需 `ComfyUI-Spark-H3` 或 `H3_SPARK_CUSTOM_NODE_DIR`。
