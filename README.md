# Relay-Attn

**English** · [中文](README_ZH.md)

<p align="center"><img src="assets/banner.png" width="100%" alt="Relay-Attn"></p>

Relay-Attn is a ComfyUI acceleration pack with two orthogonal axes: trajectory caching skips whole denoising steps, while attention backends reduce the cost of each remaining step. The core is model-agnostic; MOSS and H3-Image are validation workloads only.

| Item | Value |
|---|---|
| Version | `1.0.1` (V1.0.1) |
| Repository | https://github.com/ZenHG/ComfyUI-Relay-Attn |
| Registry id | `relay-attn` |
| Registry | https://registry.comfy.org/nodes/relay-attn |
| License | MIT; see `LICENSE` and `THIRD-PARTY-NOTICES.md` |
| Host | ComfyUI ≥ 0.45.0 |
| Base requirements | Host-provided torch / comfy / einops; Kitchen/Sage/FA4/Sparge/Sol require optional native packages |

## Quick start

1. Clone into `ComfyUI/custom_nodes/` and restart ComfyUI:
   ```bash
   git clone https://github.com/ZenHG/ComfyUI-Relay-Attn.git
   ```
2. Drag a UI workflow from `examples/` into ComfyUI, or use its `.api.json` pair.
3. Pick the workflow for your model. MOSS and H3-Image use different samplers, so absolute runtimes must not be compared across models.

| Example | Purpose |
|---|---|
| `moss_postcfg_strict_lossless` | MOSS quality-first default |
| `moss_postcfg_fast_turbo` | MOSS perceptual speed mode |
| `moss_ditfastattn_window_sparse` | Sparse-attention preview |
| `h3_image_postcfg` | H3-Image LCM 6-step + Kitchen speed preview; strict quality gate not passed |
| `qwen21_postcfg_strict_lossless` | Qwen 2.1 2K/25-step + PostCFG strict + Kitchen |
| `h3_video_reblock_postcfg/warmup1_postcfg_solprogressive` | H3 Video 8-step mainline: BlockSparse sol + SolProgressive + PostCFG + ChunkedQKVReuse (1A+1B) |

Model prerequisites: MOSS examples need MOSSImage R4, Qwen3.5 text encoder, and Flux2 VAE. H3-Image examples need the MiniMax H3 Image model, CLIP, VAE, and Kitchen.

## Recommended routes

- **MOSS image generation:** use `PostCFGCachePatch(strict_lossless)` by default. Use `fast_turbo` when perceptual drift is acceptable.
- **H3-Image quality-first:** keep SDPA as the reference. No tested H3-Image 4K combination currently passes the strict quality gate with attributable speedup.
- **H3-Image speed-first:** Kitchen is viable only with same-seed A/B validation.
- **Probes:** use `preview` for debugging, `balanced` for a trade-off, `strict` for final validation. `h3_video` is a preset tuned for H3 video progressive sampling (Kitchen + adaptive window + auto residual budget). Offline calibration is driven by `calibrate=True` (not a quality_mode).

## Public nodes

| Node | Role |
|---|---|
| `PostCFGCachePatch` | Second-order trajectory cache after PREDICT_NOISE merging |
| `ChunkedQKVReusePatch` | Reuses chunked sparse-attention QKV cast/LoRA/requant across producer slices and seeds cross-resolution stats |
| `ChunkedQKVReuseStats` | Cast-hit / cross-resolution-hit counters |
| `DiTFastAttnPatch` | Dense/approximate attention backends plus residual-window scheduling |
| `PostCFGCacheStats` | Computed/skipped step counters |
| `RelayAttnStats` | Exact/approximate/probe/fallback counters |
| `ResolutionGatedAttentionPatch` | Token-count-based dense/full-attention routing |
| `ContextWindowPatch` | Model-agnostic 1D/2D overlapping windows |
| `ContextWindowStats` | Context-window coverage and fusion statistics |

The two patches are orthogonal: caching skips whole steps; backends reduce the cost of the remaining steps.

## Backends

- Dense/full-attention: `sdpa` / `kitchen` / `sage` / `flash4`. Dense does not mean mathematically lossless; Kitchen and Sage are quantized.
- Approximate: `window_sparse` / `sparge` / `sol` / `tome`. Use only for previews or after perceptual validation.
- Unsupported backends fall back explicitly to SDPA and increment counters. No error does not prove the backend ran.

## Quality gate

Final image acceptance requires all three thresholds at the same time:

```text
SSIM ≥ 0.99
PSNR ≥ 36 dB
LPIPS ≤ 0.02
```

Runtime probes are intermediate error gates; they do not replace final same-seed image A/B validation. Always state the reference baseline: PASS vs a quantized backend is not PASS vs SDPA.

## V1.0.1 boundaries

- MOSS 1024²: `strict_lossless` reaches 1.23× and passes all three gates across three seeds; `fast_turbo` reaches 1.51× and beats native LazyCache.
- H3-Image 4K: Kitchen 1.11×, FA4 0.83×. Kitchen+PostCFG reaches 1.55× and Sol/Sparge+PostCFG reach 1.46–1.50× / 1.39–1.44×, but all fail the strict quality gate.
- Qwen 2.1: on the 4-step LoRA recipe, Kitchen is 1.50× vs SDPA and our nodes add little. On a 25-step/no-LoRA recipe, PostCFG strict + Kitchen reaches 2.41× at 2K and 3.05× at 4K vs SDPA; it passes the strict gate **vs Kitchen** but not **vs SDPA**, because Kitchen itself changes pixels. Fast preset is preview-only.
- ProgressiveLift, M2A/Reblock/Anchor/StaticKV, and related research nodes are `DEV_ONLY + EXPERIMENTAL`.
- `ChunkedQKVReusePatch` is **not** research-gated as of 2026-12-01: it reuses ComfyUI's own chunked `qkv_proj` cast result within one block call, changes no weights and no ComfyUI source, and adds 0 MB resident VRAM. It pays off for any long-sequence video model that runs ComfyUI's native `BlockSparseAttention` chunked producer under dynamic VRAM loading with LoRA applied.
- H3-Image seed sweeps should reuse one conditioning branch to avoid repeated VL encoding; use `--cache-none` only for benchmarks.

### Speedups

| Workload | Configuration | Speedup | Strict gate |
|---|---|---:|---|
| MOSS 1024² / 30-step | PostCFG `strict_lossless` | 1.23× | PASS |
| MOSS 1024² / 30-step | PostCFG `fast_turbo` | 1.51× | FAIL |
| H3-Image 4K / 6-step | Kitchen | 1.11× | FAIL |
| H3-Image 4K / 6-step | Sol + PostCFG | 1.46–1.50× | FAIL |
| H3-Image 4K / 6-step | Sparge + PostCFG | 1.39–1.44× | FAIL |
| H3-Image 4K / 6-step | Kitchen + PostCFG | 1.55× | FAIL |
| Qwen 2.1 2K / 25-step | PostCFG strict + Kitchen | 2.41× vs SDPA | PASS vs Kitchen / FAIL vs SDPA |
| H3 Video 1504×832 / 8-step | ChunkedQKVReusePatch (1A+1B), steady state | 1.20× (115.0 → 95.4s) | same-seed SSIM 0.93–0.97, within baseline noise floor |
| Qwen 2.1 4K / 25-step | PostCFG strict + Kitchen | 3.05× vs SDPA | PASS vs Kitchen / FAIL vs SDPA |

Detailed parameters, calibration notes, and negative results are kept in local development documents and are not shipped with the node package.
## Acknowledgments
Progressive-resolution sampling core in `lib/progressive_lift_sampler.py` and `core/progressive_lift.py` is adapted from the following first-hand works (see `LICENSES/`):
- **Fresco** (CVPR 2026, MIT) — progressive-resolution sampling骨架, unified noise field. `LICENSES/Fresco.txt`
- **DeCo** (CVPR 2026 Highlight, Apache-2.0) — frequency-decoupled lift. `LICENSES/DeCo.txt`
- **DemoFusion** (CVPR 2024, MIT) — progressive upscaling / artifact-aware blending concept.
- **SDXL Hires fix** (Stability AI, MIT) — VAE pixel-anchor roundtrip correction.
