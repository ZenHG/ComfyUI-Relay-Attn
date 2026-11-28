# -*- coding: utf-8 -*-  
# SPDX-License-Identifier: MIT  
"""MiniMax H3 M2A canonical block-sparse patcher (v2.2 consolidated).

Consolidates all self-audit fixes & optimizations:  
1. Lazy sibling import from already-loaded comfyui_backend (zero duplicate module, no sys.path mutation).  
2. Deterministic boolean `updated_by_wrapper` guard at layer 0 (eliminates Python `id()` reuse bug & CFG>1 clash).  
3. Chained `unet_function_wrapper` AND chained `double_block` patches (compatible with `profile_h3` / `l2_eval`).  
4. Explicit `exact_backend` ('sdpa' | 'kitchen' | 'inherit') enabling Step 0 dense Kitchen (-24.5s) test.  
5. Per-block pre-cast of q_norm/k_norm weights outside chunk loop + layer-(N-1) finally GPU cache cleanup.  
"""

from __future__ import annotations

from dataclasses import dataclass  
import importlib  
import importlib.util  
import os  
from pathlib import Path  
import sys  
import types  
from typing import Any, Callable

import torch

try:  
    from ..core.block_sparse_policy import (  
        CanonicalSparsePolicy,  
        register_canonical_backend,  
    )  
    from ..core.contracts import (  
        CanonicalBlockPlan,  
        SegmentSpec,  
        TelemetrySink,  
        pause_malloc_graph,  
        resolve_step_index_cold,  
    )  
    from .h3_layout import H3LayoutAdapter  
except ImportError:  
    from core.block_sparse_policy import (  
        CanonicalSparsePolicy,  
        register_canonical_backend,  
    )  
    from core.contracts import (  
        CanonicalBlockPlan,  
        SegmentSpec,  
        TelemetrySink,  
        pause_malloc_graph,  
        resolve_step_index_cold,  
    )  
    from adapters.h3_layout import H3LayoutAdapter

BLOCK_SPARSE_RUNTIME_KEY = "canonical_block_sparse_runtime"  
_SPARK_NODE_DIR_NAMES = ("ComfyUI-Spark-H3",)  
_REBLOCK_RUNTIME_CACHE: tuple[Any, Any, Any, Callable[..., Any]] | None = None

def _candidate_spark_node_dirs() -> list[Path]:  
    """Locate sibling ComfyUI-Spark-H3 without penetrating Windows NTFS junctions."""  
    candidates: list[Path] = []  
    env_dir = os.environ.get("H3_SPARK_CUSTOM_NODE_DIR", "").strip()  
    if env_dir:  
        candidates.append(Path(env_dir))

    try:  
        import folder_paths

        for root in folder_paths.get_folder_paths("custom_nodes") or ():  
            for name in _SPARK_NODE_DIR_NAMES:  
                candidates.append(Path(root) / name)  
    except Exception:  
        pass

    abs_self = Path(__file__).absolute()  
    if len(abs_self.parents) >= 3:  
        for name in _SPARK_NODE_DIR_NAMES:  
            candidates.append(abs_self.parents[2] / name)

    unique: list[Path] = []  
    seen: set[str] = set()  
    for path in candidates:  
        key = str(path)  
        if key not in seen:  
            seen.add(key)  
            unique.append(path)  
    return unique

def _load_spark_reblock_runtime() -> tuple[Any, Any, Any, Callable[..., Any]]:  
    """Load ``(ComfyPackedLayout, ComfySparkConfig, ComfySparkController, build_comfy_reblock_permutations)``."""  
    global _REBLOCK_RUNTIME_CACHE  
    if _REBLOCK_RUNTIME_CACHE is not None:  
        return _REBLOCK_RUNTIME_CACHE

    backend_mod = None  
    plan_mod = None  
    for mod in list(sys.modules.values()):  
        if mod is None:  
            continue  
        if backend_mod is None and hasattr(mod, "ComfySparkController") and hasattr(mod, "ComfyPackedLayout") and callable(getattr(mod, "ComfySparkConfig", None)):  
            backend_mod = mod  
        if plan_mod is None and callable(getattr(mod, "build_comfy_reblock_permutations", None)):  
            plan_mod = mod

    if backend_mod is not None and plan_mod is None:  
        pkg = getattr(backend_mod, "__package__", None)  
        if pkg:  
            try:  
                plan_mod = importlib.import_module(f"{pkg}.comfyui_reblock_plan")  
            except Exception:  
                plan_mod = None  
        if plan_mod is None and getattr(backend_mod, "__file__", None):  
            sibling = Path(backend_mod.__file__).with_name("comfyui_reblock_plan.py")  
            if sibling.is_file():  
                spec = importlib.util.spec_from_file_location("_collab_spark_reblock_plan", str(sibling))  
                if spec is not None and spec.loader is not None:  
                    plan_mod = importlib.util.module_from_spec(spec)  
                    sys.modules[spec.name] = plan_mod  
                    spec.loader.exec_module(plan_mod)

    if backend_mod is not None and plan_mod is not None:  
        _REBLOCK_RUNTIME_CACHE = (  
            backend_mod.ComfyPackedLayout,  
            backend_mod.ComfySparkConfig,  
            backend_mod.ComfySparkController,  
            plan_mod.build_comfy_reblock_permutations,  
        )  
        return _REBLOCK_RUNTIME_CACHE

    for node_dir in _candidate_spark_node_dirs():  
        backend_py = node_dir / "comfyui_backend.py"  
        plan_py = node_dir / "comfyui_reblock_plan.py"  
        if not (backend_py.is_file() and plan_py.is_file()):  
            continue  
        pkg_name = "_collab_spark_h3_bridge"  
        if pkg_name not in sys.modules:  
            pkg = types.ModuleType(pkg_name)  
            pkg.__path__ = [str(node_dir)]  
            sys.modules[pkg_name] = pkg

        def _load_sub(sub_name: str, file_path: Path):  
            full_name = f"{pkg_name}.{sub_name}"  
            existing = sys.modules.get(full_name)  
            if existing is not None:  
                return existing  
            spec = importlib.util.spec_from_file_location(full_name, str(file_path))  
            if spec is None or spec.loader is None:  
                raise RuntimeError(f"Unable to load {file_path}")  
            module = importlib.util.module_from_spec(spec)  
            sys.modules[full_name] = module  
            spec.loader.exec_module(module)  
            return module

        backend_mod = _load_sub("comfyui_backend", backend_py)  
        plan_mod = _load_sub("comfyui_reblock_plan", plan_py)  
        _REBLOCK_RUNTIME_CACHE = (  
            backend_mod.ComfyPackedLayout,  
            backend_mod.ComfySparkConfig,  
            backend_mod.ComfySparkController,  
            plan_mod.build_comfy_reblock_permutations,  
        )  
        return _REBLOCK_RUNTIME_CACHE

    raise RuntimeError(  
        "Content Reblock requires ComfyUI-Spark-H3 (comfyui_backend.py + comfyui_reblock_plan.py). "  
        "Set H3_SPARK_CUSTOM_NODE_DIR or install ComfyUI-Spark-H3 under custom_nodes/."  
    )

class _ContentReblockPlanner:  
    """AIMDO-safe wrapper around Landmark-Tree v2 Reblock with cross-layer permutation reuse."""

    def __init__(  
        self,  
        policy: CanonicalSparsePolicy,  
        *,  
        runtime_loader: Callable[[], tuple[Any, Any, Any, Callable[..., Any]]] | None = None,  
    ) -> None:  
        self.policy = policy  
        self._runtime_loader = runtime_loader if runtime_loader is not None else _load_spark_reblock_runtime  
        self._controller: Any = None  
        self._layout_cls: Any = None  
        self._build_fn: Callable[..., Any] | None = None  
        self._packed_cache: dict[tuple[int, int, str], Any] = {}  
        self._last_eval_seq: int = -1

    def _ensure_initialized(self) -> None:  
        if self._controller is not None:  
            return  
        layout_cls, config_cls, controller_cls, build_fn = self._runtime_loader()  
        layout_reuse = "q_from_k" if self.policy.reblock_layout == "q_reuse_k" else "independent"  
        config = config_cls(  
            topk_ratio=float(self.policy.default_topk_ratio),  
            topk_mode="topk_ratio",  
            tau=float(self.policy.tau),  
            global_anchor_dtype=str(self.policy.anchor_dtype),  
            tail_granularity=str(self.policy.tail_granularity),  
            video_tail_mode="dense",  
            landmark_tree_v2_midpoint_direction_mode="legacy",  
            landmark_tree_v2_layout_reuse=layout_reuse,  
        )  
        controller = controller_cls(config)  
        controller.reblock_enabled = True  
        controller.reweight_enabled = bool(self.policy.reweight)  
        controller.direct_output = bool(self.policy.direct_output)  
        controller.reblock_reuse_layers = int(self.policy.reblock_reuse_layers)  
        controller.reblock_reuse_start_layer = int(self.policy.reblock_reuse_start_layer)  
        self._layout_cls = layout_cls  
        self._controller = controller  
        self._build_fn = build_fn

    def clear_step_cache(self) -> None:  
        """Release transient per-step GPU permutations before VAE decode or next evaluation."""  
        if self._controller is not None:  
            self._controller.last_reblock = None  
            self._controller.landmark_reblock_hierarchy = None

    def reset(self) -> None:  
        self._packed_cache.clear()  
        self._last_eval_seq = -1  
        if self._controller is not None:  
            self._controller.reset()

    def _packed_layout(  
        self,  
        raw_layout: Any,  
        spec: SegmentSpec,  
        plan: CanonicalBlockPlan,  
        device: torch.device,  
    ) -> Any:  
        key = (id(raw_layout), plan.total_tokens, str(device))  
        cached = self._packed_cache.get(key)  
        if cached is not None:  
            return cached  
        if spec.sparse_span is None or spec.grid_shape_3d is None:  
            raise RuntimeError("Content Reblock requires a dense 3D sparse_span and grid_shape_3d")  
        position_ids = getattr(raw_layout, "position_ids", None)  
        if not torch.is_tensor(position_ids) or position_ids.shape != (plan.total_tokens, 3):  
            raise RuntimeError("minimax_h3_layout.position_ids is required for Content Reblock")  
        v0, v1 = spec.sparse_span  
        with pause_malloc_graph():  
            video_positions = position_ids[v0:v1].to(device=device)  
            packed = self._layout_cls(  
                permutation=plan.perm,  
                inverse_permutation=plan.inv_perm,  
                grid=spec.grid_shape_3d,  
                video_tokens=plan.sparse_tokens,  
                sequence_length=plan.total_tokens,  
                video_positions=video_positions,  
                video_start=plan.direct_sparse_start,  
            )  
        self._packed_cache[key] = packed  
        return packed

    def get_permutations(  
        self,  
        q_bthd: torch.Tensor,  
        k_bthd: torch.Tensor,  
        *,  
        raw_layout: Any,  
        spec: SegmentSpec,  
        plan: CanonicalBlockPlan,  
        step_index: int,  
        eval_seq: int,  
        layer_index: int,  
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, bool]:  
        """Return ``(query_perm, query_inv, key_perm, reused_from_cache)``."""  
        self._ensure_initialized()  
        if eval_seq != self._last_eval_seq:  
            self._last_eval_seq = eval_seq  
            self.clear_step_cache()  
        self._controller.evaluation_index = step_index

        group_info = self.policy.reblock_group(layer_index)  
        if group_info is not None:  
            group_id, is_leader = group_info  
            cache_key = (eval_seq, group_id)  
            cached = self._controller.last_reblock  
            if not is_leader and cached is not None and cached[0] == cache_key:  
                q_perm, q_inv, k_perm, hierarchy = cached[1]  
                self._controller.landmark_reblock_hierarchy = hierarchy  
                return q_perm, q_inv, k_perm, True  
        else:  
            cache_key = None

        packed = self._packed_layout(raw_layout, spec, plan, q_bthd.device)  
        with pause_malloc_graph():  
            q_perm, q_inv, k_perm, _ = self._build_fn(self._controller, q_bthd, k_bthd, packed)  
            if cache_key is not None:  
                self._controller.last_reblock = (  
                    cache_key,  
                    (q_perm, q_inv, k_perm, self._controller.landmark_reblock_hierarchy),  
                )  
        return q_perm, q_inv, k_perm, False

def _make_h3_rms_rope_fn(attn: Any, device: torch.device) -> Callable[..., None] | None:  
    """Build per-block fused RMSNorm+RoPE callable with norm weights pre-cast once per block."""  
    try:  
        import comfy.model_management as _mm  
        from spark_h3_kitchen.backends import cuda as _sk_cuda

        if hasattr(_sk_cuda, "_C") and hasattr(_sk_cuda._C, "rms_rope") and device.type == "cuda":  
            wrap = _sk_cuda._wrap_for_dlpack  
            qw = _mm.cast_to(attn.q_norm.weight, device=device)  
            kw = _mm.cast_to(attn.k_norm.weight, device=device)  
            eps = attn.q_norm.eps

            def _spark_rms_rope(qc, kc, freqs, _q_norm, _k_norm, q_dst, k_dst):  
                rot_dim = freqs.shape[-3] * 2  
                stream = torch.cuda.current_stream(qc.device).cuda_stream  
                _sk_cuda._C.rms_rope(  
                    *(wrap(t) for t in (qc, kc, freqs, qw, kw, q_dst, k_dst)),  
                    eps,  
                    stream,  
                    True,  
                    rot_dim,  
                )

            return _spark_rms_rope  
    except Exception:  
        pass

    try:  
        import comfy.model_management as _mm  
        import comfy.quant_ops as _qops

        if hasattr(_qops, "ck") and hasattr(_qops.ck, "rms_rope_split_half_"):  
            qw = _mm.cast_to(attn.q_norm.weight, device=device)  
            kw = _mm.cast_to(attn.k_norm.weight, device=device)  
            eps = attn.q_norm.eps

            def _comfy_rms_rope(qc, kc, freqs, _q_norm, _k_norm, q_dst, k_dst):  
                rot_dim = freqs.shape[-3] * 2  
                _qops.ck.rms_rope_split_half_(qc, kc, freqs, qw, kw, epsilon=eps, rot_dim=rot_dim)  
                q_dst.copy_(qc)  
                k_dst.copy_(kc)

            return _comfy_rms_rope  
    except Exception:  
        pass

    return None

def _make_exact_attention_override(exact_backend: str):  
    """Build exact-step attention override ('sdpa' | 'kitchen' | 'inherit'); safe in standalone tests."""  
    if exact_backend == "inherit":  
        return None  
    alias_map = {"sdpa": "pytorch", "kitchen": "comfy_kitchen_int8"}  
    target = alias_map.get(exact_backend)  
    if target is None:  
        raise ValueError(f"Unsupported exact_backend: {exact_backend!r}")  
    try:  
        from comfy.ldm.modules import attention as comfy_attention  
    except ImportError:  
        return None

    fn = comfy_attention.get_attention_function(target, None)  
    if fn is None:  
        raise RuntimeError(f"Exact attention backend {exact_backend!r} ({target!r}) is not registered")

    def override(_previous, *args, **kwargs):  
        return fn(*args, **kwargs)

    container_fn = getattr(fn, "container_function", None)  
    if container_fn is not None:  
        override.container_function = container_fn  
    return override

@torch.no_grad()  
def spark_canonical_kernel(  
    q_bthd: torch.Tensor,  
    k_bthd: torch.Tensor,  
    v_bthd: torch.Tensor,  
    *,  
    plan: CanonicalBlockPlan,  
    topk_ratio: float = 0.20,  
    tau: float = 1.0,  
    reweight: bool = True,  
    tail_granularity: str = "query",  
    anchor_dtype: str = "float32",  
    direct_output: bool = True,  
    query_permutation: torch.Tensor | None = None,  
    key_permutation: torch.Tensor | None = None,  
    query_inverse: torch.Tensor | None = None,  
) -> tuple[torch.Tensor, bool]:  
    """Execute SM120 ``spark_attn`` on canonical Video-First contiguous BTHD tensors."""  
    if q_bthd.dtype != torch.bfloat16 or q_bthd.shape[-1] != 128:  
        raise RuntimeError(  
            f"spark_attn requires BF16 BTHD with head_dim=128, got {q_bthd.dtype} {tuple(q_bthd.shape)}"  
        )  
    if not (q_bthd.is_contiguous() and k_bthd.is_contiguous() and v_bthd.is_contiguous()):  
        raise RuntimeError("spark_attn requires contiguous BTHD Q/K/V")

    try:  
        from spark_h3_kitchen.backends.cuda import spark_attn  
    except (ImportError, OSError) as exc:  
        raise RuntimeError("spark_h3_kitchen SM120 extension is not available") from exc

    kwargs = H3LayoutAdapter.spark_kwargs(plan, direct_output=direct_output)  
    used_direct = kwargs["video_start"] != 0  
    out = spark_attn(  
        q_bthd,  
        k_bthd,  
        v_bthd,  
        tail_granularity=tail_granularity,  
        anchor_dtype=torch.bfloat16 if anchor_dtype == "bfloat16" else torch.float32,  
        topk_ratio=float(topk_ratio),  
        tau=float(tau),  
        query_permutation=query_permutation,  
        key_permutation=key_permutation,  
        query_inverse=query_inverse,  
        reweight=bool(reweight),  
        **kwargs,  
    )  
    return out, used_direct

register_canonical_backend("canonical_bf16_sink_sparse", spark_canonical_kernel)

@dataclass  
class _StepState:  
    step_index: int = -1  
    total_steps: int = 1  
    last_sigma: float | None = None  
    eval_seq: int = 0  
    updated_by_wrapper: bool = False

    def reset(self) -> None:  
        self.step_index = -1  
        self.total_steps = 1  
        self.last_sigma = None  
        self.eval_seq = 0  
        self.updated_by_wrapper = False

    def update_cold(  
        self, transformer_options: dict[str, Any] | None, *, from_wrapper: bool = False  
    ) -> tuple[int, int] | None:  
        if not transformer_options:  
            return None  
        resolved = resolve_step_index_cold(  
            transformer_options.get("sigmas"), transformer_options.get("sample_sigmas")  
        )  
        if resolved is None:  
            return None  
        step_idx, total_steps, sigma_val = resolved  
        self.step_index = step_idx  
        self.total_steps = total_steps  
        self.last_sigma = sigma_val  
        self.eval_seq += 1  
        self.updated_by_wrapper = from_wrapper  
        return step_idx, total_steps

class H3BlockSparsePatcher:  
    """Consolidated M2A patcher: Video-First Exact Sink + Content Reblock + reuse2 + full chain safety."""

    def __init__(  
        self,  
        policy: CanonicalSparsePolicy,  
        *,  
        producer_chunk: int = 16384,  
        kernel_fn: Callable[..., tuple[torch.Tensor, bool]] | None = None,  
        rms_rope_fn: Callable[..., None] | None = None,  
        reblock_runtime_loader: Callable[[], tuple[Any, Any, Any, Callable[..., Any]]] | None = None,  
    ) -> None:  
        self.policy = policy  
        self.layout_adapter = H3LayoutAdapter(  
            sparse_scope="target-video",  
            block_size=64,  
            q_block_size=64,  
            producer_chunk=producer_chunk,  
        )  
        self.kernel_fn = kernel_fn if kernel_fn is not None else spark_canonical_kernel  
        self._explicit_rms_rope_fn = rms_rope_fn  
        self._reblock_planner = (  
            _ContentReblockPlanner(policy, runtime_loader=reblock_runtime_loader)  
            if policy.use_content_reblock  
            else None  
        )  
        self.telemetry = TelemetrySink(quality_mode="canonical_sparse")  
        self.step_state = _StepState()

    def reset(self) -> None:  
        self.layout_adapter.reset()  
        self.step_state.reset()  
        if self._reblock_planner is not None:  
            self._reblock_planner.reset()  
        self.telemetry.reset()

    def _run_block_sparse_attention(  
        self,  
        attn: Any,  
        x: torch.Tensor,  
        rope_freqs: torch.Tensor | None,  
        *,  
        raw_layout: Any,  
        spec: SegmentSpec,  
        plan: CanonicalBlockPlan,  
        step_index: int,  
        eval_seq: int,  
        layer_index: int,  
    ) -> torch.Tensor:  
        tokens = x.shape[0]  
        inner = int(attn.heads) * int(attn.head_dim)  
        rms_rope = (  
            self._explicit_rms_rope_fn  
            if self._explicit_rms_rope_fn is not None  
            else _make_h3_rms_rope_fn(attn, x.device)  
        )  
        q, k, v = self.layout_adapter.chunked_qkv_produce(  
            attn, x, rope_freqs, plan, rms_rope_fn=rms_rope  
        )  
        topk = self.policy.topk_for_step(step_index)  
        q_perm = q_inv = k_perm = None  
        try:  
            if self._reblock_planner is not None:  
                q_perm, q_inv, k_perm, reused = self._reblock_planner.get_permutations(  
                    q,  
                    k,  
                    raw_layout=raw_layout,  
                    spec=spec,  
                    plan=plan,  
                    step_index=step_index,  
                    eval_seq=eval_seq,  
                    layer_index=layer_index,  
                )  
                if reused:  
                    self.telemetry.reblock_reuses += 1  
                else:  
                    self.telemetry.reblock_builds += 1

            out, already_native = self.kernel_fn(  
                q,  
                k,  
                v,  
                plan=plan,  
                topk_ratio=topk,  
                tau=self.policy.tau,  
                reweight=self.policy.reweight,  
                tail_granularity=self.policy.tail_granularity,  
                anchor_dtype=self.policy.anchor_dtype,  
                direct_output=self.policy.direct_output,  
                query_permutation=q_perm,  
                key_permutation=k_perm,  
                query_inverse=q_inv,  
            )  
        finally:  
            del q, k, v

        if not already_native:  
            out = plan.from_canonical(out, seq_dim=1)  
        return attn.out_proj(out.reshape(tokens, inner))

    def patch(self, model: Any) -> Any:  
        diffusion_model = model.get_model_object("diffusion_model")  
        blocks = getattr(diffusion_model, "blocks", None)  
        if blocks is None:  
            raise TypeError("Target model does not expose a transformer blocks list")

        patched = model.clone()  
        patched.model_options[BLOCK_SPARSE_RUNTIME_KEY] = self.telemetry

        # 1. Chain-safe step-entry wrapper (runs ONCE per step, outside malloc_graph_begin).  
        prev_wrapper = patched.model_options.get("model_function_wrapper")

        def unet_wrapper(model_function, params):  
            c = params.get("c") or {}  
            options = c.get("transformer_options") or {}  
            prev_step = self.step_state.step_index  
            tracked = self.step_state.update_cold(options, from_wrapper=True)  
            if tracked is not None:  
                if tracked[0] == 0 and prev_step != 0:  
                    self.layout_adapter.reset()  
                    if self._reblock_planner is not None:  
                        self._reblock_planner.reset()  
                elif self._reblock_planner is not None:  
                    self._reblock_planner.clear_step_cache()  
            try:  
                if prev_wrapper is not None:  
                    return prev_wrapper(model_function, params)  
                return model_function(params["input"], params["timestep"], **c)  
            finally:  
                self.step_state.updated_by_wrapper = False

        patched.set_model_unet_function_wrapper(unet_wrapper)

        # 2. Chain-safe per-block replacement with explicit exact_backend & last-layer VRAM cleanup.  
        num_blocks = len(blocks)  
        exact_override = _make_exact_attention_override(self.policy.exact_backend)  
        existing_dit = (  
            (patched.model_options.get("transformer_options") or {})  
            .get("patches_replace", {})  
            .get("dit", {})  
        )

        def _with_exact_override(call_args: dict[str, Any]) -> dict[str, Any]:  
            if exact_override is None:  
                return call_args  
            opts = dict(call_args.get("transformer_options") or {})  
            opts["optimized_attention_override"] = exact_override  
            return {**call_args, "transformer_options": opts}

        for layer_idx, block in enumerate(blocks):  
            existing_patch = existing_dit.get(("double_block", layer_idx))

            def _make_block_patch(block=block, layer_idx=layer_idx, existing_patch=existing_patch):  
                def _invoke_downstream(call_args, extra):  
                    if existing_patch is not None:  
                        return existing_patch(call_args, extra)  
                    return extra["original_block"](call_args)

                def block_patch(args, extra):  
                    x = args["img"]  
                    options = args.get("transformer_options") or {}  
                    self.telemetry.total += 1

                    # Deterministic direct-replay guard: zero id() reuse bug, zero sync when wrapper ran.  
                    if layer_idx == 0:  
                        if self.step_state.updated_by_wrapper:  
                            self.step_state.updated_by_wrapper = False  
                        elif options.get("sigmas") is not None:  
                            self.step_state.update_cold(options, from_wrapper=False)  
                            if self._reblock_planner is not None:  
                                self._reblock_planner.clear_step_cache()

                    step_idx = self.step_state.step_index  
                    total_steps = self.step_state.total_steps  
                    eval_seq = self.step_state.eval_seq

                    spec = self.layout_adapter.extract_spec(options)  
                    plan = self.layout_adapter.canonical_plan(  
                        options,  
                        x.device,  
                        use_morton_3d=self.policy.use_morton_3d,  
                        align_to_q_block=False,  
                    )  
                    reason = self.policy.exact_reason(  
                        tokens=int(x.shape[0]),  
                        step_index=step_idx,  
                        total_steps=total_steps,  
                        block_index=layer_idx,  
                        plan=plan,  
                    )  
                    try:  
                        if reason is not None or spec is None:  
                            self.telemetry.exact += 1  
                            self.telemetry.last_reason = reason or "no_spec"  
                            return _invoke_downstream(_with_exact_override(args), extra)

                        raw_layout = options.get("minimax_h3_layout")

                        def sparse_attn_callback(h, rope_freqs=None, transformer_options={}):  
                            return self._run_block_sparse_attention(  
                                block.attn,  
                                h,  
                                rope_freqs,  
                                raw_layout=raw_layout,  
                                spec=spec,  
                                plan=plan,  
                                step_index=step_idx,  
                                eval_seq=eval_seq,  
                                layer_index=layer_idx,  
                            )

                        try:  
                            self.telemetry.approximate_calls += 1  
                            result = _invoke_downstream({**args, "attention": sparse_attn_callback}, extra)  
                            self.telemetry.approximate += 1  
                            self.telemetry.last_reason = f"canonical_sparse:{self.policy.layout_mode}"  
                            return result  
                        except Exception:  
                            self.telemetry.kernel_error += 1  
                            if self.policy.strict:  
                                raise  
                            self.telemetry.fallback += 1  
                            self.telemetry.exact += 1  
                            self.telemetry.last_reason = "kernel_error_fallback"  
                            return _invoke_downstream(_with_exact_override(args), extra)  
                    finally:  
                        if layer_idx == num_blocks - 1 and self._reblock_planner is not None:  
                            self._reblock_planner.clear_step_cache()

                return block_patch

            patched.set_model_patch_replace(_make_block_patch(), "dit", "double_block", layer_idx)

        # 3. Release cached permutation buffers on model cleanup.  
        try:  
            import comfy.patcher_extension as _pe

            patched.add_callback_with_key(  
                _pe.CallbacksMP.ON_CLEANUP,  
                "h3_canonical_block_sparse_cleanup",  
                lambda _patcher: self.reset(),  
            )  
        except Exception:  
            pass

        return patched

__all__ = [  
    "BLOCK_SPARSE_RUNTIME_KEY",  
    "H3BlockSparsePatcher",  
    "spark_canonical_kernel",  
]