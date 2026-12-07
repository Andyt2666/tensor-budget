"""Inference VRAM, KV-cache capacity, and roofline prefill/decode latency estimator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .hardware import GIB, GPUSpec, dtype_bytes
from .models import ModelSpec


@dataclass(frozen=True)
class InferenceConfig:
    """Configuration for LLM inference serving."""

    weight_dtype: Literal["fp32", "bf16", "fp16", "fp8", "int8", "int4", "nf4"] = "bf16"
    kv_dtype: Literal["fp32", "bf16", "fp16", "fp8", "int8", "int4"] = "bf16"
    batch_size: int = 1
    prompt_len: int = 2048
    gen_len: int = 512
    tp: int = 1
    pp: int = 1
    kv_overhead_factor: float = 1.08
    cuda_overhead_gb: float = 0.8

    def __post_init__(self) -> None:
        if self.batch_size < 1 or self.prompt_len < 1 or self.gen_len < 0:
            raise ValueError("batch_size and prompt_len must be >= 1; gen_len >= 0.")
        if self.tp < 1 or self.pp < 1:
            raise ValueError("tp and pp must be >= 1.")
        if self.kv_overhead_factor < 1.0:
            raise ValueError("kv_overhead_factor must be >= 1.0.")

    @property
    def total_seq_len(self) -> int:
        return self.prompt_len + self.gen_len

    @property
    def world_size(self) -> int:
        return self.tp * self.pp


@dataclass(frozen=True)
class InferenceEstimate:
    """Per-GPU memory breakdown, max concurrency, and roofline latency metrics."""

    model_name: str
    gpu_name: str
    world_size: int
    total_params: int
    active_params: int

    weights_bytes: float
    kv_cache_bytes: float
    kv_bytes_per_token_global: float
    activation_workspace_bytes: float
    overhead_bytes: float

    total_vram_bytes: float
    gpu_vram_bytes: int
    vram_utilization_pct: float
    fits_in_vram: bool
    max_batch_size: int

    prefill_flops: float
    prefill_arithmetic_intensity: float
    prefill_bottleneck: Literal["compute-bound", "memory-bound"]
    ttft_ms: float

    decode_flops_per_step: float
    decode_bytes_moved_per_step: float
    decode_arithmetic_intensity: float
    decode_bottleneck: Literal["compute-bound", "memory-bound"]
    tpot_ms: float
    decode_tokens_per_sec: float
    warnings: tuple[str, ...]

    @property
    def memory_breakdown_gb(self) -> dict[str, float]:
        return {
            "weights": self.weights_bytes / GIB,
            "kv_cache": self.kv_cache_bytes / GIB,
            "workspace": self.activation_workspace_bytes / GIB,
            "overhead": self.overhead_bytes / GIB,
            "total": self.total_vram_bytes / GIB,
        }


def estimate_inference(
    model: ModelSpec,
    gpu: GPUSpec,
    cfg: InferenceConfig,
) -> InferenceEstimate:
    """Estimate inference VRAM, max batch size, and roofline TTFT/TPOT."""
    summary = model.parameter_summary()
    w_elem = dtype_bytes(cfg.weight_dtype)
    kv_elem = dtype_bytes(cfg.kv_dtype)

    world = cfg.world_size
    weights_bytes = summary.total_params * w_elem / world

    # KV-cache across all layers (replicated if tp > n_kv_heads for GQA/MQA, else sharded by tp*pp)
    kv_elems_per_tok = model.kv_cache_elements_per_token()
    kv_bytes_per_token_global = kv_elems_per_tok * kv_elem * cfg.kv_overhead_factor

    if model.resolved_attention_type == "mla":
        # MLA latent cache is replicated across TP heads unless TP-duplicated; sharded across PP
        kv_shard = cfg.pp
    else:
        kv_tp_shard = min(cfg.tp, model.resolved_kv_heads)
        kv_shard = kv_tp_shard * cfg.pp

    kv_per_token_per_gpu = kv_bytes_per_token_global / kv_shard
    kv_cache_bytes = kv_per_token_per_gpu * cfg.batch_size * cfg.total_seq_len

    # Runtime activation workspace (chunked prefill buffer + logits)
    prefill_chunk = min(cfg.batch_size * cfg.prompt_len, 8192)
    workspace_bytes = (
        prefill_chunk * model.hidden_size * 16.0 / cfg.tp
        + cfg.batch_size * model.vocab_size * 2.0 / cfg.tp
    )
    overhead_bytes = cfg.cuda_overhead_gb * GIB

    total_vram_bytes = weights_bytes + kv_cache_bytes + workspace_bytes + overhead_bytes
    gpu_vram_bytes = gpu.vram_bytes
    util_pct = (total_vram_bytes / gpu_vram_bytes) * 100.0
    fits = total_vram_bytes <= gpu_vram_bytes

    # Max batch size that fits at target total_seq_len
    available_for_kv = gpu_vram_bytes - weights_bytes - overhead_bytes - (
        min(cfg.prompt_len, 8192) * model.hidden_size * 16.0 / cfg.tp
    )
    kv_per_seq = kv_per_token_per_gpu * cfg.total_seq_len + (model.vocab_size * 2.0 / cfg.tp)
    if available_for_kv <= 0 or kv_per_seq <= 0:
        max_batch_size = 0
    else:
        max_batch_size = max(0, int(math.floor(available_for_kv / kv_per_seq)))

    # Roofline hardware limits (summed across world_size GPUs)
    # Use BF16/FP8 compute ceiling depending on weight dtype
    compute_dtype = "fp8" if cfg.weight_dtype in ("fp8", "int8", "int4", "nf4") else cfg.weight_dtype
    peak_flops = gpu.peak_tflops(compute_dtype) * 1e12 * world * 0.70  # ~70% roofline ridge achievable
    mem_bw_bytes_s = gpu.mem_bandwidth_tb_s * 1e12 * world * 0.80  # ~80% HBM bandwidth efficiency
    ridge_point = peak_flops / mem_bw_bytes_s

    # --- Prefill Phase ---
    prefill_tokens = cfg.batch_size * cfg.prompt_len
    prefill_flops = model.forward_flops_per_token(cfg.prompt_len) * prefill_tokens
    # Prefill reads active weights once (plus small KV writes)
    prefill_bytes_moved = (
        summary.active_params * w_elem
        + prefill_tokens * kv_bytes_per_token_global
    )
    prefill_ai = prefill_flops / max(prefill_bytes_moved, 1.0)
    prefill_bottleneck: Literal["compute-bound", "memory-bound"] = (
        "compute-bound" if prefill_ai >= ridge_point else "memory-bound"
    )
    prefill_compute_s = prefill_flops / peak_flops
    prefill_mem_s = prefill_bytes_moved / mem_bw_bytes_s
    # Communication latency for TP AllReduce per layer (2 * L per forward pass)
    tp_comm_s = 0.0
    if cfg.tp > 1:
        bw = gpu.inter_gpu_bw_gb_s * 1e9
        ring = 2.0 * (cfg.tp - 1) / cfg.tp
        msg_bytes = 2.0 * prefill_tokens * model.hidden_size * 2.0
        tp_comm_s = (model.num_hidden_layers * msg_bytes * ring) / bw
    ttft_ms = (max(prefill_compute_s, prefill_mem_s) + tp_comm_s) * 1000.0

    # --- Decode Phase (1 step generating cfg.batch_size tokens) ---
    mid_ctx = cfg.prompt_len + cfg.gen_len / 2.0
    decode_flops_per_step = model.forward_flops_per_token(int(mid_ctx)) * cfg.batch_size
    # Decode reads active weights + entire KV cache for batch
    # For MoE at batch_size > 1, expected active weights grow up to total experts via coupon collector
    if model.is_moe and cfg.batch_size > 1:
        # Expected fraction of experts hit per layer: 1 - (1 - k/E)^B
        p_miss = (1.0 - model.num_experts_per_tok / model.num_experts) ** cfg.batch_size
        effective_expert_frac = 1.0 - p_miss
        non_routed = summary.total_params - summary.routed_expert_params
        active_weights_read = (
            non_routed + summary.routed_expert_params * effective_expert_frac
        ) * w_elem
    else:
        active_weights_read = summary.active_params * w_elem

    decode_bytes_moved = (
        active_weights_read
        + cfg.batch_size * mid_ctx * kv_bytes_per_token_global
    )
    decode_ai = decode_flops_per_step / max(decode_bytes_moved, 1.0)
    decode_bottleneck: Literal["compute-bound", "memory-bound"] = (
        "compute-bound" if decode_ai >= ridge_point else "memory-bound"
    )
    decode_compute_s = decode_flops_per_step / peak_flops
    decode_mem_s = decode_bytes_moved / mem_bw_bytes_s
    decode_tp_comm_s = 0.0
    if cfg.tp > 1:
        bw = gpu.inter_gpu_bw_gb_s * 1e9
        ring = 2.0 * (cfg.tp - 1) / cfg.tp
        # Latency floor (~1.5us per collective) + bandwidth term
        msg_bytes = 2.0 * cfg.batch_size * model.hidden_size * 2.0
        decode_tp_comm_s = model.num_hidden_layers * (3e-6 + (msg_bytes * ring) / bw)

    tpot_s = max(decode_compute_s, decode_mem_s) + decode_tp_comm_s
    tpot_ms = tpot_s * 1000.0
    decode_tokens_per_sec = cfg.batch_size / max(tpot_s, 1e-9)

    warnings: list[str] = []
    if not fits:
        warnings.append(
            f"OOM: requires {total_vram_bytes / GIB:.2f} GiB/GPU, exceeds {gpu.vram_gb:.1f} GiB."
        )
    elif util_pct > 90.0:
        warnings.append(
            f"Tight VRAM headroom ({util_pct:.1f}%): consider FP8 KV-cache or INT4/FP8 weights."
        )
    if cfg.tp > 1 and gpu.nvlink_bw_gb_s == 0:
        warnings.append("TP > 1 over PCIe adds noticeable AllReduce latency to TPOT.")
    if cfg.total_seq_len > model.max_position_embeddings:
        warnings.append(
            f"Sequence length ({cfg.total_seq_len}) exceeds model max_position_embeddings ({model.max_position_embeddings})."
        )

    return InferenceEstimate(
        model_name=model.name,
        gpu_name=gpu.name,
        world_size=world,
        total_params=summary.total_params,
        active_params=summary.active_params,
        weights_bytes=weights_bytes,
        kv_cache_bytes=kv_cache_bytes,
        kv_bytes_per_token_global=kv_bytes_per_token_global,
        activation_workspace_bytes=workspace_bytes,
        overhead_bytes=overhead_bytes,
        total_vram_bytes=total_vram_bytes,
        gpu_vram_bytes=gpu_vram_bytes,
        vram_utilization_pct=util_pct,
        fits_in_vram=fits,
        max_batch_size=max_batch_size,
        prefill_flops=prefill_flops,
        prefill_arithmetic_intensity=prefill_ai,
        prefill_bottleneck=prefill_bottleneck,
        ttft_ms=ttft_ms,
        decode_flops_per_step=decode_flops_per_step,
        decode_bytes_moved_per_step=decode_bytes_moved,
        decode_arithmetic_intensity=decode_ai,
        decode_bottleneck=decode_bottleneck,
        tpot_ms=tpot_ms,
        decode_tokens_per_sec=decode_tokens_per_sec,
        warnings=tuple(warnings),
    )
