"""Training VRAM, FLOPs, communication overhead, and MFU estimator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .hardware import GIB, GPUSpec, dtype_bytes
from .models import ModelSpec

OptimizerType = Literal["adamw", "adamw_8bit", "adafactor", "sgd"]
PeftType = Literal["none", "lora", "qlora", "dora"]
CkptMode = Literal["none", "selective", "full"]
OffloadMode = Literal["none", "optimizer", "params"]


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for distributed or single-GPU training."""

    precision: Literal["fp32", "bf16", "fp16", "fp8"] = "bf16"
    optimizer: OptimizerType = "adamw"
    mixed_precision_master_weights: bool | None = None
    peft: PeftType = "none"
    lora_rank: int = 16
    lora_targets: Literal["attn", "all_linear"] = "all_linear"

    zero_stage: Literal[0, 1, 2, 3] = 0
    tp: int = 1
    pp: int = 1
    dp: int = 1
    cp: int = 1
    ep: int = 1

    micro_batch_size: int = 1
    seq_len: int = 2048
    grad_accum_steps: int = 1

    activation_checkpointing: CkptMode = "none"
    use_flash_attention: bool = True
    sequence_parallel: bool = True
    cpu_offload: OffloadMode = "none"
    cuda_overhead_gb: float = 1.0

    def __post_init__(self) -> None:
        if any(v < 1 for v in (self.tp, self.pp, self.dp, self.cp, self.ep)):
            raise ValueError("Parallelism degrees (tp, pp, dp, cp, ep) must all be >= 1.")
        if self.zero_stage not in (0, 1, 2, 3):
            raise ValueError("zero_stage must be 0, 1, 2, or 3.")
        if self.micro_batch_size < 1 or self.seq_len < 1 or self.grad_accum_steps < 1:
            raise ValueError("micro_batch_size, seq_len, and grad_accum_steps must be >= 1.")
        if self.cuda_overhead_gb < 0:
            raise ValueError("cuda_overhead_gb must be >= 0.")

    @property
    def world_size(self) -> int:
        return self.tp * self.pp * self.dp * self.cp

    @property
    def global_batch_size(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.dp

    @property
    def tokens_per_step(self) -> int:
        return self.global_batch_size * self.seq_len


@dataclass(frozen=True)
class TrainingEstimate:
    """Per-GPU memory breakdown, compute budget, and bottleneck diagnostics."""

    model_name: str
    gpu_name: str
    world_size: int
    total_params: int
    trainable_params: int

    weights_bytes: float
    gradients_bytes: float
    optimizer_bytes: float
    activations_bytes: float
    logits_buffer_bytes: float
    overhead_bytes: float

    total_vram_bytes: float
    gpu_vram_bytes: int
    vram_utilization_pct: float
    fits_in_vram: bool

    step_flops: float
    compute_time_s: float
    comm_time_s: float
    step_time_s: float
    tokens_per_sec: float
    mfu_pct: float
    warnings: tuple[str, ...]

    @property
    def memory_breakdown_gb(self) -> dict[str, float]:
        return {
            "weights": self.weights_bytes / GIB,
            "gradients": self.gradients_bytes / GIB,
            "optimizer": self.optimizer_bytes / GIB,
            "activations": self.activations_bytes / GIB,
            "logits_buffer": self.logits_buffer_bytes / GIB,
            "overhead": self.overhead_bytes / GIB,
            "total": self.total_vram_bytes / GIB,
        }


def _optimizer_bytes_per_param(cfg: TrainingConfig) -> float:
    has_master = cfg.mixed_precision_master_weights
    if has_master is None:
        has_master = cfg.precision != "fp32" and cfg.optimizer == "adamw"

    master_bytes = 4.0 if (has_master and cfg.precision != "fp32") else 0.0

    if cfg.optimizer == "adamw":
        # FP32 momentum (m) + FP32 variance (v) + optional FP32 master weights
        return 8.0 + master_bytes
    if cfg.optimizer == "adamw_8bit":
        # 8-bit m + 8-bit v + ~0.125 B blockwise quantization scales
        return 2.125 + master_bytes
    if cfg.optimizer == "adafactor":
        # Factored second moment + optional master weights
        return 4.0 + master_bytes
    if cfg.optimizer == "sgd":
        # FP32 momentum buffer
        return 4.0 + master_bytes
    raise ValueError(f"Unsupported optimizer '{cfg.optimizer}'")


def _activation_bytes_per_layer(model: ModelSpec, cfg: TrainingConfig) -> float:
    """Megatron-LM style activation memory per transformer layer on one GPU."""
    b = cfg.micro_batch_size
    s = math.ceil(cfg.seq_len / cfg.cp)
    h = model.hidden_size
    a = model.num_attention_heads
    f = model.intermediate_size
    t = cfg.tp
    sp = t if cfg.sequence_parallel else 1

    # Element size for activations (usually BF16/FP16 = 2B, or FP8 = 1B)
    act_elem = 1.0 if cfg.precision == "fp8" else 2.0

    if cfg.activation_checkpointing == "full":
        # Store only the layer boundary input tensor (b, s, h) per checkpointed layer
        return b * s * h * act_elem / sp

    # Attention activations: QKV input, Q/K/V projections, attention output, dropout/norms
    attn_linear_elems = b * s * h * (5.0 / sp + 4.0 / t)
    if cfg.use_flash_attention or cfg.activation_checkpointing == "selective":
        # FlashAttention / selective ckpt avoids storing O(s^2) attention score matrices
        attn_score_elems = b * a * s * 2.0 / t  # logsumexp + softmax stats
    else:
        # Standard materialized attention: 2 * S^2 (scores + softmax probs) + dropout mask
        attn_score_elems = b * a * s * s * 2.5 / t

    # MLP / MoE activations
    if model.is_moe:
        moe_dim = model.resolved_moe_intermediate
        active_experts = model.num_experts_per_tok + model.num_shared_experts
        mlp_mult = 3.0 if model.gated_mlp else 2.0
        mlp_elems = b * s * (2.0 * h / sp + active_experts * mlp_mult * moe_dim / t)
    else:
        mlp_mult = 3.0 if model.gated_mlp else 2.0
        mlp_elems = b * s * (2.0 * h / sp + mlp_mult * f / t)

    return (attn_linear_elems + attn_score_elems + mlp_elems) * act_elem


def estimate_training(
    model: ModelSpec,
    gpu: GPUSpec,
    cfg: TrainingConfig,
) -> TrainingEstimate:
    """Estimate per-GPU VRAM breakdown, compute step time, and MFU for training."""
    if cfg.ep > 1:
        if not model.is_moe:
            raise ValueError("Expert parallelism (ep > 1) requires an MoE model.")
        if model.num_experts % cfg.ep != 0:
            raise ValueError(
                f"num_experts ({model.num_experts}) must be divisible by ep ({cfg.ep})."
            )
        if cfg.dp % cfg.ep != 0:
            raise ValueError(f"dp ({cfg.dp}) must be divisible by ep ({cfg.ep}).")

    summary = model.parameter_summary()
    total_params = summary.total_params
    routed_params = summary.routed_expert_params
    non_routed_params = total_params - routed_params

    # 1. Weight bytes per GPU
    w_elem = dtype_bytes(cfg.precision)
    if cfg.peft == "qlora":
        # 4-bit NF4 base weights (~0.532 B/param incl. double-quant scales) + BF16 LoRA adapters
        base_elem = 0.532
        lora_params = model.lora_trainable_params(rank=cfg.lora_rank, targets=cfg.lora_targets)
        trainable_params = lora_params
    elif cfg.peft in ("lora", "dora"):
        base_elem = w_elem
        lora_params = model.lora_trainable_params(rank=cfg.lora_rank, targets=cfg.lora_targets)
        trainable_params = lora_params
    else:
        base_elem = w_elem
        lora_params = 0
        trainable_params = total_params

    dp_weight_shard = cfg.dp if cfg.zero_stage == 3 else 1
    dp_expert_weight_shard = (cfg.dp // cfg.ep) if cfg.zero_stage == 3 else 1

    if cfg.cpu_offload == "params":
        # With ZeRO-3 parameter CPU offload, only ~2 layers stay pinned on GPU at a time
        layer_ratio = min(1.0, 2.0 / model.num_hidden_layers)
        weights_bytes = (
            (non_routed_params * base_elem / (cfg.tp * cfg.pp * dp_weight_shard))
            + (routed_params * base_elem / (cfg.tp * cfg.pp * cfg.ep * dp_expert_weight_shard))
        ) * layer_ratio
    else:
        weights_bytes = (
            non_routed_params * base_elem / (cfg.tp * cfg.pp * dp_weight_shard)
            + routed_params * base_elem / (cfg.tp * cfg.pp * cfg.ep * dp_expert_weight_shard)
        )
    if lora_params > 0:
        weights_bytes += lora_params * 2.0 / (cfg.tp * cfg.pp * dp_weight_shard)

    # 2. Gradients bytes per GPU
    grad_elem = 4.0 if cfg.precision == "fp32" else 2.0
    dp_grad_shard = cfg.dp if cfg.zero_stage >= 2 else 1
    dp_expert_grad_shard = (cfg.dp // cfg.ep) if cfg.zero_stage >= 2 else 1

    if cfg.peft != "none":
        gradients_bytes = trainable_params * grad_elem / (cfg.tp * cfg.pp * dp_grad_shard)
    else:
        gradients_bytes = (
            non_routed_params * grad_elem / (cfg.tp * cfg.pp * dp_grad_shard)
            + routed_params * grad_elem / (cfg.tp * cfg.pp * cfg.ep * dp_expert_grad_shard)
        )

    # 3. Optimizer state bytes per GPU
    opt_elem = _optimizer_bytes_per_param(cfg)
    dp_opt_shard = cfg.dp if cfg.zero_stage >= 1 else 1
    dp_expert_opt_shard = (cfg.dp // cfg.ep) if cfg.zero_stage >= 1 else 1

    if cfg.cpu_offload in ("optimizer", "params"):
        optimizer_bytes = 0.0
    elif cfg.peft != "none":
        optimizer_bytes = trainable_params * opt_elem / (cfg.tp * cfg.pp * dp_opt_shard)
    else:
        optimizer_bytes = (
            non_routed_params * opt_elem / (cfg.tp * cfg.pp * dp_opt_shard)
            + routed_params * opt_elem / (cfg.tp * cfg.pp * cfg.ep * dp_expert_opt_shard)
        )

    # 4. Activation memory per GPU (stage-0 worst case in 1F1B pipeline schedule)
    layers_per_stage = math.ceil(model.num_hidden_layers / cfg.pp)
    in_flight_stages = min(cfg.pp, cfg.grad_accum_steps)
    per_layer_act = _activation_bytes_per_layer(model, cfg)
    stored_acts = layers_per_stage * in_flight_stages * per_layer_act

    if cfg.activation_checkpointing == "full":
        # Add working memory of 1 full layer recomputed during backward pass
        unckpt_cfg = TrainingConfig(
            precision=cfg.precision,
            micro_batch_size=cfg.micro_batch_size,
            seq_len=cfg.seq_len,
            tp=cfg.tp,
            cp=cfg.cp,
            use_flash_attention=cfg.use_flash_attention,
            sequence_parallel=cfg.sequence_parallel,
            activation_checkpointing="none",
        )
        stored_acts += _activation_bytes_per_layer(model, unckpt_cfg)

    # Cross-entropy FP32 logits buffer on final pipeline stage
    s_local = math.ceil(cfg.seq_len / cfg.cp)
    logits_buffer_bytes = 4.0 * cfg.micro_batch_size * s_local * model.vocab_size / cfg.tp

    # 5. CUDA / PyTorch allocator / NCCL bucket overhead
    overhead_bytes = cfg.cuda_overhead_gb * GIB

    total_vram_bytes = (
        weights_bytes
        + gradients_bytes
        + optimizer_bytes
        + stored_acts
        + logits_buffer_bytes
        + overhead_bytes
    )
    gpu_vram_bytes = gpu.vram_bytes
    util_pct = (total_vram_bytes / gpu_vram_bytes) * 100.0
    fits = total_vram_bytes <= gpu_vram_bytes

    # 6. Compute FLOPs, communication overhead, and MFU
    fwd_flops_per_tok = model.forward_flops_per_token(cfg.seq_len)
    if cfg.activation_checkpointing == "full":
        bwd_mult = 4.0
    elif cfg.activation_checkpointing == "selective":
        bwd_mult = 3.15
    else:
        bwd_mult = 3.0

    # For LoRA, frozen base weights still undergo forward + input-gradient backward (~3x)
    step_flops = fwd_flops_per_tok * bwd_mult * cfg.tokens_per_step

    peak_flops_per_gpu = gpu.peak_tflops(cfg.precision) * 1e12
    # Realistic tensor-core efficiency ceiling (~55% dense compute efficiency)
    effective_compute_flops = cfg.world_size * peak_flops_per_gpu * 0.55
    compute_time_s = step_flops / effective_compute_flops

    # Analytical communication volume (bytes/GPU/step)
    bw_bytes_s = gpu.inter_gpu_bw_gb_s * 1e9
    act_elem = 1.0 if cfg.precision == "fp8" else 2.0
    comm_bytes = 0.0
    if cfg.tp > 1:
        # 2 AllReduces per layer in fwd + 2 in bwd, ring factor 2*(tp-1)/tp
        ring = 2.0 * (cfg.tp - 1) / cfg.tp
        tp_msg = 4.0 * cfg.micro_batch_size * s_local * model.hidden_size * act_elem
        comm_bytes += cfg.grad_accum_steps * layers_per_stage * tp_msg * ring
    if cfg.dp > 1:
        ring_dp = 2.0 * (cfg.dp - 1) / cfg.dp
        if cfg.zero_stage == 3:
            # AllGather weights (fwd + bwd) + ReduceScatter grads
            comm_bytes += 1.5 * (total_params * w_elem / (cfg.tp * cfg.pp)) * ring_dp
        else:
            comm_bytes += (trainable_params * grad_elem / (cfg.tp * cfg.pp)) * ring_dp
    if cfg.pp > 1:
        p2p_msg = 2.0 * cfg.micro_batch_size * s_local * model.hidden_size * act_elem
        comm_bytes += cfg.grad_accum_steps * p2p_msg

    # Assume 50% overlap of communication with compute
    raw_comm_time = comm_bytes / bw_bytes_s if bw_bytes_s > 0 else 0.0
    comm_time_s = max(0.0, raw_comm_time * 0.5)
    step_time_s = max(compute_time_s, 1e-9) + comm_time_s
    tokens_per_sec = cfg.tokens_per_step / step_time_s

    achieved_flops_per_gpu = step_flops / (cfg.world_size * step_time_s)
    mfu_pct = min(100.0, (achieved_flops_per_gpu / peak_flops_per_gpu) * 100.0)

    warnings: list[str] = []
    if not fits:
        warnings.append(
            f"OOM: requires {total_vram_bytes / GIB:.2f} GiB per GPU, exceeds {gpu.vram_gb:.1f} GiB."
        )
    elif util_pct > 90.0:
        warnings.append(
            f"High VRAM pressure ({util_pct:.1f}%): allocator fragmentation may trigger OOM."
        )
    if cfg.tp > 1 and gpu.nvlink_bw_gb_s == 0:
        warnings.append(
            "TP > 1 over PCIe without NVLink incurs heavy AllReduce communication penalties."
        )
    if not cfg.use_flash_attention and cfg.seq_len >= 4096 and cfg.activation_checkpointing == "none":
        warnings.append(
            "Standard attention without FlashAttention or selective checkpointing explodes O(S^2) VRAM."
        )
    if cfg.cpu_offload != "none":
        warnings.append(
            f"CPU offload ({cfg.cpu_offload}) saves VRAM but significantly bottlenecks step time over PCIe."
        )

    return TrainingEstimate(
        model_name=model.name,
        gpu_name=gpu.name,
        world_size=cfg.world_size,
        total_params=total_params,
        trainable_params=trainable_params,
        weights_bytes=weights_bytes,
        gradients_bytes=gradients_bytes,
        optimizer_bytes=optimizer_bytes,
        activations_bytes=stored_acts,
        logits_buffer_bytes=logits_buffer_bytes,
        overhead_bytes=overhead_bytes,
        total_vram_bytes=total_vram_bytes,
        gpu_vram_bytes=gpu_vram_bytes,
        vram_utilization_pct=util_pct,
        fits_in_vram=fits,
        step_flops=step_flops,
        compute_time_s=compute_time_s,
        comm_time_s=comm_time_s,
        step_time_s=step_time_s,
        tokens_per_sec=tokens_per_sec,
        mfu_pct=mfu_pct,
        warnings=tuple(warnings),
    )
