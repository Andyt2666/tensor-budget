"""Automatic distributed parallelism planner and context-scaling sweep engine."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from .hardware import GPUSpec
from .inference import InferenceConfig, InferenceEstimate, estimate_inference
from .models import ModelSpec
from .training import CkptMode, OptimizerType, PeftType, TrainingConfig, TrainingEstimate, estimate_training


@dataclass(frozen=True)
class TrainingPlanCandidate:
    """A ranked training strategy produced by the auto-planner."""

    config: TrainingConfig
    estimate: TrainingEstimate
    score: float
    label: str


@dataclass(frozen=True)
class InferencePlanCandidate:
    """A ranked inference deployment strategy produced by the auto-planner."""

    config: InferenceConfig
    estimate: InferenceEstimate
    score: float
    label: str


@dataclass(frozen=True)
class PlanResult:
    """Result container from training or inference planning."""

    feasible: tuple[TrainingPlanCandidate | InferencePlanCandidate, ...]
    best_infeasible: TrainingEstimate | InferenceEstimate | None
    notes: tuple[str, ...]


def _power_of_two_divisors(max_val: int, cap: int = 8) -> list[int]:
    vals = [1]
    cur = 2
    while cur <= min(max_val, cap):
        vals.append(cur)
        cur *= 2
    return vals


def plan_training(
    model: ModelSpec,
    gpu: GPUSpec,
    max_gpus: int = 8,
    seq_len: int = 4096,
    target_util_pct: float = 88.0,
    allow_peft: bool = True,
    precision: Literal["bf16", "fp16", "fp8", "fp32"] = "bf16",
    top_k: int = 8,
) -> PlanResult:
    """Search valid distributed & memory-saving strategies for training within max_gpus."""
    if max_gpus < 1:
        raise ValueError("max_gpus must be >= 1.")

    tp_choices = [
        t for t in _power_of_two_divisors(max_gpus, cap=8)
        if model.num_attention_heads % t == 0
    ]
    if not tp_choices:
        tp_choices = [1]

    pp_choices = [p for p in _power_of_two_divisors(max_gpus, cap=16)]
    zero_choices: list[Literal[0, 1, 2, 3]] = [0, 1, 2, 3]
    ckpt_choices: list[CkptMode] = ["none", "selective", "full"]
    peft_modes: list[tuple[PeftType, OptimizerType]] = [
        ("none", "adamw"),
        ("none", "adamw_8bit"),
    ]
    if allow_peft:
        peft_modes.extend([("lora", "adamw"), ("qlora", "adamw_8bit")])

    feasible: list[TrainingPlanCandidate] = []
    best_infeasible: TrainingEstimate | None = None

    for tp in tp_choices:
        for pp in pp_choices:
            if tp * pp > max_gpus:
                continue
            max_dp = max_gpus // (tp * pp)
            dp_choices = _power_of_two_divisors(max_dp, cap=max_dp)
            # Also include exact max_dp if it is not a power of 2
            if max_dp not in dp_choices:
                dp_choices.append(max_dp)

            for dp in dp_choices:
                for zero_stage in zero_choices:
                    if dp == 1 and zero_stage > 0:
                        continue
                    for peft, opt in peft_modes:
                        for ckpt in ckpt_choices:
                            # Prefer full precision TP<=8, avoid redundant combos
                            if peft == "qlora" and zero_stage == 3 and dp == 1:
                                continue
                            cfg = TrainingConfig(
                                precision=precision,
                                optimizer=opt,
                                peft=peft,
                                zero_stage=zero_stage,
                                tp=tp,
                                pp=pp,
                                dp=dp,
                                micro_batch_size=1,
                                seq_len=seq_len,
                                grad_accum_steps=1,
                                activation_checkpointing=ckpt,
                                use_flash_attention=True,
                                sequence_parallel=(tp > 1),
                            )
                            est = estimate_training(model, gpu, cfg)
                            if est.vram_utilization_pct <= target_util_pct:
                                # Rank: prioritize full FT slightly over PEFT if speed is comparable,
                                # reward throughput & MFU, lightly penalize extra GPUs & full ckpt
                                ft_bonus = 1.25 if peft == "none" else (1.0 if peft == "lora" else 0.85)
                                score = est.tokens_per_sec * ft_bonus
                                tag = (
                                    f"{peft.upper() if peft != 'none' else 'Full-FT'} | "
                                    f"TP={tp} PP={pp} DP={dp} ZeRO-{zero_stage} | "
                                    f"{opt} | ckpt={ckpt}"
                                )
                                feasible.append(
                                    TrainingPlanCandidate(
                                        config=cfg,
                                        estimate=est,
                                        score=score,
                                        label=tag,
                                    )
                                )
                            else:
                                if best_infeasible is None or est.total_vram_bytes < best_infeasible.total_vram_bytes:
                                    best_infeasible = est

    # Deduplicate keeping highest-scoring per (peft, tp, pp, dp, zero)
    feasible.sort(key=lambda c: (-c.score, c.estimate.world_size, c.estimate.vram_utilization_pct))
    seen_keys: set[tuple[str, int, int, int, int]] = set()
    deduped: list[TrainingPlanCandidate] = []
    for item in feasible:
        key = (
            item.config.peft,
            item.config.tp,
            item.config.pp,
            item.config.dp,
            item.config.zero_stage,
        )
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(item)
        if len(deduped) >= top_k:
            break

    notes: list[str] = []
    if not deduped:
        notes.append(
            f"No configuration fits within {max_gpus}x {gpu.name} at {target_util_pct:.0f}% VRAM cap."
        )
        if best_infeasible is not None:
            notes.append(
                f"Closest attempt required {best_infeasible.memory_breakdown_gb['total']:.2f} GiB/GPU "
                f"(vs {gpu.vram_gb:.1f} GiB available)."
            )
    elif all(c.config.peft != "none" for c in deduped):
        notes.append("Full fine-tuning did not fit within GPU budget; showing LoRA/QLoRA plans.")

    return PlanResult(
        feasible=tuple(deduped),
        best_infeasible=best_infeasible,
        notes=tuple(notes),
    )


def plan_inference(
    model: ModelSpec,
    gpu: GPUSpec,
    max_gpus: int = 8,
    prompt_len: int = 4096,
    gen_len: int = 512,
    batch_size: int = 1,
    target_util_pct: float = 90.0,
    top_k: int = 8,
) -> PlanResult:
    """Search valid inference precision & TP/PP layouts within max_gpus."""
    if max_gpus < 1:
        raise ValueError("max_gpus must be >= 1.")

    tp_choices = [
        t for t in _power_of_two_divisors(max_gpus, cap=8)
        if model.num_attention_heads % t == 0
    ]
    if not tp_choices:
        tp_choices = [1]
    pp_choices = _power_of_two_divisors(max_gpus, cap=8)

    dtype_pairs: list[tuple[Literal["bf16", "fp8", "int8", "int4"], Literal["bf16", "fp8", "int8"]]] = [
        ("bf16", "bf16"),
        ("fp8", "fp8"),
        ("fp8", "bf16"),
        ("int8", "int8"),
        ("int4", "fp8"),
        ("int4", "bf16"),
    ]

    feasible: list[InferencePlanCandidate] = []
    best_infeasible: InferenceEstimate | None = None

    for tp in tp_choices:
        for pp in pp_choices:
            if tp * pp > max_gpus:
                continue
            for w_dt, kv_dt in dtype_pairs:
                cfg = InferenceConfig(
                    weight_dtype=w_dt,
                    kv_dtype=kv_dt,
                    batch_size=batch_size,
                    prompt_len=prompt_len,
                    gen_len=gen_len,
                    tp=tp,
                    pp=pp,
                )
                est = estimate_inference(model, gpu, cfg)
                if est.vram_utilization_pct <= target_util_pct:
                    # Prefer higher decode throughput, fewer GPUs, higher precision tie-breaker
                    prec_bonus = 1.05 if w_dt == "bf16" else (1.0 if w_dt == "fp8" else 0.92)
                    score = est.decode_tokens_per_sec * prec_bonus / (1.0 + 0.05 * (est.world_size - 1))
                    label = f"W={w_dt.upper()} KV={kv_dt.upper()} | TP={tp} PP={pp}"
                    feasible.append(
                        InferencePlanCandidate(
                            config=cfg,
                            estimate=est,
                            score=score,
                            label=label,
                        )
                    )
                else:
                    if best_infeasible is None or est.total_vram_bytes < best_infeasible.total_vram_bytes:
                        best_infeasible = est

    feasible.sort(key=lambda c: (-c.score, c.estimate.world_size, c.estimate.tpot_ms))
    top = tuple(feasible[:top_k])

    notes: list[str] = []
    if not top:
        notes.append(
            f"Model cannot serve on <= {max_gpus}x {gpu.name} at batch={batch_size}, seq={prompt_len + gen_len}."
        )
        if best_infeasible is not None:
            notes.append(
                f"Minimum memory achieved was {best_infeasible.memory_breakdown_gb['total']:.2f} GiB/GPU."
            )

    return PlanResult(feasible=top, best_infeasible=best_infeasible, notes=tuple(notes))


def sweep_inference_context(
    model: ModelSpec,
    gpu: GPUSpec,
    base_cfg: InferenceConfig,
    seq_lens: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072),
) -> list[tuple[int, InferenceEstimate]]:
    """Sweep prompt context lengths to inspect KV-cache & roofline scaling."""
    results: list[tuple[int, InferenceEstimate]] = []
    for s in seq_lens:
        cfg = replace(base_cfg, prompt_len=s, gen_len=min(base_cfg.gen_len, 512))
        results.append((s, estimate_inference(model, gpu, cfg)))
    return results
