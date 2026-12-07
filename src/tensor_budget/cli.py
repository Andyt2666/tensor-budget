"""Command-line interface for tensor-budget."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .hardware import GPU_PRESETS, format_bytes, format_params, resolve_gpu
from .inference import InferenceConfig, estimate_inference
from .models import MODEL_PRESETS, resolve_model
from .planner import plan_inference, plan_training, sweep_inference_context
from .report import (
    format_inference_text,
    format_plan_text,
    format_sweep_text,
    format_training_text,
    render_inference_html,
    render_training_html,
    to_json_payload,
)
from .training import TrainingConfig, estimate_training


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tensor-budget",
        description="Analytical VRAM, FLOPs, KV-cache, roofline latency, and parallelism planner.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # models
    p_models = sub.add_parser("models", help="List built-in model presets or inspect a config.json.")
    p_models.add_argument("--inspect", help="Preset name or path to HuggingFace config.json")
    p_models.add_argument("--json", action="store_true", help="Output JSON.")

    # gpus
    p_gpus = sub.add_parser("gpus", help="List built-in GPU hardware presets.")
    p_gpus.add_argument("--json", action="store_true", help="Output JSON.")

    # train
    p_train = sub.add_parser("train", help="Estimate per-GPU VRAM, FLOPs, and MFU for training.")
    p_train.add_argument("--model", required=True, help="Model preset or path to config.json.")
    p_train.add_argument("--gpu", default="h100-sxm-80g", help="GPU preset name.")
    p_train.add_argument("--vram-gb", type=float, default=None, help="Override GPU VRAM in GiB.")
    p_train.add_argument("--precision", default="bf16", choices=["fp32", "bf16", "fp16", "fp8"])
    p_train.add_argument("--optimizer", default="adamw", choices=["adamw", "adamw_8bit", "adafactor", "sgd"])
    p_train.add_argument("--peft", default="none", choices=["none", "lora", "qlora", "dora"])
    p_train.add_argument("--lora-rank", type=int, default=16)
    p_train.add_argument("--lora-targets", default="all_linear", choices=["attn", "all_linear"])
    p_train.add_argument("--zero", type=int, default=0, choices=[0, 1, 2, 3], help="ZeRO stage.")
    p_train.add_argument("--tp", type=int, default=1)
    p_train.add_argument("--pp", type=int, default=1)
    p_train.add_argument("--dp", type=int, default=1)
    p_train.add_argument("--cp", type=int, default=1)
    p_train.add_argument("--ep", type=int, default=1)
    p_train.add_argument("--micro-batch", type=int, default=1)
    p_train.add_argument("--grad-accum", type=int, default=1)
    p_train.add_argument("--seq-len", type=int, default=2048)
    p_train.add_argument("--ckpt", default="none", choices=["none", "selective", "full"])
    p_train.add_argument("--no-flash-attn", action="store_true")
    p_train.add_argument("--no-sequence-parallel", action="store_true")
    p_train.add_argument("--offload", default="none", choices=["none", "optimizer", "params"])
    p_train.add_argument("--json", action="store_true", help="Output JSON.")
    p_train.add_argument("--html", help="Write self-contained HTML report to path.")

    # infer
    p_infer = sub.add_parser("infer", help="Estimate inference VRAM, KV-cache, and roofline latency.")
    p_infer.add_argument("--model", required=True, help="Model preset or path to config.json.")
    p_infer.add_argument("--gpu", default="h100-sxm-80g", help="GPU preset name.")
    p_infer.add_argument("--vram-gb", type=float, default=None, help="Override GPU VRAM in GiB.")
    p_infer.add_argument("--weight-dtype", default="bf16", choices=["fp32", "bf16", "fp16", "fp8", "int8", "int4", "nf4"])
    p_infer.add_argument("--kv-dtype", default="bf16", choices=["fp32", "bf16", "fp16", "fp8", "int8", "int4"])
    p_infer.add_argument("--batch", type=int, default=1)
    p_infer.add_argument("--prompt-len", type=int, default=2048)
    p_infer.add_argument("--gen-len", type=int, default=512)
    p_infer.add_argument("--tp", type=int, default=1)
    p_infer.add_argument("--pp", type=int, default=1)
    p_infer.add_argument("--json", action="store_true", help="Output JSON.")
    p_infer.add_argument("--html", help="Write self-contained HTML report to path.")

    # plan
    p_plan = sub.add_parser("plan", help="Auto-recommend distributed & quantization strategies.")
    p_plan.add_argument("--mode", required=True, choices=["train", "infer"])
    p_plan.add_argument("--model", required=True, help="Model preset or path to config.json.")
    p_plan.add_argument("--gpu", default="h100-sxm-80g")
    p_plan.add_argument("--vram-gb", type=float, default=None)
    p_plan.add_argument("--max-gpus", type=int, default=8)
    p_plan.add_argument("--seq-len", type=int, default=4096)
    p_plan.add_argument("--gen-len", type=int, default=512)
    p_plan.add_argument("--batch", type=int, default=1)
    p_plan.add_argument("--no-peft", action="store_true", help="Disallow LoRA/QLoRA in training plans.")
    p_plan.add_argument("--top-k", type=int, default=8)
    p_plan.add_argument("--json", action="store_true")

    # sweep
    p_sweep = sub.add_parser("sweep", help="Sweep prompt lengths to inspect KV-cache & roofline scaling.")
    p_sweep.add_argument("--model", required=True)
    p_sweep.add_argument("--gpu", default="h100-sxm-80g")
    p_sweep.add_argument("--vram-gb", type=float, default=None)
    p_sweep.add_argument("--weight-dtype", default="bf16", choices=["fp32", "bf16", "fp16", "fp8", "int8", "int4", "nf4"])
    p_sweep.add_argument("--kv-dtype", default="bf16", choices=["fp32", "bf16", "fp16", "fp8", "int8", "int4"])
    p_sweep.add_argument("--batch", type=int, default=1)
    p_sweep.add_argument("--tp", type=int, default=1)
    p_sweep.add_argument("--pp", type=int, default=1)
    p_sweep.add_argument("--json", action="store_true")

    return parser


def _cmd_models(args: argparse.Namespace) -> int:
    if args.inspect:
        spec = resolve_model(args.inspect)
        summary = spec.parameter_summary()
        if args.json:
            print(to_json_payload({"spec": spec, "summary": summary}))
        else:
            print(f"Model        : {spec.name}")
            print(f"Attention    : {spec.resolved_attention_type.upper()} (heads={spec.num_attention_heads}, kv_heads={spec.resolved_kv_heads}, head_dim={spec.resolved_head_dim})")
            print(f"Layers / Dim : {spec.num_hidden_layers} layers x {spec.hidden_size} hidden (ffn={spec.intermediate_size})")
            print(f"Total Params : {format_params(summary.total_params)} ({summary.total_params:,})")
            print(f"Active Params: {format_params(summary.active_params)} ({summary.active_params:,})")
            print(f"KV / Token   : {format_bytes(spec.kv_cache_elements_per_token() * 2)} (BF16)")
        return 0

    if args.json:
        payload = {
            k: {
                "total_params": v.parameter_summary().total_params,
                "active_params": v.parameter_summary().active_params,
                "attention": v.resolved_attention_type,
                "layers": v.num_hidden_layers,
            }
            for k, v in MODEL_PRESETS.items()
        }
        print(to_json_payload(payload))
    else:
        print(f"{'Preset':<20} {'Total':>9} {'Active':>9} {'Attn':>6} {'Layers':>7} {'Experts':>9}")
        print("-" * 66)
        for name, spec in MODEL_PRESETS.items():
            s = spec.parameter_summary()
            exp = f"{spec.num_experts_per_tok}/{spec.num_experts}" if spec.is_moe else "dense"
            print(
                f"{name:<20} {format_params(s.total_params):>9} {format_params(s.active_params):>9} "
                f"{spec.resolved_attention_type.upper():>6} {spec.num_hidden_layers:>7} {exp:>9}"
            )
    return 0


def _cmd_gpus(args: argparse.Namespace) -> int:
    if args.json:
        print(to_json_payload(GPU_PRESETS))
        return 0
    print(f"{'Preset':<18} {'Name':<24} {'VRAM':>8} {'BF16':>10} {'FP8':>10} {'HBM BW':>10} {'NVLink':>9}")
    print("-" * 94)
    for key, g in GPU_PRESETS.items():
        nvl = f"{g.nvlink_bw_gb_s:.0f} GB/s" if g.nvlink_bw_gb_s > 0 else "PCIe"
        print(
            f"{key:<18} {g.name:<24} {g.vram_gb:>6.0f}GB {g.bf16_tflops:>8.1f}T "
            f"{g.fp8_tflops:>8.1f}T {g.mem_bandwidth_tb_s:>7.2f}TB/s {nvl:>9}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "models":
            return _cmd_models(args)
        if args.command == "gpus":
            return _cmd_gpus(args)

        model = resolve_model(args.model)
        gpu = resolve_gpu(args.gpu, vram_gb_override=args.vram_gb)

        if args.command == "train":
            cfg = TrainingConfig(
                precision=args.precision,
                optimizer=args.optimizer,
                peft=args.peft,
                lora_rank=args.lora_rank,
                lora_targets=args.lora_targets,
                zero_stage=args.zero,
                tp=args.tp,
                pp=args.pp,
                dp=args.dp,
                cp=args.cp,
                ep=args.ep,
                micro_batch_size=args.micro_batch,
                grad_accum_steps=args.grad_accum,
                seq_len=args.seq_len,
                activation_checkpointing=args.ckpt,
                use_flash_attention=not args.no_flash_attn,
                sequence_parallel=not args.no_sequence_parallel,
                cpu_offload=args.offload,
            )
            est = estimate_training(model, gpu, cfg)
            if args.html:
                Path(args.html).write_text(render_training_html(model, gpu, cfg, est), encoding="utf-8")
            if args.json:
                print(to_json_payload({"config": cfg, "estimate": est}))
            else:
                print(format_training_text(model, gpu, cfg, est))
            return 0 if est.fits_in_vram else 2

        if args.command == "infer":
            cfg = InferenceConfig(
                weight_dtype=args.weight_dtype,
                kv_dtype=args.kv_dtype,
                batch_size=args.batch,
                prompt_len=args.prompt_len,
                gen_len=args.gen_len,
                tp=args.tp,
                pp=args.pp,
            )
            est = estimate_inference(model, gpu, cfg)
            if args.html:
                Path(args.html).write_text(render_inference_html(model, gpu, cfg, est), encoding="utf-8")
            if args.json:
                print(to_json_payload({"config": cfg, "estimate": est}))
            else:
                print(format_inference_text(model, gpu, cfg, est))
            return 0 if est.fits_in_vram else 2

        if args.command == "plan":
            if args.mode == "train":
                plan = plan_training(
                    model,
                    gpu,
                    max_gpus=args.max_gpus,
                    seq_len=args.seq_len,
                    allow_peft=not args.no_peft,
                    top_k=args.top_k,
                )
            else:
                plan = plan_inference(
                    model,
                    gpu,
                    max_gpus=args.max_gpus,
                    prompt_len=args.seq_len,
                    gen_len=args.gen_len,
                    batch_size=args.batch,
                    top_k=args.top_k,
                )
            if args.json:
                print(to_json_payload(plan))
            else:
                print(format_plan_text(args.mode, model, gpu, plan))
            return 0 if plan.feasible else 2

        if args.command == "sweep":
            cfg = InferenceConfig(
                weight_dtype=args.weight_dtype,
                kv_dtype=args.kv_dtype,
                batch_size=args.batch,
                tp=args.tp,
                pp=args.pp,
            )
            rows = sweep_inference_context(model, gpu, cfg)
            if args.json:
                print(to_json_payload([{"seq_len": s, "estimate": e} for s, e in rows]))
            else:
                print(format_sweep_text(model, gpu, cfg, rows))
            return 0

    except (KeyError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0
