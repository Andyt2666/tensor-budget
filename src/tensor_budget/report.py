"""Terminal, JSON, Markdown, and self-contained interactive HTML report generators."""

from __future__ import annotations

import html
import json
from dataclasses import asdict
from typing import Any

from .hardware import GIB, GPUSpec, format_bytes, format_flops, format_params
from .inference import InferenceConfig, InferenceEstimate
from .models import ModelSpec
from .planner import InferencePlanCandidate, PlanResult, TrainingPlanCandidate
from .training import TrainingConfig, TrainingEstimate


def _status_badge(fits: bool, util_pct: float) -> str:
    if not fits:
        return "OOM"
    if util_pct > 90.0:
        return "TIGHT"
    return "OK"


def format_training_text(
    model: ModelSpec,
    gpu: GPUSpec,
    cfg: TrainingConfig,
    est: TrainingEstimate,
) -> str:
    summary = model.parameter_summary()
    gb = est.memory_breakdown_gb
    status = _status_badge(est.fits_in_vram, est.vram_utilization_pct)
    lines = [
        f"=== tensor-budget | Training Analysis [{status}] ===",
        f"Model       : {model.name} (total={format_params(summary.total_params)}, "
        f"active={format_params(summary.active_params)}, attn={model.resolved_attention_type.upper()})",
        f"Cluster     : {est.world_size}x {gpu.name} ({gpu.vram_gb:.1f} GiB/GPU)",
        f"Parallelism : TP={cfg.tp} PP={cfg.pp} DP={cfg.dp} CP={cfg.cp} EP={cfg.ep} | ZeRO-{cfg.zero_stage}",
        f"Setup       : precision={cfg.precision}, optimizer={cfg.optimizer}, peft={cfg.peft}, "
        f"ckpt={cfg.activation_checkpointing}, flash_attn={cfg.use_flash_attention}",
        f"Batch       : micro={cfg.micro_batch_size}, grad_accum={cfg.grad_accum_steps}, "
        f"global_batch={cfg.global_batch_size}, seq_len={cfg.seq_len} ({cfg.tokens_per_step:,} tok/step)",
        f"Trainable   : {format_params(est.trainable_params)} "
        f"({100.0 * est.trainable_params / est.total_params:.2f}%)",
        "",
        "Per-GPU VRAM Breakdown:",
        f"  Weights       : {gb['weights']:7.2f} GiB",
        f"  Gradients     : {gb['gradients']:7.2f} GiB",
        f"  Optimizer     : {gb['optimizer']:7.2f} GiB",
        f"  Activations   : {gb['activations']:7.2f} GiB",
        f"  Logits Buffer : {gb['logits_buffer']:7.2f} GiB",
        f"  CUDA Overhead : {gb['overhead']:7.2f} GiB",
        "  ------------------------------------",
        f"  TOTAL / GPU   : {gb['total']:7.2f} GiB / {gpu.vram_gb:.1f} GiB ({est.vram_utilization_pct:.1f}%)",
        "",
        "Compute & Throughput Estimate:",
        f"  Step FLOPs    : {format_flops(est.step_flops)}",
        f"  Compute Time  : {est.compute_time_s * 1000:.2f} ms | Comm Time: {est.comm_time_s * 1000:.2f} ms",
        f"  Step Time     : {est.step_time_s * 1000:.2f} ms | Throughput: {est.tokens_per_sec:,.0f} tok/s",
        f"  Est. MFU      : {est.mfu_pct:.1f}%",
    ]
    if est.warnings:
        lines.append("")
        lines.append("Diagnostics:")
        for w in est.warnings:
            lines.append(f"  [!] {w}")
    return "\n".join(lines)


def format_inference_text(
    model: ModelSpec,
    gpu: GPUSpec,
    cfg: InferenceConfig,
    est: InferenceEstimate,
) -> str:
    gb = est.memory_breakdown_gb
    status = _status_badge(est.fits_in_vram, est.vram_utilization_pct)
    lines = [
        f"=== tensor-budget | Inference & Roofline Analysis [{status}] ===",
        f"Model       : {model.name} (total={format_params(est.total_params)}, "
        f"active={format_params(est.active_params)}, attn={model.resolved_attention_type.upper()})",
        f"Hardware    : {est.world_size}x {gpu.name} ({gpu.vram_gb:.1f} GiB/GPU, {gpu.mem_bandwidth_tb_s:.2f} TB/s HBM)",
        f"Serving     : weights={cfg.weight_dtype}, kv={cfg.kv_dtype}, TP={cfg.tp}, PP={cfg.pp}",
        f"Workload    : batch={cfg.batch_size}, prompt={cfg.prompt_len}, gen={cfg.gen_len} "
        f"(total_seq={cfg.total_seq_len})",
        "",
        "Per-GPU VRAM Breakdown:",
        f"  Weights       : {gb['weights']:7.2f} GiB",
        f"  KV Cache      : {gb['kv_cache']:7.2f} GiB ({format_bytes(est.kv_bytes_per_token_global)}/tok global)",
        f"  Workspace     : {gb['workspace']:7.2f} GiB",
        f"  CUDA Overhead : {gb['overhead']:7.2f} GiB",
        "  ------------------------------------",
        f"  TOTAL / GPU   : {gb['total']:7.2f} GiB / {gpu.vram_gb:.1f} GiB ({est.vram_utilization_pct:.1f}%)",
        f"  Max Batch     : {est.max_batch_size} concurrent sequences @ seq_len={cfg.total_seq_len}",
        "",
        "Roofline Latency & Throughput:",
        f"  Prefill       : TTFT={est.ttft_ms:.2f} ms | AI={est.prefill_arithmetic_intensity:.1f} FLOP/B "
        f"({est.prefill_bottleneck})",
        f"  Decode        : TPOT={est.tpot_ms:.2f} ms/tok | AI={est.decode_arithmetic_intensity:.1f} FLOP/B "
        f"({est.decode_bottleneck})",
        f"  Throughput    : {est.decode_tokens_per_sec:,.1f} tok/s (aggregate across batch={cfg.batch_size})",
    ]
    if est.warnings:
        lines.append("")
        lines.append("Diagnostics:")
        for w in est.warnings:
            lines.append(f"  [!] {w}")
    return "\n".join(lines)


def format_plan_text(mode: str, model: ModelSpec, gpu: GPUSpec, plan: PlanResult) -> str:
    lines = [
        f"=== tensor-budget | Auto-Planner ({mode.upper()}) ===",
        f"Model: {model.name} | GPU: {gpu.name} ({gpu.vram_gb:.1f} GiB)",
        "",
    ]
    if not plan.feasible:
        lines.append("No feasible plans found within constraints.")
    elif mode == "train":
        lines.append(
            f"{'#':>2}  {'Strategy':<48} {'GPUs':>4} {'VRAM/GPU':>10} {'Util':>6} {'Tok/s':>9} {'MFU':>6}"
        )
        lines.append("-" * 92)
        for idx, item in enumerate(plan.feasible, 1):
            assert isinstance(item, TrainingPlanCandidate)
            est = item.estimate
            lines.append(
                f"{idx:>2}  {item.label:<48} {est.world_size:>4} "
                f"{est.total_vram_bytes / GIB:>7.2f}GiB {est.vram_utilization_pct:>5.1f}% "
                f"{est.tokens_per_sec:>9,.0f} {est.mfu_pct:>5.1f}%"
            )
    else:
        lines.append(
            f"{'#':>2}  {'Strategy':<34} {'GPUs':>4} {'VRAM/GPU':>10} {'MaxB':>5} {'TTFT':>8} {'TPOT':>8} {'Tok/s':>9}"
        )
        lines.append("-" * 92)
        for idx, item in enumerate(plan.feasible, 1):
            assert isinstance(item, InferencePlanCandidate)
            est = item.estimate
            lines.append(
                f"{idx:>2}  {item.label:<34} {est.world_size:>4} "
                f"{est.total_vram_bytes / GIB:>7.2f}GiB {est.max_batch_size:>5} "
                f"{est.ttft_ms:>6.1f}ms {est.tpot_ms:>6.2f}ms {est.decode_tokens_per_sec:>9,.1f}"
            )
    if plan.notes:
        lines.append("")
        for n in plan.notes:
            lines.append(f"Note: {n}")
    return "\n".join(lines)


def format_sweep_text(
    model: ModelSpec,
    gpu: GPUSpec,
    cfg: InferenceConfig,
    rows: list[tuple[int, InferenceEstimate]],
) -> str:
    lines = [
        f"=== tensor-budget | Context Scaling Sweep ({model.name} on {cfg.world_size}x {gpu.name}) ===",
        f"Weights={cfg.weight_dtype.upper()} | KV={cfg.kv_dtype.upper()} | Batch={cfg.batch_size}",
        "",
        f"{'Prompt':>8} {'Weights':>9} {'KV Cache':>10} {'Total/GPU':>10} {'Util':>7} {'MaxB':>6} {'TTFT':>9} {'TPOT':>9} {'Status':>7}",
        "-" * 86,
    ]
    for seq_len, est in rows:
        gb = est.memory_breakdown_gb
        status = _status_badge(est.fits_in_vram, est.vram_utilization_pct)
        lines.append(
            f"{seq_len:>8,} {gb['weights']:>7.2f}GiB {gb['kv_cache']:>8.2f}GiB "
            f"{gb['total']:>8.2f}GiB {est.vram_utilization_pct:>6.1f}% {est.max_batch_size:>6} "
            f"{est.ttft_ms:>7.1f}ms {est.tpot_ms:>7.2f}ms {status:>7}"
        )
    return "\n".join(lines)


def to_json_payload(data: Any) -> str:
    def _default(obj: Any) -> Any:
        if hasattr(obj, "__dataclass_fields__"):
            return asdict(obj)
        return str(obj)

    return json.dumps(data, indent=2, default=_default)


def _render_html_report(
    *,
    title: str,
    heading: str,
    status: str,
    meta_html: str,
    kpis: list[tuple[str, str]],
    segments: list[tuple[str, float, str]],
    total_gb: float,
    gpu_vram_gb: float,
    warnings: tuple[str, ...],
    empty_warning_msg: str,
) -> str:
    """Shared self-contained HTML + SVG waterfall renderer."""
    max_scale = max(gpu_vram_gb, total_gb) * 1.05
    bar_width = 760
    x_cursor = 0.0
    rects: list[str] = []
    for label, val, color in segments:
        w = (val / max_scale) * bar_width if max_scale > 0 else 0.0
        if w > 0.5:
            rects.append(
                f'<rect x="{x_cursor:.1f}" y="24" width="{w:.1f}" height="44" fill="{color}" rx="2">'
                f"<title>{html.escape(label)}: {val:.2f} GiB</title></rect>"
            )
            x_cursor += w
    cap_x = (gpu_vram_gb / max_scale) * bar_width if max_scale > 0 else bar_width

    badge_cls = "ok" if status == "OK" else ("tight" if status == "TIGHT" else "oom")
    kpis_html = "".join(
        f'<div class="kpi"><div class="k">{html.escape(k)}</div><div class="v">{html.escape(v)}</div></div>'
        for k, v in kpis
    )
    rows_html = "\n".join(
        f"<tr><td><span class='dot' style='background:{c}'></span>{html.escape(lbl)}</td>"
        f"<td class='num'>{val:.2f} GiB</td>"
        f"<td class='num'>{(val / max(total_gb, 1e-9)) * 100:.1f}%</td></tr>"
        for lbl, val, c in segments
    )
    warnings_html = (
        "".join(f"<li>{html.escape(w)}</li>" for w in warnings)
        or f"<li>{html.escape(empty_warning_msg)}</li>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 2rem auto; max-width: 900px; padding: 0 1rem; color: #0f172a; background: #f8fafc; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 1.5rem; margin-bottom: 1.25rem; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  h1 {{ font-size: 1.4rem; margin: 0 0 0.5rem; display: flex; align-items: center; gap: 0.75rem; }}
  .badge {{ font-size: 0.8rem; padding: 0.2rem 0.6rem; border-radius: 999px; font-weight: 700; color: #fff; }}
  .ok {{ background: #16a34a; }} .tight {{ background: #d97706; }} .oom {{ background: #dc2626; }}
  .meta {{ color: #475569; font-size: 0.92rem; line-height: 1.6; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 0.75rem; }}
  th, td {{ text-align: left; padding: 0.55rem 0.5rem; border-bottom: 1px solid #e2e8f0; font-size: 0.92rem; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 8px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 0.8rem; margin-top: 0.75rem; }}
  .kpi {{ background: #f1f5f9; border-radius: 8px; padding: 0.75rem 1rem; }}
  .kpi .k {{ font-size: 0.78rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .v {{ font-size: 1.15rem; font-weight: 700; margin-top: 0.2rem; }}
</style>
</head>
<body>
  <div class="card">
    <h1>{html.escape(heading)} <span class="badge {badge_cls}">{status}</span></h1>
    <div class="meta">{meta_html}</div>
    <div class="grid">{kpis_html}</div>
  </div>
  <div class="card">
    <h2 style="font-size:1.05rem;margin-top:0;">Per-GPU VRAM Waterfall</h2>
    <svg viewBox="0 0 {bar_width} 90" width="100%" height="90" role="img" aria-label="VRAM waterfall">
      <rect x="0" y="24" width="{bar_width}" height="44" fill="#e2e8f0" rx="4" />
      {"".join(rects)}
      <line x1="{cap_x:.1f}" y1="12" x2="{cap_x:.1f}" y2="78" stroke="#0f172a" stroke-width="2" stroke-dasharray="4 3" />
      <text x="{min(cap_x + 4, bar_width - 110):.1f}" y="14" font-size="11" fill="#0f172a">GPU Cap ({gpu_vram_gb:.0f} GiB)</text>
    </svg>
    <table>
      <thead><tr><th>Component</th><th class="num">Size</th><th class="num">Share</th></tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
  </div>
  <div class="card">
    <h2 style="font-size:1.05rem;margin-top:0;">Diagnostics</h2>
    <ul style="margin:0;padding-left:1.2rem;line-height:1.6;">{warnings_html}</ul>
  </div>
</body>
</html>
"""


def render_training_html(
    model: ModelSpec,
    gpu: GPUSpec,
    cfg: TrainingConfig,
    est: TrainingEstimate,
) -> str:
    """Render a self-contained HTML memory waterfall & training diagnostics report."""
    gb = est.memory_breakdown_gb
    segments = [
        ("Weights", gb["weights"], "#2563eb"),
        ("Gradients", gb["gradients"], "#7c3aed"),
        ("Optimizer", gb["optimizer"], "#db2777"),
        ("Activations", gb["activations"], "#ea580c"),
        ("Logits Buffer", gb["logits_buffer"], "#ca8a04"),
        ("CUDA Overhead", gb["overhead"], "#64748b"),
    ]
    meta_html = (
        f"<strong>Cluster:</strong> {est.world_size}x {html.escape(gpu.name)} ({gpu.vram_gb:.1f} GiB/GPU) &nbsp;|&nbsp; "
        f"<strong>Parallelism:</strong> TP={cfg.tp}, PP={cfg.pp}, DP={cfg.dp}, CP={cfg.cp}, EP={cfg.ep}, ZeRO-{cfg.zero_stage}<br/>"
        f"<strong>Setup:</strong> precision={cfg.precision}, optimizer={cfg.optimizer}, peft={cfg.peft}, "
        f"ckpt={cfg.activation_checkpointing}, seq_len={cfg.seq_len}"
    )
    kpis = [
        ("VRAM / GPU", f"{gb['total']:.2f} / {gpu.vram_gb:.0f} GiB ({est.vram_utilization_pct:.1f}%)"),
        ("Trainable Params", format_params(est.trainable_params)),
        ("Throughput", f"{est.tokens_per_sec:,.0f} tok/s"),
        ("Est. MFU", f"{est.mfu_pct:.1f}%"),
    ]
    return _render_html_report(
        title=f"tensor-budget | {model.name} Training Report",
        heading=f"{model.name} — Training Budget",
        status=_status_badge(est.fits_in_vram, est.vram_utilization_pct),
        meta_html=meta_html,
        kpis=kpis,
        segments=segments,
        total_gb=gb["total"],
        gpu_vram_gb=gpu.vram_gb,
        warnings=est.warnings,
        empty_warning_msg="No memory or communication bottlenecks flagged.",
    )


def render_inference_html(
    model: ModelSpec,
    gpu: GPUSpec,
    cfg: InferenceConfig,
    est: InferenceEstimate,
) -> str:
    """Render a self-contained HTML inference VRAM & roofline report."""
    gb = est.memory_breakdown_gb
    segments = [
        ("Weights", gb["weights"], "#2563eb"),
        ("KV Cache", gb["kv_cache"], "#0891b2"),
        ("Workspace", gb["workspace"], "#f59e0b"),
        ("CUDA Overhead", gb["overhead"], "#64748b"),
    ]
    meta_html = (
        f"<strong>Hardware:</strong> {est.world_size}x {html.escape(gpu.name)} ({gpu.vram_gb:.1f} GiB/GPU) &nbsp;|&nbsp; "
        f"<strong>Dtypes:</strong> W={cfg.weight_dtype.upper()}, KV={cfg.kv_dtype.upper()} &nbsp;|&nbsp; "
        f"<strong>Workload:</strong> batch={cfg.batch_size}, prompt={cfg.prompt_len}, gen={cfg.gen_len}"
    )
    kpis = [
        ("VRAM / GPU", f"{gb['total']:.2f} / {gpu.vram_gb:.0f} GiB"),
        ("Max Batch Size", str(est.max_batch_size)),
        ("Prefill TTFT", f"{est.ttft_ms:.1f} ms ({est.prefill_bottleneck})"),
        ("Decode TPOT", f"{est.tpot_ms:.2f} ms ({est.decode_tokens_per_sec:,.1f} tok/s)"),
    ]
    return _render_html_report(
        title=f"tensor-budget | {model.name} Inference Report",
        heading=f"{model.name} — Inference & Roofline",
        status=_status_badge(est.fits_in_vram, est.vram_utilization_pct),
        meta_html=meta_html,
        kpis=kpis,
        segments=segments,
        total_gb=gb["total"],
        gpu_vram_gb=gpu.vram_gb,
        warnings=est.warnings,
        empty_warning_msg="Serving configuration fits cleanly within VRAM and context limits.",
    )
