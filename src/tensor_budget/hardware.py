"""GPU hardware specifications, precision tables, and unit formatters."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

DType = Literal["fp32", "bf16", "fp16", "fp8", "int8", "int4", "nf4"]

DTYPE_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
    "nf4": 0.5,
}

GIB = 1024**3
MIB = 1024**2
GB = 1000**3


@dataclass(frozen=True)
class GPUSpec:
    """Hardware compute, VRAM, memory bandwidth, and interconnect specification."""

    name: str
    vram_gb: float
    fp32_tflops: float
    bf16_tflops: float
    fp8_tflops: float
    mem_bandwidth_tb_s: float
    nvlink_bw_gb_s: float = 0.0
    pcie_bw_gb_s: float = 64.0
    tdp_watts: int = 300

    @property
    def vram_bytes(self) -> int:
        return int(self.vram_gb * GIB)

    @property
    def inter_gpu_bw_gb_s(self) -> float:
        """Effective unidirectional inter-GPU bandwidth (NVLink if present, else PCIe)."""
        return self.nvlink_bw_gb_s if self.nvlink_bw_gb_s > 0 else self.pcie_bw_gb_s

    def peak_tflops(self, dtype: str) -> float:
        d = dtype.lower()
        if d == "fp32":
            return self.fp32_tflops
        if d in {"fp8", "int8", "int4", "nf4"}:
            return self.fp8_tflops
        return self.bf16_tflops


GPU_PRESETS: dict[str, GPUSpec] = {
    "b200-192g": GPUSpec(
        name="NVIDIA B200 192GB",
        vram_gb=192.0,
        fp32_tflops=80.0,
        bf16_tflops=2250.0,
        fp8_tflops=4500.0,
        mem_bandwidth_tb_s=8.0,
        nvlink_bw_gb_s=900.0,
        pcie_bw_gb_s=128.0,
        tdp_watts=1000,
    ),
    "h200-sxm-141g": GPUSpec(
        name="NVIDIA H200 SXM 141GB",
        vram_gb=141.0,
        fp32_tflops=67.0,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        mem_bandwidth_tb_s=4.8,
        nvlink_bw_gb_s=450.0,
        pcie_bw_gb_s=64.0,
        tdp_watts=700,
    ),
    "h100-sxm-80g": GPUSpec(
        name="NVIDIA H100 SXM 80GB",
        vram_gb=80.0,
        fp32_tflops=67.0,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        mem_bandwidth_tb_s=3.35,
        nvlink_bw_gb_s=450.0,
        pcie_bw_gb_s=64.0,
        tdp_watts=700,
    ),
    "h100-pcie-80g": GPUSpec(
        name="NVIDIA H100 PCIe 80GB",
        vram_gb=80.0,
        fp32_tflops=51.0,
        bf16_tflops=756.0,
        fp8_tflops=1513.0,
        mem_bandwidth_tb_s=2.0,
        nvlink_bw_gb_s=0.0,
        pcie_bw_gb_s=64.0,
        tdp_watts=350,
    ),
    "a100-sxm-80g": GPUSpec(
        name="NVIDIA A100 SXM 80GB",
        vram_gb=80.0,
        fp32_tflops=19.5,
        bf16_tflops=312.0,
        fp8_tflops=624.0,
        mem_bandwidth_tb_s=2.039,
        nvlink_bw_gb_s=300.0,
        pcie_bw_gb_s=32.0,
        tdp_watts=400,
    ),
    "a100-pcie-40g": GPUSpec(
        name="NVIDIA A100 PCIe 40GB",
        vram_gb=40.0,
        fp32_tflops=19.5,
        bf16_tflops=312.0,
        fp8_tflops=624.0,
        mem_bandwidth_tb_s=1.555,
        nvlink_bw_gb_s=0.0,
        pcie_bw_gb_s=32.0,
        tdp_watts=250,
    ),
    "l40s-48g": GPUSpec(
        name="NVIDIA L40S 48GB",
        vram_gb=48.0,
        fp32_tflops=91.6,
        bf16_tflops=362.0,
        fp8_tflops=733.0,
        mem_bandwidth_tb_s=0.864,
        nvlink_bw_gb_s=0.0,
        pcie_bw_gb_s=32.0,
        tdp_watts=350,
    ),
    "l4-24g": GPUSpec(
        name="NVIDIA L4 24GB",
        vram_gb=24.0,
        fp32_tflops=30.3,
        bf16_tflops=121.0,
        fp8_tflops=242.0,
        mem_bandwidth_tb_s=0.300,
        nvlink_bw_gb_s=0.0,
        pcie_bw_gb_s=32.0,
        tdp_watts=72,
    ),
    "rtx-5090-32g": GPUSpec(
        name="NVIDIA RTX 5090 32GB",
        vram_gb=32.0,
        fp32_tflops=104.8,
        bf16_tflops=419.0,
        fp8_tflops=838.0,
        mem_bandwidth_tb_s=1.792,
        nvlink_bw_gb_s=0.0,
        pcie_bw_gb_s=64.0,
        tdp_watts=575,
    ),
    "rtx-5080-16g": GPUSpec(
        name="NVIDIA RTX 5080 16GB",
        vram_gb=16.0,
        fp32_tflops=56.3,
        bf16_tflops=225.0,
        fp8_tflops=450.0,
        mem_bandwidth_tb_s=0.960,
        nvlink_bw_gb_s=0.0,
        pcie_bw_gb_s=64.0,
        tdp_watts=360,
    ),
    "rtx-4090-24g": GPUSpec(
        name="NVIDIA RTX 4090 24GB",
        vram_gb=24.0,
        fp32_tflops=82.6,
        bf16_tflops=165.2,
        fp8_tflops=330.3,
        mem_bandwidth_tb_s=1.008,
        nvlink_bw_gb_s=0.0,
        pcie_bw_gb_s=32.0,
        tdp_watts=450,
    ),
    "rtx-3090-24g": GPUSpec(
        name="NVIDIA RTX 3090 24GB",
        vram_gb=24.0,
        fp32_tflops=35.6,
        bf16_tflops=71.0,
        fp8_tflops=142.0,
        mem_bandwidth_tb_s=0.936,
        nvlink_bw_gb_s=0.0,
        pcie_bw_gb_s=32.0,
        tdp_watts=350,
    ),
    "v100-32g": GPUSpec(
        name="NVIDIA V100 SXM2 32GB",
        vram_gb=32.0,
        fp32_tflops=15.7,
        bf16_tflops=125.0,
        fp8_tflops=125.0,
        mem_bandwidth_tb_s=0.900,
        nvlink_bw_gb_s=150.0,
        pcie_bw_gb_s=16.0,
        tdp_watts=300,
    ),
    "t4-16g": GPUSpec(
        name="NVIDIA T4 16GB",
        vram_gb=16.0,
        fp32_tflops=8.1,
        bf16_tflops=65.0,
        fp8_tflops=130.0,
        mem_bandwidth_tb_s=0.320,
        nvlink_bw_gb_s=0.0,
        pcie_bw_gb_s=16.0,
        tdp_watts=70,
    ),
}


def resolve_gpu(name: str, vram_gb_override: float | None = None) -> GPUSpec:
    """Resolve a GPU preset by name with optional VRAM override."""
    key = name.strip().lower()
    if key not in GPU_PRESETS:
        available = ", ".join(sorted(GPU_PRESETS.keys()))
        raise KeyError(f"Unknown GPU preset '{name}'. Available: {available}")
    spec = GPU_PRESETS[key]
    if vram_gb_override is not None:
        if vram_gb_override <= 0:
            raise ValueError("vram_gb_override must be positive.")
        spec = replace(spec, vram_gb=float(vram_gb_override))
    return spec


def dtype_bytes(dtype: str) -> float:
    key = dtype.strip().lower()
    if key not in DTYPE_BYTES:
        raise ValueError(f"Unsupported dtype '{dtype}'. Supported: {', '.join(DTYPE_BYTES)}")
    return DTYPE_BYTES[key]


def format_bytes(num_bytes: float) -> str:
    if num_bytes < 1024:
        return f"{num_bytes:.0f} B"
    if num_bytes < MIB:
        return f"{num_bytes / 1024:.2f} KiB"
    if num_bytes < GIB:
        return f"{num_bytes / MIB:.2f} MiB"
    return f"{num_bytes / GIB:.2f} GiB"


def format_gb(num_bytes: float) -> str:
    return f"{num_bytes / GIB:.2f} GiB"


def format_params(count: int) -> str:
    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.2f}B"
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.2f}K"
    return str(count)


def format_flops(flops: float) -> str:
    if flops >= 1e15:
        return f"{flops / 1e15:.2f} PFLOPs"
    if flops >= 1e12:
        return f"{flops / 1e12:.2f} TFLOPs"
    if flops >= 1e9:
        return f"{flops / 1e9:.2f} GFLOPs"
    return f"{flops:.2f} FLOPs"
