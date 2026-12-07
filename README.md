# tensor-budget

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib%20only)-brightgreen.svg)](#installation--quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Zero-dependency analytical VRAM, FLOPs, KV-cache, roofline latency, and distributed parallelism planner for deep learning & LLM workloads.**

面向大模型与深度学习训练/推理的**零外部依赖**显存预算、计算量（FLOPs）、KV-Cache 容量、Roofline 延迟与分布式并行策略规划工具（纯 Python 标准库实现）。

---

## Motivation / 项目动机

Before launching a multi-GPU training job or deploying an LLM serving cluster, engineers repeatedly hit the same questions:

- *Will Llama-3 70B or DeepSeek-V3 fit on 8× H100 / H200, or do I need ZeRO-3 / PP / FP8?*
- *Why did a 4096-token run OOM when 2048 fit — was it $O(S^2)$ attention, the FP32 cross-entropy logits buffer, or 1F1B pipeline activation buffering?*
- *What is my exact KV-cache memory per token under GQA vs. DeepSeek MLA, and what is the maximum concurrent batch size?*
- *Is inference currently compute-bound (prefill) or HBM bandwidth-bound (decode)?*

`tensor-budget` answers these questions deterministically in milliseconds—without downloading weights, initializing CUDA, or installing heavy frameworks.

---

## Key Features / 核心功能

- **Architecture-Aware Parameter & KV-Cache Modeling (`models.py`)**
  - Supports **MHA**, **GQA**, **MQA**, and **DeepSeek-style Multi-head Latent Attention (MLA)**.
  - Supports **Dense SwiGLU / GELU** and **Sparse Mixture-of-Experts (MoE)** with routed + shared experts and `first_k_dense_replace`.
  - Built-in presets (`llama-3-8b`, `llama-3-70b`, `llama-3.1-405b`, `qwen2.5-7b/32b/72b`, `mistral-7b`, `mixtral-8x7b`, `gemma-2-9b/27b`, `deepseek-v3-671b`, `gpt3-175b`) plus direct HuggingFace `config.json` inspection.
- **Training Memory & MFU Simulator (`training.py`)**
  - Exact per-GPU breakdown: **Weights**, **Gradients**, **Optimizer States** (`adamw`, `adamw_8bit`, `adafactor`, `sgd`), **Activations** (Megatron-LM formulas with FlashAttention, Sequence Parallelism, `selective`/`full` recomputation, and PP 1F1B in-flight micro-batches), **FP32 Logits Buffer**, and **CUDA Overhead**.
  - Supports **5D Parallelism** (`TP`, `PP`, `DP`, `CP`, `EP`), **ZeRO Stages 0–3**, **LoRA / DoRA / QLoRA (NF4)**, and CPU offloading.
  - Computes step FLOPs, compute vs. collective communication time, throughput (`tok/s`), and **MFU (%)**.
- **Inference KV-Cache & Roofline Engine (`inference.py`)**
  - Models weight & KV-cache quantization (`fp32`, `bf16`, `fp16`, `fp8`, `int8`, `int4`, `nf4`), PagedAttention overhead, and MoE active-expert batch amplification.
  - Calculates **Max Concurrent Batch Size**, **Prefill TTFT (ms)**, **Decode TPOT (ms/tok)**, arithmetic intensity (`FLOP/B`), and roofline bottleneck classification.
- **Auto-Planner & Context Sweep (`planner.py`)**
  - Searches feasible `(TP, PP, DP, ZeRO, PEFT, optimizer, ckpt)` or `(W_dtype, KV_dtype, TP, PP)` configurations within a GPU budget and ranks them by throughput.
  - Sweeps prompt lengths (`1K` to `128K`) to expose KV-cache saturation and batch capacity decay.
- **Multi-Format Reporting (`report.py`)**
  - Clean terminal tables, structured `--json` output (for CI/CD), and self-contained `--html` reports with inline SVG VRAM waterfall charts.

---

## Directory Structure / 目录结构

```text
tensor-budget/
├── environment.yml              # Conda environment definition
├── pyproject.toml               # PEP 621 package & pytest configuration
├── LICENSE                      # MIT License
├── README.md
├── examples/
│   ├── deepseek_v3_moe.json     # Sample DeepSeek-V3 HuggingFace config.json
│   └── llama3_8b_config.json    # Sample Llama-3 8B HuggingFace config.json
├── src/
│   └── tensor_budget/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py               # CLI subcommands (models, gpus, train, infer, plan, sweep)
│       ├── hardware.py          # GPU specs (B200, H200, H100, A100, L40S, RTX 5090/5080/4090, ...)
│       ├── models.py            # ModelSpec, parameter & FLOPs modeling, HF config parser
│       ├── training.py          # 5D parallelism, ZeRO-0/1/2/3, LoRA/QLoRA, MFU estimator
│       ├── inference.py         # KV-cache, max batch, prefill/decode roofline model
│       ├── planner.py           # Auto-planner & context length sweep
│       └── report.py            # Terminal, JSON, and self-contained SVG/HTML reports
└── tests/
    ├── test_cli.py
    ├── test_hardware.py
    ├── test_inference.py
    ├── test_models.py
    ├── test_planner.py
    ├── test_report.py
    └── test_training.py
```

---

## Installation & Quick Start / 安装与快速开始

### Option 1: Conda (Recommended)

```bash
git clone https://github.com/Andyt2666/tensor-budget.git
cd tensor-budget

conda env create -f environment.yml
conda activate tensor-budget
```

### Option 2: Pip (Zero External Runtime Dependencies)

```bash
pip install -e .
```

Or run directly from source without installation:

```bash
PYTHONPATH=src python -m tensor_budget models
```

---

## Usage Examples / 使用示例

### 1. Inspect Built-in Models or a Local `config.json`

```bash
tensor-budget models
tensor-budget models --inspect examples/deepseek_v3_moe.json
tensor-budget gpus
```

### 2. Estimate Distributed Training VRAM & MFU

```bash
tensor-budget train \
  --model llama-3-8b \
  --gpu h100-sxm-80g \
  --dp 4 --zero 2 \
  --ckpt selective \
  --seq-len 4096 \
  --html train_report.html
```

Exit code is `0` when the workload fits in VRAM, `2` on OOM, and `1` on invalid arguments—making it easy to gate training configs in CI.

### 3. Estimate Inference KV-Cache & Roofline Latency

```bash
tensor-budget infer \
  --model deepseek-v3-671b \
  --gpu h200-sxm-141g \
  --weight-dtype fp8 \
  --kv-dtype fp8 \
  --tp 8 \
  --prompt-len 8192 \
  --batch 8
```

Sample output:

```text
=== tensor-budget | Inference & Roofline Analysis [OK] ===
Model       : deepseek-v3-671b (total=671.03B, active=37.55B, attn=MLA)
Hardware    : 8x NVIDIA H200 SXM 141GB (141.0 GiB/GPU, 4.80 TB/s HBM)
Serving     : weights=fp8, kv=fp8, TP=8, PP=1
Workload    : batch=8, prompt=8192, gen=512 (total_seq=8704)

Per-GPU VRAM Breakdown:
  Weights       :   78.12 GiB
  KV Cache      :    2.46 GiB (37.06 KiB/tok global)
  Workspace     :    0.11 GiB
  CUDA Overhead :    0.80 GiB
  ------------------------------------
  TOTAL / GPU   :   81.49 GiB / 141.0 GiB (57.8%)
  Max Batch     : 201 concurrent sequences @ seq_len=8704

Roofline Latency & Throughput:
  Prefill       : TTFT=1110.04 ms | AI=183868.4 FLOP/B (compute-bound)
  Decode        : TPOT=5.65 ms/tok | AI=5.5 FLOP/B (memory-bound)
  Throughput    : 1,416.0 tok/s (aggregate across batch=8)
```

### 4. Auto-Plan Strategies for Consumer or Cluster GPUs

```bash
# Find what fits Llama-3 8B on a single 16GB RTX 5080
tensor-budget plan --mode train --model llama-3-8b --gpu rtx-5080-16g --max-gpus 1

# Find optimal serving layouts for Llama-3 70B across up to 4x H100s
tensor-budget plan --mode infer --model llama-3-70b --gpu h100-sxm-80g --max-gpus 4 --batch 8
```

### 5. Sweep Context Lengths (`1K` → `128K`)

```bash
tensor-budget sweep --model llama-3-8b --gpu rtx-4090-24g --weight-dtype int4 --kv-dtype fp8 --batch 4
```

### 6. Python API

```python
from tensor_budget import (
    TrainingConfig,
    estimate_training,
    plan_inference,
    resolve_gpu,
    resolve_model,
)

model = resolve_model("llama-3-70b")
gpu = resolve_gpu("h100-sxm-80g")

est = estimate_training(
    model,
    gpu,
    TrainingConfig(tp=4, pp=2, dp=1, zero_stage=1, seq_len=4096, activation_checkpointing="selective"),
)
print(est.memory_breakdown_gb, f"MFU={est.mfu_pct:.1f}%")

plan = plan_inference(model, gpu, max_gpus=4, prompt_len=4096, batch_size=8)
for candidate in plan.feasible[:3]:
    print(candidate.label, f"TTFT={candidate.estimate.ttft_ms:.1f}ms", f"TPOT={candidate.estimate.tpot_ms:.2f}ms")
```

---

## Testing / 运行测试

```bash
pytest -v
```

All unit and integration tests validate parameter counts, ZeRO sharding invariants, MoE/MLA math, FlashAttention vs. standard $O(S^2)$ activation scaling, roofline prefill/decode classification, HTML/JSON reporting, and CLI exit codes.

---

## License / 开源协议

Released under the [MIT License](LICENSE) © 2026 Andyt2666.
