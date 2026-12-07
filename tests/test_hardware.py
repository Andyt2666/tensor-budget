import pytest

from tensor_budget.hardware import (
    GPU_PRESETS,
    dtype_bytes,
    format_bytes,
    format_flops,
    format_params,
    resolve_gpu,
)


def test_gpu_presets_valid():
    assert len(GPU_PRESETS) >= 10
    h100 = resolve_gpu("h100-sxm-80g")
    assert h100.vram_gb == 80.0
    assert h100.inter_gpu_bw_gb_s == h100.nvlink_bw_gb_s

    rtx = resolve_gpu("rtx-5080-16g")
    assert rtx.vram_gb == 16.0
    assert rtx.inter_gpu_bw_gb_s == rtx.pcie_bw_gb_s


def test_gpu_vram_override_and_errors():
    custom = resolve_gpu("rtx-4090-24g", vram_gb_override=48.0)
    assert custom.vram_gb == 48.0
    with pytest.raises(ValueError):
        resolve_gpu("rtx-4090-24g", vram_gb_override=-1.0)
    with pytest.raises(KeyError):
        resolve_gpu("unknown-gpu-999")


def test_dtype_and_formatters():
    assert dtype_bytes("fp32") == 4.0
    assert dtype_bytes("bf16") == 2.0
    assert dtype_bytes("fp8") == 1.0
    assert dtype_bytes("nf4") == 0.5
    with pytest.raises(ValueError):
        dtype_bytes("fp2")

    assert "GiB" in format_bytes(4 * 1024**3)
    assert "B" in format_params(8_000_000_000)
    assert "TFLOPs" in format_flops(2e12)
