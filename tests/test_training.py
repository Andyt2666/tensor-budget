import pytest

from tensor_budget.hardware import resolve_gpu
from tensor_budget.models import resolve_model
from tensor_budget.training import TrainingConfig, estimate_training


def test_zero_sharding_monotonically_reduces_vram():
    model = resolve_model("llama-3-8b")
    gpu = resolve_gpu("a100-sxm-80g")

    est_z0 = estimate_training(model, gpu, TrainingConfig(dp=4, zero_stage=0))
    est_z1 = estimate_training(model, gpu, TrainingConfig(dp=4, zero_stage=1))
    est_z2 = estimate_training(model, gpu, TrainingConfig(dp=4, zero_stage=2))
    est_z3 = estimate_training(model, gpu, TrainingConfig(dp=4, zero_stage=3))

    # ZeRO-1 shards optimizer
    assert est_z1.optimizer_bytes == pytest.approx(est_z0.optimizer_bytes / 4)
    assert est_z1.gradients_bytes == pytest.approx(est_z0.gradients_bytes)
    # ZeRO-2 shards gradients + optimizer
    assert est_z2.gradients_bytes == pytest.approx(est_z0.gradients_bytes / 4)
    assert est_z2.weights_bytes == pytest.approx(est_z0.weights_bytes)
    # ZeRO-3 shards weights + gradients + optimizer
    assert est_z3.weights_bytes == pytest.approx(est_z0.weights_bytes / 4)
    assert est_z0.total_vram_bytes > est_z1.total_vram_bytes > est_z2.total_vram_bytes > est_z3.total_vram_bytes


def test_qlora_fits_llama3_8b_on_16gb_gpu():
    model = resolve_model("llama-3-8b")
    gpu = resolve_gpu("rtx-5080-16g")
    # Full BF16 AdamW OOMs on 16GB
    full_est = estimate_training(model, gpu, TrainingConfig(precision="bf16", peft="none"))
    assert full_est.fits_in_vram is False

    # QLoRA with full activation checkpointing fits on 16GB
    qlora_est = estimate_training(
        model,
        gpu,
        TrainingConfig(
            precision="bf16",
            optimizer="adamw_8bit",
            peft="qlora",
            activation_checkpointing="full",
            seq_len=2048,
        ),
    )
    assert qlora_est.fits_in_vram is True
    assert qlora_est.trainable_params < 0.02 * qlora_est.total_params


def test_flash_attention_vs_standard_at_long_context():
    model = resolve_model("llama-3-8b")
    gpu = resolve_gpu("h100-sxm-80g")
    fa = estimate_training(
        model,
        gpu,
        TrainingConfig(seq_len=8192, use_flash_attention=True, activation_checkpointing="none"),
    )
    no_fa = estimate_training(
        model,
        gpu,
        TrainingConfig(seq_len=8192, use_flash_attention=False, activation_checkpointing="none"),
    )
    assert no_fa.activations_bytes > fa.activations_bytes * 3


def test_full_ckpt_reduces_activations_but_increases_flops():
    model = resolve_model("llama-3-8b")
    gpu = resolve_gpu("h100-sxm-80g")
    none_est = estimate_training(model, gpu, TrainingConfig(seq_len=4096, activation_checkpointing="none"))
    full_est = estimate_training(model, gpu, TrainingConfig(seq_len=4096, activation_checkpointing="full"))
    assert full_est.activations_bytes < none_est.activations_bytes
    assert full_est.step_flops > none_est.step_flops


def test_moe_expert_parallelism_validation():
    moe = resolve_model("mixtral-8x7b")
    dense = resolve_model("llama-3-8b")
    gpu = resolve_gpu("h100-sxm-80g")

    est = estimate_training(moe, gpu, TrainingConfig(dp=4, ep=4, zero_stage=1))
    assert est.fits_in_vram is False or est.world_size == 4

    with pytest.raises(ValueError):
        estimate_training(dense, gpu, TrainingConfig(dp=4, ep=2))
    with pytest.raises(ValueError):
        estimate_training(moe, gpu, TrainingConfig(dp=2, ep=4))
