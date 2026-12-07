from tensor_budget.hardware import resolve_gpu
from tensor_budget.inference import InferenceConfig
from tensor_budget.models import resolve_model
from tensor_budget.planner import plan_inference, plan_training, sweep_inference_context


def test_plan_training_finds_feasible_configs():
    model = resolve_model("llama-3-8b")
    gpu = resolve_gpu("rtx-4090-24g")
    plan = plan_training(model, gpu, max_gpus=2, seq_len=2048, allow_peft=True)
    assert len(plan.feasible) > 0
    for item in plan.feasible:
        assert item.estimate.fits_in_vram is True
        assert item.estimate.world_size <= 2


def test_plan_inference_finds_tp_layouts_for_70b():
    model = resolve_model("llama-3-70b")
    gpu = resolve_gpu("h100-sxm-80g")
    plan = plan_inference(model, gpu, max_gpus=4, prompt_len=4096, batch_size=4)
    assert len(plan.feasible) > 0
    assert all(c.estimate.fits_in_vram for c in plan.feasible)


def test_plan_reports_infeasible_gracefully():
    model = resolve_model("llama-3.1-405b")
    gpu = resolve_gpu("t4-16g")
    plan = plan_training(model, gpu, max_gpus=1, seq_len=4096, allow_peft=False)
    assert len(plan.feasible) == 0
    assert plan.best_infeasible is not None
    assert len(plan.notes) > 0


def test_sweep_inference_context_monotonically_grows_kv_cache():
    model = resolve_model("llama-3-8b")
    gpu = resolve_gpu("rtx-4090-24g")
    rows = sweep_inference_context(
        model,
        gpu,
        InferenceConfig(weight_dtype="bf16", kv_dtype="bf16", batch_size=1),
        seq_lens=(1024, 4096, 16384),
    )
    assert len(rows) == 3
    kv_sizes = [e.kv_cache_bytes for _, e in rows]
    assert kv_sizes[0] < kv_sizes[1] < kv_sizes[2]
