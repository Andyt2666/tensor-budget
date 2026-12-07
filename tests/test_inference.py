from tensor_budget.hardware import resolve_gpu
from tensor_budget.inference import InferenceConfig, estimate_inference
from tensor_budget.models import resolve_model


def test_inference_quantization_reduces_weights_and_speeds_decode():
    model = resolve_model("llama-3-8b")
    gpu = resolve_gpu("rtx-4090-24g")

    bf16 = estimate_inference(model, gpu, InferenceConfig(weight_dtype="bf16", kv_dtype="bf16"))
    int4 = estimate_inference(model, gpu, InferenceConfig(weight_dtype="int4", kv_dtype="fp8"))

    assert bf16.fits_in_vram is True
    assert int4.weights_bytes < bf16.weights_bytes * 0.3
    assert int4.kv_cache_bytes < bf16.kv_cache_bytes
    assert int4.max_batch_size > bf16.max_batch_size
    assert int4.decode_tokens_per_sec > bf16.decode_tokens_per_sec


def test_inference_roofline_prefill_vs_decode_bottleneck():
    model = resolve_model("llama-3-8b")
    gpu = resolve_gpu("h100-sxm-80g")
    est = estimate_inference(
        model,
        gpu,
        InferenceConfig(weight_dtype="bf16", batch_size=1, prompt_len=4096, gen_len=512),
    )
    assert est.prefill_bottleneck == "compute-bound"
    assert est.decode_bottleneck == "memory-bound"
    assert est.prefill_arithmetic_intensity > est.decode_arithmetic_intensity


def test_inference_70b_requires_multi_gpu_in_bf16():
    model = resolve_model("llama-3-70b")
    gpu = resolve_gpu("h100-sxm-80g")
    single = estimate_inference(model, gpu, InferenceConfig(weight_dtype="bf16", tp=1))
    dual = estimate_inference(model, gpu, InferenceConfig(weight_dtype="bf16", tp=2))
    assert single.fits_in_vram is False
    assert dual.fits_in_vram is True
