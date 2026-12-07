import json

from tensor_budget.hardware import resolve_gpu
from tensor_budget.inference import InferenceConfig, estimate_inference
from tensor_budget.models import resolve_model
from tensor_budget.report import (
    format_inference_text,
    format_training_text,
    render_inference_html,
    render_training_html,
    to_json_payload,
)
from tensor_budget.training import TrainingConfig, estimate_training


def test_text_and_html_training_reports():
    model = resolve_model("llama-3-8b")
    gpu = resolve_gpu("h100-sxm-80g")
    cfg = TrainingConfig(dp=2, zero_stage=1, seq_len=2048)
    est = estimate_training(model, gpu, cfg)

    text = format_training_text(model, gpu, cfg, est)
    assert "Training Analysis" in text
    assert "TOTAL / GPU" in text

    html_doc = render_training_html(model, gpu, cfg, est)
    assert "<svg" in html_doc
    assert "llama-3-8b" in html_doc

    parsed = json.loads(to_json_payload(est))
    assert parsed["model_name"] == "llama-3-8b"


def test_text_and_html_inference_reports():
    model = resolve_model("qwen2.5-7b")
    gpu = resolve_gpu("rtx-5090-32g")
    cfg = InferenceConfig(weight_dtype="bf16", kv_dtype="fp8", batch_size=4)
    est = estimate_inference(model, gpu, cfg)

    text = format_inference_text(model, gpu, cfg, est)
    assert "Roofline" in text
    assert "Max Batch" in text

    html_doc = render_inference_html(model, gpu, cfg, est)
    assert "<svg" in html_doc
    assert "qwen2.5-7b" in html_doc
