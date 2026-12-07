from pathlib import Path

import pytest

from tensor_budget.models import MODEL_PRESETS, ModelSpec, resolve_model


def test_llama3_8b_parameter_count():
    model = resolve_model("llama-3-8b")
    summary = model.parameter_summary()
    assert 8.0e9 < summary.total_params < 8.1e9
    assert summary.active_params == summary.total_params
    assert model.resolved_attention_type == "gqa"


def test_llama3_70b_parameter_count():
    model = resolve_model("llama-3-70b")
    summary = model.parameter_summary()
    assert 70.0e9 < summary.total_params < 71.0e9


def test_deepseek_v3_moe_and_mla():
    model = resolve_model("deepseek-v3-671b")
    summary = model.parameter_summary()
    assert model.is_moe is True
    assert model.resolved_attention_type == "mla"
    # DeepSeek-V3 is ~671B total and ~37B active
    assert 650e9 < summary.total_params < 690e9
    assert 34e9 < summary.active_params < 42e9
    # MLA KV cache is dramatically smaller than standard MHA (128 heads * 128 dim)
    mla_kv_elems = model.kv_cache_elements_per_token()
    naive_mha_elems = 2 * model.num_hidden_layers * 128 * 128
    assert mla_kv_elems < naive_mha_elems / 25


def test_mixtral_8x7b_params():
    model = resolve_model("mixtral-8x7b")
    summary = model.parameter_summary()
    assert model.is_moe is True
    assert 45e9 < summary.total_params < 48e9
    assert 12e9 < summary.active_params < 14e9


def test_hf_json_loading():
    examples_dir = Path(__file__).resolve().parents[1] / "examples"
    llama = ModelSpec.from_hf_json(examples_dir / "llama3_8b_config.json")
    assert llama.parameter_summary().total_params == MODEL_PRESETS["llama-3-8b"].parameter_summary().total_params

    ds = ModelSpec.from_hf_json(examples_dir / "deepseek_v3_moe.json")
    assert ds.parameter_summary().total_params == MODEL_PRESETS["deepseek-v3-671b"].parameter_summary().total_params


def test_lora_trainable_params_scaling():
    model = resolve_model("llama-3-8b")
    r16_attn = model.lora_trainable_params(rank=16, targets="attn")
    r16_all = model.lora_trainable_params(rank=16, targets="all_linear")
    r32_all = model.lora_trainable_params(rank=32, targets="all_linear")
    assert r16_all > r16_attn
    assert r32_all == 2 * r16_all


def test_invalid_model_raises():
    with pytest.raises(ValueError):
        ModelSpec(
            name="bad",
            hidden_size=4096,
            num_hidden_layers=32,
            num_attention_heads=32,
            intermediate_size=14336,
            num_experts=4,
            num_experts_per_tok=8,
        )
    with pytest.raises(KeyError):
        resolve_model("non-existent-model-xyz")
