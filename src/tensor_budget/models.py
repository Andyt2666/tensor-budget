"""Model architecture specification, parameter counting, and HuggingFace config loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

AttentionType = Literal["mha", "gqa", "mqa", "mla"]


@dataclass(frozen=True)
class ModelParamSummary:
    """Detailed parameter breakdown for a Transformer model."""

    total_params: int
    active_params: int
    embedding_params: int
    lm_head_params: int
    attention_params: int
    ffn_dense_params: int
    ffn_moe_routed_params: int
    ffn_moe_shared_params: int
    norm_params: int

    @property
    def non_embedding_params(self) -> int:
        return self.total_params - self.embedding_params - self.lm_head_params

    @property
    def active_non_embedding_params(self) -> int:
        return self.active_params - self.embedding_params - self.lm_head_params

    @property
    def routed_expert_params(self) -> int:
        return self.ffn_moe_routed_params


@dataclass(frozen=True)
class ModelSpec:
    """Architectural specification for dense, GQA, MoE, and MLA Transformers."""

    name: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    vocab_size: int = 128256
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    max_position_embeddings: int = 8192
    tie_word_embeddings: bool = False
    gated_mlp: bool = True

    # MoE parameters
    num_experts: int = 1
    num_experts_per_tok: int = 1
    num_shared_experts: int = 0
    moe_intermediate_size: int | None = None
    first_k_dense_replace: int = 0

    # DeepSeek-style Multi-head Latent Attention (MLA)
    attention_type: AttentionType | None = None
    kv_lora_rank: int | None = None
    q_lora_rank: int | None = None
    qk_nope_head_dim: int | None = None
    qk_rope_head_dim: int | None = None
    v_head_dim: int | None = None

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.num_hidden_layers <= 0:
            raise ValueError("hidden_size and num_hidden_layers must be positive.")
        if self.num_attention_heads <= 0 or self.intermediate_size <= 0:
            raise ValueError("num_attention_heads and intermediate_size must be positive.")
        if self.num_experts < 1 or self.num_experts_per_tok < 1:
            raise ValueError("num_experts and num_experts_per_tok must be >= 1.")
        if self.num_experts_per_tok > self.num_experts:
            raise ValueError("num_experts_per_tok cannot exceed num_experts.")
        if self.first_k_dense_replace < 0 or self.first_k_dense_replace > self.num_hidden_layers:
            raise ValueError("first_k_dense_replace must be between 0 and num_hidden_layers.")

    @property
    def resolved_kv_heads(self) -> int:
        return self.num_key_value_heads if self.num_key_value_heads is not None else self.num_attention_heads

    @property
    def resolved_head_dim(self) -> int:
        return self.head_dim if self.head_dim is not None else self.hidden_size // self.num_attention_heads

    @property
    def resolved_attention_type(self) -> AttentionType:
        if self.attention_type is not None:
            return self.attention_type
        if self.kv_lora_rank is not None:
            return "mla"
        kv = self.resolved_kv_heads
        if kv == 1:
            return "mqa"
        if kv < self.num_attention_heads:
            return "gqa"
        return "mha"

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 1 and self.first_k_dense_replace < self.num_hidden_layers

    @property
    def num_dense_layers(self) -> int:
        if self.num_experts <= 1:
            return self.num_hidden_layers
        return self.first_k_dense_replace

    @property
    def num_moe_layers(self) -> int:
        return self.num_hidden_layers - self.num_dense_layers

    @property
    def resolved_moe_intermediate(self) -> int:
        return self.moe_intermediate_size if self.moe_intermediate_size is not None else self.intermediate_size

    def attention_params_per_layer(self) -> int:
        d = self.hidden_size
        n_h = self.num_attention_heads
        if self.resolved_attention_type == "mla":
            kv_rank = self.kv_lora_rank or 512
            d_nope = self.qk_nope_head_dim or 128
            d_rope = self.qk_rope_head_dim or 64
            v_dim = self.v_head_dim or d_nope
            if self.q_lora_rank:
                q_params = (
                    d * self.q_lora_rank
                    + self.q_lora_rank
                    + self.q_lora_rank * (n_h * (d_nope + d_rope))
                )
            else:
                q_params = d * (n_h * (d_nope + d_rope))
            kv_params = (
                d * (kv_rank + d_rope)
                + kv_rank
                + kv_rank * (n_h * (d_nope + v_dim))
            )
            o_params = (n_h * v_dim) * d
            return q_params + kv_params + o_params

        h_dim = self.resolved_head_dim
        kv_h = self.resolved_kv_heads
        q_proj = d * (n_h * h_dim)
        k_proj = d * (kv_h * h_dim)
        v_proj = d * (kv_h * h_dim)
        o_proj = (n_h * h_dim) * d
        return q_proj + k_proj + v_proj + o_proj

    def parameter_summary(self) -> ModelParamSummary:
        d = self.hidden_size
        mlp_mult = 3 if self.gated_mlp else 2

        embed = self.vocab_size * d
        lm_head = 0 if self.tie_word_embeddings else self.vocab_size * d
        final_norm = d

        attn_total = self.num_hidden_layers * self.attention_params_per_layer()
        layer_norms = self.num_hidden_layers * (2 * d) + final_norm

        dense_layers = self.num_dense_layers
        moe_layers = self.num_moe_layers

        ffn_dense = dense_layers * mlp_mult * d * self.intermediate_size

        moe_dim = self.resolved_moe_intermediate
        router = moe_layers * d * self.num_experts
        routed_total = moe_layers * self.num_experts * mlp_mult * d * moe_dim
        routed_active = moe_layers * self.num_experts_per_tok * mlp_mult * d * moe_dim
        shared_total = moe_layers * self.num_shared_experts * mlp_mult * d * moe_dim

        total = (
            embed
            + lm_head
            + attn_total
            + ffn_dense
            + router
            + routed_total
            + shared_total
            + layer_norms
        )
        active = (
            embed
            + lm_head
            + attn_total
            + ffn_dense
            + router
            + routed_active
            + shared_total
            + layer_norms
        )
        return ModelParamSummary(
            total_params=total,
            active_params=active,
            embedding_params=embed,
            lm_head_params=lm_head,
            attention_params=attn_total,
            ffn_dense_params=ffn_dense,
            ffn_moe_routed_params=router + routed_total,
            ffn_moe_shared_params=shared_total,
            norm_params=layer_norms,
        )

    def kv_cache_elements_per_token(self) -> int:
        """Number of scalar elements stored in KV cache per token across all layers."""
        if self.resolved_attention_type == "mla":
            kv_rank = self.kv_lora_rank or 512
            d_rope = self.qk_rope_head_dim or 64
            return self.num_hidden_layers * (kv_rank + d_rope)
        return 2 * self.num_hidden_layers * self.resolved_kv_heads * self.resolved_head_dim

    def forward_flops_per_token(self, seq_len: int = 1) -> int:
        """Forward-pass FLOPs per token including quadratic attention term."""
        summary = self.parameter_summary()
        linear_flops = 2 * summary.active_non_embedding_params
        if self.resolved_attention_type == "mla":
            d_qk = (self.qk_nope_head_dim or 128) + (self.qk_rope_head_dim or 64)
            d_v = self.v_head_dim or 128
            attn_flops = 2 * self.num_hidden_layers * self.num_attention_heads * (d_qk + d_v) * seq_len
        else:
            attn_flops = (
                4 * self.num_hidden_layers * self.num_attention_heads * self.resolved_head_dim * seq_len
            )
        return linear_flops + attn_flops

    def lora_trainable_params(
        self,
        rank: int = 16,
        targets: Literal["attn", "all_linear"] = "all_linear",
    ) -> int:
        """Calculate exact LoRA adapter parameter count across target linear layers."""
        if rank <= 0:
            return 0
        d = self.hidden_size
        n_h = self.num_attention_heads
        if self.resolved_attention_type == "mla":
            d_qk = (self.qk_nope_head_dim or 128) + (self.qk_rope_head_dim or 64)
            d_v = self.v_head_dim or 128
            q_out = n_h * d_qk
            kv_rank = self.kv_lora_rank or 512
            attn_per_layer = (
                rank * (d + q_out)
                + rank * (d + kv_rank)
                + rank * (n_h * d_v + d)
            )
        else:
            h_dim = self.resolved_head_dim
            kv_h = self.resolved_kv_heads
            q_dim = n_h * h_dim
            kv_dim = kv_h * h_dim
            # Q, K, V, O projections
            attn_per_layer = (
                rank * (d + q_dim)
                + 2 * rank * (d + kv_dim)
                + rank * (q_dim + d)
            )
        total = self.num_hidden_layers * attn_per_layer
        if targets == "all_linear":
            mlp_mult = 3 if self.gated_mlp else 2
            dense_per_layer = mlp_mult * rank * (d + self.intermediate_size)
            moe_dim = self.resolved_moe_intermediate
            moe_per_layer = (
                (self.num_experts + self.num_shared_experts)
                * mlp_mult
                * rank
                * (d + moe_dim)
            )
            total += self.num_dense_layers * dense_per_layer + self.num_moe_layers * moe_per_layer
        return total

    @classmethod
    def from_hf_dict(cls, cfg: dict[str, Any], name: str | None = None) -> "ModelSpec":
        """Construct a ModelSpec from a HuggingFace config.json dictionary."""
        model_type = str(cfg.get("model_type", "")).lower()
        hidden_size = int(cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model"))
        num_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers"))
        num_heads = int(cfg.get("num_attention_heads") or cfg.get("n_head"))
        intermediate = int(cfg.get("intermediate_size") or cfg.get("n_inner") or (4 * hidden_size))
        vocab_size = int(cfg.get("vocab_size", 32000))
        num_kv_heads = cfg.get("num_key_value_heads")
        if num_kv_heads is not None:
            num_kv_heads = int(num_kv_heads)
        head_dim = cfg.get("head_dim")
        if head_dim is not None:
            head_dim = int(head_dim)

        gated_mlp = model_type not in {"gpt2", "gpt_neo", "gptj", "opt", "bloom"}
        num_experts = int(
            cfg.get("n_routed_experts")
            or cfg.get("num_local_experts")
            or cfg.get("num_experts")
            or 1
        )
        num_experts_per_tok = int(cfg.get("num_experts_per_tok") or 1)
        num_shared_experts = int(cfg.get("n_shared_experts") or 0)
        moe_intermediate = cfg.get("moe_intermediate_size")
        if moe_intermediate is not None:
            moe_intermediate = int(moe_intermediate)
        first_k_dense = int(cfg.get("first_k_dense_replace") or 0)

        kv_lora_rank = cfg.get("kv_lora_rank")
        q_lora_rank = cfg.get("q_lora_rank")
        attention_type: AttentionType | None = "mla" if kv_lora_rank is not None else None

        resolved_name = name or str(cfg.get("_name_or_path") or model_type or "custom-model")
        return cls(
            name=resolved_name,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            intermediate_size=intermediate,
            vocab_size=vocab_size,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=int(cfg.get("max_position_embeddings") or cfg.get("n_positions") or 8192),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            gated_mlp=gated_mlp,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            num_shared_experts=num_shared_experts,
            moe_intermediate_size=moe_intermediate,
            first_k_dense_replace=first_k_dense,
            attention_type=attention_type,
            kv_lora_rank=int(kv_lora_rank) if kv_lora_rank is not None else None,
            q_lora_rank=int(q_lora_rank) if q_lora_rank is not None else None,
            qk_nope_head_dim=int(cfg["qk_nope_head_dim"]) if cfg.get("qk_nope_head_dim") else None,
            qk_rope_head_dim=int(cfg["qk_rope_head_dim"]) if cfg.get("qk_rope_head_dim") else None,
            v_head_dim=int(cfg["v_head_dim"]) if cfg.get("v_head_dim") else None,
        )

    @classmethod
    def from_hf_json(cls, path: str | Path) -> "ModelSpec":
        file_path = Path(path)
        data = json.loads(file_path.read_text(encoding="utf-8"))
        return cls.from_hf_dict(data, name=file_path.stem)


MODEL_PRESETS: dict[str, ModelSpec] = {
    "llama-3-8b": ModelSpec(
        name="llama-3-8b",
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=14336,
        vocab_size=128256,
        max_position_embeddings=8192,
        tie_word_embeddings=False,
    ),
    "llama-3-70b": ModelSpec(
        name="llama-3-70b",
        hidden_size=8192,
        num_hidden_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
        intermediate_size=28672,
        vocab_size=128256,
        max_position_embeddings=8192,
        tie_word_embeddings=False,
    ),
    "llama-3.1-405b": ModelSpec(
        name="llama-3.1-405b",
        hidden_size=16384,
        num_hidden_layers=126,
        num_attention_heads=128,
        num_key_value_heads=8,
        intermediate_size=53248,
        vocab_size=128256,
        max_position_embeddings=131072,
        tie_word_embeddings=False,
    ),
    "qwen2.5-7b": ModelSpec(
        name="qwen2.5-7b",
        hidden_size=3584,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        intermediate_size=18944,
        vocab_size=152064,
        max_position_embeddings=32768,
        tie_word_embeddings=False,
    ),
    "qwen2.5-32b": ModelSpec(
        name="qwen2.5-32b",
        hidden_size=5120,
        num_hidden_layers=64,
        num_attention_heads=40,
        num_key_value_heads=8,
        intermediate_size=27648,
        vocab_size=152064,
        max_position_embeddings=131072,
        tie_word_embeddings=False,
    ),
    "qwen2.5-72b": ModelSpec(
        name="qwen2.5-72b",
        hidden_size=8192,
        num_hidden_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
        intermediate_size=29568,
        vocab_size=152064,
        max_position_embeddings=131072,
        tie_word_embeddings=False,
    ),
    "mistral-7b": ModelSpec(
        name="mistral-7b",
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=14336,
        vocab_size=32000,
        max_position_embeddings=32768,
        tie_word_embeddings=False,
    ),
    "mixtral-8x7b": ModelSpec(
        name="mixtral-8x7b",
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=14336,
        vocab_size=32000,
        max_position_embeddings=32768,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=14336,
    ),
    "gemma-2-9b": ModelSpec(
        name="gemma-2-9b",
        hidden_size=3584,
        num_hidden_layers=42,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=256,
        intermediate_size=14336,
        vocab_size=256000,
        max_position_embeddings=8192,
        tie_word_embeddings=True,
    ),
    "gemma-2-27b": ModelSpec(
        name="gemma-2-27b",
        hidden_size=4608,
        num_hidden_layers=46,
        num_attention_heads=32,
        num_key_value_heads=16,
        head_dim=128,
        intermediate_size=36864,
        vocab_size=256000,
        max_position_embeddings=8192,
        tie_word_embeddings=True,
    ),
    "deepseek-v3-671b": ModelSpec(
        name="deepseek-v3-671b",
        hidden_size=7168,
        num_hidden_layers=61,
        num_attention_heads=128,
        intermediate_size=18432,
        vocab_size=129280,
        max_position_embeddings=163840,
        tie_word_embeddings=False,
        num_experts=256,
        num_experts_per_tok=8,
        num_shared_experts=1,
        moe_intermediate_size=2048,
        first_k_dense_replace=3,
        attention_type="mla",
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
    ),
    "gpt3-175b": ModelSpec(
        name="gpt3-175b",
        hidden_size=12288,
        num_hidden_layers=96,
        num_attention_heads=96,
        num_key_value_heads=96,
        intermediate_size=49152,
        vocab_size=50257,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
        gated_mlp=False,
    ),
}


def resolve_model(model_or_path: str) -> ModelSpec:
    """Resolve a preset name or path to a HuggingFace config.json file."""
    key = model_or_path.strip().lower()
    if key in MODEL_PRESETS:
        return MODEL_PRESETS[key]
    candidate = Path(model_or_path)
    if candidate.is_file():
        return ModelSpec.from_hf_json(candidate)
    if candidate.is_dir() and (candidate / "config.json").is_file():
        return ModelSpec.from_hf_json(candidate / "config.json")
    available = ", ".join(sorted(MODEL_PRESETS.keys()))
    raise KeyError(
        f"Unknown model '{model_or_path}'. Provide a config.json path or one of: {available}"
    )
