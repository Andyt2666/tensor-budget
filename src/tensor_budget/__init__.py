"""Zero-dependency analytical VRAM, FLOPs, KV-cache, and parallelism planner."""

from .hardware import GPU_PRESETS, GPUSpec, resolve_gpu
from .inference import InferenceConfig, InferenceEstimate, estimate_inference
from .models import MODEL_PRESETS, ModelParamSummary, ModelSpec, resolve_model
from .planner import PlanResult, plan_inference, plan_training, sweep_inference_context
from .training import TrainingConfig, TrainingEstimate, estimate_training

__all__ = [
    "GPU_PRESETS",
    "GPUSpec",
    "InferenceConfig",
    "InferenceEstimate",
    "MODEL_PRESETS",
    "ModelParamSummary",
    "ModelSpec",
    "PlanResult",
    "TrainingConfig",
    "TrainingEstimate",
    "estimate_inference",
    "estimate_training",
    "plan_inference",
    "plan_training",
    "resolve_gpu",
    "resolve_model",
    "sweep_inference_context",
]

__version__ = "0.1.0"
