"""DiffLens core PyTorch / HuggingFace / PEFT diff & interpretability engine."""

from difflens.engine.diff_engine import DiffEngine
from difflens.engine.hooks import (
    ModelAccessor,
    PositionTrace,
    capture_position_trace,
    project_linear_delta_to_vocab,
    project_to_vocab,
)
from difflens.engine.loader import (
    ModelHandle,
    empty_device_cache,
    load_model_pair,
    load_tokenizer,
    render_prompt,
    resolve_device,
    resolve_dtype,
)
from difflens.engine.snippets import generate_repro_snippet

__all__ = [
    "DiffEngine",
    "ModelAccessor",
    "ModelHandle",
    "PositionTrace",
    "capture_position_trace",
    "empty_device_cache",
    "generate_repro_snippet",
    "load_model_pair",
    "load_tokenizer",
    "project_linear_delta_to_vocab",
    "project_to_vocab",
    "render_prompt",
    "resolve_device",
    "resolve_dtype",
]
