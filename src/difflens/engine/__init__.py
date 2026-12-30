"""DiffLens core PyTorch / HuggingFace / PEFT diff & interpretability engine.

The names that need torch load on first use, so `difflens.engine.snippets` works without torch.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from difflens.engine.snippets import generate_repro_snippet

if TYPE_CHECKING:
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

_LAZY_MODULES: dict[str, str] = {
    "DiffEngine": "diff_engine",
    "ModelAccessor": "hooks",
    "PositionTrace": "hooks",
    "capture_position_trace": "hooks",
    "project_linear_delta_to_vocab": "hooks",
    "project_to_vocab": "hooks",
    "ModelHandle": "loader",
    "empty_device_cache": "loader",
    "load_model_pair": "loader",
    "load_tokenizer": "loader",
    "render_prompt": "loader",
    "resolve_device": "loader",
    "resolve_dtype": "loader",
}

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


def __getattr__(name: str) -> Any:
    module_name = _LAZY_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{module_name}"), name)
