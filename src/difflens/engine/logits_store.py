"""Bounded-RAM storage for sequential-mode lockstep logits with disk spillover."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

_LARGE_VOCAB_FP16_THRESHOLD = 32768
_SEQ_LOGITS_RAM_BUDGET_BYTES = 256 * 1024 * 1024


@dataclass
class _CompactLogitsEntry:
    tensor: torch.Tensor | None
    spill_path: Path | None
    non_finite_mask: torch.Tensor  # [T] bool
    nbytes: int


class _SequentialLogitsStore:
    """Memory-bounded per-prompt logits store for sequential mode.

    - Keeps exact float32 precision for vocab <= 32,768.
    - Uses float16 CPU storage for large vocabs (> 32,768) while preserving exact
      per-position non-finite detection computed in float32.
    - Spills to temporary files if cumulative buffered bytes exceed 256 MB.
    - Frees each prompt's buffer immediately upon `pop(idx)`.
    """

    def __init__(self, ram_budget_bytes: int = _SEQ_LOGITS_RAM_BUDGET_BYTES) -> None:
        self._ram_budget = ram_budget_bytes
        self._ram_used = 0
        self._entries: list[_CompactLogitsEntry | None] = []
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None

    def append(self, logits_f32: torch.Tensor) -> None:
        if logits_f32.numel() == 0:
            self._entries.append(
                _CompactLogitsEntry(
                    tensor=torch.empty((0, 0), dtype=torch.float32),
                    spill_path=None,
                    non_finite_mask=torch.empty((0,), dtype=torch.bool),
                    nbytes=0,
                )
            )
            return

        non_finite_mask = ~torch.isfinite(logits_f32).all(dim=-1)
        vocab_size = int(logits_f32.shape[-1])
        if vocab_size > _LARGE_VOCAB_FP16_THRESHOLD:
            # Clamp finite values within fp16 range so casting never creates spurious Inf
            safe = torch.where(
                torch.isfinite(logits_f32),
                logits_f32.clamp(min=-65000.0, max=65000.0),
                logits_f32,
            )
            stored = safe.to(dtype=torch.float16).contiguous()
        else:
            stored = logits_f32.to(dtype=torch.float32).contiguous()

        nbytes = stored.numel() * stored.element_size()
        if self._ram_used + nbytes > self._ram_budget:
            if self._tmpdir is None:
                self._tmpdir = tempfile.TemporaryDirectory(prefix="difflens_seq_logits_")
            spill_path = Path(self._tmpdir.name) / f"logits_{len(self._entries)}.pt"
            torch.save(stored, spill_path)
            self._entries.append(
                _CompactLogitsEntry(
                    tensor=None,
                    spill_path=spill_path,
                    non_finite_mask=non_finite_mask,
                    nbytes=0,
                )
            )
        else:
            self._ram_used += nbytes
            self._entries.append(
                _CompactLogitsEntry(
                    tensor=stored,
                    spill_path=None,
                    non_finite_mask=non_finite_mask,
                    nbytes=nbytes,
                )
            )

    def pop(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self._entries[idx]
        self._entries[idx] = None
        if entry is None:
            return torch.empty((0, 0), dtype=torch.float32), torch.empty((0,), dtype=torch.bool)
        self._ram_used = max(0, self._ram_used - entry.nbytes)
        if entry.spill_path is not None:
            try:
                loaded = torch.load(entry.spill_path, map_location="cpu", weights_only=True)
            except TypeError:
                loaded = torch.load(entry.spill_path, map_location="cpu")
            try:
                entry.spill_path.unlink(missing_ok=True)
            except Exception:
                pass
            return loaded.to(dtype=torch.float32), entry.non_finite_mask
        assert entry.tensor is not None
        return entry.tensor.to(dtype=torch.float32), entry.non_finite_mask

    def close(self) -> None:
        self._entries.clear()
        self._ram_used = 0
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
