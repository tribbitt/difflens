"""Targeted Hugging Face Hub pre-download with aggregate byte progress for DiffLens."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

from difflens.schemas import ModelRef
from difflens.specs import parse_model_ref, safe_path_is_file

logger = logging.getLogger(__name__)

DownloadProgressCallback = Callable[[int, int | None], None]

_TOKENIZER_AND_TEMPLATE_FILES = frozenset(
    {
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "spiece.model",
        "sentencepiece.bpe.model",
        "vocab.json",
        "vocab.txt",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
        "chat_template.json",
        "tiktoken.model",
        "tekken.json",
        "tiktoken.json",
    }
)
_MODEL_CONFIG_FILES = frozenset({"config.json", "generation_config.json"})
_SHARD_SAFETENSORS_RE = re.compile(r"^model(?:-[0-9]+-of-[0-9]+)?\.safetensors$")
_SHARD_BIN_RE = re.compile(r"^pytorch_model(?:-[0-9]+-of-[0-9]+)?\.bin$")
_ADAPTER_SAFETENSORS_RE = re.compile(r"^adapter_model(?:-[0-9]+-of-[0-9]+)?\.safetensors$")
_ADAPTER_BIN_RE = re.compile(r"^adapter_model(?:-[0-9]+-of-[0-9]+)?\.bin$")

_DEFAULT_EMIT_INTERVAL_SEC = 0.5


@dataclass(frozen=True)
class RepoFileEntry:
    rfilename: str
    size: int | None = None


class _DefaultHubClient:
    """Thin adapter around `huggingface_hub` so tests can inject a fake client with zero network."""

    def is_offline(self) -> bool:
        env_val = os.environ.get("HF_HUB_OFFLINE", "").strip().lower()
        if env_val in {"1", "true", "yes", "on"}:
            return True
        try:
            from huggingface_hub import constants

            return bool(getattr(constants, "HF_HUB_OFFLINE", False))
        except Exception:
            return False

    def try_to_load_from_cache(
        self, repo_id: str, filename: str, *, revision: str | None = None
    ) -> str | None:
        try:
            from huggingface_hub import try_to_load_from_cache

            res = try_to_load_from_cache(repo_id=repo_id, filename=filename, revision=revision)
            return res if isinstance(res, str) else None
        except Exception:
            return None

    def repo_info(
        self, repo_id: str, *, revision: str | None = None
    ) -> tuple[str | None, list[RepoFileEntry]]:
        from huggingface_hub import HfApi

        info = HfApi().repo_info(
            repo_id=repo_id,
            revision=revision,
            repo_type="model",
            files_metadata=True,
        )
        siblings: list[RepoFileEntry] = []
        for sib in getattr(info, "siblings", None) or []:
            rfilename = getattr(sib, "rfilename", None)
            if not isinstance(rfilename, str) or not rfilename:
                continue
            size = getattr(sib, "size", None)
            if size is None:
                lfs = getattr(sib, "lfs", None)
                if isinstance(lfs, dict):
                    size = lfs.get("size")
                elif lfs is not None:
                    size = getattr(lfs, "size", None)
            size_int = int(size) if isinstance(size, (int, float)) and not isinstance(size, bool) and size >= 0 else None
            siblings.append(RepoFileEntry(rfilename=rfilename, size=size_int))
        sha = getattr(info, "sha", None)
        return (str(sha) if sha else None), siblings

    def hf_hub_download(
        self,
        repo_id: str,
        filename: str,
        *,
        revision: str | None = None,
        tqdm_class: type[Any] | None = None,
    ) -> str:
        from huggingface_hub import hf_hub_download

        kwargs: dict[str, Any] = {"repo_id": repo_id, "filename": filename}
        if revision is not None:
            kwargs["revision"] = revision
        if tqdm_class is not None:
            kwargs["tqdm_class"] = tqdm_class
        return str(hf_hub_download(**kwargs))


def _read_weight_map_files(index_path: Path) -> list[str] | None:
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        return None
    files = sorted({str(v) for v in weight_map.values() if isinstance(v, str) and v})
    return files or None


def _is_snapshot_complete(snapshot_dir: Path, *, is_adapter: bool) -> bool:
    """Return True if a cached snapshot directory already has weights (and tokenizer for full models)."""
    if is_adapter:
        if (snapshot_dir / "adapter_model.safetensors").is_file() or (snapshot_dir / "adapter_model.bin").is_file():
            return True
        for idx_name in ("adapter_model.safetensors.index.json", "adapter_model.bin.index.json"):
            idx_path = snapshot_dir / idx_name
            if idx_path.is_file():
                shards = _read_weight_map_files(idx_path)
                if shards and all((snapshot_dir / s).is_file() for s in shards):
                    return True
        return False

    has_weights = (snapshot_dir / "model.safetensors").is_file() or (snapshot_dir / "pytorch_model.bin").is_file()
    if not has_weights:
        for idx_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            idx_path = snapshot_dir / idx_name
            if idx_path.is_file():
                shards = _read_weight_map_files(idx_path)
                if shards and all((snapshot_dir / s).is_file() for s in shards):
                    has_weights = True
                    break
    if not has_weights:
        return False

    return any((snapshot_dir / tf).is_file() for tf in _TOKENIZER_AND_TEMPLATE_FILES)


def _cached_hub_repo_dir(
    hub_client: Any,
    repo_id: str,
    revision: str | None = None,
) -> tuple[Path | None, bool]:
    """Return `(snapshot_dir, is_adapter)` if `repo_id` at `revision` is already completely cached locally."""
    for cfg_name, is_adapter in (("adapter_config.json", True), ("config.json", False)):
        cached = hub_client.try_to_load_from_cache(repo_id, cfg_name, revision=revision)
        if isinstance(cached, str) and safe_path_is_file(Path(cached)):
            snap_dir = Path(cached).parent
            if _is_snapshot_complete(snap_dir, is_adapter=is_adapter):
                return snap_dir, is_adapter
    return None, False


def select_repo_files(
    siblings: Iterable[RepoFileEntry],
    *,
    trust_remote_code: bool = False,
    weight_map_loader: Callable[[str], list[str] | None] | None = None,
) -> tuple[list[str], bool]:
    """Select only the top-level files `from_pretrained` needs for a model or PEFT adapter.

    Excludes subdirectories (`original/`, `onnx/`, `gguf/`, etc.) and unused formats
    (`.gguf`, `.onnx`, `.msgpack`, `.h5`, `.ot`, `consolidated*.safetensors`, and `.bin` when
    `.safetensors` weights are present). Returns `(selected_files, is_adapter)`.
    """
    top_level: list[str] = []
    all_names: set[str] = set()
    for sib in siblings:
        all_names.add(sib.rfilename)
        if "/" not in sib.rfilename and "\\" not in sib.rfilename:
            top_level.append(sib.rfilename)
    top_set = set(top_level)

    is_adapter = "adapter_config.json" in top_set
    selected: list[str] = []

    def _add(name: str) -> None:
        if name in all_names and name not in selected:
            selected.append(name)

    if is_adapter:
        _add("adapter_config.json")
        for fname in sorted(top_set & _TOKENIZER_AND_TEMPLATE_FILES):
            _add(fname)
        if trust_remote_code:
            for fname in sorted(f for f in top_level if f.endswith(".py")):
                _add(fname)

        # Prefer safetensors over .bin (matching PEFT)
        if "adapter_model.safetensors.index.json" in top_set:
            _add("adapter_model.safetensors.index.json")
            shards = weight_map_loader("adapter_model.safetensors.index.json") if weight_map_loader else None
            if shards:
                for s in shards:
                    _add(s)
            else:
                for fname in sorted(f for f in top_level if _ADAPTER_SAFETENSORS_RE.match(f)):
                    _add(fname)
        elif "adapter_model.safetensors" in top_set:
            _add("adapter_model.safetensors")
        else:
            st_adapters = sorted(f for f in top_level if f.startswith("adapter_model") and f.endswith(".safetensors"))
            if st_adapters:
                for fname in st_adapters:
                    _add(fname)
            elif "adapter_model.bin.index.json" in top_set:
                _add("adapter_model.bin.index.json")
                shards = weight_map_loader("adapter_model.bin.index.json") if weight_map_loader else None
                if shards:
                    for s in shards:
                        _add(s)
                else:
                    for fname in sorted(f for f in top_level if _ADAPTER_BIN_RE.match(f)):
                        _add(fname)
            elif "adapter_model.bin" in top_set:
                _add("adapter_model.bin")
            else:
                for fname in sorted(f for f in top_level if f.startswith("adapter_model") and f.endswith(".bin")):
                    _add(fname)
        return selected, True

    # Standard full model repo
    for fname in sorted(top_set & (_MODEL_CONFIG_FILES | _TOKENIZER_AND_TEMPLATE_FILES)):
        _add(fname)
    if trust_remote_code:
        for fname in sorted(f for f in top_level if f.endswith(".py")):
            _add(fname)

    # Prefer safetensors over .bin (matching transformers.AutoModelForCausalLM.from_pretrained)
    if "model.safetensors.index.json" in top_set:
        _add("model.safetensors.index.json")
        shards = weight_map_loader("model.safetensors.index.json") if weight_map_loader else None
        if shards:
            for s in shards:
                _add(s)
        else:
            matched = sorted(f for f in top_level if _SHARD_SAFETENSORS_RE.match(f))
            if not matched:
                matched = sorted(
                    f for f in top_level if f.endswith(".safetensors") and not f.startswith("consolidated")
                )
            for fname in matched:
                _add(fname)
    elif "model.safetensors" in top_set:
        _add("model.safetensors")
    else:
        st_all = sorted(f for f in top_level if f.endswith(".safetensors"))
        non_consolidated = [f for f in st_all if not f.startswith("consolidated")]
        st_weights = non_consolidated or st_all
        if st_weights:
            for fname in st_weights:
                _add(fname)
        elif "pytorch_model.bin.index.json" in top_set:
            _add("pytorch_model.bin.index.json")
            shards = weight_map_loader("pytorch_model.bin.index.json") if weight_map_loader else None
            if shards:
                for s in shards:
                    _add(s)
            else:
                matched = sorted(f for f in top_level if _SHARD_BIN_RE.match(f))
                if not matched:
                    matched = sorted(
                        f for f in top_level if f.endswith(".bin") and f.startswith("pytorch_model")
                    )
                for fname in matched:
                    _add(fname)
        elif "pytorch_model.bin" in top_set:
            _add("pytorch_model.bin")
        else:
            for fname in sorted(f for f in top_level if f.startswith("pytorch_model") and f.endswith(".bin")):
                _add(fname)

    return selected, False


class _AggregateDownloadTracker:
    """Tracks monotonic aggregate bytes across multiple `hf_hub_download` calls (HTTP and Xet)."""

    def __init__(
        self,
        total_bytes: int | None,
        emit: DownloadProgressCallback,
        *,
        min_interval_sec: float = _DEFAULT_EMIT_INTERVAL_SEC,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lock = threading.Lock()
        self.total_bytes = total_bytes
        self._emit = emit
        self._min_interval_sec = min_interval_sec
        self._clock = clock
        self._completed_bytes = 0
        self._active_bytes: dict[int, int] = {}
        self._next_bar_id = 0
        self._last_reported = -1
        self._last_emit_time = -1e9

    def _current_bytes_locked(self) -> int:
        raw = self._completed_bytes + sum(self._active_bytes.values())
        if self.total_bytes is not None:
            raw = min(raw, self.total_bytes)
        return max(self._last_reported, 0, raw)

    def _maybe_emit_locked(self, *, force: bool = False) -> tuple[int, int | None] | None:
        now = self._clock()
        cur = self._current_bytes_locked()
        if not force:
            if cur <= self._last_reported:
                return None
            if (now - self._last_emit_time) < self._min_interval_sec:
                return None
        elif cur == self._last_reported:
            return None
        self._last_reported = cur
        self._last_emit_time = now
        return cur, self.total_bytes

    def emit_initial(self) -> None:
        with self._lock:
            payload = self._maybe_emit_locked(force=True)
        if payload is not None:
            self._emit(payload[0], payload[1])

    def mark_file_finished(self, bar_ids: list[int], expected_size: int | None, fallback_bytes: int) -> None:
        with self._lock:
            observed = 0
            for bid in bar_ids:
                observed = max(observed, self._active_bytes.pop(bid, 0))
            final_size = expected_size if expected_size is not None else max(observed, fallback_bytes)
            self._completed_bytes += max(0, final_size)
            payload = self._maybe_emit_locked(force=False)
        if payload is not None:
            self._emit(payload[0], payload[1])

    def make_tqdm_class(self, expected_size: int | None, created_bar_ids: list[int]) -> type[Any]:
        tracker = self

        class _ProgressBar:
            """Minimal tqdm-compatible bar implementing `update` (HTTP) and `update_transfer` (hf_xet)."""

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                raw_total = kwargs.get("total")
                self.total: int | None = (
                    int(raw_total)
                    if isinstance(raw_total, (int, float)) and raw_total > 0
                    else expected_size
                )
                raw_initial = kwargs.get("initial", 0) or 0
                init_int = max(0, int(raw_initial))
                self._reconstruct_n = init_int
                self._transfer_n = init_int
                self.n = init_int
                with tracker._lock:
                    self._bar_id = tracker._next_bar_id
                    tracker._next_bar_id += 1
                    created_bar_ids.append(self._bar_id)
                    tracker._active_bytes[self._bar_id] = init_int

            def _push(self) -> None:
                cur = max(self._reconstruct_n, self._transfer_n)
                if self.total is not None and self.total > 0:
                    cur = min(cur, self.total)
                self.n = cur
                with tracker._lock:
                    tracker._active_bytes[self._bar_id] = cur
                    payload = tracker._maybe_emit_locked(force=False)
                if payload is not None:
                    tracker._emit(payload[0], payload[1])

            def update(self, n: int | float | None = 1) -> None:
                delta = int(n or 0)
                self._reconstruct_n = max(0, self._reconstruct_n + delta)
                self._push()

            def update_transfer(self, n: int | float | None = 1) -> None:
                delta = int(n or 0)
                self._transfer_n = max(0, self._transfer_n + delta)
                self._push()

            def set_postfix_str(self, *args: Any, **kwargs: Any) -> None:
                pass

            def set_transfer_postfix_str(self, *args: Any, **kwargs: Any) -> None:
                pass

            def set_description(self, *args: Any, **kwargs: Any) -> None:
                pass

            def set_description_str(self, *args: Any, **kwargs: Any) -> None:
                pass

            def refresh(self, *args: Any, **kwargs: Any) -> None:
                pass

            def close(self) -> None:
                pass

            def __enter__(self) -> _ProgressBar:
                return self

            def __exit__(self, *args: Any) -> None:
                self.close()

        return _ProgressBar


@dataclass
class _PlannedFile:
    repo_id: str
    filename: str
    requested_revision: str | None
    commit_sha: str | None
    size: int | None
    use_requested_revision: bool = False


def _plan_repo_downloads(
    hub_client: Any,
    repo_id: str,
    revision: str | None,
    *,
    trust_remote_code: bool,
    planned_repos: set[tuple[str, str | None]],
) -> tuple[list[_PlannedFile], tuple[str, str | None] | None]:
    """Plan uncached files to download for `repo_id` at `revision`.

    Returns `(planned_files, adapter_base_ref)` where `adapter_base_ref` is `(base_repo_id, base_rev)`
    if `repo_id` is a LoRA adapter whose base is also a Hub repo.
    """
    key = (repo_id, revision)
    if key in planned_repos:
        return [], None
    planned_repos.add(key)

    cached_dir, cached_is_adapter = _cached_hub_repo_dir(hub_client, repo_id, revision=revision)
    if cached_dir is not None:
        if cached_is_adapter:
            return [], _read_adapter_hub_base(cached_dir / "adapter_config.json")
        return [], None

    commit_sha, siblings = hub_client.repo_info(repo_id, revision=revision)
    size_by_file = {s.rfilename: s.size for s in siblings}
    cache_rev = commit_sha or revision
    ref_written = False

    def _download_small_metadata(fname: str) -> Path | None:
        nonlocal ref_written
        cached = hub_client.try_to_load_from_cache(repo_id, fname, revision=cache_rev)
        if isinstance(cached, str) and safe_path_is_file(Path(cached)):
            return Path(cached)
        dl_rev = revision if not ref_written else cache_rev
        local_path = Path(hub_client.hf_hub_download(repo_id, fname, revision=dl_rev))
        ref_written = True
        return local_path if safe_path_is_file(local_path) else None

    def _load_weight_map(index_name: str) -> list[str] | None:
        idx_path = _download_small_metadata(index_name)
        return _read_weight_map_files(idx_path) if idx_path is not None else None

    selected, is_adapter = select_repo_files(
        siblings,
        trust_remote_code=trust_remote_code,
        weight_map_loader=_load_weight_map,
    )

    adapter_base: tuple[str, str | None] | None = None
    if is_adapter:
        acfg_path = _download_small_metadata("adapter_config.json")
        if acfg_path is not None:
            adapter_base = _read_adapter_hub_base(acfg_path)

    planned: list[_PlannedFile] = []
    for fname in selected:
        cached = hub_client.try_to_load_from_cache(repo_id, fname, revision=cache_rev)
        if isinstance(cached, str) and safe_path_is_file(Path(cached)):
            continue
        use_req_rev = not ref_written
        ref_written = True
        planned.append(
            _PlannedFile(
                repo_id=repo_id,
                filename=fname,
                requested_revision=revision,
                commit_sha=commit_sha,
                size=size_by_file.get(fname),
                use_requested_revision=use_req_rev,
            )
        )

    return planned, adapter_base


def _read_adapter_hub_base(adapter_config_path: Path) -> tuple[str, str | None] | None:
    try:
        data = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    base = data.get("base_model_name_or_path")
    if not isinstance(base, str) or not base.strip():
        return None
    parsed = parse_model_ref(base.strip())
    if parsed.kind != "hf_hub":
        return None
    rev = data.get("revision")
    base_rev = str(rev).strip() if isinstance(rev, str) and rev.strip() else parsed.revision
    return parsed.path, base_rev


def ensure_side_downloaded(
    ref: ModelRef,
    *,
    on_progress: DownloadProgressCallback,
    trust_remote_code: bool = False,
    hub_client: Any | None = None,
    min_interval_sec: float = _DEFAULT_EMIT_INTERVAL_SEC,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Ensure all files needed by `from_pretrained` for `ref` (and its Hub base, if a LoRA) are cached.

    Returns True if any network download was performed, False if already cached / local / offline.
    """
    client = hub_client if hub_client is not None else _DefaultHubClient()
    if client.is_offline():
        return False

    planned_repos: set[tuple[str, str | None]] = set()
    planned_files: list[_PlannedFile] = []

    try:
        if ref.kind == "hf_hub":
            files, adapter_base = _plan_repo_downloads(
                client,
                ref.path,
                ref.revision,
                trust_remote_code=trust_remote_code,
                planned_repos=planned_repos,
            )
            planned_files.extend(files)

            # Explicit --base overrides adapter_config's base_model_name_or_path
            effective_base: tuple[str, str | None] | None = None
            if ref.base_model:
                parsed_base = parse_model_ref(ref.base_model)
                if parsed_base.kind == "hf_hub":
                    effective_base = (parsed_base.path, parsed_base.revision)
            elif adapter_base is not None:
                effective_base = adapter_base

            if effective_base is not None:
                base_files, _ = _plan_repo_downloads(
                    client,
                    effective_base[0],
                    effective_base[1],
                    trust_remote_code=trust_remote_code,
                    planned_repos=planned_repos,
                )
                planned_files.extend(base_files)

        elif ref.kind == "local":
            # A local LoRA adapter may reference an uncached Hugging Face Hub base model
            p = Path(os.path.expanduser(ref.path))
            acfg_path = p / "adapter_config.json"
            if not safe_path_is_file(acfg_path):
                return False
            effective_base = None
            if ref.base_model:
                parsed_base = parse_model_ref(ref.base_model)
                if parsed_base.kind == "hf_hub":
                    effective_base = (parsed_base.path, parsed_base.revision)
            else:
                effective_base = _read_adapter_hub_base(acfg_path)
            if effective_base is None:
                return False
            base_files, _ = _plan_repo_downloads(
                client,
                effective_base[0],
                effective_base[1],
                trust_remote_code=trust_remote_code,
                planned_repos=planned_repos,
            )
            planned_files.extend(base_files)
        else:
            return False
    except Exception as exc:
        # Never break loads that from_pretrained can satisfy (e.g. offline cache fallback for
        # non-standard filenames, mirrors without repo_info, or letting from_pretrained raise
        # its own canonical error). BaseException (KeyboardInterrupt/SystemExit) passes through.
        logger.debug("Skipping pre-download planning for %s: %s", ref.path, exc)
        return False

    if not planned_files:
        return False

    all_sizes_known = all(f.size is not None for f in planned_files)
    total_bytes: int | None = sum(f.size or 0 for f in planned_files) if all_sizes_known else None

    tracker = _AggregateDownloadTracker(
        total_bytes,
        on_progress,
        min_interval_sec=min_interval_sec,
        clock=clock,
    )
    tracker.emit_initial()

    for pf in planned_files:
        bar_ids: list[int] = []
        bar_cls = tracker.make_tqdm_class(pf.size, bar_ids)
        dl_rev = pf.requested_revision if pf.use_requested_revision else (pf.commit_sha or pf.requested_revision)
        try:
            local_path = client.hf_hub_download(
                pf.repo_id,
                pf.filename,
                revision=dl_rev,
                tqdm_class=bar_cls,
            )
        except Exception as exc:
            # Let from_pretrained decide: it may recover from cache, skip an optional file,
            # resume via .incomplete/xet cache, or raise the canonical error. Return True so
            # loader resets the UI from "Downloading..." back to "Loading...".
            logger.debug("Pre-download failed for %s/%s; falling back to from_pretrained: %s", pf.repo_id, pf.filename, exc)
            return True
        fallback_size = 0
        if pf.size is None:
            try:
                fallback_size = Path(local_path).stat().st_size
            except OSError:
                fallback_size = 0
        tracker.mark_file_finished(bar_ids, pf.size, fallback_size)

    return True
