"""Offline-first local RunStore for DiffLens runs, progress streaming, annotations, and bundle export/import."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from difflens.schemas import (
    Annotation,
    PromptDiffResult,
    RunBundle,
    RunProgress,
    utcnow_iso,
)

DEFAULT_CACHE_DIR = Path("~/.cache/difflens")


def get_difflens_home(home: str | Path | None = None) -> Path:
    """Resolve DiffLens home directory (explicit arg > DIFFLENS_HOME env > ~/.cache/difflens)."""
    if home is not None:
        return Path(home).expanduser().resolve()
    env_home = os.environ.get("DIFFLENS_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    return DEFAULT_CACHE_DIR.expanduser().resolve()


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text to path atomically via same-directory temporary file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, data: Any) -> None:
    """Atomically write JSON data so concurrent readers / SSE never observe partial writes."""
    serialized = json.dumps(data, indent=2, ensure_ascii=False)
    _atomic_write_text(path, serialized)


def _validate_run_id(run_id: str) -> str:
    if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id or run_id in {".", ".."}:
        raise ValueError(f"Invalid run_id: {run_id!r}")
    return run_id


class RunStore:
    """Filesystem-backed offline-first store for DiffLens RunBundles."""

    def __init__(self, home: str | Path | None = None) -> None:
        self.home = get_difflens_home(home)
        self.runs_dir = self.home / "runs"
        self.index_path = self.home / "index.json"
        self.home.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def generate_run_id() -> str:
        """Generate a short unique run identifier (e.g. `run_a1b2c3d4`)."""
        return f"run_{uuid.uuid4().hex[:8]}"

    def run_dir(self, run_id: str) -> Path:
        _validate_run_id(run_id)
        return self.runs_dir / run_id

    def run_file(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "run.json"

    def annotations_file(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "annotations.json"

    # ------------------------------------------------------------------
    # Index helpers
    # ------------------------------------------------------------------

    def _empty_index(self) -> dict[str, Any]:
        return {"version": 1, "fingerprints": {}, "runs": {}}

    def _read_index(self) -> dict[str, Any]:
        if not self.index_path.is_file():
            return self._empty_index()
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                raw.setdefault("version", 1)
                raw.setdefault("fingerprints", {})
                raw.setdefault("runs", {})
                return raw
        except Exception:
            pass
        return self._empty_index()

    def _write_index(self, index: dict[str, Any]) -> None:
        _atomic_write_json(self.index_path, index)

    @contextmanager
    def _file_lock(self, lock_path: Path) -> Iterator[None]:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+", encoding="utf-8") as lock_f:
            if fcntl is not None:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def _run_lock(self, run_id: str) -> Iterator[None]:
        _validate_run_id(run_id)
        with self._file_lock(self.run_dir(run_id) / ".lock"):
            yield

    @contextmanager
    def _index_lock(self) -> Iterator[None]:
        with self._file_lock(self.home / ".index.lock"):
            yield

    @staticmethod
    def _prompt_outcome(p: PromptDiffResult) -> str:
        """Classify a prompt into an explainable outcome key matching frontend `promptStatus`."""
        has_non_finite = bool(p.has_non_finite_logits)
        if not has_non_finite and p.mean_kl is not None and not math.isfinite(p.mean_kl):
            has_non_finite = True
        if has_non_finite:
            return "unreliable"
        if p.check_delta == "pass->fail":
            return "broke"
        if p.check_delta == "fail->pass":
            return "fixed"
        if p.check_delta == "fail->fail":
            return "both_failed"
        text_a = " ".join((p.text_a or "").split())
        text_b = " ".join((p.text_b or "").split())
        if text_a != text_b:
            return "changed"
        return "same"

    @classmethod
    def _bundle_summary(cls, bundle: RunBundle) -> dict[str, Any]:
        outcomes = {
            "unreliable": 0,
            "broke": 0,
            "fixed": 0,
            "both_failed": 0,
            "changed": 0,
            "same": 0,
        }
        top_kl: float | None = None
        non_finite_prompts = 0
        for p in bundle.prompts:
            key = cls._prompt_outcome(p)
            outcomes[key] += 1
            if key == "unreliable":
                non_finite_prompts += 1
            elif p.mean_kl is not None and math.isfinite(p.mean_kl):
                val = float(p.mean_kl)
                if top_kl is None or val > top_kl:
                    top_kl = val

        return {
            "run_id": bundle.run_id,
            "fingerprint": bundle.fingerprint,
            "status": bundle.status,
            "created_at": bundle.created_at,
            "updated_at": bundle.updated_at,
            "verdict": bundle.verdict,
            "model_a": bundle.model_a.raw,
            "model_b": bundle.model_b.raw,
            "mode": bundle.mode,
            "total_prompts": bundle.coverage.total_prompts or len(bundle.prompts),
            "guard_regressions": bundle.coverage.guard_regressions,
            "regressions_total": bundle.coverage.regressions_total,
            "outcomes": outcomes,
            "top_kl": top_kl,
            "noise_floor_kl": bundle.noise_floor_kl,
            "non_finite_prompts": non_finite_prompts,
            "progress": bundle.progress.model_dump(mode="json"),
        }

    def _index_upsert(self, bundle: RunBundle) -> None:
        with self._index_lock():
            index = self._read_index()
            index["runs"][bundle.run_id] = self._bundle_summary(bundle)
            if bundle.fingerprint:
                # Prefer completed/running runs in the primary fingerprint pointer over failed/cancelled
                prev_id = index["fingerprints"].get(bundle.fingerprint)
                prev_meta = index["runs"].get(prev_id) if prev_id else None
                if (
                    prev_id is None
                    or prev_id == bundle.run_id
                    or bundle.status in {"completed", "running", "queued"}
                    or not prev_meta
                    or prev_meta.get("status") not in {"completed", "running"}
                ):
                    index["fingerprints"][bundle.fingerprint] = bundle.run_id
            self._write_index(index)

    # ------------------------------------------------------------------
    # Public CRUD & streaming operations
    # ------------------------------------------------------------------

    def _read_annotations_unlocked(self, run_id: str) -> list[Annotation]:
        afile = self.annotations_file(run_id)
        if afile.is_file():
            try:
                raw_anns = json.loads(afile.read_text(encoding="utf-8"))
                if isinstance(raw_anns, list):
                    return [Annotation.model_validate(a) for a in raw_anns]
            except Exception:
                return []
        return []

    def save_run(self, bundle: RunBundle) -> Path:
        """Persist a RunBundle, its annotations, and update the store index atomically."""
        _validate_run_id(bundle.run_id)
        bundle.updated_at = utcnow_iso()

        rdir = self.run_dir(bundle.run_id)
        rdir.mkdir(parents=True, exist_ok=True)
        rfile = self.run_file(bundle.run_id)
        afile = self.annotations_file(bundle.run_id)

        with self._run_lock(bundle.run_id):
            # annotations.json is authoritative once present; merge so concurrent annotations are never lost
            existing_anns = self._read_annotations_unlocked(bundle.run_id)
            if existing_anns:
                if not bundle.annotations:
                    bundle.annotations = existing_anns
                else:
                    seen = {(a.prompt_id, a.label, a.note, a.author, a.created_at) for a in existing_anns}
                    merged = list(existing_anns)
                    for a in bundle.annotations:
                        key = (a.prompt_id, a.label, a.note, a.author, a.created_at)
                        if key not in seen:
                            merged.append(a)
                            seen.add(key)
                    bundle.annotations = merged
            _atomic_write_json(afile, [a.model_dump(mode="json") for a in bundle.annotations])
            _atomic_write_json(rfile, bundle.model_dump(mode="json"))

        self._index_upsert(bundle)
        return rfile

    def load_run(self, run_id: str) -> RunBundle:
        """Load a RunBundle by ID, syncing persisted annotations from annotations.json."""
        rfile = self.run_file(run_id)
        if not rfile.is_file():
            raise FileNotFoundError(f"Run '{run_id}' not found in {self.runs_dir}")

        raw = json.loads(rfile.read_text(encoding="utf-8"))
        bundle = RunBundle.model_validate(raw)

        afile = self.annotations_file(run_id)
        if afile.is_file():
            anns = self._read_annotations_unlocked(run_id)
            bundle.annotations = anns
        return bundle

    def list_run_summaries(self, limit: int = 50) -> list[dict[str, Any]]:
        """Fast O(index) run summary listing without deserializing full run.json files."""
        index = self._read_index()
        required_keys = ("regressions_total", "outcomes", "top_kl")
        run_entries: list[dict[str, Any]] = []
        indexed_ids: set[str] = set()
        for raw_entry in index.get("runs", {}).values():
            if not isinstance(raw_entry, dict):
                continue
            rid = raw_entry.get("run_id")
            if rid and all(k in raw_entry for k in required_keys):
                run_entries.append(dict(raw_entry))
                indexed_ids.add(str(rid))

        if self.runs_dir.is_dir():
            for child in self.runs_dir.iterdir():
                if child.is_dir() and child.name not in indexed_ids and (child / "run.json").is_file():
                    try:
                        b = self.load_run(child.name)
                        summary = self._bundle_summary(b)
                        run_entries.append(summary)
                        self._index_upsert(b)
                    except Exception:
                        continue

        run_entries.sort(key=lambda e: str(e.get("created_at") or ""), reverse=True)
        return run_entries[:limit]

    def list_runs(self, limit: int = 50) -> list[RunBundle]:
        """List stored RunBundles, newest first."""
        summaries = self.list_run_summaries(limit=limit * 2)
        bundles: list[RunBundle] = []
        for entry in summaries:
            if len(bundles) >= limit:
                break
            rid = entry.get("run_id")
            if not rid:
                continue
            try:
                bundles.append(self.load_run(str(rid)))
            except Exception:
                continue
        bundles.sort(key=lambda b: b.created_at, reverse=True)
        return bundles[:limit]

    def find_by_fingerprint(self, fingerprint: str) -> RunBundle | None:
        """Find an existing RunBundle matching `fingerprint` for idempotent reuse."""
        if not fingerprint:
            return None

        index = self._read_index()
        mapped_id = index.get("fingerprints", {}).get(fingerprint)
        if mapped_id:
            try:
                bundle = self.load_run(mapped_id)
                if bundle.fingerprint == fingerprint:
                    return bundle
            except FileNotFoundError:
                pass
            except Exception:
                pass

        # Fallback: scan indexed runs for matching fingerprint (preferring completed/running)
        candidates: list[dict[str, Any]] = [
            meta
            for meta in index.get("runs", {}).values()
            if isinstance(meta, dict) and meta.get("fingerprint") == fingerprint
        ]
        status_rank = {"completed": 0, "running": 1, "queued": 2, "failed": 3, "cancelled": 4}
        candidates.sort(
            key=lambda m: (status_rank.get(str(m.get("status")), 5), str(m.get("created_at") or "")),
        )
        for meta in candidates:
            rid = meta.get("run_id")
            if not rid:
                continue
            try:
                bundle = self.load_run(str(rid))
                if bundle.fingerprint == fingerprint:
                    return bundle
            except Exception:
                continue

        return None

    def update_progress(
        self,
        run_id: str,
        progress: RunProgress,
        prompt_result: PromptDiffResult | None = None,
    ) -> None:
        """Atomically update run progress and optionally append/replace a prompt result."""
        with self._run_lock(run_id):
            bundle = self.load_run(run_id)
            bundle.progress = progress
            if progress.stage in {"preflight", "loading", "running", "internals"} and bundle.status == "queued":
                bundle.status = "running"
            bundle.updated_at = utcnow_iso()

            if prompt_result is not None:
                replaced = False
                for idx, existing in enumerate(bundle.prompts):
                    if existing.prompt_id == prompt_result.prompt_id:
                        bundle.prompts[idx] = prompt_result
                        replaced = True
                        break
                if not replaced:
                    bundle.prompts.append(prompt_result)

            _atomic_write_json(self.run_file(run_id), bundle.model_dump(mode="json"))
        self._index_upsert(bundle)

    def add_annotation(self, run_id: str, annotation: Annotation) -> RunBundle:
        """Append an annotation to annotations.json under per-run lock without clobbering run.json."""
        with self._run_lock(run_id):
            bundle = self.load_run(run_id)
            anns = list(bundle.annotations)
            anns.append(annotation)
            _atomic_write_json(
                self.annotations_file(run_id),
                [a.model_dump(mode="json") for a in anns],
            )
            bundle.annotations = anns
        return bundle

    def export_bundle(self, run_id: str, dest: Path | str) -> Path:
        """Export a run as a standalone `.difflens` JSON bundle."""
        bundle = self.load_run(run_id)
        dest_path = Path(dest).expanduser()
        if dest_path.exists() and dest_path.is_dir():
            dest_path = dest_path / f"{run_id}.difflens"
        _atomic_write_json(dest_path, bundle.model_dump(mode="json"))
        return dest_path

    def import_bundle(self, src: Path | str) -> RunBundle:
        """Load a standalone `.difflens` JSON bundle and store it in the local RunStore."""
        src_path = Path(src).expanduser()
        if not src_path.is_file():
            raise FileNotFoundError(f"Bundle file not found: {src_path}")
        raw = json.loads(src_path.read_text(encoding="utf-8"))
        bundle = RunBundle.model_validate(raw)
        self.save_run(bundle)
        return bundle

    def delete_run(self, run_id: str) -> bool:
        """Delete a stored run and remove its entries from index.json."""
        rdir = self.run_dir(run_id)
        existed = rdir.exists()
        if existed:
            shutil.rmtree(rdir)

        index = self._read_index()
        removed_from_index = index["runs"].pop(run_id, None) is not None

        # Clean up any fingerprint pointers referencing this run_id
        stale_fps = [fp for fp, rid in index["fingerprints"].items() if rid == run_id]
        for fp in stale_fps:
            del index["fingerprints"][fp]
            # Repoint to another remaining run with the same fingerprint if available
            for other_id, meta in index["runs"].items():
                if isinstance(meta, dict) and meta.get("fingerprint") == fp:
                    index["fingerprints"][fp] = other_id
                    break

        if existed or removed_from_index or stale_fps:
            self._write_index(index)
        return existed or removed_from_index


DEFAULT_PREFS: dict[str, Any] = {
    "theme": "system",
    "guide": False,
    "sidebar": "full",
}


def _sanitize_prefs(raw: Any) -> dict[str, Any]:
    out = dict(DEFAULT_PREFS)
    if not isinstance(raw, dict):
        return out
    theme = raw.get("theme")
    if theme in {"system", "light", "dark"}:
        out["theme"] = theme
    guide = raw.get("guide")
    if isinstance(guide, bool):
        out["guide"] = guide
    sidebar = raw.get("sidebar")
    if sidebar in {"full", "rail"}:
        out["sidebar"] = sidebar
    return out


def load_prefs(home: str | Path | None = None) -> dict[str, Any]:
    """Load persisted UI preferences from `<difflens_home>/prefs.json`."""
    path = get_difflens_home(home) / "prefs.json"
    if not path.is_file():
        return dict(DEFAULT_PREFS)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return _sanitize_prefs(raw)
    except Exception:
        return dict(DEFAULT_PREFS)


def save_prefs(updates: dict[str, Any], home: str | Path | None = None) -> dict[str, Any]:
    """Merge whitelisted preference updates and persist atomically to `<difflens_home>/prefs.json`."""
    base = load_prefs(home)
    merged = dict(base)
    if isinstance(updates, dict):
        for key in ("theme", "guide", "sidebar"):
            if key in updates:
                merged[key] = updates[key]
    sanitized = _sanitize_prefs(merged)
    path = get_difflens_home(home) / "prefs.json"
    _atomic_write_json(path, sanitized)
    return sanitized


def get_store(home: str | Path | None = None) -> RunStore:
    """Convenience factory for RunStore."""
    return RunStore(home=home)
