"""Offline-first local RunStore for DiffLens runs, progress streaming, annotations, and bundle export/import."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import shutil
import tempfile
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from difflens.schemas import (
    Annotation,
    Measure,
    PromptDiffResult,
    RolloutSample,
    RunBundle,
    RunProgress,
    TokenInternals,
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
    """Write text to path atomically via same-directory temporary file + os.replace.

    An existing file keeps its permissions.
    """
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
        if path.exists():
            shutil.copymode(path, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, data: Any, *, compact: bool = False) -> None:
    """Atomically write JSON data so concurrent readers / SSE never observe partial writes.

    `compact` leaves out the indentation, which is several times faster and smaller for large runs.
    """
    if compact:
        serialized = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    else:
        serialized = json.dumps(data, indent=2, ensure_ascii=False)
    _atomic_write_text(path, serialized)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Atomically write raw bytes via same-directory temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            shutil.copymode(path, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json_gz(path: Path, data: Any) -> None:
    """Atomically write compact UTF-8 JSON compressed with gzip."""
    raw = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    _atomic_write_bytes(path, gzip.compress(raw, compresslevel=5))


def _read_json_gz(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.loads(f.read())


def _prompt_id_prefix(prompt_id: str) -> str:
    return f"p_{hashlib.sha256(prompt_id.encode('utf-8')).hexdigest()[:12]}_"


def _safe_internals_filename(token_ref: str, *, prompt_id: str | None = None) -> str:
    digest = hashlib.sha256(token_ref.encode("utf-8")).hexdigest()[:16]
    safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in token_ref)[:60]
    prefix = _prompt_id_prefix(prompt_id) if prompt_id is not None else ""
    return f"{prefix}{safe}_{digest}.json.gz"


def _validate_run_id(run_id: str) -> str:
    if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id or run_id in {".", ".."}:
        raise ValueError(f"Invalid run_id: {run_id!r}")
    return run_id


_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})


def _legacy_annotation_id(raw: dict[str, Any], index: int) -> str:
    """Deterministic stable ID for annotations loaded from older files that lack an `id` field."""
    key = json.dumps(
        [
            index,
            raw.get("prompt_id", ""),
            raw.get("label", "expected_change"),
            raw.get("note", ""),
            raw.get("author", "user"),
            raw.get("created_at", ""),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"ann_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"


def _parse_annotations(raw_anns: list[Any]) -> list[Annotation]:
    out: list[Annotation] = []
    for idx, item in enumerate(raw_anns):
        if isinstance(item, dict) and not str(item.get("id") or "").strip():
            patched = dict(item)
            patched["id"] = _legacy_annotation_id(item, idx)
            out.append(Annotation.model_validate(patched))
        else:
            out.append(Annotation.model_validate(item))
    return out


class RunStore:
    """Filesystem-backed offline-first store for DiffLens RunBundles.

    While a run is active, `update_progress` writes only small files next to `run.json`:
    `live.json` (progress and one short entry per finished prompt) and `prompts/<n>.json`
    (one finished prompt each). `load_run` merges them, and the next `save_run` puts everything
    into `run.json` and deletes them. `live.json` names the `run.json` version it belongs to
    (`base`), so files left by a crash are never merged into a newer `run.json`.
    """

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

    def measures_file(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "measures.json"

    def metrics_file(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "metrics.json"

    def weights_file(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "weights.json"

    def shards_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "shards"

    def prompt_shards_dir(self, run_id: str) -> Path:
        return self.shards_dir(run_id) / "prompts"

    def internals_shards_dir(self, run_id: str) -> Path:
        return self.shards_dir(run_id) / "internals"

    def rollouts_shards_dir(self, run_id: str) -> Path:
        return self.shards_dir(run_id) / "rollouts"

    def live_file(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "live.json"

    def status_file(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "status.json"

    def live_prompts_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "prompts"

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
        # Keep lock files outside runs/<run_id> so delete_run can hold _run_lock while
        # removing run_dir without unlinking the lock inode or letting late writers recreate it.
        # Global lock order across RunStore: always acquire _run_lock BEFORE _index_lock.
        with self._file_lock(self.home / ".locks" / f"{run_id}.lock"):
            yield

    @contextmanager
    def _index_lock(self) -> Iterator[None]:
        with self._file_lock(self.home / ".index.lock"):
            yield

    @staticmethod
    def _prompt_outcome(p: PromptDiffResult) -> str:
        """Classify a prompt into an explainable outcome key matching frontend `promptStatus`."""
        if p.error is not None:
            return "unreliable"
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
    def _live_prompt_entry(cls, p: PromptDiffResult, file_name: str) -> dict[str, Any]:
        from difflens.checks import build_prompt_index_row

        row = build_prompt_index_row(p).model_dump(mode="json")
        return {
            **row,
            "file": file_name,
            "outcome": row["status"],
            "failed": p.error is not None,
            "mean_kl": float(p.mean_kl) if p.mean_kl is not None and math.isfinite(p.mean_kl) else None,
            "max_kl": float(p.max_kl) if p.max_kl is not None and math.isfinite(p.max_kl) else 0.0,
        }

    @staticmethod
    def _outcome_counts(entries: list[dict[str, Any]]) -> dict[str, Any]:
        outcomes = {
            "unreliable": 0,
            "broke": 0,
            "fixed": 0,
            "both_failed": 0,
            "changed": 0,
            "same": 0,
        }
        for e in entries:
            outcomes[e["outcome"]] += 1
        kls = [e["mean_kl"] for e in entries if e["outcome"] != "unreliable" and e["mean_kl"] is not None]
        return {
            "outcomes": outcomes,
            "top_kl": max(kls, default=None),
            "non_finite_prompts": sum(1 for e in entries if e["outcome"] == "unreliable" and not e["failed"]),
        }

    @classmethod
    def _bundle_summary(cls, bundle: RunBundle) -> dict[str, Any]:
        counts = cls._outcome_counts([cls._live_prompt_entry(p, "") for p in bundle.prompts])
        return {
            "run_id": bundle.run_id,
            "fingerprint": bundle.fingerprint,
            "status": bundle.status,
            "created_at": bundle.created_at,
            "started_at": bundle.started_at,
            "updated_at": bundle.updated_at,
            "duration_sec": bundle.duration_sec,
            "verdict": bundle.verdict,
            "error_code": bundle.error.error_code if bundle.error else None,
            "model_a": bundle.model_a.raw,
            "model_b": bundle.model_b.raw,
            "mode": bundle.mode,
            "total_prompts": bundle.coverage.total_prompts or len(bundle.prompts),
            "guard_regressions": bundle.coverage.guard_regressions,
            "regressions_total": bundle.coverage.regressions_total,
            "outcomes": counts["outcomes"],
            "top_kl": counts["top_kl"],
            "noise_floor_kl": bundle.noise_floor_kl,
            "non_finite_prompts": counts["non_finite_prompts"],
            "progress": bundle.progress.model_dump(mode="json"),
            # Eval files say nothing about how their answers were made.
            "settings": None
            if bundle.mode == "results_diff"
            else {
                "max_new_tokens": bundle.sampling.max_new_tokens,
                "sampling": bundle.sampling.mode,
                "dtype": str((bundle.metadata or {}).get("dtype") or "").replace("torch.", "") or None,
            },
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
                    return _parse_annotations(raw_anns)
            except Exception:
                return []
        return []

    def read_annotations(self, run_id: str) -> list[Annotation]:
        """Read persisted annotations from `annotations.json` without parsing `run.json`."""
        _validate_run_id(run_id)
        return self._read_annotations_unlocked(run_id)

    def _safe_run_subpath(self, run_id: str, rel_path: str) -> Path:
        """Resolve a relative path inside `run_dir(run_id)`, rejecting absolute paths and traversal."""
        raw_p = Path(rel_path)
        if raw_p.is_absolute():
            raise ValueError(f"Refusing absolute shard/rollout path outside run '{run_id}': {rel_path!r}")
        base = self.run_dir(run_id).resolve()
        resolved = (base / raw_p).resolve()
        if not resolved.is_relative_to(base):
            raise ValueError(f"Path traversal detected outside run '{run_id}': {rel_path!r}")
        return resolved

    @staticmethod
    def _sanitize_live_index_row(entry: dict[str, Any]) -> dict[str, Any]:
        """Strip internal live-tracking keys and coerce non-finite mean_kl for PromptIndexRow validation."""
        cleaned = {k: v for k, v in entry.items() if k not in {"file", "outcome", "failed"}}
        mk = cleaned.get("mean_kl")
        if mk is None or (isinstance(mk, (int, float)) and not math.isfinite(float(mk))):
            cleaned["mean_kl"] = 0.0
        mx = cleaned.get("max_kl")
        if mx is None or (isinstance(mx, (int, float)) and not math.isfinite(float(mx))):
            cleaned["max_kl"] = 0.0
        return cleaned

    def _read_measures_unlocked(self, run_id: str) -> list[Measure]:
        # `measures.json` is the single on-disk source of truth so older DiffLens and v2 stay in sync.
        path = self.measures_file(run_id)
        if path.is_file():
            try:
                raw_measures = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw_measures, list):
                    parsed: list[Measure] = []
                    for item in raw_measures:
                        try:
                            parsed.append(Measure.model_validate(item))
                        except Exception:
                            continue
                    return parsed
            except Exception:
                return []
        return []

    def _write_measures_unlocked(self, run_id: str, measures: Sequence[Measure]) -> None:
        payload = [m.model_dump(mode="json") for m in measures]
        _atomic_write_json(self.measures_file(run_id), payload)

    def read_measures(self, run_id: str) -> list[Measure]:
        """Read persisted metrics/measures without parsing `run.json`."""
        _validate_run_id(run_id)
        return self._read_measures_unlocked(run_id)

    def read_metrics(self, run_id: str) -> list[Measure]:
        """Alias for `read_measures` using canonical industry-standard terminology."""
        return self.read_measures(run_id)

    @staticmethod
    def _status_payload(bundle: RunBundle, run_version: tuple[int, int]) -> dict[str, Any]:
        return {
            "run_id": bundle.run_id,
            "status": bundle.status,
            "progress": bundle.progress.model_dump(mode="json"),
            "verdict": bundle.verdict,
            "error": bundle.error.model_dump(mode="json") if bundle.error else None,
            "worker_pid": bundle.worker_pid,
            "started_at": bundle.started_at,
            "updated_at": bundle.updated_at,
            "duration_sec": bundle.duration_sec,
            "run_version": [run_version[0], run_version[1]],
        }

    def _write_status_unlocked(self, bundle: RunBundle, rfile: Path) -> None:
        st = rfile.stat()
        _atomic_write_json(
            self.status_file(bundle.run_id),
            self._status_payload(bundle, (st.st_ino, st.st_mtime_ns)),
            compact=True,
        )

    def save_run(self, bundle: RunBundle) -> Path:
        """Persist a RunBundle using `sharded_v2` layout (compact manifest `run.json` + gzipped prompt shards)."""
        _validate_run_id(bundle.run_id)
        bundle.updated_at = utcnow_iso()

        rdir = self.run_dir(bundle.run_id)
        rdir.mkdir(parents=True, exist_ok=True)
        rfile = self.run_file(bundle.run_id)
        afile = self.annotations_file(bundle.run_id)
        mfile = self.measures_file(bundle.run_id)

        with self._run_lock(bundle.run_id):
            # annotations.json and measures.json are authoritative once they exist
            if afile.is_file():
                bundle.annotations = self._read_annotations_unlocked(bundle.run_id)
            else:
                deduped: list[Annotation] = []
                seen_ids: set[str] = set()
                for a in bundle.annotations:
                    if a.id not in seen_ids:
                        deduped.append(a)
                        seen_ids.add(a.id)
                bundle.annotations = deduped

            if mfile.is_file():
                bundle.measures = self._read_measures_unlocked(bundle.run_id)
            else:
                deduped_m: list[Measure] = []
                seen_names: set[str] = set()
                for m in bundle.measures:
                    key = m.name.lower()
                    if key not in seen_names:
                        deduped_m.append(m)
                        seen_names.add(key)
                bundle.measures = deduped_m

            from difflens.checks import build_prompt_index_row, bundle_dump_preserving_legacy
            from difflens.forensics import compute_run_summary

            if bundle.prompts and bundle.summary is None:
                bundle.summary = compute_run_summary(bundle)

            if bundle.weights_diff is not None:
                _atomic_write_json(self.weights_file(bundle.run_id), bundle.weights_diff, compact=True)
                bundle.has_weights_diff = True

            _atomic_write_json(afile, [a.model_dump(mode="json") for a in bundle.annotations])
            self._write_measures_unlocked(bundle.run_id, bundle.measures)

            if bundle.storage_layout == "sharded_v2":
                # Write generation-tagged prompt + rollout shards BEFORE swapping run.json so
                # concurrent lock-free readers never mix an old manifest with overwritten shards.
                p_dir = self.prompt_shards_dir(bundle.run_id)
                r_dir = self.rollouts_shards_dir(bundle.run_id)
                gen = uuid.uuid4().hex[:8]
                written_shards: set[str] = set()
                written_rollouts: set[str] = set()
                index_rows = []
                full_dump = bundle_dump_preserving_legacy(bundle)
                raw_prompts = full_dump.get("prompts") or []

                for idx, (prompt_obj, p_dict) in enumerate(zip(bundle.prompts, raw_prompts)):
                    shard_name = f"{idx:04d}.{gen}.json.gz"
                    rel_shard = f"shards/prompts/{shard_name}"
                    written_shards.add(shard_name)

                    # Store multi-sample rollouts in generation-tagged JSONL sidecar if present
                    if prompt_obj.rollouts_a or prompt_obj.rollouts_b:
                        rollout_name = f"{idx:04d}.{gen}.jsonl"
                        rel_rollout = f"shards/rollouts/{rollout_name}"
                        written_rollouts.add(rollout_name)
                        rollout_lines = [
                            json.dumps({"side": "a", **r.model_dump(mode="json")}, ensure_ascii=False)
                            for r in prompt_obj.rollouts_a
                        ] + [
                            json.dumps({"side": "b", **r.model_dump(mode="json")}, ensure_ascii=False)
                            for r in prompt_obj.rollouts_b
                        ]
                        _atomic_write_text(r_dir / rollout_name, "\n".join(rollout_lines) + "\n")
                        p_dict["rollouts_ref"] = rel_rollout
                        prompt_obj.rollouts_ref = rel_rollout
                    else:
                        p_dict["rollouts_ref"] = None
                        prompt_obj.rollouts_ref = None

                    _atomic_write_json_gz(p_dir / shard_name, p_dict)
                    index_rows.append(build_prompt_index_row(prompt_obj, shard_file=rel_shard))

                bundle.prompt_index = index_rows
                manifest = dict(full_dump)
                manifest["schema_version"] = bundle.schema_version
                manifest["storage_layout"] = "sharded_v2"
                manifest["prompt_index"] = [r.model_dump(mode="json") for r in index_rows]
                # Write `null` (not `[]`) when sharded prompts exist so older DiffLens versions
                # refuse the file rather than silently opening a completed run with 0 prompts.
                manifest["prompts"] = None if index_rows else []
                manifest["metrics"] = [m.model_dump(mode="json") for m in bundle.measures]
                manifest["weights_diff"] = None
                _atomic_write_json(rfile, manifest, compact=True)
                self._write_status_unlocked(bundle, rfile)
                self._clear_live_unlocked(bundle.run_id)

                # Clean up stale prompt shards, stale rollouts, and merged incremental internals
                # only AFTER run.json has atomically swapped to the new generation.
                if p_dir.is_dir():
                    for existing_shard in p_dir.iterdir():
                        if existing_shard.name not in written_shards:
                            existing_shard.unlink(missing_ok=True)
                if r_dir.is_dir():
                    for existing_rollout in r_dir.iterdir():
                        if existing_rollout.name not in written_rollouts:
                            existing_rollout.unlink(missing_ok=True)
                int_dir = self.internals_shards_dir(bundle.run_id)
                if int_dir.is_dir():
                    shutil.rmtree(int_dir, ignore_errors=True)
            else:
                bundle.prompt_index = [build_prompt_index_row(p) for p in bundle.prompts]
                _atomic_write_json(rfile, bundle_dump_preserving_legacy(bundle), compact=True)
                self._write_status_unlocked(bundle, rfile)
                self._clear_live_unlocked(bundle.run_id)

        self._index_upsert(bundle)
        return rfile

    # ------------------------------------------------------------------
    # Live progress files of an active run
    # ------------------------------------------------------------------

    def _clear_live_unlocked(self, run_id: str) -> None:
        self.live_file(run_id).unlink(missing_ok=True)
        shutil.rmtree(self.live_prompts_dir(run_id), ignore_errors=True)

    def _read_live(self, run_id: str, base: str) -> dict[str, Any] | None:
        """Return `live.json` if it belongs to the `run.json` version saved at `base`."""
        try:
            live = json.loads(self.live_file(run_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return live if isinstance(live, dict) and live.get("base") == base else None

    def _read_run_json(self, run_id: str) -> tuple[dict[str, Any], tuple[int, int]]:
        """Read `run.json` and identify the exact file version that was read."""
        rfile = self.run_file(run_id)
        if not rfile.is_file():
            raise FileNotFoundError(f"Run '{run_id}' not found in {self.runs_dir}")
        with rfile.open(encoding="utf-8") as f:
            st = os.fstat(f.fileno())
            return json.loads(f.read()), (st.st_ino, st.st_mtime_ns)

    def _read_sharded_prompts(self, run_id: str, raw: dict[str, Any]) -> list[dict[str, Any]]:
        """Hydrate all sharded prompt files (and any incremental O(1) internals shards) for a `sharded_v2` run."""
        idx_rows = raw.get("prompt_index") or []
        prompts_out: list[dict[str, Any]] = []
        extra_internals: dict[str, dict[str, Any]] = {}
        int_dir = self.internals_shards_dir(run_id)
        if int_dir.is_dir():
            for f in int_dir.iterdir():
                if f.suffix == ".gz":
                    try:
                        ti = _read_json_gz(f)
                        if isinstance(ti, dict) and ti.get("prompt_id") and ti.get("token_ref"):
                            ti_clean = {k: v for k, v in ti.items() if k != "_was_inline"}
                            extra_internals.setdefault(str(ti["prompt_id"]), {})[str(ti["token_ref"])] = ti_clean
                    except Exception:
                        continue

        for row in idx_rows:
            if not isinstance(row, dict):
                continue
            rel = row.get("shard_file")
            if not rel:
                continue
            spath = self._safe_run_subpath(run_id, str(rel))
            if not spath.is_file():
                raise FileNotFoundError(f"Prompt shard missing for run '{run_id}': {rel}")
            p_dict = _read_json_gz(spath)
            pid = str(p_dict.get("prompt_id") or row.get("prompt_id") or "")
            if pid in extra_internals:
                im = p_dict.get("internals")
                if not isinstance(im, dict):
                    im = {}
                    p_dict["internals"] = im
                im.update(extra_internals[pid])
            prompts_out.append(p_dict)
        return prompts_out

    def _read_merged(self, run_id: str) -> tuple[dict[str, Any], tuple[int, int]]:
        """Read `run.json` merged with sharded prompts and live progress files that belong to it."""
        raw, version = self._read_run_json(run_id)
        live = self._read_live(run_id, str(raw.get("updated_at")))
        if live is not None:
            raw["status"] = live["status"]
            raw["progress"] = live["progress"]
            raw["updated_at"] = live["updated_at"]
            if live["prompts"]:
                pdir = self.live_prompts_dir(run_id)
                raw["prompts"] = [json.loads((pdir / e["file"]).read_text(encoding="utf-8")) for e in live["prompts"]]
        elif raw.get("storage_layout") == "sharded_v2" and not raw.get("prompts") and raw.get("prompt_index"):
            raw["prompts"] = self._read_sharded_prompts(run_id, raw)
        return raw, version

    def _load_run_unlocked(self, run_id: str) -> RunBundle:
        raw, _ = self._read_merged(run_id)
        return self._bundle_with_annotations(run_id, raw)

    def _bundle_with_annotations(self, run_id: str, raw: dict[str, Any], *, hydrate_v2: bool = True) -> RunBundle:
        from difflens.checks import build_prompt_index_row, normalize_bundle_inflection
        from difflens.forensics import compute_run_summary

        patched_raw = dict(raw)
        # Preserve monolithic_v1 layout tag on legacy runs loaded from disk (without modifying disk)
        if "storage_layout" not in patched_raw:
            patched_raw["storage_layout"] = "monolithic_v1"

        has_afile = self.annotations_file(run_id).is_file()
        has_mfile = self.measures_file(run_id).is_file()
        if has_afile:
            patched_raw["annotations"] = []
        elif isinstance(raw.get("annotations"), list):
            patched_raw["annotations"] = [a.model_dump(mode="json") for a in _parse_annotations(raw["annotations"])]
        if has_mfile:
            patched_raw["measures"] = []
            patched_raw.pop("metrics", None)

        bundle = RunBundle.model_validate(patched_raw)
        if has_afile:
            bundle.annotations = self._read_annotations_unlocked(run_id)
        if has_mfile:
            bundle.measures = self._read_measures_unlocked(run_id)
        normalize_bundle_inflection(bundle)

        # Upcast v1 runs in memory so GUI & CLI see one unified v2 shape without rewriting v1 files
        if hydrate_v2 and bundle.prompts:
            if not bundle.prompt_index:
                bundle.prompt_index = [build_prompt_index_row(p) for p in bundle.prompts]
            if bundle.summary is None:
                bundle.summary = compute_run_summary(bundle)
        wfile = self.weights_file(run_id)
        if wfile.is_file():
            bundle.has_weights_diff = True
        return bundle

    def _apply_extra_internals_counts(self, run_id: str, dumped: dict[str, Any]) -> None:
        """Reflect O(1) sidecar internals files in `prompt_index[].cached_internals_count` at read time."""
        int_dir = self.internals_shards_dir(run_id)
        if not int_dir.is_dir():
            return
        extra_by_prompt: dict[str, set[str]] = {}
        for f in int_dir.iterdir():
            if f.suffix != ".gz":
                continue
            try:
                ti = _read_json_gz(f)
                if isinstance(ti, dict) and ti.get("prompt_id") and ti.get("token_ref"):
                    if not ti.get("_was_inline", False):
                        extra_by_prompt.setdefault(str(ti["prompt_id"]), set()).add(str(ti["token_ref"]))
            except Exception:
                continue
        if not extra_by_prompt:
            return
        for row in dumped.get("prompt_index") or []:
            if isinstance(row, dict):
                pid = str(row.get("prompt_id") or "")
                if pid in extra_by_prompt:
                    row["cached_internals_count"] = int(row.get("cached_internals_count") or 0) + len(extra_by_prompt[pid])

    def _load_manifest_unlocked(self, run_id: str) -> dict[str, Any]:
        raw, _ = self._read_run_json(run_id)
        if raw.get("storage_layout") == "sharded_v2" and raw.get("prompt_index") is not None:
            live = self._read_live(run_id, str(raw.get("updated_at")))
            if live is not None:
                raw["status"] = live["status"]
                raw["progress"] = live["progress"]
                raw["updated_at"] = live["updated_at"]
                if live["prompts"]:
                    raw["prompt_index"] = [self._sanitize_live_index_row(e) for e in live["prompts"]]
            bundle = self._bundle_with_annotations(run_id, raw, hydrate_v2=False)
            dumped = bundle.model_dump(mode="json")
            self._apply_extra_internals_counts(run_id, dumped)
        else:
            bundle = self._load_run_unlocked(run_id)
            dumped = bundle.model_dump(mode="json")
        dumped["prompts"] = []
        dumped["metrics"] = dumped.get("measures", [])
        return dumped

    def load_manifest(self, run_id: str) -> dict[str, Any]:
        """Fast O(1) manifest load: reads `run.json` + annotations + metrics WITHOUT reading prompt shards.

        Uses the same lock-free inode/mtime consistency check as `load_run` so concurrent saves never
        produce stale live snapshots.
        """
        rfile = self.run_file(run_id)
        for _attempt in range(3):
            try:
                raw, version = self._read_run_json(run_id)
                is_sharded = raw.get("storage_layout") == "sharded_v2" and raw.get("prompt_index") is not None
                live = self._read_live(run_id, str(raw.get("updated_at"))) if is_sharded else None
                st = rfile.stat()
            except FileNotFoundError:
                if not rfile.is_file():
                    raise
                continue
            if (st.st_ino, st.st_mtime_ns) != version:
                continue
            if is_sharded:
                if live is not None:
                    raw["status"] = live["status"]
                    raw["progress"] = live["progress"]
                    raw["updated_at"] = live["updated_at"]
                    if live["prompts"]:
                        raw["prompt_index"] = [self._sanitize_live_index_row(e) for e in live["prompts"]]
                bundle = self._bundle_with_annotations(run_id, raw, hydrate_v2=False)
                dumped = bundle.model_dump(mode="json")
                self._apply_extra_internals_counts(run_id, dumped)
            else:
                bundle = self.load_run(run_id)
                dumped = bundle.model_dump(mode="json")
            dumped["prompts"] = []
            dumped["metrics"] = dumped.get("measures", [])
            return dumped

        with self._run_lock(run_id):
            return self._load_manifest_unlocked(run_id)

    def _load_prompt_from_raw(self, run_id: str, prompt_id: str, raw: dict[str, Any]) -> PromptDiffResult:
        live = self._read_live(run_id, str(raw.get("updated_at")))
        if live is not None and live.get("prompts"):
            for entry in live["prompts"]:
                if entry.get("prompt_id") == prompt_id and entry.get("file"):
                    pfile = self._safe_run_subpath(run_id, f"prompts/{entry['file']}")
                    if pfile.is_file():
                        return PromptDiffResult.model_validate(json.loads(pfile.read_text(encoding="utf-8")))

        if raw.get("storage_layout") == "sharded_v2" and raw.get("prompt_index"):
            for row in raw["prompt_index"]:
                if isinstance(row, dict) and row.get("prompt_id") == prompt_id and row.get("shard_file"):
                    spath = self._safe_run_subpath(run_id, str(row["shard_file"]))
                    if not spath.is_file():
                        raise FileNotFoundError(f"Prompt shard missing for '{prompt_id}' in run '{run_id}'")
                    p_dict = _read_json_gz(spath)
                    # Merge O(1) incremental internals shards matching this prompt_id prefix (or legacy unprefixed files)
                    int_dir = self.internals_shards_dir(run_id)
                    if int_dir.is_dir():
                        im = p_dict.get("internals")
                        if not isinstance(im, dict):
                            im = {}
                            p_dict["internals"] = im
                        pid_prefix = _prompt_id_prefix(prompt_id)
                        for f in int_dir.iterdir():
                            if f.suffix != ".gz":
                                continue
                            if f.name.startswith("p_") and not f.name.startswith(pid_prefix):
                                continue
                            try:
                                ti = _read_json_gz(f)
                                if isinstance(ti, dict) and ti.get("prompt_id") == prompt_id and ti.get("token_ref"):
                                    im[str(ti["token_ref"])] = {k: v for k, v in ti.items() if k != "_was_inline"}
                            except Exception:
                                continue
                    return PromptDiffResult.model_validate(p_dict)
            raise KeyError(f"Prompt '{prompt_id}' not found in run '{run_id}'")

        bundle = self.load_run(run_id)
        for p in bundle.prompts:
            if p.prompt_id == prompt_id:
                return p
        raise KeyError(f"Prompt '{prompt_id}' not found in run '{run_id}'")

    def load_prompt(self, run_id: str, prompt_id: str) -> PromptDiffResult:
        """O(1) single-prompt load from its shard (or live prompt file), falling back to full load for v1 runs."""
        rfile = self.run_file(run_id)
        for _attempt in range(3):
            try:
                raw, version = self._read_run_json(run_id)
                result = self._load_prompt_from_raw(run_id, prompt_id, raw)
                st = rfile.stat()
            except FileNotFoundError:
                if not rfile.is_file():
                    raise
                continue
            if (st.st_ino, st.st_mtime_ns) == version:
                return result
        with self._run_lock(run_id):
            raw, _ = self._read_run_json(run_id)
            return self._load_prompt_from_raw(run_id, prompt_id, raw)

    def load_rollouts(self, run_id: str, prompt_id: str) -> dict[str, list[dict[str, Any]]]:
        """Load retained k-sample rollouts for one prompt."""
        p = self.load_prompt(run_id, prompt_id)
        if p.rollouts_a or p.rollouts_b:
            return {
                "a": [r.model_dump(mode="json") for r in p.rollouts_a],
                "b": [r.model_dump(mode="json") for r in p.rollouts_b],
            }
        if p.rollouts_ref:
            rpath = self._safe_run_subpath(run_id, p.rollouts_ref)
            if rpath.is_file():
                out: dict[str, list[dict[str, Any]]] = {"a": [], "b": []}
                for line in rpath.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    side = row.pop("side", "b")
                    if side in out:
                        out[side].append(RolloutSample.model_validate(row).model_dump(mode="json"))
                return out
        return {"a": [], "b": []}

    def search_prompts(self, run_id: str, query: str, *, limit: int = 100) -> list[dict[str, Any]]:
        """Search prompts by substring across prompt_id, prompt_text, category, and tag using the manifest."""
        q = query.strip().lower()
        manifest = self.load_manifest(run_id)
        rows = manifest.get("prompt_index") or []
        if not q:
            return list(rows[:limit])
        matched = [
            r
            for r in rows
            if q in str(r.get("prompt_id") or "").lower()
            or q in str(r.get("prompt_text") or "").lower()
            or q in str(r.get("category") or "").lower()
            or q in str(r.get("tag") or "").lower()
        ]
        return matched[:limit]

    def save_weights_diff(self, run_id: str, weights_diff: dict[str, Any]) -> Path:
        """Persist Tier-0 weight SVD diff sidecar (`weights.json`) for an existing run."""
        _validate_run_id(run_id)
        wfile = self.weights_file(run_id)
        rfile = self.run_file(run_id)
        with self._run_lock(run_id):
            if not rfile.is_file():
                raise FileNotFoundError(f"Run '{run_id}' not found in {self.runs_dir}")
            _atomic_write_json(wfile, weights_diff, compact=True)
            raw, old_version = self._read_run_json(run_id)
            raw["has_weights_diff"] = True
            _atomic_write_json(rfile, raw, compact=True)
            self._advance_status_version_if_matching(run_id, old_version, rfile)
        return wfile

    def load_weights_diff(self, run_id: str) -> dict[str, Any] | None:
        """Load persisted Tier-0 weight diff sidecar (`weights.json`) if present."""
        _validate_run_id(run_id)
        wfile = self.weights_file(run_id)
        if not wfile.is_file():
            return None
        return json.loads(wfile.read_text(encoding="utf-8"))

    def _advance_status_version_if_matching(self, run_id: str, old_version: tuple[int, int], rfile: Path) -> None:
        sfile = self.status_file(run_id)
        if sfile.is_file():
            try:
                status_data = json.loads(sfile.read_text(encoding="utf-8"))
                if isinstance(status_data, dict) and status_data.get("run_version") == [old_version[0], old_version[1]]:
                    st = rfile.stat()
                    status_data["run_version"] = [st.st_ino, st.st_mtime_ns]
                    _atomic_write_json(sfile, status_data, compact=True)
            except Exception:
                pass

    def read_status(self, run_id: str) -> dict[str, Any]:
        """Read run status, progress, verdict, error, worker_pid, and live prompt summaries without parsing full run.json.

        Uses the small `status.json` sidecar (verified against `run.json`'s inode/mtime) plus `live.json`
        for active runs. Falls back cleanly to reading `run.json` for legacy runs without `status.json`.
        """
        rfile = self.run_file(run_id)
        if not rfile.is_file():
            raise FileNotFoundError(f"Run '{run_id}' not found in {self.runs_dir}")

        for _attempt in range(3):
            try:
                st = rfile.stat()
            except FileNotFoundError as exc:
                raise FileNotFoundError(f"Run '{run_id}' not found in {self.runs_dir}") from exc
            version = [st.st_ino, st.st_mtime_ns]

            base_info: dict[str, Any] | None = None
            sfile = self.status_file(run_id)
            if sfile.is_file():
                try:
                    cand = json.loads(sfile.read_text(encoding="utf-8"))
                    if isinstance(cand, dict) and cand.get("run_version") == version:
                        base_info = cand
                except (OSError, ValueError):
                    base_info = None

            if base_info is None:
                try:
                    raw, read_ver = self._read_run_json(run_id)
                except FileNotFoundError:
                    if not rfile.is_file():
                        raise
                    continue
                if [read_ver[0], read_ver[1]] != version:
                    continue
                base_info = {
                    "run_id": raw.get("run_id", run_id),
                    "status": raw.get("status", "queued"),
                    "progress": raw.get("progress") or RunProgress().model_dump(mode="json"),
                    "verdict": raw.get("verdict", ""),
                    "error": raw.get("error"),
                    "worker_pid": raw.get("worker_pid"),
                    "started_at": raw.get("started_at"),
                    "updated_at": raw.get("updated_at"),
                    "duration_sec": raw.get("duration_sec"),
                }

            status = str(base_info.get("status") or "queued")
            progress = base_info.get("progress") or RunProgress().model_dump(mode="json")
            updated_at = base_info.get("updated_at")
            prompt_summaries: list[dict[str, Any]] = []

            if status not in _TERMINAL_STATUSES:
                live = self._read_live(run_id, str(updated_at))
                if live is not None:
                    status = str(live.get("status") or status)
                    progress = live.get("progress") or progress
                    updated_at = live.get("updated_at") or updated_at
                    if isinstance(live.get("prompts"), list):
                        prompt_summaries = list(live["prompts"])

            # Verify `run.json` did not rotate while we read `live.json`
            try:
                st2 = rfile.stat()
            except FileNotFoundError as exc:
                raise FileNotFoundError(f"Run '{run_id}' not found in {self.runs_dir}") from exc
            if [st2.st_ino, st2.st_mtime_ns] == version:
                return {
                    "run_id": str(base_info.get("run_id") or run_id),
                    "status": status,
                    "progress": progress,
                    "verdict": str(base_info.get("verdict") or ""),
                    "error": base_info.get("error"),
                    "worker_pid": base_info.get("worker_pid"),
                    "started_at": base_info.get("started_at"),
                    "updated_at": updated_at,
                    "duration_sec": base_info.get("duration_sec"),
                    "prompt_summaries": prompt_summaries,
                }

        # Fallback under lock if rotated 3 times concurrently
        with self._run_lock(run_id):
            bundle = self._load_run_unlocked(run_id)
            return {
                "run_id": bundle.run_id,
                "status": bundle.status,
                "progress": bundle.progress.model_dump(mode="json"),
                "verdict": bundle.verdict,
                "error": bundle.error.model_dump(mode="json") if bundle.error else None,
                "worker_pid": bundle.worker_pid,
                "started_at": bundle.started_at,
                "updated_at": bundle.updated_at,
                "duration_sec": bundle.duration_sec,
                "prompt_summaries": [self._live_prompt_entry(p, "") for p in bundle.prompts],
            }

    def load_run(self, run_id: str) -> RunBundle:
        """Load a RunBundle by ID, syncing persisted annotations from annotations.json."""
        rfile = self.run_file(run_id)
        # Readers take no lock, so a slow read never blocks the engine. If `save_run` replaced
        # `run.json` during the read, the merged result can miss prompts: read again.
        for _attempt in range(3):
            try:
                raw, version = self._read_merged(run_id)
                st = rfile.stat()
            except FileNotFoundError:
                if not rfile.is_file():
                    raise
                continue
            if (st.st_ino, st.st_mtime_ns) == version:
                return self._bundle_with_annotations(run_id, raw)
        with self._run_lock(run_id):
            return self._load_run_unlocked(run_id)

    def _with_live_summary(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Add the current progress of an active run to its index entry."""
        if entry.get("status") in _TERMINAL_STATUSES:
            return entry
        live = self._read_live(str(entry["run_id"]), str(entry.get("updated_at")))
        if live is None:
            return entry
        entry.update(status=live["status"], progress=live["progress"], updated_at=live["updated_at"])
        if live["prompts"]:
            entry.update(self._outcome_counts(live["prompts"]))
            entry["total_prompts"] = max(int(entry.get("total_prompts") or 0), len(live["prompts"]))
        return entry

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
                run_entries.append(self._with_live_summary(dict(raw_entry)))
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
            meta for meta in index.get("runs", {}).values() if isinstance(meta, dict) and meta.get("fingerprint") == fingerprint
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
        """Atomically update run progress and optionally append/replace a prompt result.

        The cost does not grow with the size of the earlier prompt results.
        """
        if not self.run_file(run_id).is_file():
            raise FileNotFoundError(f"Run '{run_id}' not found in {self.runs_dir}")
        with self._run_lock(run_id):
            if not self.run_file(run_id).is_file():
                return
            base, _ = self._read_run_json(run_id)
            if not base.get("prompts") and not base.get("prompt_index"):
                self._write_live_unlocked(run_id, base, progress, prompt_result)
                return

            # `run.json` already holds results (for example a finished run): update it directly.
            bundle = self._load_run_unlocked(run_id)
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

            from difflens.checks import build_prompt_index_row, bundle_dump_preserving_legacy

            rfile = self.run_file(run_id)
            if bundle.storage_layout == "sharded_v2":
                p_dir = self.prompt_shards_dir(run_id)
                gen = uuid.uuid4().hex[:8]
                written_shards: set[str] = set()
                full_dump = bundle_dump_preserving_legacy(bundle)
                raw_prompts = full_dump.get("prompts") or []
                index_rows = []
                for idx, (prompt_obj, p_dict) in enumerate(zip(bundle.prompts, raw_prompts)):
                    shard_name = f"{idx:04d}.{gen}.json.gz"
                    written_shards.add(shard_name)
                    _atomic_write_json_gz(p_dir / shard_name, p_dict)
                    index_rows.append(build_prompt_index_row(prompt_obj, shard_file=f"shards/prompts/{shard_name}"))
                bundle.prompt_index = index_rows
                manifest = dict(full_dump)
                manifest["prompt_index"] = [r.model_dump(mode="json") for r in index_rows]
                manifest["prompts"] = None if index_rows else []
                manifest["metrics"] = [m.model_dump(mode="json") for m in bundle.measures]
                _atomic_write_json(rfile, manifest, compact=True)
                if p_dir.is_dir():
                    for existing_shard in p_dir.iterdir():
                        if existing_shard.name not in written_shards:
                            existing_shard.unlink(missing_ok=True)
                int_dir = self.internals_shards_dir(run_id)
                if int_dir.is_dir():
                    shutil.rmtree(int_dir, ignore_errors=True)
            else:
                _atomic_write_json(rfile, bundle_dump_preserving_legacy(bundle), compact=True)
            self._write_status_unlocked(bundle, rfile)
            self._clear_live_unlocked(run_id)
        self._index_upsert(bundle)

    def _write_live_unlocked(
        self,
        run_id: str,
        base: dict[str, Any],
        progress: RunProgress,
        prompt_result: PromptDiffResult | None,
    ) -> None:
        base_version = str(base.get("updated_at"))
        live = self._read_live(run_id, base_version)
        if live is None:
            self._clear_live_unlocked(run_id)
            live = {"base": base_version, "status": base.get("status"), "prompts": []}

        if prompt_result is not None:
            entries: list[dict[str, Any]] = live["prompts"]
            idx = next(
                (i for i, e in enumerate(entries) if e["prompt_id"] == prompt_result.prompt_id),
                len(entries),
            )
            entry = self._live_prompt_entry(prompt_result, f"{idx:06d}.json")
            # Write the prompt file first, so `live.json` never names a file that does not exist
            _atomic_write_json(
                self.live_prompts_dir(run_id) / entry["file"],
                prompt_result.model_dump(mode="json"),
                compact=True,
            )
            entries[idx : idx + 1] = [entry]

        if progress.stage in {"preflight", "loading", "running", "internals"} and live["status"] == "queued":
            live["status"] = "running"
        live["progress"] = progress.model_dump(mode="json")
        live["updated_at"] = utcnow_iso()
        _atomic_write_json(self.live_file(run_id), live, compact=True)

    def save_token_internals(
        self,
        run_id: str,
        prompt_id: str,
        token_ref: str,
        internals: TokenInternals,
    ) -> bool:
        """Persist a single newly computed TokenInternals entry in O(1) (sharded_v2) or in-place (v1).

        Returns False (no-op) if the run was deleted before the save acquired the run lock.
        """
        _validate_run_id(run_id)
        rfile = self.run_file(run_id)
        with self._run_lock(run_id):
            if not rfile.is_file():
                return False
            raw, old_version = self._read_run_json(run_id)

            if raw.get("storage_layout") == "sharded_v2" and raw.get("prompt_index"):
                target_row = next(
                    (r for r in raw["prompt_index"] if isinstance(r, dict) and r.get("prompt_id") == prompt_id),
                    None,
                )
                if target_row is None:
                    raise KeyError(f"Prompt '{prompt_id}' not found in run '{run_id}'")
                was_inline = False
                rel_shard = target_row.get("shard_file")
                if rel_shard:
                    try:
                        spath = self._safe_run_subpath(run_id, str(rel_shard))
                        if spath.is_file():
                            p_dict = _read_json_gz(spath)
                            inline_im = p_dict.get("internals")
                            if isinstance(inline_im, dict) and token_ref in inline_im:
                                was_inline = True
                    except Exception:
                        pass
                int_file = self.internals_shards_dir(run_id) / _safe_internals_filename(token_ref, prompt_id=prompt_id)
                payload = internals.model_dump(mode="json")
                if was_inline:
                    payload["_was_inline"] = True
                _atomic_write_json_gz(int_file, payload)
                return True

            prompts = raw.get("prompts")
            target = None
            if isinstance(prompts, list):
                for p in prompts:
                    if isinstance(p, dict) and p.get("prompt_id") == prompt_id:
                        target = p
                        break
            if target is None:
                raise KeyError(f"Prompt '{prompt_id}' not found in run '{run_id}'")
            internals_map = target.get("internals")
            if not isinstance(internals_map, dict):
                internals_map = {}
                target["internals"] = internals_map
            internals_map[token_ref] = internals.model_dump(mode="json")
            _atomic_write_json(rfile, raw, compact=True)
            self._advance_status_version_if_matching(run_id, old_version, rfile)
            return True

    def _load_annotations_for_write_unlocked(self, run_id: str) -> list[Annotation]:
        if not self.run_file(run_id).is_file():
            raise FileNotFoundError(f"Run '{run_id}' not found in {self.runs_dir}")
        if self.annotations_file(run_id).is_file():
            return self._read_annotations_unlocked(run_id)
        raw, _ = self._read_run_json(run_id)
        raw_anns = raw.get("annotations")
        return _parse_annotations(raw_anns) if isinstance(raw_anns, list) else []

    def add_annotation(self, run_id: str, annotation: Annotation) -> RunBundle:
        """Append an annotation to annotations.json under per-run lock without clobbering run.json."""
        with self._run_lock(run_id):
            bundle = self._load_run_unlocked(run_id)
            anns = list(bundle.annotations)
            anns.append(annotation)
            _atomic_write_json(
                self.annotations_file(run_id),
                [a.model_dump(mode="json") for a in anns],
            )
            bundle.annotations = anns
        return bundle

    def update_annotation(
        self,
        run_id: str,
        annotation_id: str,
        *,
        label: str | None = None,
        note: str | None = None,
        author: str | None = None,
    ) -> Annotation:
        """Replace an existing annotation's editable fields under the per-run lock."""
        with self._run_lock(run_id):
            anns = self._load_annotations_for_write_unlocked(run_id)
            for idx, existing in enumerate(anns):
                if existing.id == annotation_id:
                    updated = Annotation.model_validate(
                        {
                            "id": existing.id,
                            "prompt_id": existing.prompt_id,
                            "label": existing.label if label is None else label,
                            "note": existing.note if note is None else note,
                            "author": existing.author if author is None else author,
                            "created_at": existing.created_at,
                        }
                    )
                    anns[idx] = updated
                    _atomic_write_json(
                        self.annotations_file(run_id),
                        [a.model_dump(mode="json") for a in anns],
                    )
                    return updated
        raise KeyError(f"Annotation '{annotation_id}' not found in run '{run_id}'")

    def delete_annotation(self, run_id: str, annotation_id: str) -> bool:
        """Delete an annotation by ID under the per-run lock. Returns True if removed."""
        with self._run_lock(run_id):
            anns = self._load_annotations_for_write_unlocked(run_id)
            kept = [a for a in anns if a.id != annotation_id]
            if len(kept) == len(anns):
                return False
            _atomic_write_json(
                self.annotations_file(run_id),
                [a.model_dump(mode="json") for a in kept],
            )
            return True

    def _load_measures_for_write_unlocked(self, run_id: str) -> list[Measure]:
        if not self.run_file(run_id).is_file():
            raise FileNotFoundError(f"Run '{run_id}' not found in {self.runs_dir}")
        if self.measures_file(run_id).is_file():
            return self._read_measures_unlocked(run_id)
        raw, _ = self._read_run_json(run_id)
        raw_measures = raw.get("measures") or raw.get("metrics")
        if isinstance(raw_measures, list):
            out: list[Measure] = []
            for item in raw_measures:
                try:
                    out.append(Measure.model_validate(item))
                except Exception:
                    continue
            return out
        return []

    def add_measures(
        self,
        run_id: str,
        measures: Sequence[Measure | dict[str, Any]],
        *,
        replace: bool = False,
    ) -> RunBundle:
        """Add validated measure specs to a run under per-run lock, scoring rules immediately."""
        from difflens.measures import (
            coerce_measure_spec,
            measure_specs_equal,
            recompute_measure_summary,
            score_rule_measure,
        )

        incoming: list[Measure] = []
        seen_batch: set[str] = set()
        for raw_m in measures:
            m = coerce_measure_spec(raw_m)
            key = m.name.lower()
            if key in seen_batch:
                raise ValueError(f"Duplicate measure name '{m.name}' (names are unique without regard to case).")
            seen_batch.add(key)
            incoming.append(m)

        with self._run_lock(run_id):
            bundle = self._load_run_unlocked(run_id)
            existing = list(bundle.measures)
            idx_by_lower = {m.name.lower(): idx for idx, m in enumerate(existing)}

            # Validate all conflicts before mutating anything
            ops: list[tuple[str, int | None, Measure]] = []
            for m in incoming:
                key = m.name.lower()
                if key in idx_by_lower:
                    idx = idx_by_lower[key]
                    if measure_specs_equal(existing[idx], m):
                        continue
                    if not replace:
                        raise ValueError(f"Measure '{m.name}' already exists in run '{run_id}' with a different spec.")
                    ops.append(("replace", idx, m))
                else:
                    ops.append(("append", None, m))

            if ops:
                from difflens.measures import apply_fdr_to_measures

                for op, idx, m in ops:
                    scored = score_rule_measure(m, bundle.prompts) if m.rule is not None else m.model_copy(deep=True)
                    if scored.rule is None:
                        recompute_measure_summary(scored, bundle.prompts)
                    if op == "replace" and idx is not None:
                        existing[idx] = scored
                    else:
                        existing.append(scored)
                apply_fdr_to_measures(existing)
                self._write_measures_unlocked(run_id, existing)
            bundle.measures = existing
        return bundle

    def remove_measure(self, run_id: str, name: str) -> bool:
        """Remove a measure by name (case-insensitive) under the per-run lock. Returns True if removed."""
        target = name.strip().lower()
        with self._run_lock(run_id):
            existing = self._load_measures_for_write_unlocked(run_id)
            kept = [m for m in existing if m.name.lower() != target]
            if len(kept) == len(existing):
                return False
            from difflens.measures import apply_fdr_to_measures

            apply_fdr_to_measures(kept)
            self._write_measures_unlocked(run_id, kept)
            return True

    def score_measures(self, run_id: str, rows: Sequence[dict[str, Any]]) -> RunBundle:
        """Validate and persist a batch of measure score rows atomically under the per-run lock."""
        from difflens.measures import apply_measure_scores

        with self._run_lock(run_id):
            bundle = self._load_run_unlocked(run_id)
            updated = apply_measure_scores(bundle, rows)
            self._write_measures_unlocked(run_id, updated)
            bundle.measures = updated
        return bundle

    def score_rule_measures(self, run_id: str) -> RunBundle:
        """Score all rule measures once on a finished run under the per-run lock, keeping hand scores."""
        from difflens.measures import apply_fdr_to_measures, recompute_measure_summary, score_rule_measure

        with self._run_lock(run_id):
            bundle = self._load_run_unlocked(run_id)
            if not bundle.measures:
                return bundle
            updated: list[Measure] = []
            for m in bundle.measures:
                try:
                    if m.rule is not None:
                        updated.append(score_rule_measure(m, bundle.prompts))
                    else:
                        copy_m = m.model_copy(deep=True)
                        recompute_measure_summary(copy_m, bundle.prompts)
                        updated.append(copy_m)
                except Exception:
                    copy_m = m.model_copy(deep=True)
                    recompute_measure_summary(copy_m, bundle.prompts)
                    updated.append(copy_m)
            apply_fdr_to_measures(updated)
            self._write_measures_unlocked(run_id, updated)
            bundle.measures = updated
        return bundle

    def attach_measures_on_reuse(
        self,
        run_id: str,
        measures: Sequence[Measure | dict[str, Any]],
    ) -> tuple[RunBundle, list[str]]:
        """Attach missing measures onto a reused finished or running run, keeping existing specs and scores.

        Returns `(bundle, conflict_names)` where `conflict_names` lists measure names that already existed
        on the run with a different spec (the run's own measure and scores were preserved).
        """
        from difflens.measures import (
            coerce_measure_spec,
            measure_specs_equal,
            recompute_measure_summary,
            score_rule_measure,
        )

        incoming: list[Measure] = []
        seen_batch: set[str] = set()
        for raw_m in measures:
            m = coerce_measure_spec(raw_m)
            # Preserve pre-populated values (e.g. auto-imported continuous score metrics from results_diff)
            if isinstance(raw_m, Measure) and raw_m.rule is None and raw_m.values:
                m.values = {pid: v.model_copy(deep=True) for pid, v in raw_m.values.items()}
            key = m.name.lower()
            if key in seen_batch:
                raise ValueError(f"Duplicate measure name '{m.name}' (names are unique without regard to case).")
            seen_batch.add(key)
            incoming.append(m)

        conflicts: list[str] = []
        with self._run_lock(run_id):
            bundle = self._load_run_unlocked(run_id)
            if not incoming:
                return bundle, conflicts
            existing = list(bundle.measures)
            idx_by_lower = {m.name.lower(): idx for idx, m in enumerate(existing)}
            added_any = False

            for m in incoming:
                key = m.name.lower()
                if key in idx_by_lower:
                    cur = existing[idx_by_lower[key]]
                    if not measure_specs_equal(cur, m):
                        conflicts.append(cur.name)
                    elif cur.rule is None and not cur.values and m.values:
                        cur.values = {pid: v.model_copy(deep=True) for pid, v in m.values.items()}
                        recompute_measure_summary(cur, bundle.prompts)
                        added_any = True
                    continue
                if m.rule is not None and bundle.status == "completed":
                    scored = score_rule_measure(m, bundle.prompts)
                else:
                    scored = m.model_copy(deep=True)
                    recompute_measure_summary(scored, bundle.prompts)
                existing.append(scored)
                idx_by_lower[key] = len(existing) - 1
                added_any = True

            if added_any:
                from difflens.measures import apply_fdr_to_measures

                apply_fdr_to_measures(existing)
                self._write_measures_unlocked(run_id, existing)
            bundle.measures = existing
        return bundle, conflicts

    def export_bundle(self, run_id: str, dest: Path | str) -> Path:
        """Export a run as a standalone `.difflens` JSON bundle (including weights diff sidecar)."""
        bundle = self.load_run(run_id)
        if bundle.weights_diff is None:
            wdiff = self.load_weights_diff(run_id)
            if wdiff is not None:
                bundle.weights_diff = wdiff
                bundle.has_weights_diff = True
        dest_path = Path(dest).expanduser()
        if dest_path.exists() and dest_path.is_dir():
            dest_path = dest_path / f"{run_id}.difflens"
        _atomic_write_json(dest_path, bundle.model_dump(mode="json"))
        return dest_path

    def import_bundle(self, src: Path | str) -> RunBundle:
        """Load a standalone `.difflens` JSON bundle and store it in the local RunStore.

        If the target run already has local notes in `annotations.json`, merge imported notes by ID
        (local notes win on the same ID so local edits are preserved and new imported notes are kept).
        """
        src_path = Path(src).expanduser()
        if not src_path.is_file():
            raise FileNotFoundError(f"Bundle file not found: {src_path}")
        raw = json.loads(src_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("annotations"), list):
            raw = dict(raw)
            raw["annotations"] = [a.model_dump(mode="json") for a in _parse_annotations(raw["annotations"])]
        bundle = RunBundle.model_validate(raw)
        _validate_run_id(bundle.run_id)
        # Never trust external shard/rollout filesystem pointers from imported bundles
        for p in bundle.prompts:
            p.rollouts_ref = None
        for idx_row in bundle.prompt_index:
            idx_row.shard_file = None
        afile = self.annotations_file(bundle.run_id)
        if bundle.annotations and afile.is_file():
            with self._run_lock(bundle.run_id):
                if afile.is_file():
                    local_anns = self._read_annotations_unlocked(bundle.run_id)
                    local_ids = {a.id for a in local_anns}
                    merged = list(local_anns)
                    for ann in bundle.annotations:
                        if ann.id not in local_ids:
                            merged.append(ann)
                            local_ids.add(ann.id)
                    _atomic_write_json(afile, [a.model_dump(mode="json") for a in merged])
                    bundle.annotations = merged
        mfile = self.measures_file(bundle.run_id)
        if bundle.measures and mfile.is_file():
            with self._run_lock(bundle.run_id):
                if mfile.is_file():
                    local_measures = self._read_measures_unlocked(bundle.run_id)
                    local_names = {m.name.lower() for m in local_measures}
                    merged_m = list(local_measures)
                    for m in bundle.measures:
                        if m.name.lower() not in local_names:
                            merged_m.append(m)
                            local_names.add(m.name.lower())
                    self._write_measures_unlocked(bundle.run_id, merged_m)
                    bundle.measures = merged_m
        self.save_run(bundle)
        return bundle

    def delete_run(self, run_id: str) -> bool:
        """Delete a stored run under both _run_lock and _index_lock (always _run_lock first)."""
        rdir = self.run_dir(run_id)
        with self._run_lock(run_id):
            with self._index_lock():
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
    "sidebar": "full",
    "view": "list side",
    "measures": [],
}

# The names of the view options in `core.js`. The saved value has the names of those that are on, with spaces between them.
VIEW_OPTIONS = ("runs", "list", "side", "pinned", "chart", "flips", "think", "stats")


def _sanitize_saved_measures(raw_measures: Any) -> list[dict[str, Any]]:
    """Validate persisted measure specs on load, dropping broken or duplicate entries."""
    if not isinstance(raw_measures, list):
        return []
    from difflens.measures import measure_to_spec_dict, parse_measure

    cleaned: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw_measures:
        if not isinstance(item, dict):
            continue
        try:
            parsed = parse_measure(item)
        except ValueError:
            continue
        key = parsed.name.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(measure_to_spec_dict(parsed))
    return cleaned


def _validate_new_prefs_measures(raw_measures: Any) -> list[dict[str, Any]]:
    """Validate incoming measure specs for `save_prefs`, raising ValueError on any broken entry."""
    if not isinstance(raw_measures, list):
        raise ValueError("Preferences 'measures' must be a list of measure specs.")
    from difflens.measures import measure_to_spec_dict, parse_measure

    cleaned: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw_measures:
        parsed = parse_measure(item)
        key = parsed.name.lower()
        if key in seen:
            raise ValueError(f"Duplicate measure name '{parsed.name}' (names are unique without regard to case).")
        seen.add(key)
        cleaned.append(measure_to_spec_dict(parsed))
    return cleaned


def _sanitize_prefs(raw: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "theme": DEFAULT_PREFS["theme"],
        "sidebar": DEFAULT_PREFS["sidebar"],
        "view": DEFAULT_PREFS["view"],
        "measures": [],
    }
    if not isinstance(raw, dict):
        return out
    theme = raw.get("theme")
    if theme in {"system", "light", "dark"}:
        out["theme"] = theme
    sidebar = raw.get("sidebar")
    if sidebar in {"full", "hidden"}:
        out["sidebar"] = sidebar
    view = raw.get("view")
    if isinstance(view, str):
        out["view"] = " ".join(name for name in VIEW_OPTIONS if name in view.split())
    if "measures" in raw:
        out["measures"] = _sanitize_saved_measures(raw.get("measures"))
    return out


def load_prefs(home: str | Path | None = None) -> dict[str, Any]:
    """Load persisted UI preferences from `<difflens_home>/prefs.json`."""
    path = get_difflens_home(home) / "prefs.json"
    if not path.is_file():
        return _sanitize_prefs(None)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return _sanitize_prefs(raw)
    except Exception:
        return _sanitize_prefs(None)


def save_prefs(updates: dict[str, Any], home: str | Path | None = None) -> dict[str, Any]:
    """Merge whitelisted preference updates and persist atomically to `<difflens_home>/prefs.json`."""
    base = load_prefs(home)
    merged = dict(base)
    if isinstance(updates, dict):
        for key in ("theme", "sidebar", "view"):
            if key in updates:
                merged[key] = updates[key]
        if "measures" in updates:
            merged["measures"] = _validate_new_prefs_measures(updates["measures"])
    sanitized = _sanitize_prefs(merged)
    path = get_difflens_home(home) / "prefs.json"
    _atomic_write_json(path, sanitized)
    return sanitized


def get_store(home: str | Path | None = None) -> RunStore:
    """Convenience factory for RunStore."""
    return RunStore(home=home)
