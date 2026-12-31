"""What the GUI knows about models before a check: recent runs, the Hugging Face cache, and folders on this machine.

This module only lists folders and reads small JSON files. It never imports torch and never uses the network.
"""

from __future__ import annotations

import errno
import json
import os
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Any

from difflens.specs import parse_model_ref

MAX_RUNS = 100
MAX_CACHE_REPOS = 500
MAX_PARENTS = 12  # folders of recent runs that are searched for more checkpoints
MAX_CHILDREN = 500  # subfolders looked at in one of them
MAX_JSON_BYTES = 16 * 1024 * 1024  # the index of a large mixture of experts has a few MB

# The weight files that transformers and peft load, in the order they prefer them.
_WEIGHT_NAMES = (
    re.compile(r"^(?:model|adapter_model)(?:-\d+-of-(\d+))?\.safetensors$"),
    re.compile(r"^(?:pytorch_model|adapter_model)(?:-\d+-of-(\d+))?\.bin$"),
)
_WEIGHT_INDEXES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
# Weights under another name, such as an unmerged FSDP or DeepSpeed checkpoint. The setup check knows more about these.
_OTHER_WEIGHTS = re.compile(r"\.(?:safetensors|pt|pth|ckpt|distcp|gguf)$|^(?:global_step\d+|pytorch_model_fsdp_\d+)$")
_NOT_WEIGHTS = re.compile(r"^(?:optimizer|scheduler|scaler|rng_state.*|training_args)\.")

_NO_FACTS: dict[str, Any] = {
    "state": "unknown",
    "model_type": None,
    "is_lora": False,
    "is_lm": False,
    "base": None,
    "rank": None,
    "size_bytes": None,
    "saved_at": None,
}


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        if path.stat().st_size > MAX_JSON_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _inspect_weights(folder: Path) -> dict[str, Any]:
    """Return `state`, `size_bytes` and `saved_at` from the names and sizes of the weight files."""
    names: set[str] = set()
    files: dict[str, os.stat_result] = {}
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                names.add(entry.name)
                try:
                    files[entry.name] = entry.stat()
                except OSError:
                    continue  # a link in the Hugging Face cache whose file is not there
    except OSError:
        return {"state": "unknown", "size_bytes": None, "saved_at": None}

    expected: set[str] = set()
    for index_name in _WEIGHT_INDEXES:
        if index_name in files:
            weight_map = (_read_json(folder / index_name) or {}).get("weight_map")
            if not isinstance(weight_map, dict):
                return {"state": "unknown", "size_bytes": None, "saved_at": None}
            expected = {str(name) for name in weight_map.values()}
            break
    is_complete = True
    if not expected:
        for pattern in _WEIGHT_NAMES:
            matches = {name: m for name in names if (m := pattern.match(name))}
            if matches:
                expected = set(matches)
                totals = {int(m.group(1)) for m in matches.values() if m.group(1)}
                is_complete = not totals or max(totals) == sum(1 for m in matches.values() if m.group(1))
                break
    if not expected:
        has_other = any(_OTHER_WEIGHTS.search(name) and not _NOT_WEIGHTS.match(name) for name in names)
        return {"state": "unknown" if has_other else "no_weights", "size_bytes": None, "saved_at": None}

    present = [files[name] for name in expected if name in files]
    saved_at = max((st.st_mtime for st in present), default=None)
    return {
        "state": "ready" if is_complete and len(present) == len(expected) else "partial",
        "size_bytes": sum(st.st_size for st in present),
        "saved_at": datetime.fromtimestamp(saved_at, UTC).isoformat() if saved_at is not None else None,
    }


_UNSET: Any = object()


def _inspect_folder(folder: Path, *, config: Any = _UNSET) -> dict[str, Any]:
    """Facts about one folder. `state` is "ready", "partial", "no_weights", "bad_config", "not_a_model", "file", "missing" or "unknown"."""
    facts = dict(_NO_FACTS)
    try:
        if not folder.exists():
            return {**facts, "state": "missing"}
        if not folder.is_dir():
            return {**facts, "state": "file"}
        is_lora = (folder / "adapter_config.json").is_file()
        if not is_lora and not (folder / "config.json").is_file():
            # An unmerged training checkpoint has no config. The setup check says what to do with it.
            has_weights = _inspect_weights(folder)["state"] in {"ready", "partial", "unknown"}
            return {**facts, "state": "unknown" if has_weights else "not_a_model"}
    except OSError as exc:
        if exc.errno in {errno.ENAMETOOLONG, errno.ELOOP}:
            return {**facts, "state": "missing"}
        return facts
    except ValueError:
        return {**facts, "state": "missing"}
    if config is _UNSET:
        config = _read_json(folder / ("adapter_config.json" if is_lora else "config.json"))
    if config is None:
        return {**facts, "state": "bad_config", "is_lora": is_lora}
    if is_lora:
        base = config.get("base_model_name_or_path")
        rank = config.get("r")
        facts.update(
            is_lora=True, model_type=str(config.get("peft_type") or "lora").lower(), base=str(base) if base else None,
            rank=rank if isinstance(rank, int) else None,
        )  # fmt: skip
    else:
        architectures = config.get("architectures")
        facts.update(
            model_type=str(config["model_type"]) if config.get("model_type") else None,
            is_lm=isinstance(architectures, list)
            and any(isinstance(a, str) and a.endswith(("ForCausalLM", "LMHeadModel")) for a in architectures),
        )
    return {**facts, **_inspect_weights(folder)}


# ---------------------------------------------------------------- Hugging Face cache


def _hub_dir() -> Path:
    """Where huggingface_hub keeps its models. The rules are the same as there."""

    def folder(text: str) -> Path:
        return Path(os.path.expandvars(text)).expanduser()

    cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if cache:
        return folder(cache)
    home = os.environ.get("HF_HOME")
    return (folder(home) if home else folder(os.environ.get("XDG_CACHE_HOME") or "~/.cache") / "huggingface") / "hub"


def _snapshot(repo_dir: Path, revision: str | None = None) -> tuple[Path, bool] | None:
    """The folder of a revision in the cache, and True if a plain `org/name` loads it. Without a revision, prefer `main`."""
    snapshots = repo_dir / "snapshots"
    try:
        commit = (repo_dir / "refs" / (revision or "main")).read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        commit = revision or ""
    if commit and (snapshots / commit).is_dir():
        return snapshots / commit, revision is None
    if revision:
        return None
    try:
        folders = [p for p in snapshots.iterdir() if p.is_dir()]
        return (max(folders, key=lambda p: p.stat().st_mtime), False) if folders else None
    except OSError:
        return None


def _hub_ref(folder: Path) -> str | None:
    """The Hugging Face name that loads exactly this cache folder, or None for a folder outside the cache."""
    repo = _repo_of(folder)
    if repo is None or os.path.realpath(folder.parent.parent.parent) != os.path.realpath(_hub_dir()):
        return None
    found = _snapshot(folder.parent.parent)
    is_main = found is not None and found[1] and found[0].name == folder.name
    return repo if is_main else f"{repo}@{folder.name}"


def _repo_of(path: Path) -> str | None:
    """`org/name` for a folder inside the snapshots of a Hugging Face cache."""
    if path.parent.name != "snapshots" or not path.parent.parent.name.startswith("models--"):
        return None
    return path.parent.parent.name.removeprefix("models--").replace("--", "/", 1)


def _cached_models() -> Iterator[dict[str, Any]]:
    try:
        repos = [d for d in _hub_dir().iterdir() if d.name.startswith("models--")]
        repos.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    except OSError:
        return
    for repo_dir in repos[:MAX_CACHE_REPOS]:
        found = _snapshot(repo_dir)
        if found is None:
            continue
        folder = found[0]
        facts = _inspect_folder(folder)
        if facts["is_lm"] or facts["is_lora"]:
            yield {
                **facts, "ref": _hub_ref(folder), "kind": "hf_hub", "host": None, "path": str(folder.resolve()),
                "repo": _repo_of(folder), "source": "hf_cache",
            }  # fmt: skip


# ---------------------------------------------------------------- one model


def describe_model(ref: str) -> dict[str, Any]:
    """What this machine knows about one model reference. A Hugging Face model that is not in the cache is "not_downloaded".

    `path` is the folder with the files, so two texts for the same files have the same `path`.
    """
    text = ref.strip()
    try:
        parsed = parse_model_ref(text)
    except OSError as exc:
        if exc.errno != errno.ENAMETOOLONG:
            raise
        # No file can have such a name, so this is only a text that was not found.
        is_hub = text.count("/") == 1 and not text.startswith(("/", "~", "."))
        nothing = {"kind": "hf_hub", "state": "not_downloaded"} if is_hub else {"kind": "local", "state": "missing"}
        return {**_NO_FACTS, **nothing, "ref": text, "host": None, "path": text, "repo": None}
    out: dict[str, Any] = {"ref": text, "kind": parsed.kind, "host": parsed.host, "path": parsed.path, "repo": None}
    if parsed.kind == "ssh":
        return {**_NO_FACTS, **out}
    if parsed.kind == "hf_hub":
        out["repo"] = parsed.path
        found = _snapshot(_hub_dir() / f"models--{parsed.path.replace('/', '--')}", parsed.revision)
        facts = _inspect_folder(found[0]) if found and (found[1] or parsed.revision) else None
        if facts is None or facts["state"] in {"missing", "not_a_model"}:
            return {**_NO_FACTS, **out, "state": "not_downloaded"}
        return {**facts, **out, "path": str(found[0].resolve())}
    folder = Path(parsed.path)
    out["repo"] = _repo_of(folder)
    if not text.startswith(("/", "~")):
        out["ref"] = parsed.path if folder.is_absolute() else text  # a relative path means another folder after a restart
    return {**_inspect_folder(folder), **out}


# ---------------------------------------------------------------- lists


def _run_models(store: Any) -> Iterator[dict[str, Any]]:
    """Models of recent runs that still exist. A cached Hugging Face model has its name as `ref`, not its cache folder."""
    try:
        rows = [row for row in store.list_run_summaries(limit=MAX_RUNS) if row.get("mode") != "results_diff"]
    except Exception:  # a damaged run list must not hide the other models
        return
    used: dict[str, dict[str, Any]] = {}
    for row in rows:
        for ref in (str(row.get("model_a") or "").strip(), str(row.get("model_b") or "").strip()):
            if ref and not ref.startswith("results:"):
                use = used.setdefault(ref, {"last_used": row.get("created_at") or row.get("updated_at"), "has_loaded": False})
                use["has_loaded"] = use["has_loaded"] or row.get("status") == "completed"
    for ref, use in used.items():
        try:
            model = describe_model(ref)
        except (ValueError, OSError, RuntimeError):  # a host or a home folder that is not valid
            continue
        if model["state"] == "missing" or (model["state"] == "not_downloaded" and not use["has_loaded"]):
            continue
        if model["state"] == "not_downloaded":
            model["state"] = "unknown"  # it can also be a relative folder that a terminal used
        if model["kind"] == "local" and (name := _hub_ref(Path(model["path"]))):
            model.update(ref=name, kind="hf_hub")
        yield {**model, "source": "run", "last_used": use["last_used"]}


def _neighbors(folders: list[Path]) -> Iterator[dict[str, Any]]:
    """Checkpoints next to the ones of recent runs, such as later steps of the same training."""
    parents = list(dict.fromkeys(p.parent for p in folders if _repo_of(p) is None))
    for parent in parents[:MAX_PARENTS]:
        try:
            with os.scandir(parent) as entries:
                children = [Path(e.path) for e in islice(entries, MAX_CHILDREN) if e.is_dir()]
        except OSError:
            continue
        for child in children:
            if not (child / "config.json").is_file() and not (child / "adapter_config.json").is_file():
                continue
            facts = _inspect_folder(child)
            if facts["is_lm"] or facts["is_lora"]:
                yield {
                    **facts,
                    "ref": str(child),
                    "kind": "local",
                    "host": None,
                    "path": str(child),
                    "repo": None,
                    "source": "folder",
                }


def list_models(store: Any) -> list[dict[str, Any]]:
    """Models from recent runs, then the Hugging Face cache, then folders next to the runs. Each one is there once."""
    models: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(model: dict[str, Any]) -> None:
        key = model["ref"] if model["kind"] == "ssh" else os.path.realpath(model["path"])
        keys = {key, model["ref"]}
        if not keys & seen:
            models.append({"last_used": None, **model})
        seen.update(keys)

    for model in _run_models(store):
        add(model)
    folders = [Path(m["path"]) for m in models if m["kind"] == "local"]
    for model in _cached_models():
        add(model)
    for model in _neighbors(folders):
        add(model)
    return models


def browse_folder(host: str, path: str) -> dict[str, Any]:
    """The folders in one folder. On this machine it also has facts about each model, and `exists` is never None."""
    from difflens.remote.ssh import _is_ml_config, browse_remote_dir

    if host != "local":
        entries = browse_remote_dir(host, path=path)
        # The remote script gives an empty list for a folder that is not there.
        return {"host": host, "path": path, "exists": True if entries else None, "entries": entries}

    folder = Path(os.path.expanduser(path))
    try:
        is_folder = folder.is_dir()
    except OSError as exc:
        if exc.errno != errno.ENAMETOOLONG:
            raise
        is_folder = False
    if not is_folder:
        nearest = next((p for p in folder.absolute().parents if os.path.isdir(p)), Path("/"))
        return {"host": host, "path": path, "exists": False, "nearest": str(nearest), "entries": []}
    os.scandir(folder).close()  # raises if this user cannot read it
    entries = browse_remote_dir(None, path=path, inspect_config=False)
    for entry in entries:
        if entry["has_adapter_config"]:
            entry.update(_inspect_folder(Path(entry["path"])))
        elif entry["has_config"]:
            cfg = _read_json(Path(entry["path"]) / "config.json")
            if cfg is None:
                # A half-written or unreadable config.json is still the sign of a model, and the page then says what is wrong with it.
                entry["has_config"] = False
                entry["is_checkpoint"] = True
                entry.update(_inspect_folder(Path(entry["path"]), config=None))
            elif _is_ml_config(cfg):
                entry["has_config"] = True
                entry["is_checkpoint"] = True
                entry.update(_inspect_folder(Path(entry["path"]), config=cfg))
            else:
                entry["has_config"] = False
                entry["is_checkpoint"] = False
    return {"host": host, "path": path, "exists": True, "entries": entries, "folder": _inspect_folder(folder)}
