"""Model reference parsing, checkpoint content fingerprinting, and host validation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.parse
from pathlib import Path
from typing import Any, Literal

from difflens.schemas import ModelRef, RemedyOption, RunBundle, StructuredError

_SSH_URL_RE = re.compile(r"^ssh://([^/]+)/(.+)$")
_ENDPOINT_URL_RE = re.compile(r"^(https?|sglang|vllm|openai)://(.+)$", re.IGNORECASE)
_MLX_URL_RE = re.compile(r"^mlx://(.+)$", re.IGNORECASE)
# [user@]host:path (avoid Windows drive letters or URLs with ://)
_HOST_PATH_RE = re.compile(r"^((?:[A-Za-z0-9._-]+@)?[A-Za-z0-9][A-Za-z0-9._-]*):(.+)$")
_HF_HUB_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_VALID_SSH_HOST_RE = re.compile(r"^(?:[A-Za-z0-9._-]+@)?[A-Za-z0-9][A-Za-z0-9._-]*$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# Shared filenames used by preflight and loader to decide whether a LoRA directory ships its own tokenizer.
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "spiece.model",
)


def validate_ssh_host(host: str) -> str:
    """Reject empty or option-injecting SSH host names (e.g. starting with '-')."""
    h = host.strip()
    if not h or h.startswith("-") or not _VALID_SSH_HOST_RE.match(h):
        raise ValueError(f"Invalid SSH host '{host}': must not start with '-' or contain whitespace/shell metacharacters.")
    return h


def safe_path_exists(path: Path) -> bool:
    """Like `Path.exists()`, returning False on OS/path errors (ENAMETOOLONG, null byte, symlink loop)."""
    try:
        return path.exists()
    except (OSError, ValueError, RuntimeError):
        return False


def safe_path_is_dir(path: Path) -> bool:
    """Like `Path.is_dir()`, returning False on OS/path errors."""
    try:
        return path.is_dir()
    except (OSError, ValueError, RuntimeError):
        return False


def safe_path_is_file(path: Path) -> bool:
    """Like `Path.is_file()`, returning False on OS/path errors."""
    try:
        return path.is_file()
    except (OSError, ValueError, RuntimeError):
        return False


def safe_path_resolve(path: Path) -> Path:
    """Like `Path.resolve()`, returning `path` unchanged on OS/path errors (ENAMETOOLONG, null byte, symlink loop)."""
    try:
        return path.resolve()
    except (OSError, ValueError, RuntimeError):
        return path


def read_json_with_error(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Read a JSON object from `path`, returning `(data, None)` or `(None, error_message)`."""
    if not safe_path_is_file(path):
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
    except (OSError, UnicodeDecodeError) as exc:
        return None, str(exc)
    if not isinstance(data, dict):
        return None, "expected a JSON object"
    return data, None


def read_json_if_exists(path: Path) -> dict[str, Any] | None:
    """Read a JSON object from `path`, returning `None` if missing, unreadable, or not an object."""
    data, _ = read_json_with_error(path)
    return data


def read_weight_map_files(index_path: Path) -> list[str] | None:
    """Return sorted shard filenames referenced by a `*.index.json` `weight_map`, or `None`."""
    data = read_json_if_exists(index_path)
    if not data:
        return None
    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        return None
    files = sorted({str(v) for v in weight_map.values() if isinstance(v, str) and v})
    return files or None


def extract_adapter_base(
    adapter_cfg: dict[str, Any] | None,
    *,
    explicit_base: str | None = None,
) -> tuple[str | None, str | None]:
    """Return `(base_model_name_or_path, base_revision)` with `explicit_base` taking precedence."""
    base: str | None = explicit_base
    if not base and adapter_cfg:
        raw_base = adapter_cfg.get("base_model_name_or_path")
        if isinstance(raw_base, str) and raw_base.strip():
            base = raw_base.strip()
        elif raw_base:
            base = str(raw_base)
    rev: str | None = None
    if adapter_cfg:
        raw_rev = adapter_cfg.get("revision")
        if raw_rev is not None and str(raw_rev).strip():
            rev = str(raw_rev).strip()
    return base, rev


def absolute_if_local_dir(path_or_id: str | None) -> str | None:
    """Make a relative local directory absolute so a stored run does not depend on the working directory."""
    if not path_or_id:
        return path_or_id
    p = Path(os.path.expanduser(path_or_id))
    if Path(path_or_id).is_absolute() or not safe_path_is_dir(p):
        return path_or_id
    return str(safe_path_resolve(p))


def parse_model_ref(raw: str, base_model: str | None = None) -> ModelRef:
    """Parse local path, SSH path (`h100:runs/ckpt` or `ssh://h100/runs/ckpt`), or HF Hub ID."""
    s = raw.strip()
    revision: str | None = None

    # Optional @revision syntax for HF Hub IDs (not paths containing @)
    if not s.startswith(("ssh://", "/", "./", "../", "~")) and "@" in s and ":" not in s:
        repo_part, rev_part = s.rsplit("@", 1)
        if _HF_HUB_RE.match(repo_part):
            s = repo_part
            revision = rev_part

    m_mlx = _MLX_URL_RE.match(s)
    if m_mlx:
        target = m_mlx.group(1)
        return ModelRef(
            raw=raw,
            kind="mlx",
            host=None,
            path=target,
            base_model=absolute_if_local_dir(base_model),
            revision=revision,
            backend_kind="mlx",
        )

    m_ep = _ENDPOINT_URL_RE.match(s)
    if m_ep:
        scheme = m_ep.group(1).lower()
        rest = m_ep.group(2)
        if scheme in {"http", "https"}:
            url = f"{scheme}://{rest}"
            backend_kind: Literal["hf", "sglang", "vllm", "openai", "mlx"] = "openai"
        else:
            url = f"http://{rest}"
            backend_kind = scheme  # type: ignore[assignment]
        # Optional `#model_name` fragment identifies which model/LoRA to request on the server
        model_path = url
        endpoint_url = url
        if "#" in url:
            endpoint_url, model_path = url.split("#", 1)
        parsed = urllib.parse.urlsplit(endpoint_url)
        if parsed.username is not None or parsed.password is not None:
            raise ValueError(
                "Endpoint URL must not contain embedded credentials (user:pass@host). "
                "Pass API keys via DIFFLENS_API_KEY / DIFFLENS_API_KEY_A / DIFFLENS_API_KEY_B."
            )
        return ModelRef(
            raw=raw,
            kind="endpoint",
            host=None,
            path=model_path,
            base_model=base_model,
            revision=revision,
            endpoint_url=endpoint_url.rstrip("/"),
            backend_kind=backend_kind,
        )

    m_url = _SSH_URL_RE.match(s)
    if m_url:
        host, rpath = validate_ssh_host(m_url.group(1)), m_url.group(2)
        return ModelRef(raw=raw, kind="ssh", host=host, path=rpath, base_model=base_model, revision=revision)

    local_base = absolute_if_local_dir(base_model)

    # Local filesystem path check BEFORE host:path so existing local dirs win
    expanded = os.path.expanduser(s)
    if s.startswith(("/", "./", "../", "~")) or safe_path_exists(Path(expanded)):
        p = safe_path_resolve(Path(expanded))
        is_lora = safe_path_is_file(p / "adapter_config.json")
        detected_base = local_base
        if is_lora and not detected_base:
            cfg = read_json_if_exists(p / "adapter_config.json")
            detected_base, _ = extract_adapter_base(cfg)
        return ModelRef(
            raw=raw,
            kind="local",
            host=None,
            path=str(p),
            base_model=detected_base,
            is_lora=is_lora,
            revision=revision,
        )

    m_hp = _HOST_PATH_RE.match(s)
    if m_hp and len(m_hp.group(1)) > 1:
        host, rpath = validate_ssh_host(m_hp.group(1)), m_hp.group(2)
        return ModelRef(raw=raw, kind="ssh", host=host, path=rpath, base_model=base_model, revision=revision)

    if _HF_HUB_RE.match(s):
        return ModelRef(raw=raw, kind="hf_hub", host=None, path=s, base_model=local_base, revision=revision)

    # Fallback: treat as local path (even if missing, so preflight reports a clear error)
    return ModelRef(
        raw=raw,
        kind="local",
        host=None,
        path=str(Path(expanded)),
        base_model=local_base,
        revision=revision,
    )


def validate_same_host(ref_a: ModelRef, ref_b: ModelRef) -> tuple[bool, str | None, str | None]:
    """Check whether A and B can execute on a single host without silent cross-host transfer.

    Returns (ok, execution_host, error_message).
    HF Hub IDs can be resolved on whichever host the other model lives on.
    """
    hosts = set()
    if ref_a.kind == "ssh":
        hosts.add(ref_a.host)
    elif ref_a.kind == "local":
        hosts.add("__local__")

    if ref_b.kind == "ssh":
        hosts.add(ref_b.host)
    elif ref_b.kind == "local":
        hosts.add("__local__")

    if len(hosts) == 0:
        return True, None, None  # Both HF Hub -> run locally
    if len(hosts) == 1:
        h = next(iter(hosts))
        return True, None if h == "__local__" else h, None

    return (
        False,
        None,
        f"Cross-host diff refused: Model A is on '{ref_a.host or ref_a.kind}' while Model B is on "
        f"'{ref_b.host or ref_b.kind}'. DiffLens never silently transfers multi-GB weights over SSH. "
        f"Place both checkpoints on the same host (or pass a Hub ID for the base model).",
    )


def fingerprint_local_checkpoint(
    path: Path,
    *,
    base_model: str | None = None,
    _seen: set[Path] | None = None,
) -> str:
    """Compute a fast, deterministic content fingerprint for a local checkpoint directory.

    Hashes config/tokenizer/adapter JSONs plus safetensors headers & file sizes (never mutable dir names).
    For LoRA adapters whose base model is a local directory, folds the base model's fingerprint as well.
    """
    h = hashlib.sha256()
    if not safe_path_exists(path):
        h.update(f"missing:{path}".encode())
        return h.hexdigest()[:16]

    resolved = safe_path_resolve(path)
    seen = set(_seen or set())
    seen.add(resolved)

    if safe_path_is_file(path):
        try:
            st = path.stat()
            h.update(f"file:{path.name}:{st.st_size}:{int(st.st_mtime)}".encode())
        except (OSError, ValueError):
            h.update(f"file:{path.name}".encode())
        return h.hexdigest()[:16]

    key_files = [
        "config.json",
        "adapter_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "tokenizer.model",
        "spiece.model",
        "vocab.json",
        "merges.txt",
        "generation_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    ]
    for name in key_files:
        fp = path / name
        if safe_path_is_file(fp):
            try:
                st = fp.stat()
                data = fp.read_bytes()
            except (OSError, ValueError):
                continue
            h.update(name.encode())
            h.update(f":{st.st_size}:{st.st_mtime_ns}:".encode())
            h.update(data)

    # Hash safetensors headers, mtime/size, and full-file / per-tensor stride samples so
    # modifying weights anywhere in the file invalidates the fingerprint.
    try:
        weight_files = sorted(p for p in path.iterdir() if safe_path_is_file(p) and p.suffix in {".safetensors", ".bin", ".pt"})
    except (OSError, ValueError):
        weight_files = []
    for wf in weight_files:
        try:
            st = wf.stat()
        except (OSError, ValueError):
            continue
        h.update(f"{wf.name}:{st.st_size}:{st.st_mtime_ns}:".encode())
        try:
            with wf.open("rb") as f:
                if st.st_size <= 4 * 1024 * 1024:
                    # Small files (e.g. LoRA adapters, tiny test models): hash completely
                    h.update(f.read())
                elif wf.suffix == ".safetensors" and st.st_size >= 8:
                    hdr_len = int.from_bytes(f.read(8), "little")
                    data_start = 8
                    header_dict: dict[str, Any] = {}
                    if 0 < hdr_len <= min(st.st_size - 8, 16 * 1024 * 1024):
                        hdr_bytes = f.read(hdr_len)
                        h.update(hdr_bytes)
                        data_start = 8 + hdr_len
                        try:
                            header_dict = json.loads(hdr_bytes.decode("utf-8"))
                        except Exception:
                            header_dict = {}
                    # Sample start, middle, and end of every tensor in the safetensors header
                    sampled_any = False
                    for tname in sorted(header_dict.keys()):
                        if tname == "__metadata__":
                            continue
                        meta = header_dict.get(tname)
                        if not isinstance(meta, dict):
                            continue
                        offsets = meta.get("data_offsets")
                        if not (isinstance(offsets, list) and len(offsets) == 2):
                            continue
                        t_start = data_start + int(offsets[0])
                        t_end = data_start + int(offsets[1])
                        if t_start < data_start or t_end > st.st_size or t_end <= t_start:
                            continue
                        sampled_any = True
                        t_len = t_end - t_start
                        for pos in (t_start, t_start + t_len // 2, max(t_start, t_end - 256)):
                            f.seek(pos)
                            h.update(f.read(min(256, t_end - pos)))
                    if not sampled_any:
                        # Fallback stride sampling across file
                        for frac in range(16):
                            off = int((st.st_size - 4096) * frac / 15) if st.st_size > 4096 else 0
                            f.seek(off)
                            h.update(f.read(4096))
                else:
                    # Large .bin/.pt: stride sample 16 evenly spaced 4KB windows across the file
                    for frac in range(16):
                        off = int((st.st_size - 4096) * frac / 15) if st.st_size > 4096 else 0
                        f.seek(off)
                        h.update(f.read(4096))
        except OSError:
            pass

    # For LoRA adapters, fold in the base checkpoint fingerprint when local so changing base weights
    # invalidates cached runs.
    adapter_cfg_path = path / "adapter_config.json"
    if safe_path_is_file(adapter_cfg_path):
        effective_base = base_model
        if not effective_base:
            try:
                adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
                effective_base = adapter_cfg.get("base_model_name_or_path")
            except Exception:
                effective_base = None
        if effective_base:
            h.update(f"base_ref:{effective_base}:".encode())
            bp = Path(os.path.expanduser(str(effective_base)))
            if safe_path_exists(bp):
                bp_res = safe_path_resolve(bp)
                if bp_res not in seen:
                    h.update(f"base_fp:{fingerprint_local_checkpoint(bp_res, _seen=seen)}:".encode())

    return h.hexdigest()[:16]


def resolve_hub_commit(repo_id: str, revision: str | None = None) -> str | None:
    """Return the commit SHA for a Hub repo revision from the local HuggingFace cache (never hits the network)."""
    rev = revision or "main"
    if _COMMIT_SHA_RE.match(rev):
        return rev
    try:
        from huggingface_hub import constants
    except Exception:
        return None
    ref_file = Path(constants.HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}" / "refs" / rev
    try:
        sha = ref_file.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None
    return sha if _COMMIT_SHA_RE.match(sha) else None


def parse_hub_snapshot_path(path_or_id: str | None) -> tuple[str, str] | None:
    """If `path_or_id` is a HuggingFace Hub cache snapshot directory (`.../models--org--repo/snapshots/<rev>`),
    return `(repo_id, snapshot_rev)`, else `None`.
    """
    if not path_or_id:
        return None
    raw = path_or_id.strip()
    if not raw:
        return None
    p = Path(os.path.expanduser(raw))
    candidates = [p]
    if safe_path_exists(p):
        resolved = safe_path_resolve(p)
        if resolved != p:
            candidates.append(resolved)
    for cand in candidates:
        parts = cand.parts
        if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
            raw_repo = parts[-3][len("models--") :]
            repo_id = raw_repo.replace("--", "/", 1) if "--" in raw_repo else raw_repo
            rev = parts[-1]
            if repo_id and rev:
                return repo_id, rev
    return None


def _extract_hub_identity(path_or_id: str, explicit_revision: str | None = None) -> tuple[str, str | None] | None:
    """Extract `(repo_id, resolved_commit_or_revision)` for a Hub repo ID or Hub cache snapshot path."""
    snap = parse_hub_snapshot_path(path_or_id)
    if snap is not None:
        return snap[0], snap[1]
    s = path_or_id.strip()
    inline_rev: str | None = None
    if not s.startswith(("ssh://", "/", "./", "../", "~")) and "@" in s and ":" not in s:
        repo_part, rev_part = s.rsplit("@", 1)
        if _HF_HUB_RE.match(repo_part):
            s = repo_part
            inline_rev = rev_part
    if _HF_HUB_RE.match(s):
        rev = explicit_revision or inline_rev
        resolved = resolve_hub_commit(s, rev) or rev or "main"
        return s, resolved
    return None


def compare_model_identities(
    a: str | None,
    b: str | None,
    *,
    rev_a: str | None = None,
    rev_b: str | None = None,
) -> Literal["same", "different_revision", "different"]:
    """Compare two model paths or Hub IDs, treating a Hub repo ID and its cached snapshot as the same repo.

    Returns:
    - `"same"`: identical local path, identical string with matching revisions, or same Hub repo at matching revision.
    - `"different_revision"`: same Hub repo (including repo ID vs cached snapshot), but known revisions differ.
    - `"different"`: different checkpoints/repos.
    """
    if not a or not b:
        return "different"
    sa, sb = a.strip(), b.strip()
    hub_a = _extract_hub_identity(sa, rev_a)
    hub_b = _extract_hub_identity(sb, rev_b)

    if sa == sb:
        if hub_a is not None and hub_b is not None:
            ra = hub_a[1] or rev_a or "main"
            rb = hub_b[1] or rev_b or "main"
            if ra != rb:
                return "different_revision"
        elif (rev_a or None) != (rev_b or None):
            return "different_revision"
        return "same"

    pa = Path(os.path.expanduser(sa))
    pb = Path(os.path.expanduser(sb))
    if safe_path_exists(pa) and safe_path_exists(pb):
        if safe_path_resolve(pa) == safe_path_resolve(pb):
            return "same"

    if hub_a is not None and hub_b is not None and hub_a[0].lower() == hub_b[0].lower():
        if hub_a[1] is not None and hub_b[1] is not None and hub_a[1] != hub_b[1]:
            return "different_revision"
        return "same"

    return "different"


def fingerprint_hub_model(repo_id: str, revision: str | None = None) -> str:
    """Fingerprint a Hub model by its commit SHA when the local cache knows it, else by repo and revision."""
    resolved = resolve_hub_commit(repo_id, revision) or revision or "main"
    return hashlib.sha256(f"hf_hub:{repo_id}@{resolved}".encode()).hexdigest()[:16]


def fingerprint_model_ref(ref: ModelRef) -> str:
    """Fingerprint a local or Hub model reference.

    Job submission, preflight, and the engine must all use this function. If they compute
    different values for one model, a finished run is never found again.
    """
    if ref.kind == "local":
        return fingerprint_local_checkpoint(Path(os.path.expanduser(ref.path)), base_model=ref.base_model)
    if ref.kind == "hf_hub":
        return fingerprint_hub_model(ref.path, ref.revision)
    if ref.kind == "endpoint":
        key = f"endpoint:{ref.backend_kind or 'openai'}:{ref.endpoint_url or ''}:{ref.path}:{ref.base_model or ''}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    if ref.kind == "mlx":
        p = Path(os.path.expanduser(ref.path))
        if safe_path_exists(p):
            return fingerprint_local_checkpoint(p, base_model=ref.base_model)
        return hashlib.sha256(f"mlx:{ref.path}@{ref.revision or 'main'}".encode()).hexdigest()[:16]
    raise ValueError(f"Cannot fingerprint '{ref.raw}' from this machine: probe the SSH host instead.")


def checkpoint_changed_error(ref: ModelRef, side: str) -> ValueError:
    return ValueError(
        f"CHECKPOINT_CHANGED: Model {side.upper()} at '{ref.path}' changed after this run. "
        "Run the diff again to compare the current weights."
    )


def check_checkpoints_unchanged(bundle: RunBundle) -> None:
    """Raise `ValueError("CHECKPOINT_CHANGED: ...")` if a local checkpoint differs from the one the run used.

    Runs that hold no fingerprint for a side are not checked for that side.
    """
    first_prompt = next((p for p in bundle.prompts if p.error is None), None)
    for side, ref in (("a", bundle.model_a), ("b", bundle.model_b)):
        if ref.kind != "local":
            continue
        expected = getattr(first_prompt, f"checkpoint_fingerprint_{side}", None)
        if expected is None and bundle.preflight is not None:
            expected = getattr(bundle.preflight, f"model_{side}").fingerprint
        if expected and fingerprint_model_ref(ref) != expected:
            raise checkpoint_changed_error(ref, side)


def exception_load_side(exc: BaseException) -> Literal["a", "b"] | None:
    """Return `'a'` or `'b'` if `exc` (or its cause/context chain) was tagged while loading a model side."""
    pending: list[BaseException | None] = [exc]
    seen: set[int] = set()
    while pending:
        cur = pending.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        side = getattr(cur, "_difflens_side", None)
        if side in ("a", "b"):
            return side
        pending.extend((cur.__cause__, cur.__context__))
    return None


def classify_model_load_error(
    exc: BaseException,
    *,
    details: dict[str, Any] | None = None,
) -> StructuredError | None:
    """Map HuggingFace / transformers model load failures to stable error codes with short messages.

    Returns `None` if `exc` does not look like a model-lookup, auth, or network failure.
    Preserves the full raw exception text in `details["raw_error"]` and includes
    `details["side"]` (`"a"` or `"b"`) when the failing model side is known.
    """
    class_names: set[str] = set()
    messages: list[str] = []
    pending: list[BaseException | None] = [exc]
    seen: set[int] = set()
    while pending:
        cur = pending.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        class_names.add(type(cur).__name__)
        msg = str(cur)
        if msg:
            messages.append(msg.lower())
        pending.extend((cur.__cause__, cur.__context__))

    combined = "\n".join(messages)
    load_side = exception_load_side(exc)
    base_details: dict[str, Any] = {
        **(details or {}),
        "exception_type": type(exc).__name__,
        "raw_error": str(exc),
    }
    if load_side is not None and "side" not in base_details:
        base_details["side"] = load_side

    if class_names & {"GatedRepoError", "LocalTokenNotFoundError", "DisabledRepoError"} or any(
        marker in combined
        for marker in (
            "401 client error",
            "403 client error",
            "gated repo",
            "cannot access gated repo",
            "restricted and you are not in the authorized list",
            "invalid username or password",
        )
    ):
        return StructuredError(
            error_code="MODEL_ACCESS_DENIED",
            message="Access denied: this model is gated or requires a Hugging Face token (HF_TOKEN).",
            recoverable=True,
            details=base_details,
            remedies=[
                RemedyOption(
                    flag="HF_TOKEN=<token>",
                    preserves_measurement=True,
                    note="Sign in with `hf auth login` or set HF_TOKEN for gated/private repos.",
                )
            ],
        )

    if class_names & {
        "RepositoryNotFoundError",
        "RevisionNotFoundError",
        "EntryNotFoundError",
        "RemoteEntryNotFoundError",
        "HFValidationError",
    } or any(
        marker in combined
        for marker in (
            "404 client error",
            "repository not found",
            "is not a local folder and is not a valid model identifier",
            "does not appear to have a file named",
            "is not a valid git identifier",
            "revision not found",
        )
    ):
        return StructuredError(
            error_code="MODEL_NOT_FOUND",
            message="Model not found: check the local path, Hugging Face repo ID, or revision.",
            recoverable=True,
            details=base_details,
        )

    if class_names & {
        "OfflineModeIsEnabled",
        "LocalEntryNotFoundError",
        "ConnectionError",
        "ConnectTimeout",
        "ReadTimeout",
        "NewConnectionError",
        "NameResolutionError",
        "MaxRetryError",
    } or any(
        marker in combined
        for marker in (
            "outgoing traffic has been disabled",
            "offline mode",
            "we couldn't connect to",
            "failed to establish a new connection",
            "name or service not known",
            "could not resolve host",
            "temporary failure in name resolution",
            "max retries exceeded",
        )
    ):
        return StructuredError(
            error_code="MODEL_NETWORK_UNAVAILABLE",
            message="Model is not cached locally and cannot be downloaded without network access.",
            recoverable=True,
            details=base_details,
        )

    return None


def compute_run_fingerprint(
    fp_a: str,
    fp_b: str,
    prompts_payload: list[dict[str, Any]],
    sampling: dict[str, Any],
    dtype: str,
    extra: dict[str, Any] | None = None,
) -> str:
    """Compute canonical run fingerprint for caching & idempotency.

    Optional v2 sampling keys (`top_k`, `min_p`) are omitted when `None` so every v1 run
    retains its exact historical fingerprint.
    """
    canon_sampling = {k: v for k, v in sampling.items() if not (k in {"top_k", "min_p"} and v is None)}
    blob = {
        "schema": "1.0",
        "fp_a": fp_a,
        "fp_b": fp_b,
        "prompts": prompts_payload,
        "sampling": canon_sampling,
        "dtype": dtype,
        "extra": extra or {},
    }
    raw = json.dumps(blob, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]
