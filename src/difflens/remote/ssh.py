"""SSH remote transport: config parsing, host metadata, zero-VRAM probes, doctor, and streaming worker runner."""

from __future__ import annotations

import glob
import importlib.metadata
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import tomllib
from pathlib import Path
from typing import Any, Callable

from difflens.schemas import (
    CheckpointInspectInfo,
    GpuInfo,
    ModelRef,
    RunBundle,
    StructuredError,
    compute_usable_vram_gb,
    utcnow_iso,
)
from difflens.specs import validate_ssh_host

SSH_BASE_ARGS = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=10",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=3",
]

# ---------------------------------------------------------------------------
# ~/.ssh/config parsing
# ---------------------------------------------------------------------------


def _is_wildcard_host(pattern: str) -> bool:
    return any(ch in pattern for ch in ("*", "?", "!"))


def _split_ssh_directive(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    # Strip trailing inline comments (outside quotes)
    in_quote = False
    clean_chars: list[str] = []
    for ch in stripped:
        if ch == '"':
            in_quote = not in_quote
        elif ch == "#" and not in_quote:
            break
        clean_chars.append(ch)
    cleaned = "".join(clean_chars).strip()
    if not cleaned:
        return None

    # OpenSSH accepts `Key Value` or `Key=Value`
    eq_idx = cleaned.find("=")
    sp_idx = next((i for i, c in enumerate(cleaned) if c.isspace()), -1)
    if eq_idx != -1 and (sp_idx == -1 or eq_idx < sp_idx):
        key = cleaned[:eq_idx].strip()
        val = cleaned[eq_idx + 1 :].strip()
    elif sp_idx != -1:
        key = cleaned[:sp_idx].strip()
        val = cleaned[sp_idx + 1 :].strip()
    else:
        return None

    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        val = val[1:-1]
    return key.lower(), val


def _parse_ssh_config_file(
    cfg_path: Path,
    hosts_by_alias: dict[str, dict[str, Any]],
    order: list[str],
    visited: set[Path],
) -> None:
    resolved = cfg_path.expanduser().resolve()
    if resolved in visited or not resolved.is_file():
        return
    visited.add(resolved)

    current_aliases: list[str] = []
    try:
        lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return

    for line in lines:
        parsed = _split_ssh_directive(line)
        if parsed is None:
            continue
        key, val = parsed

        if key == "include":
            for pattern in shlex.split(val):
                inc_path = Path(pattern).expanduser()
                if not inc_path.is_absolute():
                    inc_path = resolved.parent / inc_path
                for match in sorted(glob.glob(str(inc_path))):
                    _parse_ssh_config_file(Path(match), hosts_by_alias, order, visited)
            continue

        if key == "host":
            tokens = shlex.split(val)
            current_aliases = [t for t in tokens if t and not _is_wildcard_host(t)]
            for alias in current_aliases:
                if alias not in hosts_by_alias:
                    hosts_by_alias[alias] = {
                        "host": alias,
                        "hostname": None,
                        "user": None,
                        "port": None,
                        "proxy_jump": None,
                    }
                    order.append(alias)
            continue

        if key == "match":
            current_aliases = []
            continue

        if not current_aliases:
            continue

        # OpenSSH first-match-wins semantics per host block
        if key == "hostname":
            for alias in current_aliases:
                if hosts_by_alias[alias]["hostname"] is None:
                    hosts_by_alias[alias]["hostname"] = val
        elif key == "user":
            for alias in current_aliases:
                if hosts_by_alias[alias]["user"] is None:
                    hosts_by_alias[alias]["user"] = val
        elif key == "port":
            try:
                port_int = int(val)
            except ValueError:
                port_int = None
            if port_int is not None:
                for alias in current_aliases:
                    if hosts_by_alias[alias]["port"] is None:
                        hosts_by_alias[alias]["port"] = port_int
        elif key == "proxyjump":
            for alias in current_aliases:
                if hosts_by_alias[alias]["proxy_jump"] is None:
                    hosts_by_alias[alias]["proxy_jump"] = val


def list_ssh_hosts(config_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Parse ~/.ssh/config and return non-wildcard host entries."""
    cfg = Path(config_path).expanduser() if config_path is not None else Path("~/.ssh/config").expanduser()
    hosts_by_alias: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    _parse_ssh_config_file(cfg, hosts_by_alias, order, set())
    return [hosts_by_alias[alias] for alias in order]


# ---------------------------------------------------------------------------
# ~/.config/difflens/hosts.toml management
# ---------------------------------------------------------------------------


def get_hosts_config_path(config_path: Path | str | None = None) -> Path:
    if config_path is not None:
        return Path(config_path).expanduser()
    env_path = os.environ.get("DIFFLENS_HOSTS_CONFIG", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return Path("~/.config/difflens/hosts.toml").expanduser()


def _toml_escape_str(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\b", "\\b")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\f", "\\f")
        .replace("\r", "\\r")
    )
    return f'"{escaped}"'


def _toml_format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return _toml_escape_str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_format_value(v) for v in value) + "]"
    return _toml_escape_str(str(value))


def _toml_format_key(key: str) -> str:
    if key and all(c.isalnum() or c in {"_", "-"} for c in key):
        return key
    return _toml_escape_str(key)


def _dump_hosts_toml(hosts_map: dict[str, dict[str, Any]]) -> str:
    lines: list[str] = ["# DiffLens remote host metadata", ""]
    for host_name in sorted(hosts_map.keys()):
        entry = hosts_map[host_name]
        if not isinstance(entry, dict):
            continue
        lines.append(f"[hosts.{_toml_escape_str(host_name)}]")
        for k in sorted(entry.keys()):
            v = entry[k]
            if v is None:
                continue
            lines.append(f"{_toml_format_key(k)} = {_toml_format_value(v)}")
        lines.append("")
    return "\n".join(lines)


def _load_all_hosts_toml(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    hosts_section = raw.get("hosts")
    if isinstance(hosts_section, dict):
        return {str(k): dict(v) for k, v in hosts_section.items() if isinstance(v, dict)}
    return {}


def get_host_config(host: str, *, config_path: Path | str | None = None) -> dict[str, Any]:
    """Read remembered metadata for `host` from ~/.config/difflens/hosts.toml."""
    path = get_hosts_config_path(config_path)
    all_hosts = _load_all_hosts_toml(path)
    return dict(all_hosts.get(host, {}))


def save_host_config(host: str, data: dict[str, Any], *, config_path: Path | str | None = None) -> None:
    """Persist per-host metadata (`python_path`, `difflens_available`, `last_checked`, etc.) atomically."""
    path = get_hosts_config_path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    all_hosts = _load_all_hosts_toml(path)
    merged = dict(all_hosts.get(host, {}))
    for k, v in data.items():
        if v is None:
            merged.pop(k, None)
        else:
            merged[k] = v
    all_hosts[host] = merged

    content = _dump_hosts_toml(all_hosts)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".hosts.toml.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# SSH execution & GPU probing
# ---------------------------------------------------------------------------


def run_ssh_command(
    host: str,
    remote_cmd: str,
    *,
    stdin_data: str | None = None,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    """Run a non-interactive SSH command on `host` (BatchMode=yes, ConnectTimeout=10)."""
    safe_host = validate_ssh_host(host)
    cmd = ["ssh", *SSH_BASE_ARGS, "--", safe_host, remote_cmd]
    return subprocess.run(
        cmd,
        input=stdin_data,
        capture_output=True,
        text=True,
        # A login banner can hold any bytes: never fail on text that is not valid UTF-8
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def parse_nvidia_smi_output(stdout: str) -> list[GpuInfo]:
    """Parse `nvidia-smi --query-gpu=index,name,memory.total,memory.free,memory.used --format=csv,noheader,nounits`."""
    gpus: list[GpuInfo] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            total_gb = round(float(parts[2]) / 1024.0, 2)
            free_gb = round(float(parts[3]) / 1024.0, 2)
            used_gb = round(float(parts[4]) / 1024.0, 2)
        except ValueError:
            continue
        gpus.append(
            GpuInfo(
                index=idx,
                name=name,
                total_vram_gb=total_gb,
                free_vram_gb=free_gb,
                used_vram_gb=used_gb,
                usable_vram_gb=compute_usable_vram_gb(free_gb),
                backend="cuda",
            )
        )
    return gpus


def probe_remote_gpus(host: str, *, timeout: int = 15) -> list[GpuInfo]:
    """Query GPUs on an SSH host via nvidia-smi."""
    cmd = (
        "nvidia-smi --query-gpu=index,name,memory.total,memory.free,memory.used "
        "--format=csv,noheader,nounits"
    )
    proc = run_ssh_command(host, cmd, timeout=timeout)
    if proc.returncode != 0:
        return []
    return parse_nvidia_smi_output(proc.stdout)


# ---------------------------------------------------------------------------
# Zero-VRAM, zero-dependency remote checkpoint probe
# ---------------------------------------------------------------------------

_REMOTE_CHECKPOINT_PROBE_SCRIPT = r"""
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path

def read_json(p: Path):
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None

def fingerprint_dir(path: Path, seen=None) -> str:
    h = hashlib.sha256()
    if not path.exists():
        h.update(f"missing:{path}".encode())
        return h.hexdigest()[:16]
    resolved = path.resolve()
    seen_set = set(seen or set())
    seen_set.add(resolved)
    if path.is_file():
        st = path.stat()
        h.update(f"file:{path.name}:{st.st_size}:{int(st.st_mtime)}".encode())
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
        if fp.is_file():
            h.update(name.encode())
            st = fp.stat()
            h.update(f":{st.st_size}:{st.st_mtime_ns}:".encode())
            h.update(fp.read_bytes())
    weight_files = sorted(
        p for p in path.iterdir()
        if p.is_file() and p.suffix in {".safetensors", ".bin", ".pt"}
    )
    for wf in weight_files:
        st = wf.stat()
        h.update(f"{wf.name}:{st.st_size}:{st.st_mtime_ns}:".encode())
        try:
            with wf.open("rb") as f:
                if st.st_size <= 4 * 1024 * 1024:
                    h.update(f.read())
                elif wf.suffix == ".safetensors" and st.st_size >= 8:
                    hdr_len = int.from_bytes(f.read(8), "little")
                    data_start = 8
                    header_dict = {}
                    if 0 < hdr_len <= min(st.st_size - 8, 16 * 1024 * 1024):
                        hdr_bytes = f.read(hdr_len)
                        h.update(hdr_bytes)
                        data_start = 8 + hdr_len
                        try:
                            header_dict = json.loads(hdr_bytes.decode("utf-8"))
                        except Exception:
                            header_dict = {}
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
                        for frac in range(16):
                            off = int((st.st_size - 4096) * frac / 15) if st.st_size > 4096 else 0
                            f.seek(off)
                            h.update(f.read(4096))
                else:
                    for frac in range(16):
                        off = int((st.st_size - 4096) * frac / 15) if st.st_size > 4096 else 0
                        f.seek(off)
                        h.update(f.read(4096))
        except OSError:
            pass
    adapter_cfg_path = path / "adapter_config.json"
    if adapter_cfg_path.is_file():
        effective_base = None
        try:
            adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
            effective_base = adapter_cfg.get("base_model_name_or_path")
        except Exception:
            effective_base = None
        if effective_base:
            h.update(f"base_ref:{effective_base}:".encode())
            bp = Path(os.path.expanduser(str(effective_base)))
            if bp.exists():
                bp_res = bp.resolve()
                if bp_res not in seen_set:
                    h.update(f"base_fp:{fingerprint_dir(bp_res, seen=seen_set)}:".encode())
    return h.hexdigest()[:16]

def inspect_safetensors(st_files):
    total_params = 0
    total_bytes = 0
    lora_b_max_abs = None
    lora_b_sq_sum = 0.0
    lora_b_seen = False
    corrupt_reasons = []

    for sf in st_files:
        try:
            sz = sf.stat().st_size
            if sz < 8:
                corrupt_reasons.append(f"{sf.name}: file too small ({sz} bytes < 8-byte header)")
                continue
            with sf.open("rb") as f:
                hdr_len = int.from_bytes(f.read(8), "little")
                if hdr_len <= 0:
                    corrupt_reasons.append(f"{sf.name}: invalid safetensors header length ({hdr_len})")
                    continue
                if 8 + hdr_len > sz:
                    corrupt_reasons.append(
                        f"{sf.name}: truncated header (requires {8 + hdr_len} bytes, file is {sz} bytes)"
                    )
                    continue
                if hdr_len > 128 * 1024 * 1024:
                    corrupt_reasons.append(f"{sf.name}: header too large ({hdr_len} bytes)")
                    continue
                try:
                    header = json.loads(f.read(hdr_len).decode("utf-8"))
                except Exception as exc:
                    corrupt_reasons.append(f"{sf.name}: corrupt JSON header ({exc})")
                    continue
                if not isinstance(header, dict):
                    corrupt_reasons.append(f"{sf.name}: header is not a JSON object")
                    continue
                data_start = 8 + hdr_len
                max_end = 0
                bad_offsets = False
                for name, meta in header.items():
                    if name == "__metadata__":
                        continue
                    if not isinstance(meta, dict) or "data_offsets" not in meta:
                        corrupt_reasons.append(f"{sf.name}: tensor '{name}' missing data_offsets")
                        bad_offsets = True
                        break
                    offsets = meta.get("data_offsets")
                    if (
                        not isinstance(offsets, list)
                        or len(offsets) != 2
                        or not all(isinstance(x, int) for x in offsets)
                        or offsets[0] < 0
                        or offsets[1] < offsets[0]
                    ):
                        corrupt_reasons.append(f"{sf.name}: tensor '{name}' invalid data_offsets")
                        bad_offsets = True
                        break
                    if offsets[1] > max_end:
                        max_end = offsets[1]
                if bad_offsets:
                    continue
                if data_start + max_end > sz:
                    corrupt_reasons.append(
                        f"{sf.name}: truncated tensor payload (requires {data_start + max_end} bytes, file is {sz} bytes)"
                    )
                    continue

                for name, meta in header.items():
                    if name == "__metadata__" or not isinstance(meta, dict):
                        continue
                    shape = meta.get("shape") or []
                    numel = 1
                    for dim in shape:
                        numel *= int(dim)
                    total_params += numel
                    offsets = meta.get("data_offsets")
                    if isinstance(offsets, list) and len(offsets) == 2:
                        total_bytes += max(0, int(offsets[1]) - int(offsets[0]))
                    if "lora_b" in name.lower() and isinstance(offsets, list) and len(offsets) == 2:
                        dtype = str(meta.get("dtype", "")).upper()
                        start, end = int(offsets[0]), int(offsets[1])
                        nbytes = end - start
                        if nbytes <= 0 or nbytes > 64 * 1024 * 1024:
                            continue
                        f.seek(data_start + start)
                        raw = f.read(nbytes)
                        vals = []
                        if dtype == "F32":
                            cnt = len(raw) // 4
                            vals = struct.unpack(f"<{cnt}f", raw[: cnt * 4])
                        elif dtype == "F64":
                            cnt = len(raw) // 8
                            vals = struct.unpack(f"<{cnt}d", raw[: cnt * 8])
                        elif dtype == "F16":
                            cnt = len(raw) // 2
                            vals = struct.unpack(f"<{cnt}e", raw[: cnt * 2])
                        elif dtype == "BF16":
                            cnt = len(raw) // 2
                            u16s = struct.unpack(f"<{cnt}H", raw[: cnt * 2])
                            buf = struct.pack(f"<{cnt}I", *(u << 16 for u in u16s))
                            vals = struct.unpack(f"<{cnt}f", buf)
                        if vals:
                            lora_b_seen = True
                            local_max = max(abs(v) for v in vals if math.isfinite(v))
                            if lora_b_max_abs is None or local_max > lora_b_max_abs:
                                lora_b_max_abs = local_max
                            lora_b_sq_sum += sum(v * v for v in vals if math.isfinite(v))
        except Exception as exc:
            corrupt_reasons.append(f"{sf.name}: read error ({exc})")
            continue

    lora_b_l2 = math.sqrt(lora_b_sq_sum) if lora_b_seen else None
    return total_params, total_bytes, lora_b_max_abs, lora_b_l2, corrupt_reasons

def main():
    raw_path = sys.argv[1]
    path = Path(os.path.expanduser(raw_path))
    result = {
        "exists": path.exists(),
        "resolved_path": str(path),
        "format": "unknown",
        "architecture": None,
        "model_type": None,
        "num_hidden_layers": None,
        "hidden_size": None,
        "vocab_size": None,
        "estimated_params_b": None,
        "estimated_vram_gb": None,
        "has_chat_template": None,
        "chat_template_hash": None,
        "bos_token_id": None,
        "eos_token_id": None,
        "pad_token_id": None,
        "added_tokens": [],
        "base_model_name_or_path": None,
        "lora_r": None,
        "lora_alpha": None,
        "lora_target_modules": [],
        "lora_modules_to_save": [],
        "lora_b_max_abs": None,
        "lora_b_l2_norm": None,
        "fingerprint": fingerprint_dir(path),
    }
    if not path.exists():
        print(json.dumps(result))
        return

    names = [p.name for p in path.iterdir()] if path.is_dir() else [path.name]
    lower_names = [n.lower() for n in names]

    has_fsdp = any(
        n.endswith(".distcp")
        or n == ".metadata"
        or n == "fsdp_config.json"
        or n.startswith("model_world_size_")
        or n.startswith("pytorch_model_fsdp")
        for n in lower_names
    )
    has_ds_shards = any(
        n.startswith("zero_pp_rank_")
        or n.startswith("bf16_zero_pp_rank_")
        or n.startswith("fp32_zero_pp_rank_")
        or n.startswith("mp_rank_")
        for n in lower_names
    )

    cfg = read_json(path / "config.json") if path.is_dir() else None
    adapter_cfg = read_json(path / "adapter_config.json") if path.is_dir() else None
    # A LoRA adapter without tokenizer files uses the tokenizer and chat template of its base model
    tok_dir = path
    if isinstance(adapter_cfg, dict) and not any(
        (path / n).is_file()
        for n in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json", "spiece.model")
    ):
        tok_base = (sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None) or adapter_cfg.get("base_model_name_or_path")
        if tok_base:
            base_dir = Path(os.path.expanduser(str(tok_base)))
            # A Hub base is not inspected here, so its template stays unknown (None)
            tok_dir = base_dir if base_dir.is_dir() else None
    tok_cfg = read_json(tok_dir / "tokenizer_config.json") if tok_dir is not None and tok_dir.is_dir() else None
    special_map = read_json(tok_dir / "special_tokens_map.json") if tok_dir is not None and tok_dir.is_dir() else None
    added_tok = read_json(tok_dir / "added_tokens.json") if tok_dir is not None and tok_dir.is_dir() else None
    tok_json = read_json(tok_dir / "tokenizer.json") if tok_dir is not None and tok_dir.is_dir() else None
    result["tokenizer_inspected"] = any(x is not None for x in (tok_cfg, special_map, added_tok, tok_json))

    st_files = sorted(path.glob("*.safetensors")) if path.is_dir() else []
    bin_files = sorted(list(path.glob("*.bin")) + list(path.glob("*.pt"))) if path.is_dir() else []
    merged_bin_files = [
        f for f in bin_files
        if not (
            f.name.lower().startswith("zero_pp_rank_")
            or f.name.lower().startswith("bf16_zero_pp_rank_")
            or f.name.lower().startswith("fp32_zero_pp_rank_")
            or f.name.lower().startswith("mp_rank_")
        )
    ]
    has_merged_weights = bool(st_files) or bool(merged_bin_files)
    has_ds = has_ds_shards and not has_merged_weights

    if adapter_cfg is not None:
        result["format"] = "lora_adapter"
    elif has_fsdp:
        result["format"] = "fsdp_unmerged"
    elif has_ds:
        result["format"] = "deepspeed_unmerged"
    elif st_files:
        result["format"] = "hf_safetensors"
    elif merged_bin_files:
        result["format"] = "hf_pytorch"

    if isinstance(cfg, dict):
        archs = cfg.get("architectures")
        if isinstance(archs, list) and archs:
            result["architecture"] = str(archs[0])
        result["model_type"] = cfg.get("model_type")
        result["num_hidden_layers"] = cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers")
        result["hidden_size"] = cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model")
        result["vocab_size"] = cfg.get("vocab_size")
        result["bos_token_id"] = cfg.get("bos_token_id")
        result["eos_token_id"] = cfg.get("eos_token_id")
        result["pad_token_id"] = cfg.get("pad_token_id")

    if isinstance(adapter_cfg, dict):
        result["base_model_name_or_path"] = adapter_cfg.get("base_model_name_or_path")
        result["lora_r"] = adapter_cfg.get("r")
        result["lora_alpha"] = adapter_cfg.get("lora_alpha")
        raw_bias = adapter_cfg.get("bias")
        result["lora_bias"] = str(raw_bias).strip().lower() if raw_bias is not None else "none"
        raw_rev = adapter_cfg.get("revision")
        result["adapter_base_revision"] = str(raw_rev).strip() if raw_rev is not None and str(raw_rev).strip() else None
        tmods = adapter_cfg.get("target_modules")
        if isinstance(tmods, list):
            result["lora_target_modules"] = [str(m) for m in tmods]
        elif isinstance(tmods, str):
            result["lora_target_modules"] = [tmods]
        mts = adapter_cfg.get("modules_to_save")
        if isinstance(mts, list):
            result["lora_modules_to_save"] = [str(m) for m in mts]

        # Resolve remote base model config for accurate LoRA VRAM estimation (P1-4)
        base_override = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None
        eff_base = base_override or adapter_cfg.get("base_model_name_or_path")
        if eff_base:
            result["base_model_name_or_path"] = eff_base
            bp = Path(os.path.expanduser(str(eff_base)))
            if bp.is_dir():
                base_cfg = read_json(bp / "config.json")
                if isinstance(base_cfg, dict):
                    if result["architecture"] is None:
                        archs = base_cfg.get("architectures")
                        if isinstance(archs, list) and archs:
                            result["architecture"] = str(archs[0])
                    if result["model_type"] is None:
                        result["model_type"] = base_cfg.get("model_type")
                    if result["num_hidden_layers"] is None:
                        result["num_hidden_layers"] = base_cfg.get("num_hidden_layers") or base_cfg.get("n_layer") or base_cfg.get("num_layers")
                    if result["hidden_size"] is None:
                        result["hidden_size"] = base_cfg.get("hidden_size") or base_cfg.get("n_embd") or base_cfg.get("d_model")
                    if result["vocab_size"] is None:
                        result["vocab_size"] = base_cfg.get("vocab_size")
                if base_override:
                    # Include explicit base override in fingerprint (P1-6)
                    result["fingerprint"] = hashlib.sha256(
                        f"{result['fingerprint']}:base_override:{fingerprint_dir(bp)}".encode("utf-8")
                    ).hexdigest()[:16]

    if isinstance(tok_cfg, dict):
        ct = tok_cfg.get("chat_template")
        result["has_chat_template"] = bool(ct)
        if ct:
            ct_str = ct if isinstance(ct, str) else json.dumps(ct, sort_keys=True)
            result["chat_template_hash"] = hashlib.sha256(ct_str.encode("utf-8")).hexdigest()[:16]
        if result["bos_token_id"] is None and isinstance(tok_cfg.get("bos_token_id"), (int, list)):
            result["bos_token_id"] = tok_cfg.get("bos_token_id")
        if result["eos_token_id"] is None and isinstance(tok_cfg.get("eos_token_id"), (int, list)):
            result["eos_token_id"] = tok_cfg.get("eos_token_id")
        if result["pad_token_id"] is None and isinstance(tok_cfg.get("pad_token_id"), int):
            result["pad_token_id"] = tok_cfg.get("pad_token_id")

    def _extract_tok_str(val):
        if isinstance(val, str):
            return val
        if isinstance(val, dict) and isinstance(val.get("content"), str):
            return val["content"]
        return None

    def _norm_tok_list(val):
        if val is None:
            return []
        if isinstance(val, str):
            return [val]
        if isinstance(val, dict):
            out = []
            for v in val.values():
                t = _extract_tok_str(v)
                if t is not None:
                    out.append(t)
            return out
        if isinstance(val, list):
            return [_extract_tok_str(x) or str(x) for x in val]
        return []

    added = set()
    if isinstance(added_tok, dict):
        added.update(str(k) for k in added_tok.keys())
    if isinstance(tok_cfg, dict):
        atd = tok_cfg.get("added_tokens_decoder")
        if isinstance(atd, dict):
            for entry in atd.values():
                if isinstance(entry, dict) and isinstance(entry.get("content"), str):
                    added.add(entry["content"])
        added.update(_norm_tok_list(tok_cfg.get("additional_special_tokens")))
        added.update(_norm_tok_list(tok_cfg.get("extra_special_tokens")))
    if isinstance(special_map, dict):
        added.update(_norm_tok_list(special_map.get("additional_special_tokens")))
    if isinstance(tok_json, dict) and isinstance(tok_json.get("added_tokens"), list):
        for entry in tok_json["added_tokens"]:
            if isinstance(entry, dict) and isinstance(entry.get("content"), str):
                added.add(entry["content"])
    result["added_tokens"] = sorted(added)

    if not result["has_chat_template"] and tok_dir is not None and (tok_dir / "chat_template.jinja").is_file():
        try:
            ct_str = (tok_dir / "chat_template.jinja").read_text(encoding="utf-8")
            if ct_str.strip():
                result["has_chat_template"] = True
                result["chat_template_hash"] = hashlib.sha256(ct_str.encode("utf-8")).hexdigest()[:16]
        except OSError:
            pass

    corrupt_reasons = []
    if st_files:
        total_params, total_bytes, lora_b_max_abs, lora_b_l2, st_corrupt = inspect_safetensors(st_files)
        corrupt_reasons.extend(st_corrupt)
        # Never use tiny adapter weight bytes as full-model VRAM for LoRAs (P1-4)
        if result["format"] != "lora_adapter":
            if total_params > 0:
                result["estimated_params_b"] = round(total_params / 1e9, 4)
            if total_bytes > 0:
                result["estimated_vram_gb"] = round((total_bytes / (1024 ** 3)) * 1.15, 2)
        if lora_b_max_abs is not None:
            result["lora_b_max_abs"] = float(lora_b_max_abs)
        if lora_b_l2 is not None:
            result["lora_b_l2_norm"] = float(lora_b_l2)

    if path.is_dir():
        for idx_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            idx_data = read_json(path / idx_name)
            if isinstance(idx_data, dict) and isinstance(idx_data.get("weight_map"), dict):
                referenced = sorted(set(str(v) for v in idx_data["weight_map"].values()))
                missing = [s for s in referenced if not (path / s).is_file()]
                if missing:
                    corrupt_reasons.append(f"missing shard(s) in {idx_name}: {', '.join(missing[:5])}")

    if corrupt_reasons:
        result["format"] = "unknown"
        result["architecture"] = f"CORRUPT:{'; '.join(corrupt_reasons)}"

    if result["estimated_params_b"] is None and result["num_hidden_layers"] and result["hidden_size"]:
        L = int(result["num_hidden_layers"])
        H = int(result["hidden_size"])
        V = int(result["vocab_size"] or 32000)
        est = (L * 12 * H * H + 2 * V * H) / 1e9
        result["estimated_params_b"] = round(est, 4)
        result["estimated_vram_gb"] = round(est * 2.0 * 1.15, 2)

    print(json.dumps(result))

if __name__ == "__main__":
    main()
"""


def probe_remote_checkpoint(
    host: str,
    remote_path: str | ModelRef,
    *,
    dtype: str = "bf16",
    timeout: int = 30,
) -> CheckpointInspectInfo:
    """Inspect a checkpoint on an SSH host with zero VRAM and zero remote difflens dependency."""
    ref_in = remote_path if isinstance(remote_path, ModelRef) else None
    path_str = ref_in.path if ref_in is not None else str(remote_path)
    base_arg = (ref_in.base_model or "") if ref_in is not None else ""
    remote_cmd = (
        f"python3 - {shlex.quote(path_str)} {shlex.quote(base_arg)}"
        if base_arg
        else f"python3 - {shlex.quote(path_str)}"
    )
    proc = run_ssh_command(
        host,
        remote_cmd,
        stdin_data=_REMOTE_CHECKPOINT_PROBE_SCRIPT,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Remote checkpoint probe failed on '{host}:{path_str}': {err}")

    stdout = proc.stdout.strip()
    # Grab last valid JSON line in case SSH printed a banner before stdout
    data: dict[str, Any] | None = None
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                data = parsed
                break
        except json.JSONDecodeError:
            continue

    if data is None:
        raise RuntimeError(f"Remote checkpoint probe returned non-JSON output on '{host}': {stdout[:300]}")

    is_lora = data.get("format") == "lora_adapter"
    base_model = data.get("base_model_name_or_path") or (ref_in.base_model if ref_in else None)
    ref = ModelRef(
        raw=ref_in.raw if ref_in is not None else f"{host}:{path_str}",
        kind="ssh",
        host=host,
        path=path_str,
        base_model=base_model,
        is_lora=is_lora,
        revision=ref_in.revision if ref_in else None,
    )

    # Adjust estimated VRAM for requested dtype when params are known
    est_params_b = data.get("estimated_params_b")
    est_vram_gb = data.get("estimated_vram_gb")
    if isinstance(est_params_b, (int, float)) and est_params_b > 0:
        bpp_map = {
            "bf16": 2.2,
            "bfloat16": 2.2,
            "fp16": 2.2,
            "float16": 2.2,
            "fp32": 4.4,
            "float32": 4.4,
            "int8": 1.2,
            "8bit": 1.2,
            "int4": 0.7,
            "4bit": 0.7,
            "nf4": 0.7,
        }
        bpp = bpp_map.get(dtype.lower())
        if bpp is not None:
            est_vram_gb = round((est_params_b * 1e9 * bpp) / (1024**3) + (0.25 if est_params_b >= 0.05 else 0.05), 2)

    return CheckpointInspectInfo(
        ref=ref,
        exists=bool(data.get("exists", False)),
        format=data.get("format", "unknown"),
        architecture=data.get("architecture"),
        model_type=data.get("model_type"),
        num_hidden_layers=data.get("num_hidden_layers"),
        hidden_size=data.get("hidden_size"),
        vocab_size=data.get("vocab_size"),
        estimated_params_b=est_params_b,
        estimated_vram_gb=est_vram_gb,
        has_chat_template=data.get("has_chat_template"),
        chat_template_hash=data.get("chat_template_hash"),
        bos_token_id=data.get("bos_token_id"),
        eos_token_id=data.get("eos_token_id"),
        pad_token_id=data.get("pad_token_id"),
        added_tokens=list(data.get("added_tokens") or []),
        tokenizer_inspected=data.get("tokenizer_inspected"),
        base_model_name_or_path=base_model,
        lora_r=data.get("lora_r"),
        lora_alpha=data.get("lora_alpha"),
        lora_target_modules=list(data.get("lora_target_modules") or []),
        lora_modules_to_save=list(data.get("lora_modules_to_save") or []),
        lora_bias=data.get("lora_bias"),
        adapter_base_revision=data.get("adapter_base_revision"),
        lora_b_max_abs=data.get("lora_b_max_abs"),
        lora_b_l2_norm=data.get("lora_b_l2_norm"),
        fingerprint=data.get("fingerprint"),
    )


# ---------------------------------------------------------------------------
# Local & remote directory browser (with checkpoint detection)
# ---------------------------------------------------------------------------

_REMOTE_BROWSE_SCRIPT = r"""
import json
import os
import sys
from pathlib import Path

def main():
    raw = sys.argv[1] if len(sys.argv) > 1 else "~"
    root = Path(os.path.expanduser(raw)).resolve()
    entries = []
    if not root.is_dir():
        print(json.dumps(entries))
        return
    try:
        children = sorted(root.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        children = []
    for child in children:
        try:
            if not child.is_dir():
                continue
            has_cfg = (child / "config.json").is_file()
            has_adapter = (child / "adapter_config.json").is_file()
            entries.append({
                "name": child.name,
                "path": str(child),
                "is_dir": True,
                "is_checkpoint": has_cfg or has_adapter,
                "is_lora": has_adapter,
                "has_config": has_cfg,
                "has_adapter_config": has_adapter,
            })
        except OSError:
            continue
    print(json.dumps(entries))

if __name__ == "__main__":
    main()
"""


MAX_BROWSE_CONFIG_BYTES = 16 * 1024 * 1024  # matches model_catalog.MAX_JSON_BYTES


def _is_ml_config(cfg_data: Any) -> bool:
    return isinstance(cfg_data, dict) and (
        "model_type" in cfg_data
        or "architectures" in cfg_data
        or "num_hidden_layers" in cfg_data
        or "hidden_size" in cfg_data
    )


def browse_remote_dir(
    host: str | None,
    path: str = "~",
    *,
    inspect_config: bool = True,
    max_config_bytes: int = MAX_BROWSE_CONFIG_BYTES,
) -> list[dict[str, Any]]:
    """List directories on local (`host is None or host == 'local'`) or remote SSH host with checkpoint detection."""
    if host is None or host in {"", "local", "localhost"}:
        root = Path(os.path.expanduser(path)).resolve()
        if not root.is_dir():
            return []
        entries: list[dict[str, Any]] = []
        try:
            children = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return []
        for child in children:
            try:
                if not child.is_dir():
                    continue
                cfg_path = child / "config.json"
                has_cfg = cfg_path.is_file()
                has_adapter = (child / "adapter_config.json").is_file()
                if not inspect_config:
                    is_ml_cfg = has_cfg
                else:
                    is_ml_cfg = False
                    if has_cfg:
                        try:
                            if cfg_path.stat().st_size <= max_config_bytes:
                                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                                if _is_ml_config(cfg_data):
                                    is_ml_cfg = True
                        except Exception:
                            is_ml_cfg = False
                entries.append(
                    {
                        "name": child.name,
                        "path": str(child),
                        "is_dir": True,
                        "is_checkpoint": is_ml_cfg or has_adapter,
                        "is_lora": has_adapter,
                        "has_config": is_ml_cfg,
                        "has_adapter_config": has_adapter,
                    }
                )
            except OSError:
                continue
        return entries

    remote_cmd = f"python3 - {shlex.quote(path)}"
    proc = run_ssh_command(host, remote_cmd, stdin_data=_REMOTE_BROWSE_SCRIPT, timeout=20)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Failed to browse '{host}:{path}': {err}")
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            continue
    return []


# ---------------------------------------------------------------------------
# Local & remote host doctor
# ---------------------------------------------------------------------------

_REMOTE_DOCTOR_SCRIPT = r"""
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

def probe_python(py_exe: str):
    code = (
        "import importlib.metadata, importlib.util, json, sys; "
        "pkgs = {}; "
        "\nfor name in ('torch', 'transformers', 'peft', 'difflens'):\n"
        "    spec = importlib.util.find_spec(name)\n"
        "    if spec is None:\n"
        "        pkgs[name] = None\n"
        "    else:\n"
        "        try:\n"
        "            pkgs[name] = importlib.metadata.version(name)\n"
        "        except Exception:\n"
        "            pkgs[name] = 'installed'\n"
        "print(json.dumps({'python_path': sys.executable, 'python_version': sys.version.split()[0], 'packages': pkgs}))"
    )
    try:
        p = subprocess.run([py_exe, "-c", code], capture_output=True, text=True, timeout=10, check=False)
        if p.returncode == 0:
            for ln in reversed(p.stdout.strip().splitlines()):
                try:
                    d = json.loads(ln)
                    if isinstance(d, dict) and "packages" in d:
                        return d
                except Exception:
                    continue
    except Exception:
        pass
    return None

def main():
    hint = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None
    candidates = []
    if hint:
        candidates.append(hint)
    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        candidates.append(str(Path(venv) / "bin" / "python"))
    home = Path.home()
    for rel in [
        ".venv/bin/python",
        "venv/bin/python",
    ]:
        candidates.append(str(home / rel))
    uv_tool_dir = os.environ.get("UV_TOOL_DIR")
    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    if uv_tool_dir:
        uv_python = Path(os.path.expanduser(uv_tool_dir)) / "difflens" / "bin" / "python"
    elif xdg_data_home:
        uv_python = Path(os.path.expanduser(xdg_data_home)) / "uv" / "tools" / "difflens" / "bin" / "python"
    else:
        uv_python = home / ".local" / "share" / "uv" / "tools" / "difflens" / "bin" / "python"
    candidates.append(str(uv_python))
    for rel in [
        ".local/bin/python3",
        "miniconda3/bin/python",
        "anaconda3/bin/python",
    ]:
        candidates.append(str(home / rel))
    for name in ("python3", "python"):
        w = shutil.which(name)
        if w:
            candidates.append(w)
    candidates.append(sys.executable)

    seen = set()
    best = None
    best_score = -1
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        if not Path(cand).is_file():
            continue
        info = probe_python(cand)
        if info is None:
            continue
        pkgs = info.get("packages") or {}
        score = (
            (4 if pkgs.get("difflens") else 0)
            + (2 if pkgs.get("torch") else 0)
            + (1 if pkgs.get("transformers") else 0)
            + (1 if pkgs.get("peft") else 0)
        )
        if score > best_score:
            best_score = score
            best = info
            if score >= 8:
                break

    free_disk_gb = None
    try:
        du = shutil.disk_usage(str(home))
        free_disk_gb = round(du.free / (1024 ** 3), 2)
    except OSError:
        pass

    gpu_csv = ""
    if shutil.which("nvidia-smi"):
        try:
            gp = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total,memory.free,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if gp.returncode == 0:
                gpu_csv = gp.stdout
        except Exception:
            pass

    out = {
        "python_path": best["python_path"] if best else sys.executable,
        "python_version": best["python_version"] if best else sys.version.split()[0],
        "packages": best["packages"] if best else {},
        "free_disk_gb": free_disk_gb,
        "nvidia_smi_csv": gpu_csv,
    }
    print(json.dumps(out))

if __name__ == "__main__":
    main()
"""


def _check_local_packages() -> dict[str, str | None]:
    pkgs: dict[str, str | None] = {}
    for name in ("torch", "transformers", "peft", "difflens"):
        if importlib.util.find_spec(name) is None:
            pkgs[name] = None
        else:
            try:
                pkgs[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pkgs[name] = "installed"
    return pkgs


def _probe_local_gpus() -> list[GpuInfo]:
    """Detect local GPUs with the same probe as preflight, so `doctor` and `check` report the same VRAM."""
    try:
        from difflens.preflight import detect_local_gpus

        return detect_local_gpus()
    except Exception:
        return []


def doctor_host(
    host: str | None = None,
    *,
    hosts_config_path: Path | str | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Diagnose local or remote SSH host readiness (Python, packages, disk, GPUs)."""
    if host is None or host in {"", "local"}:
        pkgs = _check_local_packages()
        free_disk_gb: float | None = None
        try:
            du = shutil.disk_usage(str(Path.home()))
            free_disk_gb = round(du.free / (1024**3), 2)
        except OSError:
            pass
        gpus = _probe_local_gpus()
        torch_avail = bool(pkgs.get("torch"))
        transformers_avail = bool(pkgs.get("transformers"))
        difflens_avail = bool(pkgs.get("difflens"))
        missing = [name for name in ("torch", "transformers", "difflens") if not pkgs.get(name)]
        ok = bool(sys.executable and torch_avail and transformers_avail and difflens_avail)
        return {
            "ok": ok,
            "host": "local",
            "reachable": True,
            "error": None if ok else f"Missing required packages: {', '.join(missing)}",
            "missing": missing,
            "python_path": sys.executable,
            "python_version": sys.version.split()[0],
            "packages": pkgs,
            "difflens_available": difflens_avail,
            "free_disk_gb": free_disk_gb,
            "gpus": [g.model_dump() for g in gpus],
        }

    safe_host = validate_ssh_host(host)
    saved = get_host_config(safe_host, config_path=hosts_config_path)
    hint = str(saved.get("python_path") or "")
    remote_cmd = f"python3 - {shlex.quote(hint)}"
    try:
        proc = run_ssh_command(safe_host, remote_cmd, stdin_data=_REMOTE_DOCTOR_SCRIPT, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "host": safe_host,
            "reachable": False,
            "error": f"SSH connection to '{safe_host}' timed out after {timeout}s",
            "missing": ["torch", "transformers", "difflens"],
            "python_path": None,
            "python_version": None,
            "packages": {},
            "difflens_available": False,
            "free_disk_gb": None,
            "gpus": [],
        }

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"ssh exited with code {proc.returncode}").strip()
        return {
            "ok": False,
            "host": safe_host,
            "reachable": False,
            "error": err,
            "missing": ["torch", "transformers", "difflens"],
            "python_path": None,
            "python_version": None,
            "packages": {},
            "difflens_available": False,
            "free_disk_gb": None,
            "gpus": [],
        }

    data: dict[str, Any] | None = None
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict) and "python_path" in parsed:
                data = parsed
                break
        except json.JSONDecodeError:
            continue

    if data is None:
        return {
            "ok": False,
            "host": safe_host,
            "reachable": False,
            "error": f"Unexpected doctor output from '{safe_host}': {proc.stdout[:200]}",
            "missing": ["torch", "transformers", "difflens"],
            "python_path": None,
            "python_version": None,
            "packages": {},
            "difflens_available": False,
            "free_disk_gb": None,
            "gpus": [],
        }

    pkgs = dict(data.get("packages") or {})
    py_path = data.get("python_path")
    torch_avail = bool(pkgs.get("torch"))
    transformers_avail = bool(pkgs.get("transformers"))
    difflens_avail = bool(pkgs.get("difflens"))
    missing = [name for name in ("torch", "transformers", "difflens") if not pkgs.get(name)]
    ok = bool(py_path and torch_avail and transformers_avail and difflens_avail)
    gpus = parse_nvidia_smi_output(str(data.get("nvidia_smi_csv") or ""))

    if py_path:
        save_host_config(
            safe_host,
            {
                "python_path": str(py_path),
                "difflens_available": difflens_avail,
                "last_checked": utcnow_iso(),
            },
            config_path=hosts_config_path,
        )

    err_msg: str | None = None
    if not py_path:
        err_msg = "No Python interpreter found on remote host"
    elif missing:
        err_msg = f"Missing required packages on '{safe_host}': {', '.join(missing)}"

    return {
        "ok": ok,
        "host": safe_host,
        "reachable": True,
        "error": err_msg,
        "missing": missing,
        "python_path": py_path,
        "python_version": data.get("python_version"),
        "packages": pkgs,
        "difflens_available": difflens_avail,
        "free_disk_gb": data.get("free_disk_gb"),
        "gpus": [g.model_dump() for g in gpus],
    }


# ---------------------------------------------------------------------------
# Streaming remote diff worker execution over SSH
# ---------------------------------------------------------------------------


class RemoteWorkerError(RuntimeError):
    """Raised when the remote DiffLens worker fails or returns an error event."""

    def __init__(self, message: str, structured: StructuredError | None = None) -> None:
        super().__init__(message)
        self.structured = structured


def _stop_process(proc: subprocess.Popen[str], *, grace_sec: float = 5.0) -> int:
    """Terminate `proc`, kill it if it does not stop in time, and reap it."""
    proc.terminate()
    try:
        return proc.wait(timeout=grace_sec)
    except subprocess.TimeoutExpired:
        proc.kill()
        return proc.wait()


def run_remote_diff_job(
    host: str,
    payload: dict[str, Any],
    on_event: Callable[[dict[str, Any]], None] | None = None,
    *,
    python_path: str | None = None,
    hosts_config_path: Path | str | None = None,
) -> RunBundle:
    """Run `python -m difflens.remote.worker` over SSH, streaming JSONL events in real time."""
    safe_host = validate_ssh_host(host)
    py = python_path
    if not py:
        saved = get_host_config(safe_host, config_path=hosts_config_path)
        py = saved.get("python_path")
    if not py:
        doc = doctor_host(safe_host, hosts_config_path=hosts_config_path)
        if not doc.get("reachable"):
            raise RemoteWorkerError(
                f"Cannot reach SSH host '{safe_host}': {doc.get('error') or 'unreachable'}",
                structured=StructuredError(
                    error_code="SSH_UNREACHABLE",
                    message=f"Cannot reach SSH host '{safe_host}'",
                    details={"host": safe_host, "error": doc.get("error")},
                ),
            )
        py = doc.get("python_path") or "python3"

    remote_cmd = f"{shlex.quote(str(py))} -m difflens.remote.worker"
    cmd = ["ssh", *SSH_BASE_ARGS, "--", safe_host, remote_cmd]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    assert proc.stdin is not None
    assert proc.stdout is not None
    assert proc.stderr is not None

    # Drain stderr concurrently in a daemon thread with a bounded 64KB ring buffer
    # so large progress-bar output on stderr never deadlocks the stdout/stderr pipes.
    max_stderr_chars = 65536
    stderr_chunks: list[str] = []
    stderr_len = 0

    def _drain_stderr() -> None:
        nonlocal stderr_len
        try:
            while True:
                chunk = proc.stderr.read(4096)  # type: ignore[union-attr]
                if not chunk:
                    break
                stderr_chunks.append(chunk)
                stderr_len += len(chunk)
                while stderr_len > max_stderr_chars * 2 and len(stderr_chunks) > 1:
                    dropped = stderr_chunks.pop(0)
                    stderr_len -= len(dropped)
        except (OSError, ValueError):
            pass  # The pipe was closed during a read

    stderr_thread = threading.Thread(target=_drain_stderr, name="difflens-ssh-stderr", daemon=True)
    stderr_thread.start()

    final_bundle: RunBundle | None = None
    worker_error: RemoteWorkerError | None = None
    stream_finished = False

    try:
        # Keep stdin open while worker executes so remote worker's stdin-EOF watchdog
        # detects unexpected SSH disconnects and exits cleanly instead of leaking VRAM.
        try:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
        except BrokenPipeError:
            pass  # `ssh` already exited: its stderr and exit code below give the reason

        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(evt, dict):
                continue

            if on_event is not None:
                on_event(evt)

            etype = evt.get("event")
            if etype == "complete" and "bundle" in evt:
                final_bundle = RunBundle.model_validate(evt["bundle"])
            elif etype == "error":
                err_obj = evt.get("error")
                structured: StructuredError | None = None
                if isinstance(err_obj, dict):
                    try:
                        structured = StructuredError.model_validate(err_obj)
                    except Exception:
                        structured = None
                msg = str(
                    evt.get("message")
                    or (structured.message if structured else None)
                    or "Remote worker returned an error"
                )
                worker_error = RemoteWorkerError(msg, structured=structured)
        stream_finished = True
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        if stream_finished:
            returncode = proc.wait()
        else:
            returncode = _stop_process(proc)
        stderr_thread.join(timeout=5.0)
        proc.stdout.close()
        # Closing a pipe that another thread still reads from would block
        if not stderr_thread.is_alive():
            proc.stderr.close()

    stderr_text = "".join(stderr_chunks)[-max_stderr_chars:].strip()

    if worker_error is not None:
        raise worker_error
    if final_bundle is not None:
        return final_bundle

    raise RemoteWorkerError(
        f"Remote worker on '{safe_host}' exited with code {returncode} without completing: {stderr_text}",
        structured=StructuredError(
            error_code="REMOTE_WORKER_FAILED",
            message=f"Remote worker on '{safe_host}' exited with code {returncode}",
            details={"host": safe_host, "returncode": returncode, "stderr": stderr_text[:1000]},
        ),
    )
