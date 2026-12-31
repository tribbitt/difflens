"""SSH config parsing (~/.ssh/config) and per-host metadata (~/.config/difflens/hosts.toml)."""

from __future__ import annotations

import glob
import os
import shlex
import tempfile
import tomllib
from pathlib import Path
from typing import Any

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
