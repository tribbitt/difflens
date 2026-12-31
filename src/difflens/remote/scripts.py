"""Embedded zero-dependency Python scripts sent over SSH stdin to remote hosts."""

from __future__ import annotations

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
