"""Unit tests for Pillar 1 (preflight.py) and Pillar 2a (results_diff.py)."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from safetensors.numpy import save_file

from difflens.checks import (
    evaluate_check,
    evaluate_checks,
    load_suite,
    pin_prompt_to_suite,
    summarize_coverage_and_verdict,
)
from difflens.preflight import (
    detect_local_gpus,
    inspect_local_checkpoint,
    run_preflight,
)
from difflens.results_diff import load_results_jsonl, run_results_diff
from difflens.schemas import (
    CheckSpec,
    GpuInfo,
    PreflightReport,
    PromptDiffResult,
    PromptItem,
    RunBundle,
)
from difflens.specs import (
    check_checkpoints_unchanged,
    fingerprint_hub_model,
    fingerprint_model_ref,
    parse_model_ref,
)


# ---------------------------------------------------------------------------
# Helpers to build synthetic checkpoints on disk (zero VRAM, milliseconds)
# ---------------------------------------------------------------------------


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _make_hf_safetensors_ckpt(
    ckpt_dir: Path,
    *,
    num_layers: int = 32,
    hidden_size: int = 4096,
    intermediate_size: int = 11008,
    vocab_size: int = 32000,
    bos_token_id: int = 1,
    eos_token_id: int | list[int] = 2,
    pad_token_id: int | None = 0,
    chat_template: str | None = "{% for m in messages %}{{ m.content }}{% endfor %}",
    add_bos_token: bool = False,
    added_tokens: dict[str, int] | None = None,
    weight_seed: int = 0,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        ckpt_dir / "config.json",
        {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": num_layers,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": vocab_size,
            "bos_token_id": bos_token_id,
            "eos_token_id": eos_token_id,
            "pad_token_id": pad_token_id,
            "tie_word_embeddings": False,
        },
    )
    tok_cfg: dict[str, Any] = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "pad_token": "<pad>",
        "add_bos_token": add_bos_token,
    }
    if chat_template is not None:
        tok_cfg["chat_template"] = chat_template
    _write_json(ckpt_dir / "tokenizer_config.json", tok_cfg)
    if added_tokens:
        _write_json(ckpt_dir / "added_tokens.json", added_tokens)

    rng = np.random.default_rng(weight_seed)
    tensors = {
        "model.embed_tokens.weight": rng.normal(size=(8, 8)).astype(np.float32),
        "lm_head.weight": rng.normal(size=(8, 8)).astype(np.float32),
    }
    save_file(tensors, str(ckpt_dir / "model.safetensors"))
    return ckpt_dir


def _make_lora_ckpt(
    ckpt_dir: Path,
    *,
    base_model: str,
    r: int = 16,
    lora_alpha: float = 32.0,
    zero_lora_b: bool = False,
    bf16_raw: bool = False,
    modules_to_save: list[str] | None = None,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        ckpt_dir / "adapter_config.json",
        {
            "peft_type": "LORA",
            "r": r,
            "lora_alpha": lora_alpha,
            "target_modules": ["q_proj", "v_proj"],
            "modules_to_save": list(modules_to_save) if modules_to_save is not None else [],
            "base_model_name_or_path": base_model,
        },
    )
    lora_a = np.ones((4, 8), dtype=np.float32) * 0.1
    lora_b = np.zeros((8, 4), dtype=np.float32) if zero_lora_b else np.full((8, 4), 0.25, dtype=np.float32)

    if bf16_raw:
        # Write a valid raw BF16 safetensors file without requiring torch
        def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
            u32 = arr.astype("<f4").view("<u4")
            return (u32 >> 16).astype("<u2").tobytes()

        b_a = f32_to_bf16_bytes(lora_a)
        b_b = f32_to_bf16_bytes(lora_b)
        header = {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": {
                "dtype": "BF16",
                "shape": list(lora_a.shape),
                "data_offsets": [0, len(b_a)],
            },
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": {
                "dtype": "BF16",
                "shape": list(lora_b.shape),
                "data_offsets": [len(b_a), len(b_a) + len(b_b)],
            },
        }
        hdr_bytes = json.dumps(header).encode("utf-8")
        (ckpt_dir / "adapter_model.safetensors").write_bytes(
            struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b_a + b_b
        )
    else:
        save_file(
            {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": lora_a,
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": lora_b,
            },
            str(ckpt_dir / "adapter_model.safetensors"),
        )
    return ckpt_dir


# ---------------------------------------------------------------------------
# Pillar 1: Preflight tests
# ---------------------------------------------------------------------------


def test_inspect_valid_hf_safetensors_and_fingerprint(tmp_path: Path) -> None:
    ckpt = _make_hf_safetensors_ckpt(tmp_path / "model_a", weight_seed=1)
    ref = parse_model_ref(str(ckpt))
    info = inspect_local_checkpoint(ref, dtype="bf16")

    assert info.exists is True
    assert info.format == "hf_safetensors"
    assert info.architecture == "LlamaForCausalLM"
    assert info.model_type == "llama"
    assert info.num_hidden_layers == 32
    assert info.hidden_size == 4096
    assert info.vocab_size == 32000
    assert info.bos_token_id == 1
    assert info.eos_token_id == 2
    assert info.pad_token_id == 0
    assert info.has_chat_template is True
    assert info.chat_template_hash is not None
    assert info.estimated_params_b is not None and 5.0 < info.estimated_params_b < 8.5
    assert info.estimated_vram_gb is not None and 10.0 < info.estimated_vram_gb < 18.0
    assert info.fingerprint is not None and len(info.fingerprint) == 16

    # Deterministic fingerprint for identical checkpoint/copy, different for altered weights
    ckpt_same = tmp_path / "model_a_copy"
    shutil.copytree(ckpt, ckpt_same)
    ckpt_diff = _make_hf_safetensors_ckpt(tmp_path / "model_b", weight_seed=2)
    assert inspect_local_checkpoint(parse_model_ref(str(ckpt))).fingerprint == info.fingerprint
    assert inspect_local_checkpoint(parse_model_ref(str(ckpt_same))).fingerprint == info.fingerprint
    assert inspect_local_checkpoint(parse_model_ref(str(ckpt_diff))).fingerprint != info.fingerprint


def test_truncated_safetensors_detected_fatal(tmp_path: Path) -> None:
    ckpt_a = _make_hf_safetensors_ckpt(tmp_path / "good")
    ckpt_b = _make_hf_safetensors_ckpt(tmp_path / "truncated")

    # Truncate the last 20 bytes of model.safetensors (simulating half-written checkpoint)
    sf = ckpt_b / "model.safetensors"
    raw = sf.read_bytes()
    sf.write_bytes(raw[:-20])

    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        report = run_preflight(str(ckpt_a), str(ckpt_b))

    assert report.ok is False
    assert report.has_fatal is True
    codes = {f.code for f in report.findings if f.severity == "fatal"}
    assert "SAFETENSORS_CORRUPT" in codes


def test_missing_index_shard_detected_fatal(tmp_path: Path) -> None:
    ckpt_a = _make_hf_safetensors_ckpt(tmp_path / "good")
    ckpt_b = _make_hf_safetensors_ckpt(tmp_path / "sharded_incomplete")
    _write_json(
        ckpt_b / "model.safetensors.index.json",
        {
            "weight_map": {
                "model.embed_tokens.weight": "model.safetensors",
                "model.layers.0.weight": "model-00002-of-00002.safetensors",
            }
        },
    )

    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        report = run_preflight(str(ckpt_a), str(ckpt_b))

    assert report.ok is False
    assert any(f.code == "MISSING_SHARD_FILES" and f.severity == "fatal" for f in report.findings)


def test_fsdp_and_deepspeed_unmerged_detected_fatal(tmp_path: Path) -> None:
    good = _make_hf_safetensors_ckpt(tmp_path / "good")

    fsdp_dir = tmp_path / "fsdp_ckpt"
    fsdp_dir.mkdir()
    (fsdp_dir / "model_rank_0.pt").write_bytes(b"dummy")
    (fsdp_dir / "optim_states_rank_0.pt").write_bytes(b"dummy")

    ds_dir = tmp_path / "ds_ckpt"
    ds_dir.mkdir()
    (ds_dir / "zero_pp_rank_0_mp_rank_00_model_states.pt").write_bytes(b"dummy")
    (ds_dir / "bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt").write_bytes(b"dummy")

    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        rep_fsdp = run_preflight(str(good), str(fsdp_dir))
        rep_ds = run_preflight(str(good), str(ds_dir))

    assert rep_fsdp.ok is False
    assert rep_fsdp.model_b.format == "fsdp_unmerged"
    assert any(f.code == "FSDP_UNMERGED" and f.severity == "fatal" for f in rep_fsdp.findings)

    assert rep_ds.ok is False
    assert rep_ds.model_b.format == "deepspeed_unmerged"
    assert any(f.code == "DEEPSPEED_UNMERGED" and f.severity == "fatal" for f in rep_ds.findings)


def test_noop_lora_detected_for_alpha_zero_and_zeroed_lora_b(tmp_path: Path) -> None:
    base = _make_hf_safetensors_ckpt(tmp_path / "base", num_layers=4, hidden_size=256, intermediate_size=512)
    lora_zero_alpha = _make_lora_ckpt(tmp_path / "lora_alpha0", base_model=str(base), lora_alpha=0.0, zero_lora_b=False)
    lora_zero_b = _make_lora_ckpt(tmp_path / "lora_b0", base_model=str(base), lora_alpha=16.0, zero_lora_b=True)
    lora_zero_b_bf16 = _make_lora_ckpt(
        tmp_path / "lora_b0_bf16", base_model=str(base), lora_alpha=16.0, zero_lora_b=True, bf16_raw=True
    )

    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        rep_alpha = run_preflight(str(base), str(lora_zero_alpha))
        rep_b0 = run_preflight(str(base), str(lora_zero_b))
        rep_b0_bf16 = run_preflight(str(base), str(lora_zero_b_bf16))

    assert rep_alpha.ok is False
    assert any(f.code == "LORA_NOOP_ADAPTER" and f.severity == "fatal" for f in rep_alpha.findings)

    assert rep_b0.ok is False
    assert rep_b0.model_b.lora_b_max_abs == 0.0
    assert rep_b0.model_b.lora_b_l2_norm == 0.0
    assert any(f.code == "LORA_NOOP_ADAPTER" and f.severity == "fatal" for f in rep_b0.findings)

    assert rep_b0_bf16.ok is False
    assert rep_b0_bf16.model_b.lora_b_max_abs == 0.0
    assert any(f.code == "LORA_NOOP_ADAPTER" and f.severity == "fatal" for f in rep_b0_bf16.findings)


def test_active_lora_hot_swap_execution_plan_and_base_mismatch(tmp_path: Path) -> None:
    base = _make_hf_safetensors_ckpt(tmp_path / "base", num_layers=32, hidden_size=4096, intermediate_size=11008)
    other_base = _make_hf_safetensors_ckpt(tmp_path / "other_base", num_layers=32, hidden_size=4096)
    lora_active = _make_lora_ckpt(
        tmp_path / "lora_active", base_model=str(base), lora_alpha=32.0, zero_lora_b=False, bf16_raw=True
    )
    lora_other = _make_lora_ckpt(
        tmp_path / "lora_other", base_model=str(other_base), lora_alpha=32.0, zero_lora_b=False
    )

    gpu_24g = [GpuInfo(index=0, name="RTX 4090", total_vram_gb=24.0, free_vram_gb=22.0, used_vram_gb=2.0)]
    with patch("difflens.preflight.detect_local_gpus", return_value=gpu_24g):
        rep = run_preflight(str(base), str(lora_active))
        rep_mismatch = run_preflight(str(base), str(lora_other))

    assert rep.ok is True
    assert rep.model_b.format == "lora_adapter"
    assert rep.model_b.lora_b_max_abs is not None and rep.model_b.lora_b_max_abs == pytest.approx(0.25, abs=1e-2)
    assert rep.model_b.lora_b_l2_norm is not None and rep.model_b.lora_b_l2_norm > 0.0
    assert any(f.code == "LORA_HOT_SWAP_ELIGIBLE" and f.severity == "info" for f in rep.findings)
    assert rep.execution_plan is not None
    assert rep.execution_plan.strategy == "lora_hot_swap"
    assert rep.execution_plan.safe is True
    assert rep.vram_error is None

    assert any(f.code == "LORA_BASE_MISMATCH" for f in rep_mismatch.findings)
    assert rep_mismatch.execution_plan is not None
    assert rep_mismatch.execution_plan.strategy != "lora_hot_swap"


def test_tokenizer_and_template_hazards(tmp_path: Path) -> None:
    ckpt_a = _make_hf_safetensors_ckpt(
        tmp_path / "a",
        vocab_size=32000,
        eos_token_id=2,
        pad_token_id=2,  # PAD == EOS collision
        chat_template="{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}",
        add_bos_token=True,  # Double-BOS hazard
        added_tokens={"<|im_start|>": 32000},
    )
    ckpt_b = _make_hf_safetensors_ckpt(
        tmp_path / "b",
        vocab_size=32064,
        eos_token_id=32001,
        pad_token_id=0,
        chat_template="{% for m in messages %}<|user|>{{ m.content }}{% endfor %}",
        add_bos_token=False,
        added_tokens={"<|im_start|>": 32000, "<think>": 32002},
    )

    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        report = run_preflight(str(ckpt_a), str(ckpt_b))

    assert report.ok is True  # warnings do not mark preflight failed
    codes = {f.code for f in report.findings}
    assert "CHAT_TEMPLATE_MISMATCH" in codes
    assert "DOUBLE_BOS_HAZARD" in codes
    assert "EOS_TOKEN_DRIFT" in codes
    assert "PAD_EQUALS_EOS_WARNING" in codes
    assert "VOCAB_SIZE_MISMATCH" in codes


def test_cross_host_refused(tmp_path: Path) -> None:
    local_ckpt = _make_hf_safetensors_ckpt(tmp_path / "local_a")
    report = run_preflight(str(local_ckpt), "h100:/data/ckpts/model_b")

    assert report.ok is False
    assert report.has_fatal is True
    assert any(f.code == "CROSS_HOST_REFUSED" and f.severity == "fatal" for f in report.findings)


def test_vram_safety_check_and_remedies(tmp_path: Path) -> None:
    # Two ~6.7B bf16 models -> ~14 GB each, ~28 GB dual peak
    ckpt_a = _make_hf_safetensors_ckpt(tmp_path / "m7b_a", num_layers=32, hidden_size=4096, intermediate_size=11008)
    ckpt_b = _make_hf_safetensors_ckpt(tmp_path / "m7b_b", num_layers=32, hidden_size=4096, intermediate_size=11008)

    # GPU 0 has 20 GB free (usable ~18 GB: fits sequential ~14 GB, NOT dual ~28 GB)
    # GPU 1 has 48 GB free (usable ~43.2 GB: fits dual ~28 GB)
    gpus = [
        GpuInfo(index=0, name="RTX 3090", total_vram_gb=24.0, free_vram_gb=20.0, used_vram_gb=4.0),
        GpuInfo(index=1, name="A6000", total_vram_gb=48.0, free_vram_gb=48.0, used_vram_gb=0.0),
    ]

    with patch("difflens.preflight.detect_local_gpus", return_value=gpus):
        # Explicitly target busy GPU 0 without --sequential -> VRAM_INSUFFICIENT
        rep_fail = run_preflight(str(ckpt_a), str(ckpt_b), gpu_index=0, sequential=False)
        # Same GPU 0 WITH --sequential -> succeeds cleanly!
        rep_seq = run_preflight(str(ckpt_a), str(ckpt_b), gpu_index=0, sequential=True)
        # Auto GPU selection picks GPU 1 -> dual fits!
        rep_dual = run_preflight(str(ckpt_a), str(ckpt_b))

    assert rep_fail.ok is False
    assert rep_fail.vram_error is not None
    assert rep_fail.vram_error.error_code == "VRAM_INSUFFICIENT"
    remedy_map = {r.flag: r.preserves_measurement for r in rep_fail.vram_error.remedies}
    assert remedy_map["--sequential"] is True
    assert remedy_map["--gpu 1"] is True
    assert "--dtype int8" not in remedy_map
    assert rep_fail.execution_plan is not None
    assert rep_fail.execution_plan.safe is False

    assert rep_seq.ok is True
    assert rep_seq.vram_error is None
    assert rep_seq.execution_plan is not None
    assert rep_seq.execution_plan.strategy == "sequential"
    assert rep_seq.execution_plan.safe is True

    assert rep_dual.ok is True
    assert rep_dual.vram_error is None
    assert rep_dual.execution_plan is not None
    assert rep_dual.execution_plan.strategy == "dual"
    assert rep_dual.execution_plan.gpu_index == 1


def test_detect_local_gpus_nvidia_smi_fallback() -> None:
    class FakeProc:
        returncode = 0
        stdout = "0, NVIDIA H100 80GB HBM3, 81920, 61440, 20480\n"

    with (
        patch("difflens.preflight._detect_cuda_via_torch", return_value=[]),
        patch("difflens.preflight.shutil.which", return_value="/usr/bin/nvidia-smi"),
        patch("difflens.preflight.subprocess.run", return_value=FakeProc()),
    ):
        gpus = detect_local_gpus()

    assert len(gpus) == 1
    assert gpus[0].index == 0
    assert gpus[0].name == "NVIDIA H100 80GB HBM3"
    assert gpus[0].total_vram_gb == 80.0
    assert gpus[0].free_vram_gb == 60.0
    assert gpus[0].backend == "cuda"


# ---------------------------------------------------------------------------
# Pillar 2a: Results Diff tests
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_load_results_jsonl_flexible_keys(tmp_path: Path) -> None:
    p = _write_jsonl(
        tmp_path / "eval.jsonl",
        [
            {
                "task_id": 0,
                "question": "What is 2+2?",
                "prediction": "4",
                "score": 1.0,
                "finish_reason": "stop",
                "tag": "guard",
                "category": "math",
            },
            {
                "doc_id": "d1",
                "messages": [{"role": "user", "content": "Say hi"}],
                "completion": "Hello!",
                "is_correct": False,
                "finish_reason": "length",
            },
        ],
    )
    rows = load_results_jsonl(p)
    assert len(rows) == 2
    assert rows[0]["id"] == "0"
    assert rows[0]["prompt"] == "What is 2+2?"
    assert rows[0]["output"] == "4"
    assert rows[0]["passed"] is True
    assert rows[0]["stop_reason"] == "eos"

    assert rows[1]["id"] == "d1"
    assert "user: Say hi" in rows[1]["prompt"]
    assert rows[1]["passed"] is False
    assert rows[1]["stop_reason"] == "max_tokens"


def test_run_results_diff_regressions_think_truncation_loop_and_k_samples(tmp_path: Path) -> None:
    suite_file = _write_jsonl(
        tmp_path / "suite.jsonl",
        [
            {
                "id": "guard_json",
                "tag": "guard",
                "category": "format",
                "prompt": "Return JSON with key ok.",
                "checks": ["json"],
            },
            {
                "id": "target_reason",
                "tag": "target",
                "category": "reasoning",
                "prompt": "Compute 12 * 13.",
                "checks": [{"type": "contains", "value": "156", "name": "has_156"}],
            },
            {
                "id": "guard_loop",
                "tag": "guard",
                "category": "stability",
                "prompt": "Summarize in one sentence.",
                "checks": ["no_loop"],
            },
            {
                "id": "guard_ksample",
                "tag": "guard",
                "category": "coding",
                "prompt": "Write add(a, b).",
            },
        ],
    )

    loop_text = "The result is repeating forever. " * 10
    results_a = _write_jsonl(
        tmp_path / "results_a.jsonl",
        [
            {
                "id": "guard_json",
                "output": '{"ok": true}',
                "passed": True,
                "finish_reason": "stop",
            },
            {
                "id": "target_reason",
                "output": "<think>12 * 10 = 120, plus 24 = 144</think>\nThe answer is 144.",
                "finish_reason": "stop",
            },
            {
                "id": "guard_loop",
                "output": "Short clean summary.",
                "finish_reason": "stop",
            },
            {
                "id": "guard_ksample",
                "samples": [
                    {"output": "def add(a, b): return a + b", "passed": True, "stop_reason": "eos"},
                    {"output": "def add(a, b): return a + b", "passed": True, "stop_reason": "eos"},
                    {"output": "def add(a, b): return a + b", "passed": True, "stop_reason": "eos"},
                    {"output": "def add(a, b): return a - b", "passed": False, "stop_reason": "eos"},
                ],
            },
        ],
    )
    results_b = _write_jsonl(
        tmp_path / "results_b.jsonl",
        [
            {
                "id": "guard_json",
                "output": "Sure! Here is your answer: ok = true (truncated",
                "passed": False,
                "finish_reason": "length",
            },
            {
                "id": "target_reason",
                "output": "<think>12 * 10 = 120, plus 36 = 156</think>\nThe answer is 156.",
                "finish_reason": "stop",
            },
            {
                "id": "guard_loop",
                "output": loop_text,
                "finish_reason": "stop",
            },
            {
                "id": "guard_ksample",
                "samples": [
                    {"output": "def add(a, b): return a + b", "passed": True, "stop_reason": "eos"},
                    {"output": "def add(a, b): return a + b", "passed": True, "stop_reason": "eos"},
                    {"output": "def add(a, b): return a * b", "passed": False, "stop_reason": "eos"},
                    {"output": "def add(a, b): return a - b", "passed": False, "stop_reason": "eos"},
                ],
            },
        ],
    )

    bundle = run_results_diff(results_a, results_b, suite_path=suite_file)

    assert bundle.mode == "results_diff"
    assert bundle.status == "completed"
    assert len(bundle.prompts) == 4
    assert bundle.sampling.k == 4

    # Triage sorting: guard pass->fail regressions MUST rank at the top!
    top_ids = [p.prompt_id for p in bundle.prompts[:2]]
    assert set(top_ids) == {"guard_json", "guard_loop"}
    assert bundle.prompts[0].triage_score >= bundle.prompts[1].triage_score >= bundle.prompts[2].triage_score

    by_id = {p.prompt_id: p for p in bundle.prompts}

    # Guard JSON regression + truncation detection
    gj = by_id["guard_json"]
    assert gj.check_delta == "pass->fail"
    assert gj.stop_reason_a == "eos"
    assert gj.stop_reason_b == "max_tokens"
    assert gj.calibrated_divergence > 0.0

    # Target reasoning improvement + <think> segmentation
    tr = by_id["target_reason"]
    assert tr.check_delta == "fail->pass"
    assert any(s.kind == "think" for s in tr.segments_a)
    assert any(s.kind == "answer" for s in tr.segments_b)

    # Loop detection overrides finish_reason="stop" -> "loop" and fails no_loop check
    gl = by_id["guard_loop"]
    assert gl.stop_reason_b == "loop"
    assert gl.check_delta == "pass->fail"

    # k-sample paired pass rates + explicit small-k caution note
    gk = by_id["guard_ksample"]
    assert gk.k_samples == 4
    assert gk.pass_count_a == 3
    assert gk.pass_count_b == 2
    assert gk.sample_caution is not None
    assert "3/4 -> 2/4" in gk.sample_caution
    assert "weak statistical evidence" in gk.sample_caution.lower()

    # Coverage & plain-English verdict
    assert bundle.coverage.guard_regressions == 2
    assert bundle.coverage.target_improvements == 1
    assert bundle.coverage.truncations_b == 1
    assert bundle.coverage.loops_b == 1
    assert "regressed" in bundle.verdict.lower()
    assert "max_tokens" in bundle.verdict
    assert "repetition loops" in bundle.verdict.lower()

    # Fingerprint determinism
    bundle2 = run_results_diff(results_a, results_b, suite_path=suite_file)
    assert bundle2.fingerprint == bundle.fingerprint


def test_ssh_unreachable_returns_fatal_finding() -> None:
    with patch(
        "difflens.remote.ssh.probe_remote_checkpoint",
        side_effect=RuntimeError("ssh: connect to host badhost port 22: Connection refused"),
    ):
        report = run_preflight("badhost:/runs/ckpt_a", "badhost:/runs/ckpt_b")

    assert report.ok is False
    assert report.has_fatal is True
    assert any(f.code == "SSH_UNREACHABLE" and f.severity == "fatal" for f in report.findings)


def test_two_loras_same_base_hot_swap(tmp_path: Path) -> None:
    base = _make_hf_safetensors_ckpt(tmp_path / "base", num_layers=8, hidden_size=512, intermediate_size=1024)
    lora_a = _make_lora_ckpt(tmp_path / "lora_a", base_model=str(base), lora_alpha=16.0, zero_lora_b=False)
    lora_b = _make_lora_ckpt(tmp_path / "lora_b", base_model=str(base), lora_alpha=32.0, zero_lora_b=False)

    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        report = run_preflight(str(lora_a), str(lora_b))

    assert report.ok is True
    assert any(f.code == "LORA_HOT_SWAP_ELIGIBLE" for f in report.findings)
    assert report.execution_plan is not None
    assert report.execution_plan.strategy == "lora_hot_swap"


def test_results_diff_positional_fallback_without_ids(tmp_path: Path) -> None:
    ra = _write_jsonl(
        tmp_path / "a.jsonl",
        [
            {"input": "Hello", "response": "Hi there!", "correct": True},
            {"input": "Bye", "response": "Goodbye!", "correct": True},
        ],
    )
    rb = _write_jsonl(
        tmp_path / "b.jsonl",
        [
            {"input": "Hello", "response": "Hi there!", "correct": True},
            {"input": "Bye", "response": "ERROR", "correct": False},
        ],
    )
    bundle = run_results_diff(ra, rb)
    assert len(bundle.prompts) == 2
    assert bundle.prompts[0].prompt_id == "p2"
    assert bundle.prompts[0].check_delta == "pass->fail"
    assert bundle.prompts[1].prompt_id == "p1"
    assert bundle.prompts[1].calibrated_divergence == 0.0


# ---------------------------------------------------------------------------
# Audit regression tests (P0-10, P1-4, P1-7, P1-8, P1-9, P1-10)
# ---------------------------------------------------------------------------


def test_results_diff_disjoint_ids_raises_value_error(tmp_path: Path) -> None:
    ra = _write_jsonl(
        tmp_path / "disjoint_a.jsonl",
        [
            {"id": "a1", "prompt": "Q1", "output": "ok", "passed": True},
            {"id": "a2", "prompt": "Q2", "output": "ok", "passed": True},
        ],
    )
    rb = _write_jsonl(
        tmp_path / "disjoint_b.jsonl",
        [
            {"id": "b1", "prompt": "Q1", "output": "bad", "passed": False},
            {"id": "b2", "prompt": "Q2", "output": "bad", "passed": False},
        ],
    )
    with pytest.raises(ValueError, match="Zero matching prompt IDs"):
        run_results_diff(ra, rb)


def test_results_diff_duplicate_ids_grouped_and_unmatched_counted(tmp_path: Path) -> None:
    ra = _write_jsonl(
        tmp_path / "dup_a.jsonl",
        [
            {"id": "p1", "prompt": "Solve x+1=3", "output": "2", "passed": True, "stop_reason": "eos"},
            {"id": "p1", "prompt": "Solve x+1=3", "output": "2", "passed": True, "stop_reason": "eos"},
            {"id": "p1", "prompt": "Solve x+1=3", "output": "3", "passed": False, "stop_reason": "eos"},
            {"id": "only_a", "prompt": "Extra A", "output": "a", "passed": True},
        ],
    )
    rb = _write_jsonl(
        tmp_path / "dup_b.jsonl",
        [
            {"id": "p1", "prompt": "Solve x+1=3", "output": "9", "passed": False, "stop_reason": "eos"},
            {"id": "p1", "prompt": "Solve x+1=3", "output": "8", "passed": False, "stop_reason": "eos"},
            {"id": "p1", "prompt": "Solve x+1=3", "output": "2", "passed": True, "stop_reason": "eos"},
            {"id": "only_b1", "prompt": "Extra B1", "output": "b1", "passed": True},
            {"id": "only_b2", "prompt": "Extra B2", "output": "b2", "passed": False},
        ],
    )

    bundle = run_results_diff(ra, rb)
    assert len(bundle.prompts) == 1
    p1 = bundle.prompts[0]
    assert p1.prompt_id == "p1"
    # Grouped into k=3 samples instead of overwriting with last row (which would have been False -> True)
    assert p1.k_samples == 3
    assert p1.pass_count_a == 2
    assert p1.pass_count_b == 1
    assert p1.passed_a is True
    assert p1.passed_b is False
    assert p1.check_delta == "pass->fail"
    assert p1.sample_caution is not None
    assert "2/3 -> 1/3" in p1.sample_caution

    assert bundle.coverage.unmatched_a == 1
    assert bundle.coverage.unmatched_b == 2
    assert "1 prompt ID(s) only in A" in bundle.coverage.untested_note
    assert "2 prompt ID(s) only in B" in bundle.coverage.untested_note


def test_results_diff_preserves_original_prompt_item(tmp_path: Path) -> None:
    suite_file = _write_jsonl(
        tmp_path / "suite_chat.jsonl",
        [
            {
                "id": "chat_1",
                "tag": "target",
                "category": "formatting",
                "messages": [{"role": "user", "content": "Return JSON"}],
                "checks": ["json"],
            }
        ],
    )
    ra = _write_jsonl(
        tmp_path / "chat_a.jsonl",
        [
            {"id": "chat_1", "output": '{"ok": true}'},
            {
                "id": "adhoc_msg",
                "tag": "guard",
                "category": "safety",
                "messages": [{"role": "user", "content": "Say hello"}],
                "output": "Hello!",
            },
        ],
    )
    rb = _write_jsonl(
        tmp_path / "chat_b.jsonl",
        [
            {"id": "chat_1", "output": "not json"},
            {
                "id": "adhoc_msg",
                "tag": "guard",
                "category": "safety",
                "messages": [{"role": "user", "content": "Say hello"}],
                "output": "Hi!",
            },
        ],
    )

    bundle = run_results_diff(ra, rb, suite_path=suite_file)
    by_id = {p.prompt_id: p for p in bundle.prompts}

    chat_1 = by_id["chat_1"]
    assert chat_1.original_prompt is not None
    assert chat_1.original_prompt.id == "chat_1"
    assert chat_1.original_prompt.tag == "target"
    assert chat_1.original_prompt.category == "formatting"
    assert chat_1.original_prompt.messages == [{"role": "user", "content": "Return JSON"}]
    assert len(chat_1.original_prompt.checks) == 1
    assert chat_1.original_prompt.checks[0].type == "json"

    adhoc = by_id["adhoc_msg"]
    assert adhoc.original_prompt is not None
    assert adhoc.original_prompt.id == "adhoc_msg"
    assert adhoc.original_prompt.tag == "guard"
    assert adhoc.original_prompt.category == "safety"
    assert adhoc.original_prompt.messages == [{"role": "user", "content": "Say hello"}]


def test_preflight_empty_directory_is_fatal_invalid_format(tmp_path: Path) -> None:
    good = _make_hf_safetensors_ckpt(tmp_path / "good")
    empty_dir = tmp_path / "empty_ckpt"
    empty_dir.mkdir()

    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        report = run_preflight(str(good), str(empty_dir))

    assert report.ok is False
    assert report.has_fatal is True
    assert report.model_b.exists is True
    assert report.model_b.format == "unknown"
    assert any(f.code == "CHECKPOINT_INVALID_FORMAT" and f.severity == "fatal" for f in report.findings)


def test_preflight_ambiguous_missing_local_path_inside_existing_dir_is_fatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    good = _make_hf_safetensors_ckpt(tmp_path / "good")
    (tmp_path / "runs").mkdir()

    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        report = run_preflight(str(good), "runs/missing_ckpt")
        report_warn = run_preflight(str(good), "checkpoints/nonexistent_step")

    assert report.ok is False
    assert report.has_fatal is True
    assert any(
        f.code == "AMBIGUOUS_LOCAL_PATH_AS_HUB" and f.severity == "fatal" and f.side == "b"
        for f in report.findings
    )

    # Common local dir prefix whose parent doesn't exist locally emits a warning (does not break valid Hub IDs)
    assert any(
        f.code == "AMBIGUOUS_LOCAL_PATH_AS_HUB" and f.severity == "warning" and f.side == "b"
        for f in report_warn.findings
    )


def test_preflight_merged_ckpt_with_zero_to_fp32_not_flagged_deepspeed(tmp_path: Path) -> None:
    ckpt_a = _make_hf_safetensors_ckpt(tmp_path / "a")
    ckpt_b = _make_hf_safetensors_ckpt(tmp_path / "b_merged")
    # DeepSpeed leaves zero_to_fp32.py in merged checkpoint directories
    (ckpt_b / "zero_to_fp32.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")

    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        report = run_preflight(str(ckpt_a), str(ckpt_b))

    assert report.ok is True
    assert report.model_b.format == "hf_safetensors"
    assert not any(f.code == "DEEPSPEED_UNMERGED" for f in report.findings)


def test_preflight_remote_corruption_and_unknown_format_fatal() -> None:
    from types import SimpleNamespace
    from difflens.schemas import CheckpointInspectInfo

    good_remote = CheckpointInspectInfo(
        ref=parse_model_ref("h100:/data/a"),
        exists=True,
        format="hf_safetensors",
        estimated_vram_gb=14.0,
    )
    corrupt_remote = SimpleNamespace(
        **CheckpointInspectInfo(
            ref=parse_model_ref("h100:/data/b"),
            exists=True,
            format="hf_safetensors",
            estimated_vram_gb=14.0,
        ).model_dump(),
        corruption_errors=[("model.safetensors", "truncated payload")],
    )
    unknown_remote = CheckpointInspectInfo(
        ref=parse_model_ref("h100:/data/empty"),
        exists=True,
        format="unknown",
    )

    with (
        patch("difflens.remote.ssh.probe_remote_gpus", return_value=[]),
        patch(
            "difflens.remote.ssh.probe_remote_checkpoint",
            side_effect=[good_remote, unknown_remote],
        ),
    ):
        rep_unknown = run_preflight("h100:/data/a", "h100:/data/empty")

    assert rep_unknown.ok is False
    assert any(f.code == "CHECKPOINT_INVALID_FORMAT" and f.severity == "fatal" for f in rep_unknown.findings)

    # Also verify attached corruption_errors on a remote info object triggers fatal SAFETENSORS_CORRUPT
    class RemoteInspectWithErrors(CheckpointInspectInfo):
        corruption_errors: list[tuple[str, str]] = []

    bad_remote = RemoteInspectWithErrors(
        ref=parse_model_ref("h100:/data/b"),
        exists=True,
        format="hf_safetensors",
        estimated_vram_gb=14.0,
        corruption_errors=[("model.safetensors", "truncated header")],
    )
    assert corrupt_remote.corruption_errors  # sanity check
    with (
        patch("difflens.remote.ssh.probe_remote_gpus", return_value=[]),
        patch(
            "difflens.remote.ssh.probe_remote_checkpoint",
            side_effect=[good_remote, bad_remote],
        ),
    ):
        rep_corrupt = run_preflight("h100:/data/a", "h100:/data/b")

    assert rep_corrupt.ok is False
    assert any(f.code == "SAFETENSORS_CORRUPT" and f.severity == "fatal" for f in rep_corrupt.findings)


def test_preflight_unknown_hub_vram_not_safe_or_zero_gb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    gpu_24g = [GpuInfo(index=0, name="RTX 4090", total_vram_gb=24.0, free_vram_gb=22.0, used_vram_gb=2.0)]

    with (
        patch("difflens.preflight.detect_local_gpus", return_value=gpu_24g),
        patch("difflens.preflight._try_read_hf_cached_json", return_value=None),
    ):
        report = run_preflight("org-a/uncached-model-a", "org-b/uncached-model-b")

    assert report.ok is True  # valid Hub IDs remain usable (warning, not fatal)
    assert any(f.code == "VRAM_ESTIMATE_UNKNOWN" and f.severity == "warning" for f in report.findings)
    assert report.execution_plan is not None
    assert report.execution_plan.safe is False
    assert "0.0 GB" not in report.execution_plan.note
    assert "fits" not in report.execution_plan.note.lower()
    assert "unknown" in report.execution_plan.note.lower()


def test_preflight_vram_remedies_no_int8_and_fp16_for_fp32(tmp_path: Path) -> None:
    ckpt_a = _make_hf_safetensors_ckpt(tmp_path / "a", num_layers=32, hidden_size=4096, intermediate_size=11008)
    ckpt_b = _make_hf_safetensors_ckpt(tmp_path / "b", num_layers=32, hidden_size=4096, intermediate_size=11008)
    gpu_24g = [GpuInfo(index=0, name="RTX 4090", total_vram_gb=24.0, free_vram_gb=22.0, used_vram_gb=2.0)]

    with patch("difflens.preflight.detect_local_gpus", return_value=gpu_24g):
        rep_bf16 = run_preflight(str(ckpt_a), str(ckpt_b), dtype="bf16")
        rep_fp32 = run_preflight(str(ckpt_a), str(ckpt_b), dtype="fp32")

    assert rep_bf16.vram_error is not None
    bf16_flags = {r.flag for r in rep_bf16.vram_error.remedies}
    assert "--dtype int8" not in bf16_flags

    assert rep_fp32.vram_error is not None
    fp32_map = {r.flag: r.preserves_measurement for r in rep_fp32.vram_error.remedies}
    assert "--dtype int8" not in fp32_map
    assert fp32_map["--dtype fp16"] is False


def test_preflight_explicit_base_precedence_and_fix_hint_flag(tmp_path: Path) -> None:
    base_actual = _make_hf_safetensors_ckpt(tmp_path / "base_actual", num_layers=8, hidden_size=512, intermediate_size=1024)
    stale_base = _make_hf_safetensors_ckpt(tmp_path / "stale_base", num_layers=8, hidden_size=512, intermediate_size=1024)
    # adapter_config.json points to stale_base, NOT base_actual
    lora = _make_lora_ckpt(tmp_path / "lora_stale", base_model=str(stale_base), lora_alpha=16.0, zero_lora_b=False)

    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        # Without --base: mismatch warning MUST suggest `--base` (not `--base-model`)
        rep_mismatch = run_preflight(str(base_actual), str(lora))
        # With explicit --base: overrides adapter_config.json and enables LoRA hot-swap!
        rep_override = run_preflight(str(base_actual), str(lora), base_model=str(base_actual))

    mismatch_findings = [f for f in rep_mismatch.findings if f.code == "LORA_BASE_MISMATCH"]
    assert len(mismatch_findings) == 1
    assert mismatch_findings[0].fix_hint is not None
    assert "--base" in mismatch_findings[0].fix_hint
    assert "--base-model" not in mismatch_findings[0].fix_hint

    assert rep_override.ok is True
    assert rep_override.model_b.base_model_name_or_path == str(base_actual)
    assert not any(f.code == "LORA_BASE_MISMATCH" for f in rep_override.findings)
    assert any(f.code == "LORA_HOT_SWAP_ELIGIBLE" for f in rep_override.findings)
    assert rep_override.execution_plan is not None
    assert rep_override.execution_plan.strategy == "lora_hot_swap"


# ---------------------------------------------------------------------------
# Backbone audit regressions: suites and checks
# ---------------------------------------------------------------------------


def test_pin_to_suite_without_trailing_newline_keeps_suite_readable(tmp_path: Path) -> None:
    """P0-5: the new record must start on its own line."""
    suite = tmp_path / "suite.jsonl"
    suite.write_text('{"id":"a","prompt":"hi"}', encoding="utf-8")

    pin_prompt_to_suite(suite, PromptItem(id="b", prompt="yo"))
    items, _, _ = load_suite(suite)
    assert [(i.id, i.prompt) for i in items] == [("a", "hi"), ("b", "yo")]
    assert suite.read_text(encoding="utf-8").endswith("\n")

    # A second pin of the same ID replaces the entry in place
    pin_prompt_to_suite(suite, PromptItem(id="a", prompt="changed"))
    items, _, _ = load_suite(suite)
    assert [(i.id, i.prompt) for i in items] == [("a", "changed"), ("b", "yo")]


def test_pin_keeps_blank_lines_and_permissions_and_creates_folders(tmp_path: Path) -> None:
    # A row without an ID gets its ID from its line number, so blank lines must stay
    suite = tmp_path / "suite.jsonl"
    suite.write_text('\n{"prompt":"no id"}\n', encoding="utf-8")
    suite.chmod(0o640)
    pin_prompt_to_suite(suite, PromptItem(id="new", prompt="x"))
    assert [i.id for i in load_suite(suite)[0]] == ["p2", "new"]
    assert suite.stat().st_mode & 0o777 == 0o640

    nested_yaml = tmp_path / "missing" / "folder" / "difflens.yaml"
    dest = pin_prompt_to_suite(nested_yaml, PromptItem(id="n", prompt="x"))
    assert dest.parent == nested_yaml.parent
    assert [i.id for i in load_suite(nested_yaml)[0]] == ["n"]


@pytest.mark.parametrize("sep", ["\u2028", "\u2029", "\u0085"])
def test_unicode_line_separators_do_not_split_jsonl_records(tmp_path: Path, sep: str) -> None:
    """P1-8: only a newline ends a JSONL record."""
    text = f"first{sep}second"
    suite = tmp_path / "suite.jsonl"
    pin_prompt_to_suite(suite, PromptItem(id="u", prompt=text))
    pin_prompt_to_suite(suite, PromptItem(id="v", prompt="plain"))
    assert [i.prompt for i in load_suite(suite)[0]] == [text, "plain"]

    results = tmp_path / "results.jsonl"
    results.write_text(json.dumps({"id": "u", "output": text}, ensure_ascii=False) + "\n", encoding="utf-8")
    rows = load_results_jsonl(results)
    assert [r["output"] for r in rows] == [text]


def test_suite_row_that_is_not_an_object_names_the_line(tmp_path: Path) -> None:
    suite = tmp_path / "suite.jsonl"
    suite.write_text('{"id":"a","prompt":"hi"}\n[1, 2]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Line 2"):
        load_suite(suite)


@pytest.mark.parametrize(
    ("spec", "text", "passed"),
    [
        (CheckSpec(type="contains", value=0), "the answer is seven", False),
        (CheckSpec(type="contains", value=0), "the answer is 0", True),
        (CheckSpec(type="not_contains", value=0), "seven", True),
        (CheckSpec(type="not_contains", value=0), "0", False),
        (CheckSpec(type="exact_match", value=0), "0", True),
        (CheckSpec(type="regex", value=0), "a 0", True),
        (CheckSpec(type="regex", value=0), "a", False),
        (CheckSpec(type="max_length", value=0), "x" * 400, False),
        (CheckSpec(type="min_length", value=0), "", True),
        # Unset values keep their defaults
        (CheckSpec(type="max_length"), "x" * 400, True),
        (CheckSpec(type="min_length"), "", False),
        (CheckSpec(type="contains", pattern="abc"), "xabcx", True),
    ],
)
def test_check_value_zero_is_a_real_value(spec: CheckSpec, text: str, passed: bool) -> None:
    """P1-7: `value: 0` is not the same as no value."""
    assert evaluate_check(spec, text).passed is passed


def test_invalid_check_does_not_stop_the_other_checks() -> None:
    """P1-6: a bad regex gives a failed outcome that is marked as an error, and the verdict says so."""
    outcomes, passed = evaluate_checks(
        [
            CheckSpec(type="regex", pattern="[unclosed", name="bad_regex"),
            CheckSpec(type="max_length", value="many", name="bad_limit"),
            CheckSpec(type="contains", value="ok", name="good"),
        ],
        "ok",
    )
    assert passed is False
    assert [(o.name, o.passed, o.error) for o in outcomes] == [
        ("bad_regex", False, True),
        ("bad_limit", False, True),
        ("good", True, False),
    ]
    assert "invalid regex check" in outcomes[0].detail

    prompts = [
        PromptDiffResult(prompt_id="p1", prompt_text="x", checks_a=outcomes, checks_b=outcomes),
        PromptDiffResult(prompt_id="p2", prompt_text="y", error="ValueError: System role not supported"),
    ]
    coverage, verdict = summarize_coverage_and_verdict(prompts)
    assert coverage.total_prompts == 2
    assert coverage.failed_prompts == 1
    assert "1 of 2 prompt(s) could not run (p2)" in verdict
    assert "2 check(s) are invalid (bad_limit, bad_regex)" in verdict
    assert "0 check regressions across 1 evaluated prompts" in verdict


# ---------------------------------------------------------------------------
# Backbone audit regressions: fingerprints, chat templates, lazy torch
# ---------------------------------------------------------------------------


def test_changed_local_checkpoint_is_detected_for_an_old_run(tmp_path: Path) -> None:
    """P0-3: layers for an old run must never come from weights that a later training run wrote."""
    ckpt_a = _make_hf_safetensors_ckpt(tmp_path / "a", weight_seed=1)
    ckpt_b = _make_hf_safetensors_ckpt(tmp_path / "b", weight_seed=2)
    ref_a, ref_b = parse_model_ref(str(ckpt_a)), parse_model_ref(str(ckpt_b))
    report = PreflightReport(
        ok=True,
        model_a=inspect_local_checkpoint(ref_a),
        model_b=inspect_local_checkpoint(ref_b),
    )
    # Preflight, job submission, and the engine must agree on the fingerprint
    assert report.model_a.fingerprint == fingerprint_model_ref(ref_a)
    bundle = RunBundle(run_id="run_old", fingerprint="fp", model_a=ref_a, model_b=ref_b, preflight=report)
    from_prompt = bundle.model_copy(
        update={
            "preflight": None,
            "prompts": [
                PromptDiffResult(
                    prompt_id="p1", prompt_text="x", checkpoint_fingerprint_b=fingerprint_model_ref(ref_b)
                )
            ],
        }
    )
    check_checkpoints_unchanged(bundle)
    check_checkpoints_unchanged(from_prompt)

    _make_hf_safetensors_ckpt(tmp_path / "b", weight_seed=3)
    for changed in (bundle, from_prompt):
        with pytest.raises(ValueError, match="^CHECKPOINT_CHANGED: Model B"):
            check_checkpoints_unchanged(changed)
    # A run without any fingerprint cannot be checked
    check_checkpoints_unchanged(bundle.model_copy(update={"preflight": None}))


def _write_hf_cache_ref(cache: Path, repo_id: str, sha: str) -> Path:
    repo_dir = cache / f"models--{repo_id.replace('/', '--')}"
    (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
    (repo_dir / "refs" / "main").write_text(sha, encoding="utf-8")
    snapshot = repo_dir / "snapshots" / sha
    snapshot.mkdir(parents=True, exist_ok=True)
    return snapshot


def test_hub_fingerprint_is_the_same_everywhere_and_follows_the_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-9: preflight and job submission must give one Hub model one fingerprint."""
    from huggingface_hub import constants

    from difflens.jobs import _quick_ref_fingerprint

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    ref = parse_model_ref("org/tiny")
    before = fingerprint_hub_model("org/tiny")
    assert _quick_ref_fingerprint(ref) == (before, True)
    assert inspect_local_checkpoint(ref).fingerprint == before

    _write_hf_cache_ref(tmp_path / "hub", "org/tiny", "a" * 40)
    at_commit_a = fingerprint_hub_model("org/tiny")
    assert at_commit_a == fingerprint_hub_model("org/tiny", "a" * 40)
    _write_hf_cache_ref(tmp_path / "hub", "org/tiny", "b" * 40)
    assert fingerprint_hub_model("org/tiny") not in {before, at_commit_a}


def test_lora_inherits_chat_template_file_of_its_base(tmp_path: Path) -> None:
    """P1-11: transformers 5 saves the template in `chat_template.jinja`, not in tokenizer_config.json."""
    base = _make_hf_safetensors_ckpt(tmp_path / "base", chat_template=None)
    (base / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    lora = _make_lora_ckpt(tmp_path / "lora", base_model=str(base))

    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        report = run_preflight(str(base), str(lora))
        assert report.model_b.has_chat_template is True
        assert report.model_b.chat_template_hash == report.model_a.chat_template_hash
        assert not any(f.code == "CHAT_TEMPLATE_MISMATCH" for f in report.findings)

        # An adapter with its own tokenizer uses its own template, so a real difference is still reported
        _write_json(lora / "tokenizer_config.json", {"chat_template": "{{ other }}"})
        report = run_preflight(str(base), str(lora))
        assert any(f.code == "CHAT_TEMPLATE_MISMATCH" for f in report.findings)


def test_lora_on_hub_base_inherits_the_cached_chat_template(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = _write_hf_cache_ref(tmp_path / "hub", "org/base", "c" * 40)
    _write_json(snapshot / "config.json", {"model_type": "llama"})
    _write_json(snapshot / "tokenizer_config.json", {"eos_token": "</s>"})

    def fake_cache(repo_id: str, filename: str, revision: str | None = None, **_: Any) -> str | None:
        path = snapshot / filename
        return str(path) if repo_id == "org/base" and path.is_file() else None

    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", fake_cache)
    lora = _make_lora_ckpt(tmp_path / "lora", base_model="org/base")

    # The template file is not in the cache, so its presence is unknown on both sides
    assert inspect_local_checkpoint(parse_model_ref("org/base")).has_chat_template is None
    assert inspect_local_checkpoint(parse_model_ref(str(lora))).has_chat_template is None

    (snapshot / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    base_info = inspect_local_checkpoint(parse_model_ref("org/base"))
    lora_info = inspect_local_checkpoint(parse_model_ref(str(lora)))
    assert base_info.has_chat_template is True and lora_info.has_chat_template is True
    assert base_info.chat_template_hash == lora_info.chat_template_hash


def test_relative_base_model_becomes_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-3: a stored run must mean the same models from any working directory."""
    base = _make_hf_safetensors_ckpt(tmp_path / "runs" / "base")
    lora = _make_lora_ckpt(tmp_path / "runs" / "lora", base_model="org/original-base")
    monkeypatch.chdir(tmp_path)
    ref = parse_model_ref("runs/lora", base_model="runs/base")
    assert (ref.path, ref.base_model) == (str(lora.resolve()), str(base.resolve()))
    assert parse_model_ref("h100:runs/lora", base_model="runs/base").base_model == "runs/base"
    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        report = run_preflight("runs/base", ref, base_model="runs/base")
    assert report.model_b.fingerprint == fingerprint_model_ref(ref)


def test_snippets_import_does_not_load_torch() -> None:
    """The snippet generator must work where torch is missing or aborts on import (for example a sandbox)."""
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "from difflens.engine.snippets import generate_repro_snippet\n"
        "import difflens.engine\n"
        "assert difflens.engine.generate_repro_snippet is generate_repro_snippet\n"
        "assert 'difflens.engine.diff_engine' not in sys.modules\n"
        "try:\n"
        "    difflens.engine.no_such_name\n"
        "except AttributeError:\n"
        "    print('ok')\n"
    )
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": src_dir},
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_results_diff_identical_tokens_short_circuits_sequence_matcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Identical token sequences return 0.0 without running O(N^2) SequenceMatcher."""
    import difflens.results_diff as rd_mod

    def _forbid(*args: Any, **kwargs: Any):
        raise AssertionError("SequenceMatcher should not run on identical token lists")

    monkeypatch.setattr(rd_mod, "SequenceMatcher", _forbid)
    assert rd_mod._lexical_calibrated_divergence("Hello, world! 42", "hello,   world! 42") == 0.0


def test_lora_base_matches_hub_repo_against_cached_snapshot_and_flags_revision_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hub repo ID and its cached snapshot path are the same base; differing revisions report revision mismatch."""
    from huggingface_hub import constants

    from difflens.engine.loader import _detect_lora_hot_swap

    hub_cache = tmp_path / "hub"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub_cache))
    sha_main = "a" * 40
    sha_old = "b" * 40
    snap_main = _write_hf_cache_ref(hub_cache, "org/base-model", sha_main)
    _make_hf_safetensors_ckpt(snap_main)
    snap_old = hub_cache / "models--org--base-model" / "snapshots" / sha_old
    _make_hf_safetensors_ckpt(snap_old)

    lora = _make_lora_ckpt(tmp_path / "lora", base_model="org/base-model")

    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        # Matching snapshot -> no LORA_BASE_MISMATCH, hot-swap eligible
        rep_same = run_preflight(str(snap_main), str(lora))
        codes_same = {f.code for f in rep_same.findings}
        assert "LORA_BASE_MISMATCH" not in codes_same
        assert "LORA_BASE_REVISION_MISMATCH" not in codes_same
        assert "LORA_HOT_SWAP_ELIGIBLE" in codes_same
        assert _detect_lora_hot_swap(parse_model_ref(str(snap_main)), parse_model_ref(str(lora)))[0] == "base_vs_lora"

        # Different snapshot revision -> LORA_BASE_REVISION_MISMATCH (not LORA_BASE_MISMATCH), no hot-swap
        rep_rev = run_preflight(str(snap_old), str(lora))
        codes_rev = {f.code for f in rep_rev.findings}
        assert "LORA_BASE_MISMATCH" not in codes_rev
        assert "LORA_BASE_REVISION_MISMATCH" in codes_rev
        assert "LORA_HOT_SWAP_ELIGIBLE" not in codes_rev
        assert _detect_lora_hot_swap(parse_model_ref(str(snap_old)), parse_model_ref(str(lora)))[0] is None


def test_vocab_mismatch_handles_transformers5_format_lora_base_and_uninspected_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VOCAB_SIZE_MISMATCH must read v5 tokenizer.json/extra_special_tokens, inherit base for LoRA, and not fire on uninspected Hub repos."""
    # Base uses v4 tokenizer_config.json with added_tokens_decoder
    base = _make_hf_safetensors_ckpt(tmp_path / "base")
    _write_json(
        base / "tokenizer_config.json",
        {
            "added_tokens_decoder": {
                "0": {"content": "<|endoftext|>"},
                "1": {"content": "<|im_start|>"},
                "2": {"content": "<|im_end|>"},
            },
            "additional_special_tokens": ["<|im_start|>", "<|im_end|>"],
        },
    )

    # LoRA with transformers 5 tokenizer format (extra_special_tokens + tokenizer.json added_tokens, no added_tokens_decoder)
    lora_v5 = _make_lora_ckpt(tmp_path / "lora_v5", base_model=str(base))
    _write_json(
        lora_v5 / "tokenizer_config.json",
        {"extra_special_tokens": ["<|im_start|>", "<|im_end|>"]},
    )
    _write_json(
        lora_v5 / "tokenizer.json",
        {
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>"},
                {"id": 1, "content": "<|im_start|>"},
                {"id": 2, "content": "<|im_end|>"},
            ]
        },
    )

    # LoRA without tokenizer files inherits base tokenizer
    lora_no_tok = _make_lora_ckpt(tmp_path / "lora_no_tok", base_model=str(base))

    # Uncached Hub model (neither config nor tokenizer in cache)
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda *a, **kw: None)
    gpu = GpuInfo(index=0, name="Test GPU", total_vram_gb=24.0, free_vram_gb=20.0, backend="cuda")

    with patch("difflens.preflight.detect_local_gpus", return_value=[gpu]):
        rep_v5 = run_preflight(str(base), str(lora_v5))
        assert not any(f.code == "VOCAB_SIZE_MISMATCH" for f in rep_v5.findings)
        assert rep_v5.model_b.added_tokens == rep_v5.model_a.added_tokens
        assert rep_v5.execution_plan is not None and rep_v5.execution_plan.estimate_partial is False

        rep_notok = run_preflight(str(base), str(lora_no_tok))
        assert not any(f.code == "VOCAB_SIZE_MISMATCH" for f in rep_notok.findings)
        assert rep_notok.model_b.added_tokens == rep_notok.model_a.added_tokens

        # Uncached Hub model B: VOCAB_SIZE_MISMATCH must NOT fire, and memory estimate must be marked partial
        rep_uncached = run_preflight(str(base), "org/not-in-cache-model")
        assert not any(f.code == "VOCAB_SIZE_MISMATCH" for f in rep_uncached.findings)
        assert rep_uncached.model_b.tokenizer_inspected is False
        assert rep_uncached.execution_plan is not None
        assert rep_uncached.execution_plan.estimate_partial is True
        assert rep_uncached.execution_plan.unknown_vram_sides == ["b"]
        assert "Partial memory estimate" in rep_uncached.execution_plan.note


def test_jsonl_parse_errors_report_filename_and_line_number(tmp_path: Path) -> None:
    """Bad JSONL in results_diff or suite loading names the file and 1-based line number."""
    from difflens.checks import load_prompts_from_jsonl, load_suite

    bad_first = tmp_path / "broken_first.jsonl"
    bad_first.write_text("not json at all\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken_first\.jsonl.*line 1"):
        load_results_jsonl(bad_first)

    bad_mid = tmp_path / "eval_b.jsonl"
    bad_mid.write_text('{"id": "p1", "output": "ok"}\n\n{"id": "p2", bad}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"eval_b\.jsonl.*line 3"):
        load_results_jsonl(bad_mid)

    good = tmp_path / "eval_a.jsonl"
    good.write_text('{"id": "p1", "output": "ok"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"eval_b\.jsonl.*line 3"):
        run_results_diff(good, bad_mid)

    bad_suite = tmp_path / "bad_suite.jsonl"
    bad_suite.write_text('{"id": "p1", "prompt": "hi"}\n{broken\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad_suite\.jsonl.*line 2"):
        load_prompts_from_jsonl(bad_suite)

    bad_json = tmp_path / "bad_suite.json"
    bad_json.write_text('[\n  {"id": "p1"}\n  bad\n]', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad_suite\.json.*line 3"):
        load_suite(bad_json)


def test_detect_loop_catches_short_phrase_loops_without_false_positives(tmp_path: Path) -> None:
    """Short word-level and spaceless CJK/emoji loops fire only on max_tokens; EOS repetitions never regress."""
    from difflens.checks import detect_loop

    # True short/mid-phrase/spaceless loops when the answer hit max_tokens
    for loop_txt in (
        " to the right of the right to the right of the right to the right of the right to the",
        "The answer is to go back to the house to go back to the house to go back to the house to go",
        "Paris Paris Paris Paris Paris Paris Paris Paris Paris Paris",
        "I think I think I think I think I think I think",
        "in the box in the box in the box in the box",
        "Here is a normal introduction explaining the problem clearly. " + "then we do this step " * 4,
        "- Do the same thing\n" * 5,
        "\n\nA:\n\nYes, it is.\n\nA:\n\nYes, it is.\n\nA:\n\nYes, it is.\n\nA:\n\nYes, it is.\n\nA:",
        "答案是" + "我不知道。" * 15,
        "はい、" + "そうですね。" * 20,
        "Great! " + "🎉" * 40,
    ):
        assert detect_loop(loop_txt, hit_token_limit=True) is True, loop_txt

    # Intentional repetition ending with EOS (hit_token_limit=False) MUST NOT be flagged as a loop
    eos_repetitions = [
        "Do not go gentle into that good night.\nRage, rage against the dying of the light.\n" * 3,
        "a,b,c\n" + "yes,no,yes\n" * 8,
        "Q: Is it open?\nA: Yes, it is open daily.\n" * 3,
    ]
    for txt in eos_repetitions:
        assert detect_loop(txt, hit_token_limit=False) is False

    # And in results_diff with a `no_loop` check, EOS or omitted stop_reason gives 0 regressions
    suite_file = _write_jsonl(
        tmp_path / "loop_suite.jsonl",
        [{"id": f"p{i}", "tag": "guard", "prompt": "Repeat as requested.", "checks": ["no_loop"]} for i in range(3)],
    )
    a_file = _write_jsonl(
        tmp_path / "loop_a.jsonl",
        [{"id": f"p{i}", "output": "Done.", "stop_reason": "eos"} for i in range(3)],
    )
    b_eos = _write_jsonl(
        tmp_path / "loop_b_eos.jsonl",
        [{"id": f"p{i}", "output": txt, "stop_reason": "eos"} for i, txt in enumerate(eos_repetitions)],
    )
    b_unknown = _write_jsonl(
        tmp_path / "loop_b_unknown.jsonl",
        [{"id": f"p{i}", "output": txt} for i, txt in enumerate(eos_repetitions)],
    )
    assert run_results_diff(a_file, b_eos, suite_path=suite_file).coverage.regressions_total == 0
    assert run_results_diff(a_file, b_unknown, suite_path=suite_file).coverage.regressions_total == 0

    # False-positive guards even under hit_token_limit=True: emphasis, lists, tables, code, poems, CJK prose
    for safe_txt in (
        "no no no",
        "No, no, no, no!",
        "ha ha ha ha ha",
        "Wait wait wait, let me check that again.",
        "Shopping list:\n- Apples\n- Bananas\n- Oranges\n- Grapes\n- Pears",
        "Steps:\n1. Open the file\n2. Edit the config\n3. Save\n4. Run tests",
        "- Step 1: pass\n- Step 2: pass\n- Step 3: pass\n- Step 4: pass\n- Step 5: pass",
        "| A | B | C |\n| --- | --- | --- |\n| 0 | 0 | 0 |\n| 0 | 0 | 0 |\n| 0 | 0 | 0 |\n| 0 | 0 | 0 |\n| 0 | 0 | 0 |",
        "| Test | Result |\n| --- | --- |\n| a | yes |\n| b | yes |\n| c | yes |\n| d | yes |",
        "| A | B |\n| --- | --- |\n| yes | yes |\n| yes | yes |\n| yes | yes |\n| yes | yes |\n| yes | yes |\n| yes | yes |",
        "matrix = [\n  [0, 0, 0, 0, 0, 0],\n  [0, 0, 0, 0, 0, 0],\n  [0, 0, 0, 0, 0, 0],\n]",
        "function f() {\n  if (a) {\n    if (b) {\n      if (c) {\n        return 1;\n      }\n    }\n  }\n}",
        "def f\n  if a\n    if b\n      if c\n        x\n      end\n    end\n  end\nend",
        "self.a = a\nself.b = b\nself.c = c\nself.d = d\nself.e = e\nself.f = f",
        "The woods are lovely, dark and deep,\nBut I have promises to keep,\nAnd miles to go before I sleep,\nAnd miles to go before I sleep.",
        "Under the autumn sky we walked along the quiet river bank until dusk fell over the hills.\nStill the river flows on,\nStill the river flows on,\nStill the river flows on,",
        "Row, row, row your boat, gently down the stream. Merrily, merrily, merrily, merrily, life is but a dream.",
        "Let it snow, let it snow, let it snow!",
        "これはテストです。" + "東京は日本の首都です。" * 2 + "ありがとうございました。",
        "我们今天学习了很多知识，明天继续学习新的内容。" * 2 + "谢谢大家。",
    ):
        assert detect_loop(safe_txt, hit_token_limit=True) is False, safe_txt


def test_preflight_invalid_format_distinguishes_corrupt_config_missing_weights_and_files(
    tmp_path: Path,
) -> None:
    """CHECKPOINT_INVALID_FORMAT must accurately distinguish corrupt JSON, config-without-weights, and file paths."""
    good = _make_hf_safetensors_ckpt(tmp_path / "good")

    # 1. Folder with corrupt config.json (no weights) -> must report unreadable config.json with reason
    bad_cfg_only = tmp_path / "bad_cfg_only"
    bad_cfg_only.mkdir()
    (bad_cfg_only / "config.json").write_text("{not valid json", encoding="utf-8")

    # 2. Folder with corrupt config.json AND weight files -> must still catch unreadable config.json
    bad_cfg_with_weights = _make_hf_safetensors_ckpt(tmp_path / "bad_cfg_with_weights")
    (bad_cfg_with_weights / "config.json").write_text('{"model_type": }', encoding="utf-8")

    # 3. Folder with corrupt adapter_config.json -> must report unreadable adapter_config.json with reason
    bad_adapter = tmp_path / "bad_adapter"
    bad_adapter.mkdir()
    (bad_adapter / "adapter_config.json").write_text("not json", encoding="utf-8")

    # 4. Folder with valid config.json and NO weights -> must say config.json is valid but weights are missing
    cfg_no_weights = tmp_path / "cfg_no_weights"
    cfg_no_weights.mkdir()
    _write_json(cfg_no_weights / "config.json", {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 64})

    # 5. Path that is a file (both plain file and a safetensors file) -> must say it is a file, not a directory
    plain_file = tmp_path / "notes.txt"
    plain_file.write_text("hello", encoding="utf-8")
    sf_file = good / "model.safetensors"

    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        r1 = run_preflight(str(good), str(bad_cfg_only))
        r2 = run_preflight(str(good), str(bad_cfg_with_weights))
        r3 = run_preflight(str(good), str(bad_adapter))
        r4 = run_preflight(str(good), str(cfg_no_weights))
        r5 = run_preflight(str(good), str(plain_file))
        r6 = run_preflight(str(good), str(sf_file))

    for rep in (r1, r2, r3, r4, r5, r6):
        assert rep.ok is False
        assert rep.has_fatal is True

    f1 = [f for f in r1.findings if f.code == "CHECKPOINT_INVALID_FORMAT"]
    assert len(f1) == 1
    assert "config.json cannot be read" in f1[0].message
    assert "invalid JSON" in f1[0].message
    assert "no config.json" not in f1[0].message

    f2 = [f for f in r2.findings if f.code == "CHECKPOINT_INVALID_FORMAT"]
    assert len(f2) == 1
    assert "config.json cannot be read" in f2[0].message
    assert "invalid JSON" in f2[0].message

    f3 = [f for f in r3.findings if f.code == "CHECKPOINT_INVALID_FORMAT"]
    assert len(f3) == 1
    assert "adapter_config.json cannot be read" in f3[0].message
    assert "invalid JSON" in f3[0].message

    f4 = [f for f in r4.findings if f.code == "CHECKPOINT_INVALID_FORMAT"]
    assert len(f4) == 1
    assert "valid config.json" in f4[0].message and "no model weight files" in f4[0].message
    assert "no config.json" not in f4[0].message

    for rep in (r5, r6):
        ff = [f for f in rep.findings if f.code == "CHECKPOINT_INVALID_FORMAT"]
        assert len(ff) == 1
        assert "is a file, not a checkpoint directory" in ff[0].message

    # 6. Valid LoRA adapter with a broken stray config.json (PEFT never reads it) -> warning only, NOT fatal
    lora_stray_cfg = _make_lora_ckpt(tmp_path / "lora_stray_cfg", base_model=str(good))
    (lora_stray_cfg / "config.json").write_text("{corrupt stray config", encoding="utf-8")
    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        r7 = run_preflight(str(good), str(lora_stray_cfg))
    assert r7.ok is True
    assert r7.has_fatal is False
    assert not any(f.code == "CHECKPOINT_INVALID_FORMAT" for f in r7.findings)
    assert any(f.code == "CHECKPOINT_CONFIG_WARNING" and f.severity == "warning" for f in r7.findings)

    # 7. Folder with weight files but NO config.json -> fatal CHECKPOINT_INVALID_FORMAT (HF cannot load without config.json)
    weights_no_cfg = _make_hf_safetensors_ckpt(tmp_path / "weights_no_cfg")
    (weights_no_cfg / "config.json").unlink()
    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        r8 = run_preflight(str(good), str(weights_no_cfg))
    assert r8.ok is False
    assert r8.has_fatal is True
    f8 = [f for f in r8.findings if f.code == "CHECKPOINT_INVALID_FORMAT" and f.severity == "fatal"]
    assert len(f8) == 1
    assert "has model weight files but no config.json" in f8[0].message


def test_preflight_handles_long_names_null_bytes_and_symlink_loops_without_500(
    tmp_path: Path,
) -> None:
    """500-char paths (ENAMETOOLONG), embedded null bytes, and symlink loops report CHECKPOINT_NOT_FOUND, never crash."""
    from fastapi.testclient import TestClient
    from difflens.api import create_app

    good = _make_hf_safetensors_ckpt(tmp_path / "good")
    long_name = "a" * 500
    long_path = str(tmp_path / ("x" * 500))
    null_path = str(tmp_path / "bad\x00ckpt")
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        for bad in (long_name, long_path, null_path, str(loop_a)):
            rep = run_preflight(str(good), bad)
            assert rep.ok is False
            assert rep.has_fatal is True
            assert rep.model_b.exists is False
            assert any(f.code == "CHECKPOINT_NOT_FOUND" and f.side == "b" for f in rep.findings), (
                f"Expected CHECKPOINT_NOT_FOUND for {bad!r}, got {rep.findings}"
            )

        # Also verify via POST /api/preflight that 500-char names and null bytes return 200, not 500
        from difflens.storage import RunStore

        app = create_app(store=RunStore(home=tmp_path / "home"), auth_token="tok")
        client = TestClient(app)
        for bad in (long_name, null_path, str(loop_a)):
            resp = client.post(
                "/api/preflight",
                json={"model_a": str(good), "model_b": bad},
                headers={"X-DiffLens-Token": "tok"},
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["ok"] is False
            assert any(f["code"] == "CHECKPOINT_NOT_FOUND" for f in body["findings"])


def test_skill_md_error_codes_exist_in_source() -> None:
    """Every ALL_CAPS error/finding code mentioned in SKILL.md must exist in the Python source."""
    import re

    src_root = Path(__file__).resolve().parents[1] / "src" / "difflens"
    skill_text = (src_root / "skill" / "SKILL.md").read_text(encoding="utf-8")
    documented_codes = sorted(set(re.findall(r"`([A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+)`", skill_text)))
    assert documented_codes, "Expected error codes in SKILL.md"

    all_py_source = "\n".join(p.read_text(encoding="utf-8") for p in src_root.rglob("*.py"))
    missing = [code for code in documented_codes if f'"{code}"' not in all_py_source and f"'{code}'" not in all_py_source]
    assert not missing, f"SKILL.md names error codes not found in src/difflens: {missing}"


def test_uncached_hub_main_does_not_match_arbitrary_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bare Hub ID whose `main` ref is not cached must not match an arbitrary snapshot SHA."""
    from difflens.specs import compare_model_identities

    hub_cache = tmp_path / "hf_cache"
    sha = "a" * 40
    snap = hub_cache / "models--org--demo" / "snapshots" / sha
    snap.mkdir(parents=True)
    # Intentionally do NOT write refs/main
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(hub_cache))

    assert compare_model_identities("org/demo", str(snap)) == "different_revision"
    assert compare_model_identities("org/demo@main", str(snap)) == "different_revision"
    assert compare_model_identities("org/demo", "org/demo") == "same"
    assert compare_model_identities("org/demo", "org/demo@v2") == "different_revision"


def test_ssh_remote_probe_collects_v5_added_tokens_and_tokenizer_inspected(tmp_path: Path) -> None:
    """The SSH remote probe script collects transformers 5.x added tokens and reports tokenizer_inspected."""
    import subprocess
    import sys
    from difflens.remote.ssh import _REMOTE_CHECKPOINT_PROBE_SCRIPT

    ckpt = _make_hf_safetensors_ckpt(tmp_path / "v5_ckpt")
    # Remove v4 tokenizer_config.json decoder and write v5 format (extra_special_tokens + tokenizer.json)
    _write_json(ckpt / "tokenizer_config.json", {"extra_special_tokens": ["<|v5_extra|>"]})
    _write_json(ckpt / "special_tokens_map.json", {"additional_special_tokens": [{"content": "<|map_tok|>"}]})
    _write_json(ckpt / "tokenizer.json", {"added_tokens": [{"id": 100, "content": "<|tok_json_tok|>"}]})

    proc = subprocess.run(
        [sys.executable, "-c", _REMOTE_CHECKPOINT_PROBE_SCRIPT, str(ckpt), ""],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["tokenizer_inspected"] is True
    assert set(data["added_tokens"]) >= {"<|v5_extra|>", "<|map_tok|>", "<|tok_json_tok|>"}


def test_execution_plan_usable_and_requested_peak_vram_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GpuInfo.usable_vram_gb, ExecutionPlan.usable_vram_gb, and requested_peak_vram_gb across all modes."""
    from difflens.schemas import ExecutionPlan, compute_usable_vram_gb

    # Backwards-compatible optional defaults on legacy serialized plans / GPU info
    legacy_plan = ExecutionPlan(strategy="dual")
    assert legacy_plan.usable_vram_gb is None
    assert legacy_plan.requested_peak_vram_gb is None
    legacy_gpu = GpuInfo(index=0, name="Legacy", total_vram_gb=24.0, free_vram_gb=20.0)
    assert legacy_gpu.usable_vram_gb is None

    ckpt_a = _make_hf_safetensors_ckpt(tmp_path / "model_a", weight_seed=1)
    ckpt_b = _make_hf_safetensors_ckpt(tmp_path / "model_b", weight_seed=2)
    lora_b = _make_lora_ckpt(tmp_path / "lora_b", base_model=str(ckpt_a))

    # 1. Dual overflows and sequential fits (multi-GPU: CUDA + MPS margin check)
    gpus_two = [
        GpuInfo(index=0, name="GPU-20G", total_vram_gb=24.0, free_vram_gb=20.0, backend="cuda"),
        GpuInfo(index=1, name="Apple Silicon (MPS)", total_vram_gb=16.0, free_vram_gb=12.0, backend="mps"),
    ]
    with patch("difflens.preflight.detect_local_gpus", return_value=gpus_two):
        rep_dual_overflow = run_preflight(str(ckpt_a), str(ckpt_b), dtype="bf16", sequential=False)

    assert len(rep_dual_overflow.gpus) == 2
    assert rep_dual_overflow.gpus[0].usable_vram_gb == compute_usable_vram_gb(20.0) == 18.0
    assert rep_dual_overflow.gpus[1].usable_vram_gb == compute_usable_vram_gb(12.0) == 10.5

    plan = rep_dual_overflow.execution_plan
    assert plan is not None
    est_a = plan.estimated_model_a_gb
    est_b = plan.estimated_model_b_gb
    peak_dual = round(est_a + est_b, 2)
    peak_seq = round(max(est_a, est_b), 2)
    assert peak_dual > 18.0 >= peak_seq
    assert plan.strategy == "sequential"  # suggested fallback unchanged
    assert plan.estimated_peak_vram_gb == peak_seq  # unchanged for backwards compatibility
    assert plan.requested_peak_vram_gb == peak_dual  # actual need of current (dual) settings
    assert plan.usable_vram_gb == 18.0
    assert plan.requested_peak_vram_gb > plan.usable_vram_gb
    assert plan.safe is False
    assert rep_dual_overflow.vram_error is not None

    # 2. Sequential requested (fits)
    with patch("difflens.preflight.detect_local_gpus", return_value=[gpus_two[0]]):
        rep_seq = run_preflight(str(ckpt_a), str(ckpt_b), dtype="bf16", sequential=True)
    assert rep_seq.ok is True
    assert rep_seq.execution_plan is not None
    assert rep_seq.execution_plan.strategy == "sequential"
    assert rep_seq.execution_plan.estimated_peak_vram_gb == peak_seq
    assert rep_seq.execution_plan.requested_peak_vram_gb == peak_seq
    assert rep_seq.execution_plan.usable_vram_gb == 18.0

    # 3. Single-base LoRA hot-swap
    with patch("difflens.preflight.detect_local_gpus", return_value=[gpus_two[0]]):
        rep_lora = run_preflight(str(ckpt_a), str(lora_b), dtype="bf16", sequential=False)
    assert rep_lora.ok is True
    assert rep_lora.execution_plan is not None
    expected_lora = round(max(rep_lora.execution_plan.estimated_model_a_gb, rep_lora.execution_plan.estimated_model_b_gb) + 0.2, 2)
    assert rep_lora.execution_plan.strategy == "lora_hot_swap"
    assert rep_lora.execution_plan.estimated_peak_vram_gb == expected_lora
    assert rep_lora.execution_plan.requested_peak_vram_gb == expected_lora
    assert rep_lora.execution_plan.usable_vram_gb == 18.0

    # 4. CPU (no GPU detected): dual, sequential, and hot-swap
    with patch("difflens.preflight.detect_local_gpus", return_value=[]):
        rep_cpu_dual = run_preflight(str(ckpt_a), str(ckpt_b), dtype="bf16", sequential=False)
        rep_cpu_seq = run_preflight(str(ckpt_a), str(ckpt_b), dtype="bf16", sequential=True)
        rep_cpu_lora = run_preflight(str(ckpt_a), str(lora_b), dtype="bf16", sequential=False)
    for rep_cpu, expected_peak, expected_strat in (
        (rep_cpu_dual, peak_dual, "cpu"),
        (rep_cpu_seq, peak_seq, "cpu"),
        (rep_cpu_lora, expected_lora, "lora_hot_swap"),
    ):
        assert rep_cpu.execution_plan is not None
        assert rep_cpu.execution_plan.strategy == expected_strat
        assert rep_cpu.execution_plan.device == "cpu"
        assert rep_cpu.execution_plan.usable_vram_gb is None
        assert rep_cpu.execution_plan.estimated_peak_vram_gb == expected_peak
        assert rep_cpu.execution_plan.requested_peak_vram_gb == expected_peak

    # 5. One unknown model (uncached Hub repo on side B)
    empty_hub = tmp_path / "empty_hf_cache"
    empty_hub.mkdir()
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(empty_hub))
    with patch("difflens.preflight.detect_local_gpus", return_value=[gpus_two[0]]):
        rep_unknown = run_preflight(str(ckpt_a), "uncached-org/unknown-model-v1", dtype="bf16", sequential=False)
    assert rep_unknown.execution_plan is not None
    assert rep_unknown.execution_plan.estimate_partial is True
    assert rep_unknown.execution_plan.unknown_vram_sides == ["b"]
    assert rep_unknown.execution_plan.safe is False
    assert rep_unknown.execution_plan.estimated_peak_vram_gb == est_a
    assert rep_unknown.execution_plan.requested_peak_vram_gb == est_a
    assert rep_unknown.execution_plan.usable_vram_gb == 18.0


def test_results_diff_records_bounded_unmatched_prompts_and_keeps_cli_json_bounded(tmp_path: Path) -> None:
    """results_diff keeps unmatched rows bounded per side and length without affecting verdict/outcomes/CLI JSON."""
    from difflens.cli import format_run_summary_json
    from difflens.results_diff import (
        _MAX_UNMATCHED_ANSWER_CHARS,
        _MAX_UNMATCHED_PER_SIDE,
        _MAX_UNMATCHED_PROMPT_CHARS,
    )
    from difflens.schemas import CoverageSummary
    from difflens.storage import RunStore

    # Legacy CoverageSummary without `unmatched` still validates cleanly
    assert CoverageSummary.model_validate({"total_prompts": 1, "unmatched_a": 2}).unmatched == []

    # Baseline matched-only files to verify verdict/outcomes stay identical
    base_a = tmp_path / "base_a.jsonl"
    base_b = tmp_path / "base_b.jsonl"
    shared_row_a = json.dumps({"id": "shared_1", "prompt": "2+2?", "output": "4", "passed": True})
    shared_row_b = json.dumps({"id": "shared_1", "prompt": "2+2?", "output": "4", "passed": True})
    base_a.write_text(shared_row_a + "\n", encoding="utf-8")
    base_b.write_text(shared_row_b + "\n", encoding="utf-8")
    baseline = run_results_diff(base_a, base_b)

    # Files with 205 unmatched rows in A (first has huge prompt/answer) and 203 in B
    extra_a = _MAX_UNMATCHED_PER_SIDE + 5
    extra_b = _MAX_UNMATCHED_PER_SIDE + 3
    lines_a = [shared_row_a]
    for i in range(extra_a):
        prompt_text = ("P" * (_MAX_UNMATCHED_PROMPT_CHARS + 120)) if i == 0 else f"prompt A {i}"
        answer_text = ("A" * (_MAX_UNMATCHED_ANSWER_CHARS + 250)) if i == 0 else f"answer A {i}"
        lines_a.append(json.dumps({"id": f"only_a_{i}", "prompt": prompt_text, "output": answer_text}))
    lines_b = [shared_row_b]
    for i in range(extra_b):
        lines_b.append(json.dumps({"id": f"only_b_{i}", "prompt": f"prompt B {i}", "output": f"answer B {i}"}))

    fa = tmp_path / "a.jsonl"
    fb = tmp_path / "b.jsonl"
    fa.write_text("\n".join(lines_a) + "\n", encoding="utf-8")
    fb.write_text("\n".join(lines_b) + "\n", encoding="utf-8")

    bundle = run_results_diff(fa, fb)
    assert bundle.verdict == baseline.verdict
    assert RunStore._bundle_summary(bundle)["outcomes"] == RunStore._bundle_summary(baseline)["outcomes"]
    assert bundle.coverage.total_prompts == 1
    assert bundle.coverage.unmatched_a == extra_a
    assert bundle.coverage.unmatched_b == extra_b

    unmatched = bundle.coverage.unmatched
    a_items = [u for u in unmatched if u.side == "a"]
    b_items = [u for u in unmatched if u.side == "b"]
    assert len(a_items) == _MAX_UNMATCHED_PER_SIDE
    assert len(b_items) == _MAX_UNMATCHED_PER_SIDE
    assert a_items[0].prompt_id == "only_a_0"
    assert len(a_items[0].prompt) == _MAX_UNMATCHED_PROMPT_CHARS
    assert a_items[0].prompt.endswith("…")
    assert len(a_items[0].answer) == _MAX_UNMATCHED_ANSWER_CHARS
    assert a_items[0].answer.endswith("…")
    assert b_items[0].model_dump() == {
        "prompt_id": "only_b_0",
        "side": "b",
        "prompt": "prompt B 0",
        "answer": "answer B 0",
    }

    # CLI --json summary keeps counts but excludes the unmatched list
    store = RunStore(home=tmp_path / "store")
    store.save_run(bundle)
    cli_json = format_run_summary_json(bundle, store)
    assert cli_json["coverage"]["unmatched_a"] == extra_a
    assert cli_json["coverage"]["unmatched_b"] == extra_b
    assert "unmatched" not in cli_json["coverage"]

    # Positional matching (no IDs) also records unmatched trailing rows
    pos_a = tmp_path / "pos_a.jsonl"
    pos_b = tmp_path / "pos_b.jsonl"
    pos_a.write_text(
        json.dumps({"prompt": "q1", "output": "a1"}) + "\n",
        encoding="utf-8",
    )
    pos_b.write_text(
        json.dumps({"prompt": "q1", "output": "b1"})
        + "\n"
        + json.dumps({"prompt": "q2", "output": "b2"})
        + "\n",
        encoding="utf-8",
    )
    pos_bundle = run_results_diff(pos_a, pos_b)
    assert pos_bundle.coverage.unmatched_a == 0
    assert pos_bundle.coverage.unmatched_b == 1
    assert [u.model_dump() for u in pos_bundle.coverage.unmatched] == [
        {"prompt_id": "p2", "side": "b", "prompt": "q2", "answer": "b2"}
    ]
