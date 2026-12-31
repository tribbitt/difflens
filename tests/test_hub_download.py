"""Unit tests for targeted Hugging Face Hub pre-download and aggregate byte progress."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest


def test_hub_download_file_selection_excludes_unused_formats_and_dirs() -> None:
    """select_repo_files picks only needed config/tokenizer/weights and skips GGUF, ONNX, original/, etc."""
    from difflens.engine.hub_download import RepoFileEntry, select_repo_files

    siblings = [
        RepoFileEntry("config.json", 500),
        RepoFileEntry("generation_config.json", 200),
        RepoFileEntry("tokenizer.json", 2_000_000),
        RepoFileEntry("tokenizer_config.json", 1_000),
        RepoFileEntry("chat_template.jinja", 800),
        RepoFileEntry("model.safetensors.index.json", 4_000),
        RepoFileEntry("model-00001-of-00002.safetensors", 100_000_000),
        RepoFileEntry("model-00002-of-00002.safetensors", 100_000_000),
        RepoFileEntry("consolidated.00.safetensors", 200_000_000),
        RepoFileEntry("pytorch_model.bin", 200_000_000),
        RepoFileEntry("model.Q4_K_M.gguf", 80_000_000),
        RepoFileEntry("flax_model.msgpack", 200_000_000),
        RepoFileEntry("tf_model.h5", 200_000_000),
        RepoFileEntry("onnx/model.onnx", 150_000_000),
        RepoFileEntry("original/consolidated.00.pth", 200_000_000),
        RepoFileEntry("README.md", 10_000),
        RepoFileEntry("modeling_custom.py", 5_000),
    ]
    selected, is_adapter = select_repo_files(
        siblings,
        trust_remote_code=False,
        weight_map_loader=lambda name: ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
    )
    assert is_adapter is False
    assert set(selected) == {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }

    # trust_remote_code=True includes root .py files
    selected_trc, _ = select_repo_files(siblings, trust_remote_code=True)
    assert "modeling_custom.py" in selected_trc
    assert "onnx/model.onnx" not in selected_trc
    assert "original/consolidated.00.pth" not in selected_trc
    assert "model.Q4_K_M.gguf" not in selected_trc

    # Without safetensors, falls back to pytorch_model.bin
    bin_only = [
        RepoFileEntry("config.json", 500),
        RepoFileEntry("tokenizer.json", 1_000),
        RepoFileEntry("pytorch_model.bin", 50_000_000),
        RepoFileEntry("model.gguf", 40_000_000),
    ]
    sel_bin, _ = select_repo_files(bin_only)
    assert set(sel_bin) == {"config.json", "tokenizer.json", "pytorch_model.bin"}

    # LoRA adapter prefers adapter_model.safetensors over adapter_model.bin
    lora_files = [
        RepoFileEntry("adapter_config.json", 400),
        RepoFileEntry("adapter_model.safetensors", 5_000_000),
        RepoFileEntry("adapter_model.bin", 5_000_000),
        RepoFileEntry("tokenizer_config.json", 800),
        RepoFileEntry("README.md", 1_000),
    ]
    sel_lora, is_lora = select_repo_files(lora_files)
    assert is_lora is True
    assert set(sel_lora) == {"adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json"}


def test_hub_download_progress_fake_client_xet_throttling_lora_offline_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fake hub client tests aggregate byte progress (HTTP & xet), unknown totals, LoRA+base, offline, and errors."""
    import json

    import difflens.engine.hub_download as hd_mod
    import difflens.engine.loader as loader_mod
    from difflens.engine.hub_download import RepoFileEntry, ensure_side_downloaded
    from difflens.schemas import ModelRef
    from difflens.specs import classify_model_load_error, exception_load_side

    class _FakeHubClient:
        def __init__(self, repos: dict[str, dict[str, Any]], *, offline: bool = False, xet_mode: bool = False) -> None:
            self.repos = repos
            self.offline = offline
            self.xet_mode = xet_mode
            self.cache: dict[tuple[str, str, str | None], Path] = {}
            self.repo_info_calls: list[tuple[str, str | None]] = []
            self.download_calls: list[tuple[str, str, str | None]] = []
            self.now = 0.0

        def clock(self) -> float:
            return self.now

        def is_offline(self) -> bool:
            return self.offline

        def try_to_load_from_cache(self, repo_id: str, filename: str, *, revision: str | None = None) -> str | None:
            p = self.cache.get((repo_id, filename, revision)) or self.cache.get((repo_id, filename, None))
            return str(p) if p is not None and p.is_file() else None

        def repo_info(self, repo_id: str, *, revision: str | None = None) -> tuple[str | None, list[RepoFileEntry]]:
            self.repo_info_calls.append((repo_id, revision))
            spec = self.repos[repo_id]
            if "error" in spec:
                raise spec["error"]
            return spec.get("sha", "a" * 40), spec["siblings"]

        def hf_hub_download(
            self,
            repo_id: str,
            filename: str,
            *,
            revision: str | None = None,
            tqdm_class: type[Any] | None = None,
        ) -> str:
            self.download_calls.append((repo_id, filename, revision))
            spec = self.repos[repo_id]
            size_map = {s.rfilename: s.size for s in spec["siblings"]}
            fsize = size_map.get(filename)
            chunks = spec.get("chunks", {}).get(filename, [fsize or 100])
            if tqdm_class is not None:
                with tqdm_class(total=fsize, initial=0) as bar:
                    for dt, nbytes in chunks:
                        self.now += dt
                        if self.xet_mode:
                            # hf_xet streams network bytes via update_transfer while disk update() lags at 0
                            bar.update_transfer(nbytes)
                        else:
                            bar.update(nbytes)
                            bar.update_transfer(nbytes)
                    if self.xet_mode and fsize:
                        bar.update(fsize)
            out_dir = tmp_path / "hub_cache" / repo_id.replace("/", "--")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / filename
            out_file.parent.mkdir(parents=True, exist_ok=True)
            content = spec.get("contents", {}).get(filename, "x")
            out_file.write_text(content, encoding="utf-8")
            sha = spec.get("sha", "a" * 40)
            self.cache[(repo_id, filename, revision)] = out_file
            self.cache[(repo_id, filename, sha)] = out_file
            self.cache[(repo_id, filename, None)] = out_file
            return str(out_file)

    # 1) Multi-file Xet download: aggregate bytes grow monotonically across files, throttled at 0.5s
    repos_xet = {
        "org/m1": {
            "sha": "1" * 40,
            "siblings": [
                RepoFileEntry("config.json", 1_000),
                RepoFileEntry("tokenizer.json", 2_000_000),
                RepoFileEntry("model.safetensors", 10_000_000),
                RepoFileEntry("model.gguf", 5_000_000),
            ],
            "chunks": {
                "config.json": [(0.05, 1_000)],
                "tokenizer.json": [(0.2, 1_000_000), (0.4, 1_000_000)],
                "model.safetensors": [(0.2, 2_000_000), (0.2, 2_000_000), (0.3, 3_000_000), (0.6, 3_000_000)],
            },
        }
    }
    client_xet = _FakeHubClient(repos_xet, xet_mode=True)
    updates: list[tuple[int, int | None]] = []
    did_dl = ensure_side_downloaded(
        ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
        on_progress=lambda dl, tot: updates.append((dl, tot)),
        hub_client=client_xet,
        min_interval_sec=0.5,
        clock=client_xet.clock,
    )
    assert did_dl is True
    assert all(fname != "model.gguf" for _, fname, _ in client_xet.download_calls)
    assert updates[0] == (0, 12_001_000)
    assert all(tot == 12_001_000 for _, tot in updates)
    # Monotonic across file boundaries (never resets to 0 between tokenizer.json and model.safetensors)
    dl_vals = [dl for dl, _ in updates]
    assert dl_vals == sorted(dl_vals)
    assert dl_vals[-1] == 12_001_000
    assert 3 <= len(updates) <= 6  # throttled (not every single chunk)

    # 2) Already cached -> zero repo_info / download calls, returns False
    prev_info_count = len(client_xet.repo_info_calls)
    prev_dl_count = len(client_xet.download_calls)
    updates_cached: list[tuple[int, int | None]] = []
    assert (
        ensure_side_downloaded(
            ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
            on_progress=lambda dl, tot: updates_cached.append((dl, tot)),
            hub_client=client_xet,
        )
        is False
    )
    assert len(client_xet.repo_info_calls) == prev_info_count
    assert len(client_xet.download_calls) == prev_dl_count
    assert updates_cached == []

    # 3) Offline mode -> zero network calls
    client_off = _FakeHubClient(repos_xet, offline=True)
    assert (
        ensure_side_downloaded(
            ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
            on_progress=lambda dl, tot: None,
            hub_client=client_off,
        )
        is False
    )
    assert client_off.repo_info_calls == []

    # 4) Unknown file size -> download_bytes is None while downloaded_bytes still grows
    repos_unk = {
        "org/unk": {
            "sha": "2" * 40,
            "siblings": [
                RepoFileEntry("config.json", 500),
                RepoFileEntry("model.safetensors", None),
            ],
            "chunks": {
                "config.json": [(0.0, 500)],
                "model.safetensors": [(0.6, 4_000_000), (0.6, 6_000_000)],
            },
        }
    }
    client_unk = _FakeHubClient(repos_unk, xet_mode=False)
    unk_updates: list[tuple[int, int | None]] = []
    assert (
        ensure_side_downloaded(
            ModelRef(raw="org/unk", kind="hf_hub", path="org/unk"),
            on_progress=lambda dl, tot: unk_updates.append((dl, tot)),
            hub_client=client_unk,
            min_interval_sec=0.5,
            clock=client_unk.clock,
        )
        is True
    )
    assert all(tot is None for _, tot in unk_updates)
    assert unk_updates[0][0] == 0 and unk_updates[-1][0] >= 10_000_500

    # 5) LoRA adapter + uncached Hub base downloads both under one combined total
    repos_lora = {
        "org/adapter": {
            "sha": "3" * 40,
            "siblings": [
                RepoFileEntry("adapter_config.json", 200),
                RepoFileEntry("adapter_model.safetensors", 3_000_000),
            ],
            "contents": {"adapter_config.json": json.dumps({"base_model_name_or_path": "org/base"})},
            "chunks": {"adapter_model.safetensors": [(0.6, 3_000_000)]},
        },
        "org/base": {
            "sha": "4" * 40,
            "siblings": [
                RepoFileEntry("config.json", 400),
                RepoFileEntry("tokenizer.json", 1_000_000),
                RepoFileEntry("model.safetensors", 20_000_000),
            ],
            "chunks": {
                "config.json": [(0.1, 400)],
                "tokenizer.json": [(0.6, 1_000_000)],
                "model.safetensors": [(0.6, 20_000_000)],
            },
        },
    }
    client_lora = _FakeHubClient(repos_lora)
    lora_updates: list[tuple[int, int | None]] = []
    assert (
        ensure_side_downloaded(
            ModelRef(raw="org/adapter", kind="hf_hub", path="org/adapter"),
            on_progress=lambda dl, tot: lora_updates.append((dl, tot)),
            hub_client=client_lora,
            min_interval_sec=0.5,
            clock=client_lora.clock,
        )
        is True
    )
    assert lora_updates[0] == (0, 24_000_400)
    assert lora_updates[-1] == (24_000_400, 24_000_400)

    # 6) load_model_pair emits Downloading -> Loading (null bytes)
    events: list[tuple[str, str, int | None, int | None]] = []
    monkeypatch.setattr(loader_mod, "load_tokenizer", lambda ref, **kw: object())
    monkeypatch.setattr(loader_mod, "_load_single_model", lambda ref, **kw: object())
    monkeypatch.setattr(
        hd_mod,
        "ensure_side_downloaded",
        lambda ref, on_progress, **kw: (on_progress(50, 100), on_progress(100, 100), True)[-1] if ref.path == "org/a" else False,
    )
    loader_mod.load_model_pair(
        ModelRef(raw="org/a", kind="hf_hub", path="org/a"),
        ModelRef(raw="org/b", kind="hf_hub", path="org/b"),
        device="cpu",
        dtype="fp32",
        eager=True,
        on_load_side=lambda s: events.append(("load", s, None, None)),
        on_download_progress=lambda s, dl, tot: events.append(("dl", s, dl, tot)),
    )
    assert events[0] == ("dl", "a", 50, 100)
    assert events[1] == ("dl", "a", 100, 100)
    assert events[2] == ("load", "a", None, None)

    # 7) Planning failure (offline unrecognized cache or mirror without repo_info) never fails load
    unrecognized_dir = tmp_path / "hub_cache" / "org--qwen_custom"
    unrecognized_dir.mkdir(parents=True, exist_ok=True)
    (unrecognized_dir / "config.json").write_text("{}", encoding="utf-8")
    (unrecognized_dir / "model.safetensors").write_text("x", encoding="utf-8")
    (unrecognized_dir / "qwen.tiktoken").write_text("x", encoding="utf-8")

    client_plan_fail = _FakeHubClient(
        {"org/qwen_custom": {"error": ConnectionError("no network")}},
        offline=False,
    )
    client_plan_fail.cache[("org/qwen_custom", "config.json", None)] = unrecognized_dir / "config.json"
    plan_updates: list[tuple[int, int | None]] = []
    assert (
        ensure_side_downloaded(
            ModelRef(raw="org/qwen_custom", kind="hf_hub", path="org/qwen_custom"),
            on_progress=lambda dl, tot: plan_updates.append((dl, tot)),
            hub_client=client_plan_fail,
        )
        is False
    )
    assert plan_updates == []

    # 8) Download failure falls back to from_pretrained and returns True so loader clears download bar
    class _FailingDownloadClient(_FakeHubClient):
        def __init__(self, repos: dict[str, dict[str, Any]], dl_error: BaseException) -> None:
            super().__init__(repos)
            self._dl_error = dl_error

        def hf_hub_download(
            self, repo_id: str, filename: str, *, revision: str | None = None, tqdm_class: type[Any] | None = None
        ) -> str:
            raise self._dl_error

    client_dl_fail = _FailingDownloadClient(repos_xet, RuntimeError("mirror file error"))
    dl_fail_updates: list[tuple[int, int | None]] = []
    assert (
        ensure_side_downloaded(
            ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
            on_progress=lambda dl, tot: dl_fail_updates.append((dl, tot)),
            hub_client=client_dl_fail,
        )
        is True
    )
    assert dl_fail_updates == [(0, 12_001_000)]

    # End-to-end through load_model_pair: download failure resets to Loading and still succeeds via from_pretrained
    fallback_events: list[tuple[str, str, int | None, int | None]] = []
    monkeypatch.setattr(hd_mod, "_DefaultHubClient", lambda: _FailingDownloadClient(repos_xet, RuntimeError("transient")))
    monkeypatch.setattr(hd_mod, "ensure_side_downloaded", ensure_side_downloaded)
    loader_mod.load_model_pair(
        ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
        ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
        device="cpu",
        dtype="fp32",
        eager=True,
        on_load_side=lambda s: fallback_events.append(("load", s, None, None)),
        on_download_progress=lambda s, dl, tot: fallback_events.append(("dl", s, dl, tot)),
    )
    assert ("dl", "a", 0, 12_001_000) in fallback_events
    assert ("load", "a", None, None) in fallback_events

    # 9) Cancel (SystemExit / KeyboardInterrupt) passes straight through planning and file download
    for cancel_exc in (SystemExit(143), KeyboardInterrupt()):
        client_cancel_plan = _FakeHubClient({"org/m1": {"error": cancel_exc}})
        with pytest.raises(type(cancel_exc)):
            ensure_side_downloaded(
                ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
                on_progress=lambda dl, tot: None,
                hub_client=client_cancel_plan,
            )
        client_cancel_dl = _FailingDownloadClient(repos_xet, cancel_exc)
        with pytest.raises(type(cancel_exc)):
            ensure_side_downloaded(
                ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
                on_progress=lambda dl, tot: None,
                hub_client=client_cancel_dl,
            )

    # 10) Nonexistent repo on side B: pre-download skips, from_pretrained raises MODEL_NOT_FOUND with side == "b"
    missing_err = OSError("404 Client Error: Repository Not Found for url: org/missing")
    client_missing = _FakeHubClient(
        {
            "org/a": {"sha": "5" * 40, "siblings": [RepoFileEntry("config.json", 10)]},
            "org/missing": {"error": missing_err},
        }
    )
    monkeypatch.setattr(hd_mod, "_DefaultHubClient", lambda: client_missing)

    def _tok_missing_b(ref: ModelRef, **kw: Any) -> object:
        if ref.path == "org/missing":
            raise missing_err
        return object()

    monkeypatch.setattr(loader_mod, "load_tokenizer", _tok_missing_b)
    with pytest.raises(OSError) as err_info:
        loader_mod.load_model_pair(
            ModelRef(raw="org/a", kind="hf_hub", path="org/a"),
            ModelRef(raw="org/missing", kind="hf_hub", path="org/missing"),
            device="cpu",
            dtype="fp32",
            eager=False,
            on_download_progress=lambda s, dl, tot: None,
        )
    assert exception_load_side(err_info.value) == "b"
    classified = classify_model_load_error(err_info.value)
    assert classified is not None
    assert classified.error_code == "MODEL_NOT_FOUND"
    assert classified.details["side"] == "b"
