"""Tests for what the page knows about models, suites, and eval files on this machine."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from support import make_rich_bundle, write_fake_checkpoint, write_text

from difflens.api import create_app
from difflens.schemas import (
    ModelRef,
)
from difflens.storage import RunStore


@pytest.fixture
def model_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, RunStore]:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    store = RunStore(home=tmp_path / "home")
    client = TestClient(create_app(store=store, auth_token="tok"), headers={"X-DiffLens-Token": "tok"})
    return client, store


def _cache_model(hub: Path, repo: str, weights: dict[str, int | None], config: dict[str, Any] | None = None) -> Path:
    """A repo in a Hugging Face cache. A weight file with the size None is a link to a file that is not there."""
    repo_dir = hub / f"models--{repo.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / ("c" * 40)
    snapshot.mkdir(parents=True)
    (repo_dir / "refs").mkdir()
    (repo_dir / "blobs").mkdir()
    (repo_dir / "refs" / "main").write_text("c" * 40, encoding="utf-8")
    (snapshot / "config.json").write_text(
        json.dumps(config or {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}), encoding="utf-8"
    )
    for name, size in weights.items():
        blob = repo_dir / "blobs" / name
        if size is not None:
            blob.write_bytes(b"0" * size)
        (snapshot / name).symlink_to(blob)
    return snapshot


def test_model_list_says_what_is_on_disk(model_client: tuple[TestClient, RunStore], tmp_path: Path) -> None:
    client, _ = model_client
    hub = tmp_path / "hub"
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    _cache_model(hub, "org/full", {shards[0]: 30, shards[1]: 12, "pytorch_model.bin": 99})
    _cache_model(hub, "org/half", {shards[0]: 30})
    indexed = _cache_model(hub, "org/indexed", {shards[0]: 30, shards[1]: None})
    index = {"weight_map": {"a": shards[0], "b": shards[1]}}
    (indexed / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    _cache_model(hub, "org/config-only", {})
    _cache_model(hub, "org/vision", {"model.safetensors": 5}, {"model_type": "vit", "architectures": ["ViTModel"]})

    models = {m["ref"]: m for m in client.get("/api/models/recent").json()["models"]}
    # Only the weights that load count, so the size does not have the .bin copy.
    assert (models["org/full"]["state"], models["org/full"]["size_bytes"]) == ("ready", 42)
    assert (models["org/half"]["state"], models["org/half"]["size_bytes"]) == ("partial", 30)
    assert models["org/indexed"]["state"] == "partial"
    assert models["org/config-only"]["state"] == "no_weights"
    assert "org/vision" not in models


def test_model_list_has_each_model_once_and_finds_neighbors(model_client: tuple[TestClient, RunStore], tmp_path: Path) -> None:
    client, store = model_client
    snapshot = _cache_model(tmp_path / "hub", "org/base", {"model.safetensors": 8})
    run_dir = tmp_path / "training"
    for name in ("checkpoint-500", "checkpoint-1000"):
        write_fake_checkpoint(run_dir / name)
    adapter = run_dir / "adapter"
    adapter.mkdir()
    adapter_config = {"peft_type": "LORA", "r": 4, "base_model_name_or_path": "org/base"}
    (adapter / "adapter_config.json").write_text(json.dumps(adapter_config), encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"0" * 7)
    (run_dir / "logs").mkdir()

    bundle = make_rich_bundle("run_models")
    bundle.model_a = ModelRef(raw=str(snapshot), kind="local", path=str(snapshot))
    bundle.model_b = ModelRef(raw=str(run_dir / "checkpoint-500"), kind="local", path=str(run_dir / "checkpoint-500"))
    store.save_run(bundle)
    remote = make_rich_bundle("run_remote")
    remote.model_a = ModelRef(raw="h100:runs/a", kind="ssh", host="h100", path="runs/a")
    remote.model_b = ModelRef(raw=str(tmp_path / "deleted"), kind="local", path=str(tmp_path / "deleted"))
    store.save_run(remote)

    models = {m["ref"]: m for m in client.get("/api/models/recent").json()["models"]}
    # The cache folder of the run has its Hugging Face name, which an adapter also uses for its base.
    assert set(models) == {
        "org/base",
        "h100:runs/a",
        str(run_dir / "checkpoint-500"),
        str(run_dir / "checkpoint-1000"),
        str(adapter),
    }
    assert models["org/base"]["path"] == str(snapshot.resolve())
    assert models["org/base"]["last_used"] == bundle.created_at
    assert models["h100:runs/a"]["state"] == "unknown"
    assert models[str(run_dir / "checkpoint-1000")]["last_used"] is None
    lora = models[str(adapter)]
    assert (lora["is_lora"], lora["base"], lora["rank"], lora["state"]) == (True, "org/base", 4, "ready")
    assert lora["size_bytes"] == 7


def test_model_list_skips_names_that_only_failed(model_client: tuple[TestClient, RunStore]) -> None:
    client, store = model_client
    for run_id, status, name in (("run_bad", "failed", "org/typo"), ("run_good", "completed", "org/worked")):
        bundle = make_rich_bundle(run_id)
        bundle.status = status  # type: ignore[assignment]
        bundle.model_a = bundle.model_b = ModelRef(raw=name, kind="hf_hub", path=name)
        store.save_run(bundle)
    models = client.get("/api/models/recent").json()["models"]
    # It can also be a relative folder of a terminal, so the list does not say that it is not downloaded.
    assert [(m["ref"], m["state"]) for m in models] == [("org/worked", "unknown")]


def test_describe_model_for_each_kind_of_text(model_client: tuple[TestClient, RunStore], tmp_path: Path) -> None:
    client, _ = model_client
    _cache_model(tmp_path / "hub", "org/base", {"model.safetensors": 8})
    ckpt = tmp_path / "ckpt"
    write_fake_checkpoint(ckpt)
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    unmerged = tmp_path / "unmerged"
    (unmerged / "pytorch_model_fsdp_0").mkdir(parents=True)
    (unmerged / "config.json").write_text("{}", encoding="utf-8")

    def describe(ref: str) -> dict[str, Any]:
        res = client.get("/api/models/describe", params={"ref": ref})
        assert res.status_code == 200, res.text
        return res.json()

    assert describe("org/base")["state"] == "ready"
    assert describe("org/base")["path"] == describe(f"{tmp_path}/hub/models--org--base/snapshots/{'c' * 40}")["path"]
    assert describe(f"org/base@{'c' * 40}")["state"] == "ready"
    assert describe("org/base@v2")["state"] == "not_downloaded"
    assert describe("org/other")["state"] == "not_downloaded"
    assert describe("ssh://h100/runs/a")["host"] == "h100"
    assert describe(str(ckpt))["state"] == "ready"
    assert describe(str(tmp_path))["state"] == "not_a_model"
    assert describe(str(tmp_path / "nope"))["state"] == "missing"
    assert describe(str(tmp_path / "notes.txt"))["state"] == "file"
    assert describe(str(tmp_path / ("x" * 500)))["state"] == "missing"
    assert describe("x" * 500)["state"] == "missing"
    assert describe("org/" + "x" * 500)["state"] == "not_downloaded"
    assert describe(str(unmerged))["state"] == "unknown"  # the setup check explains these
    (unmerged / "config.json").unlink()
    assert describe(str(unmerged))["state"] == "unknown"
    assert client.get("/api/models/describe", params={"ref": ""}).status_code == 422
    assert client.get("/api/models/describe", params={"ref": "org/base"}, headers={"X-DiffLens-Token": "x"}).status_code == 401


def test_browse_tells_an_empty_folder_from_a_missing_one(
    model_client: tuple[TestClient, RunStore], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import difflens.remote.ssh as ssh_mod

    client, _ = model_client
    write_fake_checkpoint(tmp_path / "runs" / "ckpt")
    (tmp_path / "runs" / "empty").mkdir()

    def browse(path: Path) -> dict[str, Any]:
        return client.get("/api/hosts/local/browse", params={"path": str(path)}).json()

    listing = browse(tmp_path / "runs")
    entries = {e["name"]: e for e in listing["entries"]}
    assert (entries["ckpt"]["model_type"], entries["ckpt"]["state"]) == ("llama", "ready")
    assert not entries["empty"]["is_checkpoint"]
    assert browse(tmp_path / "runs" / "ckpt")["folder"]["state"] == "ready"
    assert browse(tmp_path / "runs" / "empty")["exists"] is True

    write_fake_checkpoint(tmp_path / "broken" / "half-written")
    (tmp_path / "broken" / "half-written" / "config.json").write_text('{"model_type": ', encoding="utf-8")
    (tmp_path / "broken" / "app").mkdir()
    (tmp_path / "broken" / "app" / "config.json").write_text('{"port": 80}', encoding="utf-8")
    entries = {e["name"]: e for e in browse(tmp_path / "broken")["entries"]}
    assert (entries["half-written"]["is_checkpoint"], entries["half-written"]["state"]) == (True, "bad_config")
    assert not entries["app"]["is_checkpoint"]
    missing = browse(tmp_path / "nope" / "deeper")
    assert (missing["exists"], missing["nearest"]) == (False, str(tmp_path))
    assert browse(tmp_path / ("x" * 500) / "deeper")["nearest"] == str(tmp_path)

    if os.name == "posix" and os.geteuid() != 0:
        (tmp_path / "runs" / "empty").chmod(0)
        try:
            assert client.get("/api/hosts/local/browse", params={"path": str(tmp_path / "runs" / "empty")}).status_code == 403
        finally:
            (tmp_path / "runs" / "empty").chmod(0o755)

    def fail(host: str, path: str = "~") -> None:
        raise RuntimeError(f"Failed to browse '{host}:{path}': ssh: connection refused")

    monkeypatch.setattr(ssh_mod, "browse_remote_dir", fail)
    error = client.get("/api/hosts/h100/browse", params={"path": "/x"})
    assert (error.status_code, error.json()["detail"]) == (502, "ssh: connection refused")

    # The remote script gives the same answer for both, so the page must not claim either.
    monkeypatch.setattr(ssh_mod, "browse_remote_dir", lambda host, path="~": [])
    assert client.get("/api/hosts/h100/browse", params={"path": "/x"}).json()["exists"] is None


def test_describe_file_says_what_a_run_would_reject(model_client: tuple[TestClient, RunStore], tmp_path: Path) -> None:
    client, _ = model_client

    def describe(kind: str, name: str, text: str | bytes | None = None) -> dict[str, Any]:
        path = tmp_path / name
        if text is not None:
            path.write_bytes(text if isinstance(text, bytes) else text.encode())
        res = client.get("/api/files/describe", params={"kind": kind, "path": str(path)})
        assert res.status_code == 200, res.text
        body = res.json()
        assert str(tmp_path) not in (body["problem"] or ""), "the page shows the text at the field, so it has no path"
        return body

    good = describe("suite", "good.jsonl", '{"id": "a", "prompt": "x", "checks": ["json"]}\n\n{"id": "b", "prompt": "y"}\n')
    assert (good["count"], good["note"], good["problem"]) == (2, None, None)
    assert describe("suite", "no-prompt.jsonl", '{"id": "a"}\n')["note"] == "1 without a prompt"
    assert "line 2" in describe("suite", "broken.jsonl", '{"id": "a", "prompt": "x"}\n{"id": \n')["problem"]
    assert describe("suite", "list.jsonl", "[1]\n")["problem"].startswith("Line 1")
    assert "nope" in describe("suite", "check.jsonl", '{"id": "a", "prompt": "x", "checks": ["nope"]}\n')["problem"]
    assert describe("suite", "row.json", '[{"prompt": "x"}]')["problem"].startswith("id: ")
    assert describe("suite", "plain.yaml", "sampling: {k: 1}\n")["note"] == "Uses the built-in prompts"
    assert (
        "gone.jsonl"
        in client.get(
            "/api/files/describe",
            params={"kind": "suite", "path": str(write_text(tmp_path / "names.yaml", "suite: gone.jsonl\n"))},
        ).json()["problem"]
    )
    assert describe("suite", "empty.jsonl", "")["problem"] == "The file has no rows."
    assert describe("suite", "notes.txt", "x")["problem"].startswith("Unsupported suite file format")
    assert describe("suite", "bytes.jsonl", b"\xff\xfe\x00")["problem"] == "The file is not UTF-8 text."
    assert describe("suite", "missing.jsonl")["problem"] == "There is no file at this path."
    assert describe("suite", "x" * 500)["problem"]
    (tmp_path / "folder").mkdir()
    assert describe("suite", "folder")["problem"].startswith("This is a folder")

    results = describe("results", "eval.jsonl", '{"id": "a", "output": "x"}\n{"id": "b"}\n')
    assert (results["count"], results["note"], results["problem"]) == (2, "1 without an output", None)
    assert "line 1" in describe("results", "eval-broken.jsonl", "nope\n")["problem"]
    assert client.get("/api/files/describe", params={"kind": "other", "path": "x"}).status_code == 422
    assert (
        client.get("/api/files/describe", params={"kind": "suite", "path": "x"}, headers={"X-DiffLens-Token": "x"}).status_code
        == 401
    )


def test_browse_lists_files_only_when_asked(model_client: tuple[TestClient, RunStore], tmp_path: Path) -> None:
    client, _ = model_client
    folder = tmp_path / "evals"
    (folder / "inner").mkdir(parents=True)
    for name in ("a.jsonl", "suite.yaml", "photo.png"):
        write_text(folder / name, "{}")

    def names(**params: str) -> set[str]:
        listing = client.get("/api/hosts/local/browse", params={"path": str(folder), **params}).json()
        return {e["name"] for e in listing["entries"]}

    assert names() == {"inner"}
    assert names(files="results") == {"inner", "a.jsonl"}
    assert names(files="suite") == {"inner", "a.jsonl", "suite.yaml"}
