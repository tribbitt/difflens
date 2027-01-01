"""Tests for the local server."""

from __future__ import annotations

import json
import os
import weakref
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from support import make_rich_bundle, write_fake_checkpoint, write_results_pair

from difflens import (
    __version__,
)
from difflens.api import create_app
from difflens.api.live_engine import engine_cache_key
from difflens.export_html import WEB_DIR
from difflens.schemas import (
    CheckpointInspectInfo,
    ExecutionPlan,
    ModelRef,
    PreflightReport,
    RebranchResult,
    RunBundle,
    TokenInternals,
)
from difflens.specs import parse_model_ref
from difflens.storage import VIEW_OPTIONS, RunStore


def test_api_auth_and_endpoints(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "api_home")
    bundle = make_rich_bundle("run_api01")
    store.save_run(bundle)

    api_app = create_app(store=store, auth_token="secret_test_token_12345678901234")
    client = TestClient(api_app)
    headers = {"X-DiffLens-Token": "secret_test_token_12345678901234"}

    # Public health endpoint requires no auth
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "ok", "version": __version__}

    # Auth enforcement: 401 without token
    assert client.get("/api/runs").status_code == 401
    assert client.get("/api/smoke-pack").status_code == 401
    assert client.get("/api/runs", headers={"X-DiffLens-Token": "wrong"}).status_code == 401

    # Cookie auth set via GET /?token=...
    r_idx = client.get("/?token=secret_test_token_12345678901234")
    assert r_idx.status_code == 200
    assert "DiffLens" in r_idx.text
    assert client.get("/api/smoke-pack").status_code == 200  # cookie persisted in TestClient

    # Explicit header auth
    client_hdr = TestClient(api_app)
    r_sp = client_hdr.get("/api/smoke-pack", headers=headers)
    assert r_sp.status_code == 200
    assert r_sp.json()["count"] == 15

    # Results diff endpoint
    pa, pb = write_results_pair(tmp_path, with_regression=True)
    r_rd = client_hdr.post(
        "/api/runs/results-diff",
        headers=headers,
        json={"results_a_path": str(pa), "results_b_path": str(pb)},
    )
    assert r_rd.status_code == 200, r_rd.text
    rd_data = r_rd.json()
    assert rd_data["mode"] == "results_diff"
    rd_id = rd_data["run_id"]

    # List runs includes both seeded run and newly created results-diff run
    r_list = client_hdr.get("/api/runs", headers=headers)
    assert r_list.status_code == 200
    run_ids = {r["run_id"] for r in r_list.json()["runs"]}
    assert "run_api01" in run_ids
    assert rd_id in run_ids

    # Get run & prompt
    r_get = client_hdr.get("/api/runs/run_api01", headers=headers)
    assert r_get.status_code == 200
    assert r_get.json()["run_id"] == "run_api01"

    r_pm = client_hdr.get("/api/runs/run_api01/prompts/g1", headers=headers)
    assert r_pm.status_code == 200
    assert r_pm.json()["prompt_id"] == "g1"

    # Cached token internals -> 200; uncached token without live worker -> 409
    r_int = client_hdr.get("/api/runs/run_api01/tokens/g1.b.t1/internals", headers=headers)
    assert r_int.status_code == 200
    assert r_int.json()["evidence_type"] == "observational"
    assert r_int.json()["inflection_layer"] == 1

    r_uncached = client_hdr.get("/api/runs/run_api01/tokens/g1.b.t0/internals", headers=headers)
    assert r_uncached.status_code == 409
    assert "Live worker needed" in r_uncached.json()["detail"]

    # Snippet endpoint
    r_snip = client_hdr.get("/api/runs/run_api01/tokens/g1.b.t1/snippet", headers=headers)
    assert r_snip.status_code == 200
    assert "AutoModelForCausalLM" in r_snip.json()["snippet"]

    # Annotations endpoint
    r_ann = client_hdr.post(
        "/api/runs/run_api01/annotations",
        headers=headers,
        json={"prompt_id": "g1", "label": "investigate", "note": "Check LoRA alpha"},
    )
    assert r_ann.status_code == 200
    assert r_ann.json()["label"] == "investigate"
    assert any(a.note == "Check LoRA alpha" for a in store.load_run("run_api01").annotations)

    # Pin endpoint
    pin_suite = tmp_path / "api_suite.yaml"
    r_pin = client_hdr.post(
        "/api/runs/run_api01/pin",
        headers=headers,
        json={"prompt_id": "g1", "suite_path": str(pin_suite), "tag": "guard", "check": "json"},
    )
    assert r_pin.status_code == 200
    assert r_pin.json()["pinned"] is True
    assert pin_suite.is_file()

    # Export HTML endpoint
    r_html = client_hdr.get("/api/runs/run_api01/export.html", headers=headers)
    assert r_html.status_code == 200
    assert "text/html" in r_html.headers["content-type"]
    assert "run_api01" in r_html.text

    # SSE events stream for completed run emits progress, prompt, done
    with client_hdr.stream("GET", "/api/runs/run_api01/events", headers=headers) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "event: progress" in body
    assert "event: prompt" in body
    assert "event: done" in body

    # Worker unload endpoint + rebranch + default token + async diff 202
    from difflens.schemas import RebranchResult

    class DummyEngine:
        unloaded = False
        last_side: str | None = None

        def rebranch(
            self,
            prompt_result: Any,
            token_pos: int,
            forced_token_id: int,
            max_new_tokens: int = 64,
            side: str = "b",
        ) -> RebranchResult:
            self.last_side = side
            return RebranchResult(
                token_ref=f"{prompt_result.prompt_id}.{side}.t{token_pos}",
                forced_token_id=forced_token_id,
                forced_token_text='{"city":',
                continuation_a=' "Tokyo"}',
                continuation_b=' "Tokyo"}',
                stop_reason_a="eos",
                stop_reason_b="eos",
                tokens_generated_a=3,
                tokens_generated_b=3,
            )

        def unload(self) -> None:
            self.unloaded = True

    dummy = DummyEngine()
    api_app.state.active_engine = dummy
    api_app.state.active_engine_key = engine_cache_key(bundle)

    r_rb = client_hdr.post(
        "/api/runs/run_api01/tokens/g1.a.t1/rebranch",
        headers=headers,
        json={"forced_token_id": 101, "max_new_tokens": 16},
    )
    assert r_rb.status_code == 200, r_rb.text
    assert r_rb.json()["forced_token_id"] == 101
    assert dummy.last_side == "a"

    r_unload = client_hdr.post("/api/worker/unload", headers=headers)
    assert r_unload.status_code == 200
    assert r_unload.json()["unloaded"] is True
    assert dummy.unloaded is True
    assert api_app.state.active_engine is None

    # Default generated auth token is 32 URL-safe chars
    default_app = create_app(store=store)
    assert isinstance(default_app.state.auth_token, str)
    assert len(default_app.state.auth_token) == 32


def test_api_async_diff_returns_202(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import difflens.jobs as jobs_mod

    store = RunStore(home=tmp_path / "api_async_home")
    queued = make_rich_bundle("run_api_async")
    queued.status = "queued"
    monkeypatch.setattr(jobs_mod, "start_async_diff_job", lambda params, store=None: queued)

    api_app = create_app(store=store, auth_token="tok_async_1234567890123456789012")
    client = TestClient(api_app)
    r = client.post(
        "/api/runs/diff",
        headers={"X-DiffLens-Token": "tok_async_1234567890123456789012"},
        json={"model_a": "/tmp/a", "model_b": "/tmp/b"},
    )
    assert r.status_code == 202
    assert r.json()["run_id"] == "run_api_async"


def test_api_error_codes_and_engine_cache_key_and_sse_zombie(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """API 401/400/404/502 handling, cache key, lazy attach, SSE zombie."""
    import difflens.jobs as jobs_mod
    import difflens.remote.ssh as ssh_mod

    store = RunStore(home=tmp_path / "api_p2_home")
    bundle = make_rich_bundle("run_err01")
    bundle.preflight = PreflightReport(
        ok=True,
        model_a=CheckpointInspectInfo(ref=bundle.model_a, exists=True, vocab_size=500),
        model_b=CheckpointInspectInfo(ref=bundle.model_b, exists=True, vocab_size=500),
        execution_plan=ExecutionPlan(strategy="dual", device="cpu", dtype="bf16", safe=True),
    )
    store.save_run(bundle)

    tok = "secret_api_p2_token_123456789012"
    api_app = create_app(store=store, auth_token=tok)
    client = TestClient(api_app)
    headers = {"X-DiffLens-Token": tok}

    # 1) Non-ASCII auth token in query / header / cookie -> 401 (never 500)
    assert client.get("/api/runs?token=café_🚀").status_code == 401
    assert client.get("/api/runs", headers={b"X-DiffLens-Token": b"caf\xe9"}).status_code == 401
    assert client.get("/api/runs", headers={b"Cookie": b"difflens_token=caf\xe9"}).status_code == 401
    assert client.get("/?token=café_🚀").status_code == 200  # renders page without crashing

    # 2) Missing run_id on /cancel -> 404 (not 500)
    assert client.post("/api/runs/does_not_exist/cancel", headers=headers).status_code == 404

    # 3) Bad suite path on /api/runs/diff and /api/runs/results-diff -> 400 (not 500)
    r_bad_diff = client.post(
        "/api/runs/diff",
        headers=headers,
        json={"model_a": "/tmp/a", "model_b": "/tmp/b", "suite": str(tmp_path / "missing_suite.yaml")},
    )
    assert r_bad_diff.status_code == 400

    pa, pb = write_results_pair(tmp_path)
    r_bad_rd = client.post(
        "/api/runs/results-diff",
        headers=headers,
        json={
            "results_a_path": str(pa),
            "results_b_path": str(pb),
            "suite_path": str(tmp_path / "missing_suite.yaml"),
        },
    )
    assert r_bad_rd.status_code == 400

    # 4) Disjoint IDs ValueError on /api/runs/results-diff -> 400 (not 500)
    import difflens.results_diff as rd_mod

    monkeypatch.setattr(
        rd_mod,
        "run_results_diff",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("No overlapping prompt IDs between A and B")),
    )
    r_disjoint = client.post(
        "/api/runs/results-diff",
        headers=headers,
        json={"results_a_path": str(pa), "results_b_path": str(pb)},
    )
    assert r_disjoint.status_code == 400
    assert "overlapping" in r_disjoint.json()["detail"]

    # 5) Out-of-range token_pos and negative / out-of-range forced_token_id -> 400 (not 500)
    assert client.get("/api/runs/run_err01/tokens/g1.b.t999/internals", headers=headers).status_code == 400
    assert (
        client.post(
            "/api/runs/run_err01/tokens/g1.b.t999/rebranch",
            headers=headers,
            json={"forced_token_id": 10},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/runs/run_err01/tokens/g1.b.t1/rebranch",
            headers=headers,
            json={"forced_token_id": -5},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/runs/run_err01/tokens/g1.b.t1/rebranch",
            headers=headers,
            json={"forced_token_id": 99999},  # > vocab_size 500
        ).status_code
        == 400
    )

    # 6) Unreachable / invalid host on /browse and /doctor -> 400 / 502 (not 500)
    monkeypatch.setattr(
        ssh_mod,
        "browse_remote_dir",
        lambda host, path="~": (_ for _ in ()).throw(RuntimeError("ssh: Could not resolve hostname")),
    )
    monkeypatch.setattr(
        ssh_mod,
        "doctor_host",
        lambda host: (_ for _ in ()).throw(ValueError("Invalid SSH host '-bad'")),
    )
    assert client.get("/api/hosts/unreachable-host/browse", headers=headers).status_code == 502
    assert client.get("/api/hosts/-bad/doctor", headers=headers).status_code == 400

    # 7) Engine cache key differentiates dtype and revision
    b_bf16 = make_rich_bundle("run_key1")
    b_bf16.metadata = {"dtype": "bf16"}
    b_fp16 = make_rich_bundle("run_key2")
    b_fp16.metadata = {"dtype": "fp16"}
    b_rev = make_rich_bundle("run_key3")
    b_rev.metadata = {"dtype": "bf16"}
    b_rev.model_a.revision = "v2"
    assert engine_cache_key(b_bf16) != engine_cache_key(b_fp16)
    assert engine_cache_key(b_bf16) != engine_cache_key(b_rev)

    # 8) POST /api/runs/diff passes force=True and applies YAML sampling/thresholds
    suite_jsonl = tmp_path / "api_suite.jsonl"
    suite_jsonl.write_text(json.dumps({"id": "p1", "prompt": "Test"}) + "\n", encoding="utf-8")
    suite_yaml = tmp_path / "api_suite.yaml"
    suite_yaml.write_text(
        "suite: api_suite.jsonl\n"
        "sampling:\n"
        "  mode: sampled\n"
        "  k: 3\n"
        "  max_new_tokens: 77\n"
        "thresholds:\n"
        "  max_guard_regressions: 4\n",
        encoding="utf-8",
    )
    captured_api_params: dict[str, Any] = {}
    queued = make_rich_bundle("run_api_yaml")
    queued.status = "queued"

    def fake_start(params: dict[str, Any], store: Any = None) -> RunBundle:
        captured_api_params.update(params)
        return queued

    monkeypatch.setattr(jobs_mod, "start_async_diff_job", fake_start)
    r_diff = client.post(
        "/api/runs/diff",
        headers=headers,
        json={"model_a": "/tmp/a", "model_b": "/tmp/b", "suite": str(suite_yaml), "force": True},
    )
    assert r_diff.status_code == 202, r_diff.text
    assert captured_api_params["force"] is True
    assert captured_api_params["sampling"]["k"] == 3
    assert captured_api_params["sampling"]["max_new_tokens"] == 77
    assert captured_api_params["thresholds"]["max_guard_regressions"] == 4

    # 9) Lazy attach on uncached token internals when local checkpoints exist
    ckpt_a = tmp_path / "real_a"
    ckpt_b = tmp_path / "real_b"
    write_fake_checkpoint(ckpt_a)
    write_fake_checkpoint(ckpt_b)
    lazy_bundle = make_rich_bundle("run_lazy01")
    lazy_bundle.model_a = ModelRef(raw=str(ckpt_a), kind="local", path=str(ckpt_a))
    lazy_bundle.model_b = ModelRef(raw=str(ckpt_b), kind="local", path=str(ckpt_b))
    store.save_run(lazy_bundle)

    import difflens.engine.diff_engine as de_mod

    class FakeLazyEngine:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def compute_internals_for_prompt(self, prompt_result: Any, token_pos: int, side: str = "b") -> TokenInternals:
            return TokenInternals(
                token_ref=f"{prompt_result.prompt_id}.{side}.t{token_pos}",
                prompt_id=prompt_result.prompt_id,
                side=side,  # type: ignore[arg-type]
                token_pos=token_pos,
                token_a_id=10,
                token_a_text=" ",
                token_b_id=11,
                token_b_text="!",
            )

        def unload(self) -> None:
            pass

    monkeypatch.setattr(de_mod, "DiffEngine", FakeLazyEngine)
    r_lazy = client.get("/api/runs/run_lazy01/tokens/g1.b.t0/internals", headers=headers)
    assert r_lazy.status_code == 200, r_lazy.text
    assert r_lazy.json()["token_ref"] == "g1.b.t0"
    # Cached back into store
    assert "g1.b.t0" in store.load_run("run_lazy01").prompts[0].internals
    # Clean up lease/engine
    client.post("/api/worker/unload", headers=headers)

    # 10) SSE detects dead/zombie worker via get_job_status and emits done event
    zombie = make_rich_bundle("run_zombie01")
    zombie.status = "running"
    zombie.worker_pid = 999999  # non-existent PID
    store.save_run(zombie)

    with client.stream("GET", "/api/runs/run_zombie01/events", headers=headers) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "event: done" in body
    assert '"status": "failed"' in body
    assert "WORKER_EXITED_UNEXPECTEDLY" in body


def test_api_run_summary_outcomes_prefs_and_recent_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = RunStore(home=tmp_path / "difflens_home")
    bundle = make_rich_bundle("run_b1test")
    ckpt_a = tmp_path / "ckpt_a"
    ckpt_b = tmp_path / "ckpt_b"
    write_fake_checkpoint(ckpt_a)
    write_fake_checkpoint(ckpt_b)
    bundle.model_a = ModelRef(raw=str(ckpt_a), kind="local", path=str(ckpt_a))
    bundle.model_b = ModelRef(raw=str(ckpt_b), kind="local", path=str(ckpt_b))
    store.save_run(bundle)

    # B1: Simulate a legacy index entry lacking regressions_total / outcomes / top_kl
    index = store._read_index()
    index["runs"]["run_b1test"] = {
        "run_id": "run_b1test",
        "status": "completed",
        "created_at": bundle.created_at,
        "model_a": str(ckpt_a),
        "model_b": str(ckpt_b),
    }
    store._write_index(index)

    rows = store.list_run_summaries()
    assert len(rows) == 1
    row = rows[0]
    assert row["regressions_total"] == bundle.coverage.regressions_total
    assert isinstance(row["outcomes"], dict)
    assert row["outcomes"]["broke"] == 1
    assert row["top_kl"] is not None

    # B3: Prefs GET/PUT + SSR HTML injection
    token = "prefs-token"
    app = create_app(store=store, auth_token=token)
    client = TestClient(app)
    headers = {"X-DiffLens-Token": token}

    r_get = client.get("/api/prefs", headers=headers)
    assert r_get.status_code == 200
    assert r_get.json() == {"theme": "system", "sidebar": "full", "view": "list side", "measures": []}

    r_put = client.put(
        "/api/prefs",
        headers=headers,
        json={"theme": "light", "sidebar": "hidden", "view": "chart unknown list", "unknown_key": "ignored"},
    )
    assert r_put.status_code == 200
    assert r_put.json() == {"theme": "light", "sidebar": "hidden", "view": "list chart", "measures": []}

    r_idx = client.get(f"/?token={token}")
    assert r_idx.status_code == 200
    assert 'data-theme="light"' in r_idx.text
    assert 'data-sidebar="hidden"' in r_idx.text
    assert 'data-view="list chart"' in r_idx.text
    # The page and the server have the same names for the view options.
    assert json.dumps(list(VIEW_OPTIONS)) in (WEB_DIR / "core.js").read_text(encoding="utf-8")

    # B2: Recent models joins run models + HF cache
    fake_hf = tmp_path / "hf_hub"
    snap = fake_hf / "models--org--tiny-lm" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(
        json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HF_HUB_CACHE", str(fake_hf))

    r_models = client.get("/api/models/recent", headers=headers)
    assert r_models.status_code == 200
    refs = {m["ref"]: m for m in r_models.json()["models"]}
    assert refs[str(ckpt_a)]["last_used"] == bundle.created_at
    assert str(ckpt_b) in refs
    # The cache has no `main`, so a plain name would download. The reference names the commit.
    assert "org/tiny-lm" not in refs
    assert refs["org/tiny-lm@abc123"]["source"] == "hf_cache"
    assert refs["org/tiny-lm@abc123"]["model_type"] == "llama"


def test_api_bad_input_returns_4xx(
    api_store: RunStore, api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each of these requests returned a plain 500."""
    api_store.save_run(make_rich_bundle("run_bad"))
    pa, pb = write_results_pair(tmp_path)

    # Pin into a folder that does not exist yet, and into `~`
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.chdir(tmp_path)
    for suite_path in (str(tmp_path / "new" / "folder" / "suite.yaml"), "~/pins/suite.jsonl"):
        res = api_client.post("/api/runs/run_bad/pin", json={"prompt_id": "g1", "suite_path": suite_path})
        assert res.status_code == 200, res.text
        assert Path(res.json()["suite_path"]).is_file()
    assert (tmp_path / "user" / "pins" / "suite.jsonl").is_file()
    assert not (tmp_path / "~").exists()

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("suite: [unclosed", encoding="utf-8")
    bad_rows = tmp_path / "rows.jsonl"
    bad_rows.write_text('["not", "an", "object"]\n', encoding="utf-8")
    bad_json = tmp_path / "suite.json"
    bad_json.write_text("5", encoding="utf-8")
    half_emoji = tmp_path / "emoji.jsonl"
    half_emoji.write_text('{"id": "g1", "prompt": "Return JSON", "output": "\\ud83d"}\n', encoding="utf-8")

    results = {"results_a_path": str(pa), "results_b_path": str(pb)}
    models = {"model_a": "/tmp/a", "model_b": "/tmp/b"}
    for path, body, expected in (
        ("/api/runs/run_bad/pin", {"prompt_id": "g1", "suite_path": str(bad_yaml)}, 400),
        ("/api/runs/run_bad/pin", {"prompt_id": "g1", "suite_path": str(tmp_path)}, 400),
        ("/api/runs/run_bad/pin", {"prompt_id": "\ud83d"}, 404),
        ("/api/runs/results-diff", {**results, "results_b_path": str(tmp_path)}, 400),
        ("/api/runs/results-diff", {**results, "results_b_path": str(tmp_path / "none.jsonl")}, 404),
        ("/api/runs/results-diff", {**results, "run_id": "../x"}, 400),
        ("/api/runs/results-diff", {**results, "run_id": "x" * 300}, 422),
        ("/api/runs/results-diff", {**results, "results_b_path": str(half_emoji)}, 400),
        ("/api/runs/results-diff", {**results, "suite_path": str(bad_rows)}, 400),
        ("/api/runs/results-diff", {**results, "suite_path": str(bad_yaml)}, 400),
        ("/api/runs/diff", {**models, "suite": str(bad_rows)}, 400),
        ("/api/runs/diff", {**models, "suite": str(bad_json)}, 400),
        ("/api/runs/diff", {**models, "suite": "\ud83d.jsonl"}, 400),
    ):
        # `json.dumps` escapes the half emoji, as a browser does
        res = api_client.post(path, content=json.dumps(body), headers={"Content-Type": "application/json"})
        assert res.status_code == expected, (body, res.text)
        assert res.json()["detail"]
    assert api_client.get("/api/runs/run_bad/tokens/g1.b.t99/snippet").status_code == 400
    assert [r["run_id"] for r in api_store.list_run_summaries()] == ["run_bad"]


INTERNALS_URL = "/api/runs/run_live/tokens/g1.b.t0/internals"


class _StubEngine:
    """Stands in for DiffEngine. `failure` is raised by the next use."""

    failure: Exception | None = None
    before_return: Any = None
    models: list[weakref.ref[Any]] = []
    alive_at_unload: list[bool] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def compute_internals_for_prompt(self, prompt_result: Any, token_pos: int, side: str = "b") -> TokenInternals:
        model = type("Model", (), {})()  # a local variable, as in the real engine
        _StubEngine.models.append(weakref.ref(model))
        if _StubEngine.failure is not None:
            raise _StubEngine.failure
        if _StubEngine.before_return is not None:
            _StubEngine.before_return()
        return TokenInternals(
            token_ref=f"{prompt_result.prompt_id}.{side}.t{token_pos}", prompt_id=prompt_result.prompt_id, token_pos=token_pos,
            token_a_id=1, token_a_text="a", token_b_id=2, token_b_text="b",
        )  # fmt: skip

    def rebranch(self, *args: Any, **kwargs: Any) -> RebranchResult:
        raise _StubEngine.failure or AssertionError("not expected")

    def unload(self) -> None:
        _StubEngine.alive_at_unload.append(any(ref() is not None for ref in _StubEngine.models))


@pytest.fixture
def live_run(api_store: RunStore, fake_gpu: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Saves the run `run_live` with preflight data. Returns the folder of its Model B."""
    from difflens.preflight import run_preflight

    ckpt_a, ckpt_b = tmp_path / "live_a", tmp_path / "live_b"
    write_fake_checkpoint(ckpt_a)
    write_fake_checkpoint(ckpt_b)
    bundle = make_rich_bundle("run_live")
    bundle.model_a = ModelRef(raw=str(ckpt_a), kind="local", path=str(ckpt_a))
    bundle.model_b = ModelRef(raw=str(ckpt_b), kind="local", path=str(ckpt_b))
    bundle.preflight = run_preflight(bundle.model_a, bundle.model_b)
    api_store.save_run(bundle)
    monkeypatch.setattr("difflens.engine.diff_engine.DiffEngine", _StubEngine)
    for name, value in (("failure", None), ("before_return", None), ("models", []), ("alive_at_unload", [])):
        monkeypatch.setattr(_StubEngine, name, value)
    return ckpt_b


def _leases(store: RunStore) -> list[Path]:
    return list((store.home / "leases").glob("*.lock"))


def test_api_live_work_refuses_changed_checkpoints(api_store: RunStore, api_client: TestClient, live_run: Path) -> None:
    """Layers from new weights must never be saved beside the tokens of an old run."""
    (live_run / "generation_config.json").write_text("{}", encoding="utf-8")
    for res in (
        api_client.get(INTERNALS_URL),
        api_client.post("/api/runs/run_live/tokens/g1.b.t0/rebranch", json={"forced_token_id": 5}),
    ):
        assert res.status_code == 409, res.text
        assert res.json()["detail"]["error_code"] == "CHECKPOINT_CHANGED"
        assert "Model B" in res.json()["detail"]["message"]
    assert _StubEngine.models == [] and _leases(api_store) == []


def test_api_live_work_refuses_checkpoints_that_change_while_loading(
    api_store: RunStore, api_client: TestClient, live_run: Path
) -> None:
    _StubEngine.before_return = lambda: (live_run / "generation_config.json").write_text("{}", encoding="utf-8")
    res = api_client.get(INTERNALS_URL)
    assert res.status_code == 409, res.text
    assert "g1.b.t0" not in api_store.load_run("run_live").prompts[0].internals
    assert _leases(api_store) == []


@pytest.mark.parametrize(
    ("failure", "expected"),
    [(RuntimeError("CUDA out of memory"), 503), (RuntimeError("broken kernel"), 500), (ValueError("bad config"), 400)],
)
def test_api_engine_failure_frees_models_and_lease(
    api_store: RunStore, api_client: TestClient, live_run: Path, failure: Exception, expected: int
) -> None:
    """The traceback must not keep the models alive while the engine unloads."""
    _StubEngine.failure = failure
    res = api_client.get(INTERNALS_URL)
    assert res.status_code == expected, res.text
    assert _StubEngine.alive_at_unload == [False]
    assert _leases(api_store) == []
    assert api_client.app.state.active_engine is None  # type: ignore[attr-defined]

    # The next request starts again with a new engine
    _StubEngine.failure = None
    assert api_client.get(INTERNALS_URL).status_code == 200
    assert len(_leases(api_store)) == 1

    # Bad input does not unload an engine that works
    _StubEngine.failure = ValueError("bad token")
    assert api_client.post("/api/runs/run_live/tokens/g1.b.t0/rebranch", json={"forced_token_id": 5}).status_code == 400
    assert api_client.app.state.active_engine is not None  # type: ignore[attr-defined]
    assert api_client.post("/api/worker/unload").json() == {"unloaded": True}
    assert _leases(api_store) == []


def test_delete_run_refuses_a_live_run(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "home")
    client = TestClient(create_app(store=store, auth_token="t"))
    headers = {"X-DiffLens-Token": "t"}
    ref = {"model_a": parse_model_ref("/a"), "model_b": parse_model_ref("/b")}
    store.save_run(RunBundle(run_id="run_done", fingerprint="f1", status="completed", **ref))
    # The process of this test is alive, so the run counts as live.
    store.save_run(RunBundle(run_id="run_live", fingerprint="f2", status="running", worker_pid=os.getpid(), **ref))

    assert client.delete("/api/runs/run_done").status_code == 401
    refused = client.delete("/api/runs/run_live", headers=headers)
    assert refused.status_code == 409
    assert "Cancel it first" in refused.json()["detail"]

    assert client.delete("/api/runs/run_done", headers=headers).json() == {"run_id": "run_done", "deleted": True}
    assert not store.run_dir("run_done").exists()
    assert [row["run_id"] for row in client.get("/api/runs", headers=headers).json()["runs"]] == ["run_live"]
    assert client.delete("/api/runs/run_done", headers=headers).status_code == 404
