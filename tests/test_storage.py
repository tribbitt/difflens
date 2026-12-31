"""Unit tests for RunStore persistence, live progress sidecars, annotations, and legacy run preservation."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from difflens import storage as store_mod
from difflens.jobs import (
    execute_job,
    get_job_status,
)
from difflens.schemas import (
    Annotation,
    CheckpointInspectInfo,
    ModelRef,
    PreflightReport,
    PromptDiffResult,
    RunBundle,
    RunProgress,
)
from difflens.storage import RunStore, get_difflens_home, get_store


def _make_sample_bundle(
    run_id: str = "run_test0001",
    fingerprint: str = "fp_abc12345",
    status: str = "completed",
    created_at: str = "2026-01-01T00:00:00+00:00",
    verdict: str = "0 check regressions across 1 evaluated prompts.",
) -> RunBundle:
    return RunBundle(
        run_id=run_id,
        fingerprint=fingerprint,
        status=status,  # type: ignore[arg-type]
        created_at=created_at,
        updated_at=created_at,
        model_a=ModelRef(raw="/tmp/model_a", kind="local", path="/tmp/model_a"),
        model_b=ModelRef(raw="/tmp/model_b", kind="local", path="/tmp/model_b"),
        verdict=verdict,
        prompts=[
            PromptDiffResult(
                prompt_id="p1",
                tag="guard",
                prompt_text="Say hello in JSON.",
                text_a='{"msg": "hi"}',
                text_b='{"msg": "hello"}',
                check_delta="pass->pass",
            )
        ],
    )


def test_run_store_full_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home_dir = tmp_path / "difflens_home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home_dir))
    assert get_difflens_home() == home_dir.resolve()

    store = get_store()
    rid = store.generate_run_id()
    assert rid.startswith("run_") and len(rid) == 12

    b1 = _make_sample_bundle(
        run_id="run_00000001",
        fingerprint="fp_1111",
        created_at="2026-01-01T10:00:00+00:00",
    )
    b2 = _make_sample_bundle(
        run_id="run_00000002",
        fingerprint="fp_2222",
        created_at="2026-01-02T10:00:00+00:00",
    )
    store.save_run(b1)
    store.save_run(b2)

    # list_run_summaries returns newest first
    runs = store.list_run_summaries()
    assert [r["run_id"] for r in runs] == ["run_00000002", "run_00000001"]

    # find_by_fingerprint returns exact match
    found = store.find_by_fingerprint("fp_1111")
    assert found is not None and found.run_id == "run_00000001"
    assert store.find_by_fingerprint("fp_missing") is None

    # Incremental progress updates & prompt streaming
    new_prompt = PromptDiffResult(
        prompt_id="p2",
        tag="target",
        prompt_text="Add 2+2",
        text_a="5",
        text_b="4",
        check_delta="fail->pass",
    )
    store.update_progress(
        "run_00000001",
        RunProgress(stage="running", message="2/2", completed_prompts=2, total_prompts=2),
        prompt_result=new_prompt,
    )
    reloaded = store.load_run("run_00000001")
    assert reloaded.progress.completed_prompts == 2
    assert [p.prompt_id for p in reloaded.prompts] == ["p1", "p2"]

    # Annotations persistence & sync
    ann = Annotation(prompt_id="p1", label="regression", note="Lost JSON key", author="alice")
    annotated = store.add_annotation("run_00000001", ann)
    assert len(annotated.annotations) == 1
    assert (store.run_dir("run_00000001") / "annotations.json").is_file()
    reloaded2 = store.load_run("run_00000001")
    assert len(reloaded2.annotations) == 1
    assert reloaded2.annotations[0].note == "Lost JSON key"

    # Export & import .difflens bundle into a separate store
    export_file = tmp_path / "exported" / "bundle.difflens"
    out_path = store.export_bundle("run_00000001", export_file)
    assert out_path.is_file()

    other_store = RunStore(home=tmp_path / "other_home")
    imported = other_store.import_bundle(out_path)
    assert imported.run_id == "run_00000001"
    assert len(imported.annotations) == 1
    assert other_store.find_by_fingerprint("fp_1111") is not None

    # Delete run
    assert store.delete_run("run_00000001") is True
    assert store.delete_run("run_00000001") is False
    assert store.find_by_fingerprint("fp_1111") is None
    with pytest.raises(FileNotFoundError):
        store.load_run("run_00000001")


def test_run_store_save_run_preserves_existing_annotations(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "store")
    b = _make_sample_bundle(run_id="run_ann_keep", fingerprint="fp_ann")
    store.save_run(b)
    store.add_annotation("run_ann_keep", Annotation(prompt_id="p1", label="regression", note="Keep me"))

    # Overwrite with a fresh bundle that has empty annotations -> existing annotations must survive!
    updated = _make_sample_bundle(run_id="run_ann_keep", fingerprint="fp_ann", verdict="Updated verdict")
    assert updated.annotations == []
    store.save_run(updated)

    loaded = store.load_run("run_ann_keep")
    assert loaded.verdict == "Updated verdict"
    assert len(loaded.annotations) == 1
    assert loaded.annotations[0].note == "Keep me"


def _prompt_result(i: int, **fields: Any) -> PromptDiffResult:
    return PromptDiffResult(prompt_id=f"p{i}", prompt_text=f"prompt {i}", text_a="x", text_b="x", **fields)


def _start_active_run(store: RunStore, status: str = "running") -> RunBundle:
    bundle = _make_sample_bundle(run_id="run_active", fingerprint="fp_active", status=status)
    bundle.prompts = []
    store.save_run(bundle)
    return bundle


def test_progress_updates_do_not_rewrite_earlier_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each finished prompt rewrote all earlier ones, so 100 prompts took 117 seconds."""
    store = RunStore(home=tmp_path / "store")
    _start_active_run(store, status="queued")
    run_json_before = store.run_file("run_active").read_bytes()
    index_before = store.index_path.read_bytes()

    written: list[tuple[str, int]] = []
    real_write = store_mod._atomic_write_text

    def _spy_write(path: Path, text: str) -> None:
        written.append((path.name, len(text)))
        real_write(path, text)

    monkeypatch.setattr(store_mod, "_atomic_write_text", _spy_write)
    payload = "y" * 20_000
    for i in range(30):
        store.update_progress(
            "run_active",
            RunProgress(stage="running", completed_prompts=i + 1, total_prompts=30),
            prompt_result=_prompt_result(i, rendered_prompt_a=payload),
        )

    assert store.run_file("run_active").read_bytes() == run_json_before
    assert store.index_path.read_bytes() == index_before
    # One prompt file and one short progress file per prompt, whatever came before
    assert len(written) == 60
    assert max(size for _, size in written) < 30_000

    loaded = store.load_run("run_active")
    assert loaded.status == "running"
    assert loaded.progress.completed_prompts == 30
    assert [p.prompt_id for p in loaded.prompts] == [f"p{i}" for i in range(30)]

    # A repeated prompt replaces its result and keeps its place
    store.update_progress("run_active", RunProgress(stage="running"), prompt_result=_prompt_result(3, check_delta="pass->fail"))
    loaded = store.load_run("run_active")
    assert len(loaded.prompts) == 30
    assert loaded.prompts[3].check_delta == "pass->fail"

    # The run list shows the live state
    [row] = store.list_run_summaries()
    assert row["status"] == "running"
    assert row["total_prompts"] == 30
    assert row["outcomes"]["broke"] == 1 and row["outcomes"]["same"] == 29

    # The next save puts everything into run.json
    loaded.status = "completed"
    store.save_run(loaded)
    assert not store.live_file("run_active").exists()
    assert not store.live_prompts_dir("run_active").exists()
    final = store.load_run("run_active")
    assert final.status == "completed" and len(final.prompts) == 30
    assert store.list_run_summaries()[0]["status"] == "completed"


def test_live_files_left_by_a_crash_do_not_change_a_newer_run(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "store")
    bundle = _start_active_run(store)
    store.update_progress("run_active", RunProgress(stage="running"), prompt_result=_prompt_result(0))
    live_text = store.live_file("run_active").read_text(encoding="utf-8")

    bundle.status = "completed"
    bundle.prompts = [_prompt_result(1), _prompt_result(2)]
    store.save_run(bundle)
    # As if the process stopped after it wrote run.json and before it deleted the live files
    store.live_file("run_active").write_text(live_text, encoding="utf-8")
    loaded = store.load_run("run_active")
    assert loaded.status == "completed"
    assert [p.prompt_id for p in loaded.prompts] == ["p1", "p2"]


def test_annotation_during_an_active_run_keeps_live_results(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "store")
    _start_active_run(store)
    store.update_progress("run_active", RunProgress(stage="running"), prompt_result=_prompt_result(0))
    store.add_annotation("run_active", Annotation(prompt_id="p0", label="noise", note="n"))
    loaded = store.load_run("run_active")
    assert [p.prompt_id for p in loaded.prompts] == ["p0"]
    assert [a.note for a in loaded.annotations] == ["n"]


def test_readers_never_see_fewer_prompts_while_a_run_is_saved(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "store")
    _start_active_run(store)
    stop = threading.Event()
    counts: list[int] = []
    errors: list[BaseException] = []

    def _read() -> None:
        try:
            while not stop.is_set():
                counts.append(len(store.load_run("run_active").prompts))
        except BaseException as exc:
            errors.append(exc)

    reader = threading.Thread(target=_read)
    reader.start()
    try:
        for i in range(40):
            bundle = store.load_run("run_active")
            if not bundle.prompts:
                store.update_progress("run_active", RunProgress(stage="running"), prompt_result=_prompt_result(0))
                bundle = store.load_run("run_active")
            store.save_run(bundle)
            store.update_progress("run_active", RunProgress(stage="running"), prompt_result=_prompt_result(i + 1))
    finally:
        stop.set()
        reader.join(timeout=10)
    assert not errors
    assert counts == sorted(counts)


def test_update_progress_for_a_missing_run_creates_nothing(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "store")
    with pytest.raises(FileNotFoundError):
        store.update_progress("run_missing", RunProgress(stage="running"))
    assert not store.run_dir("run_missing").exists()


def test_failed_prompt_is_not_shown_as_unchanged(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "store")
    bundle = _make_sample_bundle(run_id="run_failed_prompt")
    bundle.prompts = [PromptDiffResult(prompt_id="p1", prompt_text="x", error="ValueError: bad template")]
    store.save_run(bundle)
    [row] = store.list_run_summaries()
    assert row["outcomes"]["unreliable"] == 1 and row["outcomes"]["same"] == 0
    assert row["non_finite_prompts"] == 0


def test_read_status_and_get_job_status_avoid_full_run_parse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Status polling reads status.json + live.json without loading full run.json or prompt files."""
    store = RunStore(home=tmp_path / "store")
    _start_active_run(store)
    store.update_progress(
        "run_active",
        RunProgress(stage="running", message="p0 done", completed_prompts=1, total_prompts=2),
        prompt_result=_prompt_result(0),
    )

    # Spy on load_run to prove normal status polls never touch it
    def _forbid_load_run(run_id: str) -> RunBundle:
        raise AssertionError(f"load_run should not be called during normal status poll ({run_id})")

    monkeypatch.setattr(store, "load_run", _forbid_load_run)

    st = get_job_status("run_active", store=store)
    assert st["status"] == "running"
    assert st["progress"]["completed_prompts"] == 1
    assert st["progress"]["message"] == "p0 done"

    raw_st = store.read_status("run_active")
    assert len(raw_st["prompt_summaries"]) == 1
    assert raw_st["prompt_summaries"][0]["prompt_id"] == "p0"

    # Terminal run also avoids load_run
    done = _make_sample_bundle(run_id="run_done_status", status="completed", verdict="All good")
    store.save_run(done)
    st_done = get_job_status("run_done_status", store=store)
    assert st_done["status"] == "completed"
    assert st_done["verdict"] == "All good"

    # Legacy run without status.json falls back cleanly to run.json
    store.status_file("run_done_status").unlink()
    st_legacy = get_job_status("run_done_status", store=store)
    assert st_legacy["status"] == "completed"
    assert st_legacy["verdict"] == "All good"

    # read_annotations works without load_run
    store.add_annotation("run_done_status", Annotation(prompt_id="p1", label="regression", note="checked"))
    anns = store.read_annotations("run_done_status")
    assert [a.note for a in anns] == ["checked"]


def test_delete_run_uses_index_lock_and_removes_status_sidecar(tmp_path: Path) -> None:
    """Concurrent delete_run and save_run never drop a surviving run from index.json, and status.json is removed."""
    store = RunStore(home=tmp_path / "store")
    for i in range(15):
        store.save_run(_make_sample_bundle(run_id=f"run_del_{i}", fingerprint=f"fp_del_{i}"))
    assert store.status_file("run_del_0").is_file()

    errors: list[BaseException] = []

    def _deleter() -> None:
        try:
            for i in range(15):
                assert store.delete_run(f"run_del_{i}") is True
        except BaseException as exc:
            errors.append(exc)

    def _saver() -> None:
        try:
            for i in range(15):
                store.save_run(_make_sample_bundle(run_id=f"run_keep_{i}", fingerprint=f"fp_keep_{i}"))
        except BaseException as exc:
            errors.append(exc)

    t_del = threading.Thread(target=_deleter)
    t_save = threading.Thread(target=_saver)
    t_del.start()
    t_save.start()
    t_del.join(timeout=15)
    t_save.join(timeout=15)
    assert not errors

    # Every saved run must still be present in index.json; every deleted run (and its status.json) must be gone
    index = store._read_index()
    for i in range(15):
        assert f"run_keep_{i}" in index["runs"]
        assert f"run_del_{i}" not in index["runs"]
        assert not store.status_file(f"run_del_{i}").exists()
        with pytest.raises(FileNotFoundError):
            store.read_status(f"run_del_{i}")
    summary_ids = {row["run_id"] for row in store.list_run_summaries(limit=100)}
    assert summary_ids == {f"run_keep_{i}" for i in range(15)}


def test_load_run_normalizes_legacy_inflection_and_preflight_layer_mismatch(tmp_path: Path) -> None:
    """Re-opening old runs through RunStore.load_run upgrades legacy split rules so GUI and CLI agree."""
    from difflens.checks import INFLECTION_RULE_VERSION
    from difflens.schemas import LayerLensPoint, TokenInternals

    store = RunStore(home=tmp_path / "store")

    # 1. Old Gen-1/Gen-2 run with aligned layers where old rule named L19 instead of sign-split L2
    b_aligned = _make_sample_bundle(run_id="run_old_aligned", fingerprint="fp_old_a")
    b_aligned.prompts[0].internals["p1.b.t0"] = TokenInternals(
        token_ref="p1.b.t0",
        prompt_id="p1",
        side="b",
        token_pos=0,
        token_a_id=1,
        token_a_text="Write",
        token_b_id=2,
        token_b_text="Here",
        delta_logit_lens=[
            LayerLensPoint(
                layer=0, logit_a_token_a=0.0, logit_a_token_b=3.0, logit_b_token_a=0.0, logit_b_token_b=9.0, delta_logit_diff=6.0
            ),
            LayerLensPoint(
                layer=1, logit_a_token_a=0.0, logit_a_token_b=0.2, logit_b_token_a=0.0, logit_b_token_b=9.6, delta_logit_diff=9.4
            ),
            LayerLensPoint(
                layer=2,
                logit_a_token_a=0.0,
                logit_a_token_b=-2.8,
                logit_b_token_a=0.0,
                logit_b_token_b=9.3,
                delta_logit_diff=12.1,
            ),
            LayerLensPoint(
                layer=3,
                logit_a_token_a=0.0,
                logit_a_token_b=-8.1,
                logit_b_token_a=0.0,
                logit_b_token_b=12.7,
                delta_logit_diff=20.8,
            ),
        ],
        inflection_layer=1,
        largest_step_layer=3,
        inflection_summary="Not flat L0 (gap up to 6.00) -> Splits at L1 (gap +9.40 logit, +20.80 at L3, largest step +8.70 at L3)",
    )
    store.save_run(b_aligned)
    loaded = store.load_run("run_old_aligned")
    ti = loaded.prompts[0].internals["p1.b.t0"]
    assert ti.inflection_layer == 2
    assert ti.largest_step_layer == 3
    assert ti.inflection_rule_version == INFLECTION_RULE_VERSION
    assert ti.inflection_summary.startswith("Splits at L2")

    # 2. Old run with mismatched layer counts only recorded in preflight (like run_80d6df16)
    b_mismatch = _make_sample_bundle(run_id="run_old_mismatch", fingerprint="fp_old_m")
    b_mismatch.preflight = PreflightReport(
        ok=True,
        model_a=CheckpointInspectInfo(ref=b_mismatch.model_a, num_hidden_layers=24),
        model_b=CheckpointInspectInfo(ref=b_mismatch.model_b, num_hidden_layers=32),
    )
    b_mismatch.prompts[0].internals["p1.b.t0"] = TokenInternals(
        token_ref="p1.b.t0",
        prompt_id="p1",
        side="b",
        token_pos=0,
        token_a_id=1,
        token_a_text="a",
        token_b_id=2,
        token_b_text="b",
        delta_logit_lens=[
            LayerLensPoint(
                layer=0,
                logit_a_token_a=0.0,
                logit_a_token_b=-6.0,
                logit_b_token_a=0.0,
                logit_b_token_b=11.0,
                delta_logit_diff=17.0,
            ),
        ],
        inflection_layer=0,
        inflection_summary="Diverges at L0 (+17.00 logit)",
    )
    store.save_run(b_mismatch)
    loaded_m = store.load_run("run_old_mismatch")
    ti_m = loaded_m.prompts[0].internals["p1.b.t0"]
    assert ti_m.layer_count_mismatch is True
    assert (ti_m.num_layers_a, ti_m.num_layers_b) == (24, 32)
    assert ti_m.inflection_layer is None
    assert ti_m.largest_step_layer is None
    assert "No aligned split" in ti_m.inflection_summary


def test_annotation_stable_ids_legacy_load_update_delete_and_api_routes(tmp_path: Path) -> None:
    """Annotations have stable IDs, load from legacy ID-less files, and support PUT/DELETE with Unicode and newlines."""
    from fastapi.testclient import TestClient

    from difflens.api import create_app

    store = RunStore(home=tmp_path / "store")
    bundle = _make_sample_bundle(run_id="run_ann_crud", fingerprint="fp_ann_crud")
    store.save_run(bundle)

    # 1. Legacy annotations.json without `id` fields must still load with deterministic stable IDs
    legacy_note = "Line 1: café 東京 🚀\nLine 2: α + β → γ"
    store.annotations_file("run_ann_crud").write_text(
        json.dumps(
            [
                {
                    "prompt_id": "p1",
                    "label": "investigate",
                    "note": legacy_note,
                    "author": "alice",
                    "created_at": "2026-01-01T00:00:00+00:00",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded1 = store.load_run("run_ann_crud")
    loaded2 = store.load_run("run_ann_crud")
    assert len(loaded1.annotations) == 1
    legacy_id = loaded1.annotations[0].id
    assert legacy_id.startswith("ann_")
    assert legacy_id == loaded2.annotations[0].id
    assert loaded1.annotations[0].note == legacy_note

    # 2. Edit and delete via API routes (PUT & DELETE /api/runs/{run_id}/annotations/{id})
    app = create_app(store=store, auth_token="tok")
    client = TestClient(app)
    hdrs = {"X-DiffLens-Token": "tok"}

    # Add a second annotation via POST
    multiline_unicode = "First line — 日本語\nSecond line: naïve résumé\nThird: 🔬"
    r_post = client.post(
        "/api/runs/run_ann_crud/annotations",
        json={"prompt_id": "p1", "label": "regression", "note": multiline_unicode, "author": "bob"},
        headers=hdrs,
    )
    assert r_post.status_code == 200, r_post.text
    created = r_post.json()
    assert created["id"].startswith("ann_")
    assert created["id"] != legacy_id
    assert created["note"] == multiline_unicode

    # Update the legacy annotation via PUT (fixing a typo, preserving line breaks + Unicode)
    fixed_note = "Fixed typo: café 東京 ✨\nStill line 2\nLine 3"
    r_put = client.put(
        f"/api/runs/run_ann_crud/annotations/{legacy_id}",
        json={"label": "expected_change", "note": fixed_note},
        headers=hdrs,
    )
    assert r_put.status_code == 200, r_put.text
    updated = r_put.json()
    assert updated["id"] == legacy_id
    assert updated["prompt_id"] == "p1"
    assert updated["label"] == "expected_change"
    assert updated["note"] == fixed_note
    assert updated["author"] == "alice"
    assert updated["created_at"] == "2026-01-01T00:00:00+00:00"

    # Reload confirms both annotations survived with exact Unicode & line breaks
    after_put = store.load_run("run_ann_crud")
    assert [a.id for a in after_put.annotations] == [legacy_id, created["id"]]
    assert after_put.annotations[0].note == fixed_note
    assert after_put.annotations[1].note == multiline_unicode

    # Delete the created annotation via DELETE
    r_del = client.delete(f"/api/runs/run_ann_crud/annotations/{created['id']}", headers=hdrs)
    assert r_del.status_code == 200, r_del.text
    assert r_del.json() == {"deleted": True, "id": created["id"]}
    assert [a.id for a in store.load_run("run_ann_crud").annotations] == [legacy_id]

    # Deleting again or updating a missing ID returns 404
    assert client.delete(f"/api/runs/run_ann_crud/annotations/{created['id']}", headers=hdrs).status_code == 404
    assert (
        client.put(
            "/api/runs/run_ann_crud/annotations/ann_missing",
            json={"note": "x"},
            headers=hdrs,
        ).status_code
        == 404
    )
    assert client.delete("/api/runs/run_missing/annotations/ann_missing", headers=hdrs).status_code == 404


def test_legacy_run_json_is_never_mutated_by_read_export_annotate_pin_or_xray(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Old run.json stays byte-identical after show, export, X-ray view, annotate, and pin; uncached X-ray adds only the new token."""
    import hashlib

    from fastapi.testclient import TestClient
    from typer.testing import CliRunner

    import difflens.cli as cli_mod
    from difflens.api import create_app
    from difflens.checks import INFLECTION_RULE_VERSION
    from difflens.schemas import LayerLensPoint, TokenInternals

    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    store = RunStore(home=home)

    # Write a legacy run.json directly on disk (old split rule, no inflection_rule_version)
    bundle = _make_sample_bundle(run_id="run_legacy_ro", fingerprint="fp_legacy_ro")
    bundle.prompts[0].internals["p1.b.t0"] = TokenInternals(
        token_ref="p1.b.t0",
        prompt_id="p1",
        side="b",
        token_pos=0,
        token_a_id=1,
        token_a_text="Write",
        token_b_id=2,
        token_b_text="Here",
        delta_logit_lens=[
            LayerLensPoint(
                layer=0, logit_a_token_a=0.0, logit_a_token_b=3.0, logit_b_token_a=0.0, logit_b_token_b=9.0, delta_logit_diff=6.0
            ),
            LayerLensPoint(
                layer=1,
                logit_a_token_a=0.0,
                logit_a_token_b=-2.8,
                logit_b_token_a=0.0,
                logit_b_token_b=9.3,
                delta_logit_diff=12.1,
            ),
        ],
        inflection_layer=0,
        largest_step_layer=None,
        inflection_summary="Diverges at L0 (+6.00 logit)",
    )
    rdir = store.run_dir("run_legacy_ro")
    rdir.mkdir(parents=True, exist_ok=True)
    rfile = store.run_file("run_legacy_ro")
    raw_legacy = bundle.model_dump(mode="json")
    raw_legacy["prompts"][0]["internals"]["p1.b.t0"].pop("inflection_rule_version", None)
    rfile.write_text(json.dumps(raw_legacy, separators=(",", ":")), encoding="utf-8")
    initial_sha = hashlib.sha256(rfile.read_bytes()).hexdigest()

    # In-memory load upgrades to rule v2 (split=1)
    loaded = store.load_run("run_legacy_ro")
    assert loaded.prompts[0].internals["p1.b.t0"].inflection_layer == 1
    assert loaded.prompts[0].internals["p1.b.t0"].inflection_rule_version == INFLECTION_RULE_VERSION

    # Run show, status, export --html, export --bundle, annotate, pin, and API cached X-ray view
    runner = CliRunner()
    app = create_app(store=store, auth_token="tok")
    client = TestClient(app)
    hdrs = {"X-DiffLens-Token": "tok"}

    for cmd in (
        ["show", "run_legacy_ro", "--json"],
        ["show", "run_legacy_ro", "p1.b.t0", "--lens", "--json"],
        ["status", "run_legacy_ro", "--json"],
        ["export", "run_legacy_ro", "--html", str(tmp_path / "out.html"), "--json"],
        ["export", "run_legacy_ro", "--bundle", str(tmp_path / "out.difflens"), "--json"],
        ["annotate", "run_legacy_ro", "p1", "--note", "checked", "--json"],
        ["pin", "run_legacy_ro", "p1", "--suite", str(tmp_path / "suite.jsonl"), "--json"],
    ):
        res = runner.invoke(cli_mod.app, cmd)
        assert res.exit_code == 0, f"{cmd}: {res.output}"
        assert hashlib.sha256(rfile.read_bytes()).hexdigest() == initial_sha, f"run.json changed after {cmd}"

    r_xray = client.get("/api/runs/run_legacy_ro/tokens/p1.b.t0/internals", headers=hdrs)
    assert r_xray.status_code == 200
    assert r_xray.json()["inflection_layer"] == 1
    assert hashlib.sha256(rfile.read_bytes()).hexdigest() == initial_sha

    # Saving a newly computed uncached X-ray token adds ONLY the new token, leaving legacy p1.b.t0 untouched on disk
    new_ti = TokenInternals(
        token_ref="p1.b.t1",
        prompt_id="p1",
        side="b",
        token_pos=1,
        token_a_id=3,
        token_a_text="a",
        token_b_id=4,
        token_b_text="b",
        inflection_layer=1,
        largest_step_layer=1,
        inflection_summary="Splits at L1 (gap +5.00 logit)",
        inflection_rule_version=INFLECTION_RULE_VERSION,
    )
    store.save_token_internals("run_legacy_ro", "p1", "p1.b.t1", new_ti)
    on_disk = json.loads(rfile.read_text(encoding="utf-8"))
    old_on_disk = on_disk["prompts"][0]["internals"]["p1.b.t0"]
    new_on_disk = on_disk["prompts"][0]["internals"]["p1.b.t1"]
    assert old_on_disk["inflection_layer"] == 0
    assert old_on_disk["inflection_summary"] == "Diverges at L0 (+6.00 logit)"
    assert old_on_disk.get("inflection_rule_version") is None
    assert new_on_disk["inflection_rule_version"] == INFLECTION_RULE_VERSION
    assert new_on_disk["inflection_layer"] == 1


def test_stale_save_run_never_resurrects_deleted_or_duplicates_edited_annotations(tmp_path: Path) -> None:
    """annotations.json is authoritative by ID; a stale save_run cannot undo edits or deletes."""
    store = RunStore(home=tmp_path / "store")
    bundle = _make_sample_bundle(run_id="run_ann_stale", fingerprint="fp_ann_stale")
    store.save_run(bundle)

    a1 = Annotation(prompt_id="p1", label="investigate", note="original 1")
    a2 = Annotation(prompt_id="p1", label="regression", note="to delete")
    store.add_annotation("run_ann_stale", a1)
    store.add_annotation("run_ann_stale", a2)

    # Simulate a worker holding a stale in-memory copy loaded before edits/deletes
    stale_bundle = store.load_run("run_ann_stale")
    assert [a.id for a in stale_bundle.annotations] == [a1.id, a2.id]

    # User edits a1 and deletes a2 while the stale bundle is still in memory
    store.update_annotation("run_ann_stale", a1.id, label="expected_change", note="edited 1")
    assert store.delete_annotation("run_ann_stale", a2.id) is True

    # Stale save_run must keep the edited a1 (no duplicate ID) and keep a2 deleted
    store.save_run(stale_bundle)
    reloaded = store.load_run("run_ann_stale")
    assert len(reloaded.annotations) == 1
    assert reloaded.annotations[0].id == a1.id
    assert reloaded.annotations[0].note == "edited 1"
    assert reloaded.annotations[0].label == "expected_change"
    assert store.delete_annotation("run_ann_stale", a1.id) is True
    assert store.load_run("run_ann_stale").annotations == []


def test_save_token_internals_does_not_bless_stale_status_sidecar(tmp_path: Path) -> None:
    """save_token_internals updates status.json's run_version only if the old stamp already matched run.json."""
    from difflens.schemas import TokenInternals

    store = RunStore(home=tmp_path / "store")
    bundle = _make_sample_bundle(run_id="run_stale_status", fingerprint="fp_stale_status")
    bundle.status = "failed"
    store.save_run(bundle)

    # Simulate a crash that left a stale status.json saying "completed" with an old run_version stamp
    sfile = store.status_file("run_stale_status")
    stale_status = json.loads(sfile.read_text(encoding="utf-8"))
    stale_status["status"] = "completed"
    stale_status["run_version"] = [0, 0]
    sfile.write_text(json.dumps(stale_status), encoding="utf-8")

    ti = TokenInternals(
        token_ref="p1.b.t0",
        prompt_id="p1",
        side="b",
        token_pos=0,
        token_a_id=1,
        token_a_text="a",
        token_b_id=2,
        token_b_text="b",
    )
    store.save_token_internals("run_stale_status", "p1", "p1.b.t0", ti)

    # Stale status.json must NOT have been re-stamped; read_status must still report "failed" from run.json
    after_sidecar = json.loads(sfile.read_text(encoding="utf-8"))
    assert after_sidecar["run_version"] == [0, 0]
    assert store.read_status("run_stale_status")["status"] == "failed"

    # When status.json IS valid (matches run.json), save_token_internals DOES advance run_version
    bundle_ok = _make_sample_bundle(run_id="run_fresh_status", fingerprint="fp_fresh_status")
    store.save_run(bundle_ok)
    store.save_token_internals("run_fresh_status", "p1", "p1.b.t0", ti)
    st = store.run_file("run_fresh_status").stat()
    fresh_sidecar = json.loads(store.status_file("run_fresh_status").read_text(encoding="utf-8"))
    assert fresh_sidecar["run_version"] == [st.st_ino, st.st_mtime_ns]


def test_run_records_started_at_and_duration_sec_while_old_runs_stay_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New runs persist started_at and duration_sec (in run.json, index, and status); legacy runs default to None."""
    from difflens.results_diff import run_results_diff

    store = RunStore(home=tmp_path / "store")

    # 1. Old run.json without started_at / duration_sec loads cleanly with None
    old_bundle = _make_sample_bundle(run_id="run_old_no_time", fingerprint="fp_old_time")
    store.save_run(old_bundle)
    raw_old = json.loads(store.run_file("run_old_no_time").read_text(encoding="utf-8"))
    raw_old.pop("started_at", None)
    raw_old.pop("duration_sec", None)
    store.run_file("run_old_no_time").write_text(json.dumps(raw_old), encoding="utf-8")
    loaded_old = store.load_run("run_old_no_time")
    assert loaded_old.started_at is None
    assert loaded_old.duration_sec is None

    # 2. results_diff populates started_at and duration_sec
    fa = tmp_path / "a.jsonl"
    fb = tmp_path / "b.jsonl"
    fa.write_text('{"id": "p1", "output": "ok"}\n', encoding="utf-8")
    fb.write_text('{"id": "p1", "output": "ok!"}\n', encoding="utf-8")
    rb = run_results_diff(fa, fb)
    assert isinstance(rb.started_at, str) and rb.started_at
    assert isinstance(rb.duration_sec, float) and rb.duration_sec >= 0.0
    store.save_run(rb)
    summary = next(e for e in store.list_run_summaries() if e["run_id"] == rb.run_id)
    assert summary["started_at"] == rb.started_at
    assert summary["duration_sec"] == rb.duration_sec
    status = store.read_status(rb.run_id)
    assert status["started_at"] == rb.started_at
    assert status["duration_sec"] == rb.duration_sec

    # 3. execute_job (0-prompt fast path) records started_at and duration_sec
    queued = _make_sample_bundle(run_id="run_job_time", fingerprint="fp_job_time")
    queued.status = "queued"
    store.save_run(queued)
    (store.run_dir("run_job_time") / "job_params.json").write_text(
        json.dumps({"model_a": str(tmp_path / "a"), "model_b": str(tmp_path / "b"), "prompts": []}),
        encoding="utf-8",
    )
    done = execute_job("run_job_time", home=store.home)
    assert done.status == "completed"
    assert isinstance(done.started_at, str) and done.started_at
    assert isinstance(done.duration_sec, float) and done.duration_sec >= 0.0


def test_import_bundle_merges_annotations_by_id_with_local_winning(tmp_path: Path) -> None:
    """Importing a .difflens bundle into an existing run ID keeps local edits and adds new imported notes."""
    store = RunStore(home=tmp_path / "store")
    bundle = _make_sample_bundle(run_id="run_imp_merge", fingerprint="fp_imp_merge")
    store.save_run(bundle)

    shared = Annotation(id="ann_shared000001", prompt_id="p1", label="investigate", note="local edited version")
    local_only = Annotation(id="ann_local0000002", prompt_id="p1", label="noise", note="local only")
    store.add_annotation("run_imp_merge", shared)
    store.add_annotation("run_imp_merge", local_only)

    # Create a .difflens export containing an older version of `ann_shared000001` plus a brand-new imported note
    imported_bundle = _make_sample_bundle(run_id="run_imp_merge", fingerprint="fp_imp_merge")
    imported_bundle.annotations = [
        Annotation(id="ann_shared000001", prompt_id="p1", label="regression", note="imported older version"),
        Annotation(id="ann_import000003", prompt_id="p1", label="expected_change", note="imported teammate note"),
    ]
    bundle_file = tmp_path / "teammate.difflens"
    bundle_file.write_text(imported_bundle.model_dump_json(), encoding="utf-8")

    result = store.import_bundle(bundle_file)
    by_id = {a.id: a for a in result.annotations}
    assert set(by_id) == {"ann_shared000001", "ann_local0000002", "ann_import000003"}
    assert by_id["ann_shared000001"].note == "local edited version"
    assert by_id["ann_shared000001"].label == "investigate"
    assert by_id["ann_local0000002"].note == "local only"
    assert by_id["ann_import000003"].note == "imported teammate note"
    assert len(store.load_run("run_imp_merge").annotations) == 3


def test_delete_run_holds_run_lock_and_late_xray_save_is_noop(tmp_path: Path) -> None:
    """delete_run serializes with save_token_internals via _run_lock, and a late save writes nothing back."""
    from difflens.schemas import TokenInternals

    store = RunStore(home=tmp_path / "store")
    bundle = _make_sample_bundle(run_id="run_del_xray", fingerprint="fp_del_xray")
    store.save_run(bundle)

    ti = TokenInternals(
        token_ref="p1.b.t0",
        prompt_id="p1",
        side="b",
        token_pos=0,
        token_a_id=1,
        token_a_text="a",
        token_b_id=2,
        token_b_text="b",
    )

    # 1. Hold _run_lock to prove delete_run waits for it before removing the run
    entered = threading.Event()
    release = threading.Event()
    deleted_done = threading.Event()

    def _holder() -> None:
        with store._run_lock("run_del_xray"):
            entered.set()
            release.wait(timeout=5)

    def _deleter() -> None:
        entered.wait(timeout=5)
        assert store.delete_run("run_del_xray") is True
        deleted_done.set()

    t1 = threading.Thread(target=_holder)
    t2 = threading.Thread(target=_deleter)
    t1.start()
    t2.start()
    assert entered.wait(timeout=5)
    assert not deleted_done.wait(timeout=0.1)  # delete_run is blocked by _run_lock
    release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert deleted_done.is_set()
    assert not store.run_dir("run_del_xray").exists()

    # 2. A late save_token_internals after delete_run is a clean no-op and recreates zero files
    assert store.save_token_internals("run_del_xray", "p1", "p1.b.t0", ti) is False
    assert not store.run_dir("run_del_xray").exists()
    assert "run_del_xray" not in store._read_index()["runs"]


def test_bundle_summary_includes_error_code_and_preserves_legacy_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_bundle_summary stores error_code for failed runs; old index rows without it are not refilled."""
    from difflens.schemas import StructuredError

    store = RunStore(home=tmp_path / "store")
    ok_bundle = _make_sample_bundle(run_id="run_ok_ec", fingerprint="fp_ok_ec")
    store.save_run(ok_bundle)

    failed_bundle = _make_sample_bundle(run_id="run_fail_ec", fingerprint="fp_fail_ec")
    failed_bundle.status = "failed"
    failed_bundle.error = StructuredError(error_code="MODEL_NOT_FOUND", message="Model not found")
    store.save_run(failed_bundle)

    summaries = {s["run_id"]: s for s in store.list_run_summaries()}
    assert summaries["run_ok_ec"]["error_code"] is None
    assert summaries["run_fail_ec"]["error_code"] == "MODEL_NOT_FOUND"

    # Simulate an older index.json row without "error_code" and ensure list_run_summaries does not refill it
    index = store._read_index()
    index["runs"]["run_fail_ec"].pop("error_code")
    store._write_index(index)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("list_run_summaries should not load run.json to refill missing error_code")

    monkeypatch.setattr(store, "load_run", _boom)
    legacy_summaries = {s["run_id"]: s for s in store.list_run_summaries()}
    assert "error_code" not in legacy_summaries["run_fail_ec"]
    assert "error_code" not in store._read_index()["runs"]["run_fail_ec"]


def test_model_catalog_finds_the_same_cache_as_huggingface_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from difflens.model_catalog import _hub_dir

    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert _hub_dir() == tmp_path / ".cache" / "huggingface" / "hub"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert _hub_dir() == tmp_path / "xdg" / "huggingface" / "hub"
    monkeypatch.setenv("HF_HOME", "$HOME/hf")
    assert _hub_dir() == tmp_path / "hf" / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", "~/hub")
    assert _hub_dir() == tmp_path / "hub"
