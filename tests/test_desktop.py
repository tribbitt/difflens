"""Tests for the native desktop window, its JS bridge, shutdown, CLI dispatch, and the macOS app bundle."""

from __future__ import annotations

import json
import os
import plistlib
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import webview
from typer.testing import CliRunner

from difflens import EXIT_OK, EXIT_RUNTIME_ERROR, EXIT_USAGE_ERROR, app_install, desktop, jobs
from difflens.api import create_app
from difflens.cli import app as cli_app
from difflens.desktop import DesktopBridge, DesktopServer, ScreenRect, WindowBounds
from difflens.remote.leases import acquire_lease, list_active_leases
from difflens.schemas import RunBundle
from difflens.specs import parse_model_ref
from difflens.storage import RunStore

runner = CliRunner()
INSET = "&inset=1" if sys.platform == "darwin" else ""
LAPTOP = ScreenRect(0, 0, 1800, 1169)
LEFT_MONITOR = ScreenRect(-1920, 0, 1920, 1080)


class FakeEngine:
    unloads = 0

    def unload(self) -> None:
        self.unloads += 1


class FakeWindow:
    """Records calls. `answers` holds the results of the file dialogs, in order."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.dialogs: list[tuple[Any, dict[str, Any]]] = []
        self.titles: list[str] = []
        self.confirm = True
        self.questions: list[str] = []
        self.destroyed = threading.Event()

    def create_file_dialog(self, dialog_type: Any, **options: Any) -> Any:
        self.dialogs.append((dialog_type, options))
        return self.answers.pop(0)

    def set_title(self, title: str) -> None:
        self.titles.append(title)

    def create_confirmation_dialog(self, title: str, message: str) -> bool:
        self.questions.append(message)
        return self.confirm

    def destroy(self) -> None:
        self.destroyed.set()


def _bridge(*answers: Any) -> tuple[DesktopBridge, FakeWindow]:
    bridge, window = DesktopBridge(), FakeWindow(*answers)
    bridge._attach(window)
    return bridge, window


def _get(url: str) -> int:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=5) as res:
            return res.status
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code


@pytest.fixture
def store(tmp_path: Path) -> RunStore:
    return RunStore(home=tmp_path / "home")


@pytest.fixture
def sleeping_job(store: RunStore):
    """A running diff job that this process started."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    store.save_run(
        RunBundle(
            run_id="run_job",
            fingerprint="fp",
            model_a=parse_model_ref("/a"),
            model_b=parse_model_ref("/b"),
            status="running",
            worker_pid=proc.pid,
        )
    )
    jobs._SPAWNED_PROCS["run_job"] = proc
    yield proc
    jobs._SPAWNED_PROCS.pop("run_job", None)
    proc.kill()
    proc.wait()


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------


@pytest.fixture
def local_session(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("SSH_CONNECTION", "SSH_TTY", "DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(desktop, "_has_macos_window_session", lambda: True)


def test_linux_needs_display_and_toolkit(monkeypatch: pytest.MonkeyPatch, local_session: None) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert "DISPLAY" in (desktop.desktop_unavailable_reason() or "")

    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setattr(desktop.importlib.util, "find_spec", lambda name: None)
    assert "GTK" in (desktop.desktop_unavailable_reason() or "")

    monkeypatch.setattr(desktop.importlib.util, "find_spec", lambda name: name == "PyQt6")
    assert desktop.desktop_unavailable_reason() is None
    # X forwarding gives an SSH session a display, so the window can open there.
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.1 1 10.0.0.2 22")
    assert desktop.desktop_unavailable_reason() is None


def test_macos_needs_local_window_session(monkeypatch: pytest.MonkeyPatch, local_session: None) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    assert desktop.desktop_unavailable_reason() is None

    monkeypatch.setattr(desktop, "_has_macos_window_session", lambda: False)
    assert "window server" in (desktop.desktop_unavailable_reason() or "")

    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.1 1 10.0.0.2 22")
    assert "SSH" in (desktop.desktop_unavailable_reason() or "")


def test_missing_pywebview_is_reported(monkeypatch: pytest.MonkeyPatch, local_session: None) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "webview", None)
    assert "pywebview cannot be imported" in (desktop.desktop_unavailable_reason() or "")


# ---------------------------------------------------------------------------
# Window bounds
# ---------------------------------------------------------------------------


def test_window_bounds_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "config" / "window.json"
    saved = WindowBounds(1200, 800, -40, 60)
    desktop.save_window_bounds(saved, path)
    assert desktop.load_window_bounds(path) == saved


@pytest.mark.parametrize(
    "text", [None, "", "{", "[]", "null", "{}", '{"width": "wide", "height": 1}', '{"width": 1e999, "height": 1}']
)
def test_damaged_window_state_gives_defaults(tmp_path: Path, text: str | None) -> None:
    path = tmp_path / "window.json"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    assert desktop.load_window_bounds(path) == WindowBounds(desktop.DEFAULT_WIDTH, desktop.DEFAULT_HEIGHT)


@pytest.mark.parametrize(
    ("bounds", "screens", "expected"),
    [
        (WindowBounds(1380, 880, 100, 50), [LAPTOP], WindowBounds(1380, 880, 100, 50)),
        (WindowBounds(1380, 880), [LAPTOP], WindowBounds(1380, 880)),
        # The monitor of the saved position is connected, then disconnected.
        (WindowBounds(1380, 880, -1900, 10), [LAPTOP, LEFT_MONITOR], WindowBounds(1380, 880, -1900, 10)),
        (WindowBounds(1380, 880, -1900, 10), [LAPTOP], WindowBounds(1380, 880)),
        # Partly outside, larger than the screen, and smaller than the minimum.
        (WindowBounds(1380, 880, 1700, 1000), [LAPTOP], WindowBounds(1380, 880, 420, 289)),
        (WindowBounds(4000, 3000, 0, 0), [LAPTOP], WindowBounds(1800, 1169, 0, 0)),
        (WindowBounds(10, 10, 5, 5), [LAPTOP], WindowBounds(400, 320, 5, 5)),
        # The size of a small tile is not made larger.
        (WindowBounds(480, 900, 8, 47), [LAPTOP], WindowBounds(480, 900, 8, 47)),
        (WindowBounds(1380, 880, 100, 50), [], WindowBounds(1380, 880)),
    ],
)
def test_clamp_window_bounds(bounds: WindowBounds, screens: list[ScreenRect], expected: WindowBounds) -> None:
    assert desktop.clamp_window_bounds(bounds, screens) == expected


@pytest.fixture
def macos_window(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """A real NSWindow that never shows, so AppKit itself applies the frames. `end_live_resize` ends a drag of its edge."""
    appkit = pytest.importorskip("AppKit")
    style = appkit.NSWindowStyleMaskTitled | appkit.NSWindowStyleMaskResizable
    native = appkit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        ((40, 40), (1000, 600)), style, appkit.NSBackingStoreBuffered, True
    )
    native.setReleasedWhenClosed_(False)
    monkeypatch.setattr(desktop, "WINDOW_STATE_PATH", tmp_path / "window.json")

    def end_live_resize() -> None:
        center = pytest.importorskip("Foundation").NSNotificationCenter.defaultCenter()
        center.postNotificationName_object_(appkit.NSWindowDidEndLiveResizeNotification, native)

    return SimpleNamespace(native=native, end_live_resize=end_live_resize)


def _saved_size() -> tuple[int, int]:
    saved = desktop.load_window_bounds()
    return saved.width, saved.height


def test_a_tile_is_not_saved_as_the_window_size(macos_window: SimpleNamespace) -> None:
    native = macos_window.native
    native.setFrame_display_(((40, 40), (1000, 600)), False)
    bounds = desktop._MacosBounds(macos_window)
    bounds.track()
    bounds.save()
    assert _saved_size() == (1000, 600)

    # A tiling manager sets the frame. The window can be smaller than its minimum, and the saved size stays.
    native.setFrame_display_(((8, 8), (380, 500)), False)
    bounds.save()
    assert _saved_size() == (1000, 600)

    native.setFrame_display_(((60, 60), (900, 500)), False)
    macos_window.end_live_resize()
    bounds.save()
    assert _saved_size() == (900, 500)

    # A move alone is saved.
    native.setFrameOrigin_((90, 60))
    bounds.save()
    assert desktop.load_window_bounds().x == 90


def test_a_zoomed_window_is_saved(macos_window: SimpleNamespace) -> None:
    bounds = desktop._MacosBounds(macos_window)
    bounds.track()
    screen = macos_window.native.screen()
    if screen is None:
        pytest.skip("this machine has no screen")
    visible = screen.visibleFrame()
    macos_window.native.setFrame_display_(visible, False)
    bounds.save()
    assert _saved_size() == (int(visible.size.width), int(visible.size.height))


def test_macos_screens_are_converted_to_top_left_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    screens = [webview.Screen(0, 0, 1800, 1169), webview.Screen(1800, 169, 1920, 1080)]
    assert desktop._screen_rects(screens) == [LAPTOP, ScreenRect(1800, -80, 1920, 1080)]


# ---------------------------------------------------------------------------
# JS bridge
# ---------------------------------------------------------------------------


def test_bridge_exposes_only_the_contract() -> None:
    public = {name for name in dir(DesktopBridge()) if not name.startswith("_")}
    assert public == {
        "is_desktop", "get_platform", "pick_directory", "pick_file",
        "save_file", "set_title", "set_theme", "titlebar_double_click", "open_external", "reveal_in_finder",
    }  # fmt: skip


def test_bridge_platform_and_title() -> None:
    bridge, window = _bridge()
    assert bridge.is_desktop() is True
    assert bridge.get_platform() == {"platform": sys.platform, "desktop": True, "version": desktop.__version__}
    bridge.set_title("b vs a - DiffLens")
    bridge.set_title("  ")
    assert window.titles == ["b vs a - DiffLens", "DiffLens"]


def test_titlebar_double_click_runs_on_the_main_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    app_helper = pytest.importorskip("PyObjCTools.AppHelper")
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(app_helper, "callAfter", lambda *args: calls.append(args))
    bridge, window = _bridge()

    monkeypatch.setattr(sys, "platform", "linux")
    bridge.titlebar_double_click()
    monkeypatch.setattr(sys, "platform", "darwin")
    DesktopBridge().titlebar_double_click()
    assert calls == []

    bridge.titlebar_double_click()
    assert calls == [(desktop._run_macos_titlebar_double_click, window)]


@pytest.mark.parametrize(
    ("setting", "expected"),
    [
        (None, ["performZoom_"]),
        ("Maximize", ["performZoom_"]),
        ("Fill", ["performZoom_"]),
        ("Minimize", ["performMiniaturize_"]),
        ("None", []),
    ],
)
def test_titlebar_double_click_follows_the_system_setting(
    monkeypatch: pytest.MonkeyPatch, setting: str | None, expected: list[str]
) -> None:
    foundation = pytest.importorskip("Foundation")
    defaults = MagicMock()
    defaults.standardUserDefaults().stringForKey_.side_effect = {"AppleActionOnDoubleClick": setting}.get
    monkeypatch.setattr(foundation, "NSUserDefaults", defaults)
    native = MagicMock()
    desktop._run_macos_titlebar_double_click(SimpleNamespace(native=native))
    assert [call[0] for call in native.method_calls] == expected


def test_pick_directory(tmp_path: Path) -> None:
    file = tmp_path / "config.json"
    file.touch()
    bridge, window = _bridge(("/models/a",), None, ())
    assert bridge.pick_directory("Model A", str(file)) == "/models/a"
    assert bridge.pick_directory() is None
    assert bridge.pick_directory(start_dir=str(tmp_path / "missing")) is None
    assert [d[0] for d in window.dialogs] == [webview.FileDialog.FOLDER] * 3
    assert [d[1]["directory"] for d in window.dialogs] == [str(tmp_path), "", ""]


def test_pick_file_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    bridge, window = _bridge(("/e/a.jsonl",), ("/e/b.txt",))
    assert bridge.pick_file(file_types=["JSON Lines (*.jsonl;*.json)"]) == "/e/a.jsonl"
    assert bridge.pick_file(file_types=["JSON (*.json)", "All files (*.*)"]) == "/e/b.txt"
    assert [d[1]["file_types"] for d in window.dialogs] == [("JSON Lines (*.jsonl;*.json)",), ()]


def test_save_file_writes_exact_text(tmp_path: Path) -> None:
    target = tmp_path / "report.html"
    # Cocoa returns a string and other platforms return a sequence.
    bridge, window = _bridge(str(target), (str(target),), None)
    assert bridge.save_file("../../etc/report.html", "<p>é\r\n</p>\n", ["HTML (*.html)"]) == str(target)
    assert target.read_bytes() == "<p>é\r\n</p>\n".encode()
    assert window.dialogs[0][0] == webview.FileDialog.SAVE
    assert window.dialogs[0][1]["save_filename"] == "report.html"

    assert bridge.save_file("C:\\x\\r.txt", "second") == str(target)
    assert window.dialogs[1][1]["save_filename"] == "r.txt"
    assert bridge.save_file("r.txt", "third") is None
    assert target.read_text() == "second"


def test_only_one_dialog_at_a_time() -> None:
    bridge, window = _bridge()
    inner: list[Any] = []

    def busy_dialog(dialog_type: Any, **options: Any) -> tuple[str]:
        inner.append(bridge.pick_directory())
        return ("/models/a",)

    window.create_file_dialog = busy_dialog  # type: ignore[method-assign]
    assert bridge.pick_directory() == "/models/a"
    assert inner == [None]


@pytest.mark.parametrize("url", ["https://huggingface.co/a?b=c#d", "http://127.0.0.1:8000/"])
def test_open_external_accepts_web_urls(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    opened: list[str] = []
    monkeypatch.setattr(desktop.webbrowser, "open", lambda u: opened.append(u) or True)
    assert DesktopBridge().open_external(url) is True
    assert opened == [url]


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd", "javascript:alert(1)", "java\nscript:alert(1)", "ftp://host/x", "data:text/html,x",
        "https://", "https:///path", "http://[::1", "//host/x", "example.com", "-a Calculator", "",
        "https://host/a b", " https://host", "https://host/\n-a", None, 7, ["https://host"],
    ],
)  # fmt: skip
def test_open_external_rejects_other_input(monkeypatch: pytest.MonkeyPatch, url: Any) -> None:
    monkeypatch.setattr(desktop.webbrowser, "open", lambda u: pytest.fail(f"opened {u!r}"))
    assert DesktopBridge().open_external(url) is False


def test_reveal_in_finder_checks_the_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], **_: Any) -> SimpleNamespace:
        commands.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "platform", "darwin")
    reveal = DesktopBridge().reveal_in_finder
    for bad in ("", "relative/x", "-R", "/no/such/path", "/tmp\x00/x", None):
        assert reveal(bad) is False  # type: ignore[arg-type]
    assert commands == []
    assert reveal(str(tmp_path)) is True
    assert commands == [["/usr/bin/open", "-R", str(tmp_path)]]

    monkeypatch.setattr(sys, "platform", "linux")
    assert reveal(str(tmp_path)) is False


# ---------------------------------------------------------------------------
# Server lifecycle and shutdown
# ---------------------------------------------------------------------------


def test_server_serves_on_loopback_then_frees_the_port(store: RunStore) -> None:
    server = DesktopServer(create_app(store=store, auth_token="a+b/c"))
    server.start()
    try:
        url = server.window_url("run 1/x")
        assert url == f"http://127.0.0.1:{server.port}/?token=a%2Bb%2Fc&desktop=1{INSET}#run/run%201%2Fx"
        assert _get(url) == 200
        assert _get(f"{server.base_url}/api/runs") == 401
        assert _get(f"{server.base_url}/api/runs?token=a%2Bb%2Fc") == 200
    finally:
        assert server.stop() is True
    assert not server.is_running
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", server.port)) != 0
    assert server.stop() is True


@pytest.mark.parametrize(("platform", "query"), [("darwin", "desktop=1&inset=1"), ("linux", "desktop=1"), ("win32", "desktop=1")])
def test_window_url_asks_for_the_inset_only_on_macos(
    store: RunStore, monkeypatch: pytest.MonkeyPatch, platform: str, query: str
) -> None:
    server = DesktopServer(create_app(store=store, auth_token="t"))
    monkeypatch.setattr(sys, "platform", platform)
    try:
        assert server.window_url() == f"{server.base_url}/?token=t&{query}"
    finally:
        server.stop()


def test_server_ignores_proxy_settings(store: RunStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    server = DesktopServer(create_app(store=store))
    server.start(timeout_sec=5)
    assert server.stop() is True


def test_used_port_is_an_error(store: RunStore) -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        with pytest.raises(OSError):
            DesktopServer(create_app(store=store), port=taken.getsockname()[1])


def test_shutdown_stops_server_with_open_event_stream(store: RunStore, sleeping_job: subprocess.Popen[Any]) -> None:
    server = DesktopServer(create_app(store=store, auth_token="t"))
    server.start()
    with socket.create_connection(("127.0.0.1", server.port), timeout=5) as stream:
        stream.sendall(b"GET /api/runs/run_job/events?token=t HTTP/1.1\r\nHost: x\r\n\r\n")
        assert b"200 OK" in stream.recv(4096)
        started = time.monotonic()
        assert server.stop() is True
        # The stream ends by itself. Without that, uvicorn waits 2 s and logs the request as an error.
        assert time.monotonic() - started < 1.5
        assert desktop._Shutdown(server)() is True
    assert not server.is_running


def test_shutdown_frees_engine_lease_and_jobs_once(store: RunStore, sleeping_job: subprocess.Popen[Any]) -> None:
    app, engine = create_app(store=store), FakeEngine()
    app.state.active_engine = engine
    app.state.active_engine_lease = acquire_lease("gpu:0", "run_x", lease_dir=store.home / "leases")
    server = DesktopServer(app)
    server.start()

    shutdown = desktop._Shutdown(server)
    assert shutdown() is True
    assert shutdown() is True
    assert engine.unloads == 1
    assert app.state.active_engine is None
    assert list_active_leases(store.home / "leases") == []
    assert not server.is_running
    assert sleeping_job.poll() is not None
    assert store.load_run("run_job").status == "cancelled"


def test_shutdown_releases_lease_when_unload_fails(store: RunStore) -> None:
    class BrokenEngine:
        def unload(self) -> None:
            raise RuntimeError("device lost")

    app = create_app(store=store)
    app.state.active_engine = BrokenEngine()
    app.state.active_engine_lease = acquire_lease("gpu:0", "run_x", lease_dir=store.home / "leases")
    server = DesktopServer(app)
    server.start()
    assert desktop._Shutdown(server)() is False
    assert list_active_leases(store.home / "leases") == []


def test_shutdown_reports_busy_engine(store: RunStore, monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(store=store)
    server = DesktopServer(app)
    server.start()
    real_unload = desktop.unload_active_engine
    monkeypatch.setattr(desktop, "unload_active_engine", lambda a: real_unload(a, lock_timeout_sec=0.05))
    with app.state.engine_lock:
        assert desktop._Shutdown(server)() is False
    assert not server.is_running


def test_finish_process_ends_only_a_stuck_process(monkeypatch: pytest.MonkeyPatch) -> None:
    exits: list[int] = []
    monkeypatch.setattr(desktop.os, "_exit", exits.append)
    desktop.finish_process(clean=True)
    assert exits == []
    desktop.finish_process(clean=False)
    assert exits == [0]

    release = threading.Event()
    stuck = threading.Thread(target=release.wait)
    stuck.start()
    try:
        desktop.finish_process(clean=True, grace_sec=0.05)
        assert exits == [0, 0]
    finally:
        release.set()
        stuck.join()


# ---------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------


def test_closing_asks_before_it_cancels_a_job(store: RunStore, sleeping_job: subprocess.Popen[Any]) -> None:
    window, saves = FakeWindow(), []
    window.confirm = False
    on_closing = desktop._guard_closing(window, lambda: saves.append(1))
    assert on_closing() is False
    assert not window.destroyed.wait(0.2)
    assert window.questions == ["A comparison is still running. Quit DiffLens and stop it?"]

    window.confirm = True
    assert on_closing() is False
    assert window.destroyed.wait(5)
    assert on_closing() is True
    assert len(saves) == 3


def test_closing_is_immediate_without_jobs() -> None:
    window = FakeWindow()
    assert desktop._guard_closing(window, lambda: None)() is True
    assert not window.destroyed.is_set()


class FakeEvent:
    def __init__(self) -> None:
        self.handlers: list[Any] = []

    def __iadd__(self, handler: Any) -> FakeEvent:
        self.handlers.append(handler)
        return self


@pytest.fixture
def fake_webview(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Replaces pywebview, so `run_desktop` runs with a real server and no window."""
    fake = SimpleNamespace(screens=[webview.Screen(0, 0, 1800, 1169)], settings={}, options=None, on_start=lambda: None)

    def create_window(title: str, url: str, **options: Any) -> FakeWindow:
        window = FakeWindow()
        names = ("before_show", "shown", "loaded", "resized", "moved", "closing")
        window.events = SimpleNamespace(**{name: FakeEvent() for name in names})  # type: ignore[attr-defined]
        fake.title, fake.url, fake.options, fake.window = title, url, options, window
        return window

    fake.create_window = create_window
    fake.start = lambda **_: fake.on_start()
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setenv("DIFFLENS_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(desktop, "WINDOW_STATE_PATH", tmp_path / "window.json")
    monkeypatch.setattr(desktop, "_set_macos_app_name", lambda: None)
    monkeypatch.setattr(desktop, "_observe_macos_quit", lambda shutdown: None)
    monkeypatch.setattr(desktop._LaunchFocus, "observe", lambda self: [])
    monkeypatch.setattr(desktop._MacosBounds, "track", lambda self: setattr(self, "_size", (1380, 880)))
    monkeypatch.setattr(desktop, "_activate_macos_window", lambda window: None)
    monkeypatch.setattr(desktop, "_macos_window_bounds", lambda window: WindowBounds(1380, 880, 30, 40))
    return fake


def test_run_desktop_opens_ready_server_and_cleans_up(
    fake_webview: SimpleNamespace, store: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    apps: list[Any] = []
    engine = FakeEngine()

    def capture_app(store: Any = None) -> Any:
        apps.append(create_app(store=store))
        apps[0].state.active_engine = engine
        return apps[0]

    monkeypatch.setattr(desktop, "create_app", capture_app)
    desktop.save_window_bounds(WindowBounds(1380, 880, 30, 40))
    seen: list[int] = []

    def on_start() -> None:
        seen.append(_get(fake_webview.url))
        if sys.platform == "darwin":
            fake_webview.window.events.before_show.handlers[-1]()  # keeps the first size
        assert fake_webview.window.events.closing.handlers[0]() is True

    fake_webview.on_start = on_start
    assert desktop.run_desktop("run_1", store=store) is True
    assert seen == [200]
    assert fake_webview.title == "DiffLens"
    assert f"token={apps[0].state.auth_token}&desktop=1{INSET}#run/run_1" in fake_webview.url
    options = fake_webview.options
    assert (options["width"], options["height"], options["x"], options["y"]) == (1380, 880, 30, 40)
    assert options["min_size"] == (400, 320)
    assert options["resizable"] and options["text_select"]
    assert options["background_color"] == desktop.theme_background()
    assert isinstance(options["js_api"], DesktopBridge)
    assert engine.unloads == 1
    assert desktop.load_window_bounds() == WindowBounds(1380, 880, 30, 40)
    with pytest.raises(urllib.error.URLError):
        _get(fake_webview.url)


def test_run_desktop_cleans_up_when_the_window_fails(fake_webview: SimpleNamespace, store: RunStore) -> None:
    def fail() -> None:
        raise RuntimeError("no renderer")

    fake_webview.on_start = fail
    with pytest.raises(RuntimeError, match="no renderer"):
        desktop.run_desktop(store=store)
    with pytest.raises(urllib.error.URLError):
        _get(fake_webview.url)


def test_run_desktop_reports_missing_toolkit(fake_webview: SimpleNamespace, store: RunStore) -> None:
    del fake_webview.screens
    with pytest.raises(desktop.DesktopUnavailableError):
        desktop.run_desktop(store=store)


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_only_the_macos_page_moves_the_window(
    fake_webview: SimpleNamespace, store: RunStore, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    if platform == "darwin":
        pytest.importorskip("PyObjCTools")
    monkeypatch.setattr(sys, "platform", platform)
    configured: list[Any] = []
    monkeypatch.setattr(desktop, "_set_macos_dark_appearance", lambda theme: None)
    monkeypatch.setattr(desktop, "_configure_macos_inset_titlebar", configured.append)

    def on_start() -> None:
        for handler in fake_webview.window.events.before_show.handlers:
            handler()

    fake_webview.on_start = on_start
    desktop.run_desktop(store=store)
    is_macos = platform == "darwin"
    assert configured == ([fake_webview.window] if is_macos else [])
    # Drag positions are relative to the primary screen, also when there is no saved position.
    assert fake_webview.options["screen"] is (fake_webview.screens[0] if is_macos else None)
    assert fake_webview.settings["DRAG_REGION_SELECTOR"] == (desktop.DRAG_SELECTOR if is_macos else ":not(*)")
    assert fake_webview.settings["DRAG_REGION_DIRECT_TARGET_ONLY"] is True
    assert "'" not in desktop.DRAG_SELECTOR
    assert not {"frameless", "transparent"} & set(fake_webview.options)


def test_activate_macos_window_brings_window_to_front_and_focuses_content(monkeypatch: pytest.MonkeyPatch) -> None:
    appkit = pytest.importorskip("AppKit")
    fake_app = MagicMock()
    fake_running = MagicMock()
    fake_nsapp = MagicMock()
    fake_nsapp.sharedApplication.return_value = fake_app
    fake_nsrunning = MagicMock()
    fake_nsrunning.currentApplication.return_value = fake_running
    monkeypatch.setattr(appkit, "NSApplication", fake_nsapp)
    monkeypatch.setattr(appkit, "NSRunningApplication", fake_nsrunning)
    content = MagicMock()
    native = MagicMock()
    native.contentView.return_value = content

    desktop._activate_macos_window(SimpleNamespace(native=native))

    fake_app.setActivationPolicy_.assert_called_once_with(appkit.NSApplicationActivationPolicyRegular)
    fake_running.activateWithOptions_.assert_called_once_with(
        appkit.NSApplicationActivateAllWindows | appkit.NSApplicationActivateIgnoringOtherApps
    )
    native.makeKeyAndOrderFront_.assert_called_once_with(None)
    native.makeFirstResponder_.assert_called_once_with(content)


def test_launch_focus_never_takes_the_focus_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    appkit = pytest.importorskip("AppKit")
    blocks: dict[str, Any] = {}
    center = MagicMock()
    center.defaultCenter().addObserverForName_object_queue_usingBlock_.side_effect = lambda name, _object, _queue, block: (
        blocks.update({name: block})
    )
    monkeypatch.setattr(pytest.importorskip("Foundation"), "NSNotificationCenter", center)
    calls: list[Any] = []
    monkeypatch.setattr(desktop, "_activate_macos_window", calls.append)
    window = SimpleNamespace()
    focus = desktop._LaunchFocus(window)
    focus.observe()

    blocks[appkit.NSApplicationDidFinishLaunchingNotification](None)
    focus.take()  # macOS ignored the first call
    assert calls == [window, window]
    # The page can load late, or again, when the user is in another app.
    blocks[appkit.NSApplicationDidBecomeActiveNotification](None)
    focus.take()
    assert calls == [window, window]


def test_tab_reaches_links_and_buttons() -> None:
    webkit = pytest.importorskip("WebKit")
    configuration = webkit.WKWebViewConfiguration.alloc().init()
    page = webkit.WKWebView.alloc().initWithFrame_configuration_(((0, 0), (100, 100)), configuration)
    assert not page.configuration().preferences().tabFocusesLinks()
    desktop._let_tab_reach_all_controls(SimpleNamespace(native=SimpleNamespace(contentView=lambda: page)))
    assert page.configuration().preferences().tabFocusesLinks()


def test_pywebview_has_the_drag_settings() -> None:
    assert {"DRAG_REGION_SELECTOR", "DRAG_REGION_DIRECT_TARGET_ONLY"} <= set(webview.settings)


def test_inset_titlebar_keeps_the_frame_and_the_window_buttons() -> None:
    appkit = pytest.importorskip("AppKit")
    style = (
        appkit.NSWindowStyleMaskTitled
        | appkit.NSWindowStyleMaskClosable
        | appkit.NSWindowStyleMaskMiniaturizable
        | appkit.NSWindowStyleMaskResizable
    )
    native = MagicMock()
    native.styleMask.return_value = style
    desktop._configure_macos_inset_titlebar(SimpleNamespace(native=native))

    native.setStyleMask_.assert_called_once_with(style | appkit.NSWindowStyleMaskFullSizeContentView)
    native.setTitlebarAppearsTransparent_.assert_called_once_with(True)
    native.setTitleVisibility_.assert_called_once_with(appkit.NSWindowTitleHidden)
    native.standardWindowButton_.assert_not_called()
    # AppKit makes the window shorter when the style changes, so the frame is read before and set after.
    names = [call[0] for call in native.method_calls]
    assert names.index("frame") < names.index("setStyleMask_") < names.index("setFrame_display_")
    native.setFrame_display_.assert_called_once_with(native.frame.return_value, True)
    titlebar = native.contentView().superview().subviews().lastObject()
    titlebar.setBackgroundColor_.assert_called_once_with(appkit.NSColor.clearColor())


def test_titlebar_has_an_empty_compact_toolbar_except_in_full_screen() -> None:
    appkit = pytest.importorskip("AppKit")
    # A real window that is never shown, so AppKit itself sets the height of the titlebar.
    native = appkit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        ((0, 0), (1200, 800)), appkit.NSWindowStyleMaskTitled, appkit.NSBackingStoreBuffered, True
    )
    native.setReleasedWhenClosed_(False)
    titlebar = MagicMock()
    window = MagicMock(wraps=native)
    window.contentView = MagicMock(return_value=titlebar)
    frame = native.frame()
    posted: dict[str, Any] = {}
    center = MagicMock()
    center.defaultCenter().addObserverForName_object_queue_usingBlock_.side_effect = lambda name, _window, _queue, block: (
        posted.update({name: block})
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pytest.importorskip("Foundation"), "NSNotificationCenter", center)
        desktop._configure_macos_inset_titlebar(SimpleNamespace(native=window))

    toolbar = native.toolbar()
    assert native.toolbarStyle() == appkit.NSWindowToolbarStyleUnifiedCompact
    assert len(toolbar.items()) == 0
    assert native.frame() == frame

    posted[appkit.NSWindowWillEnterFullScreenNotification](None)
    assert native.toolbar() is None
    posted[appkit.NSWindowDidExitFullScreenNotification](None)
    assert native.toolbar() == toolbar
    # The page leaves room for the window buttons only while they are there.
    scripts = [call.args[0] for call in titlebar.evaluateJavaScript_completionHandler_.call_args_list]
    assert [script.rpartition(" ")[2] for script in scripts] == ["'0'", "'1'"]
    assert native.frame() == frame  # a tiling manager set it, so it must not change


def test_background_follows_the_page_theme(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tokens_file = desktop.WEB_DIR / "tokens.css"
    css_text = (
        tokens_file.read_text(encoding="utf-8")
        if tokens_file.is_file()
        else (desktop.WEB_DIR / "base.css").read_text(encoding="utf-8")
    )
    assert desktop.theme_background(theme="dark") in css_text
    monkeypatch.setattr(desktop, "WEB_DIR", tmp_path)
    assert desktop.theme_background(theme="dark") == desktop.FALLBACK_BACKGROUND
    (tmp_path / "base.css").write_text(":root { --bg: var(--x); }", encoding="utf-8")
    assert desktop.theme_background(theme="dark") == desktop.FALLBACK_BACKGROUND
    (tmp_path / "tokens.css").write_text(":root { --bg-window: light-dark(#f3f3f0, #17191d); }", encoding="utf-8")
    assert desktop.theme_background(theme="light") == "#f3f3f0"
    assert desktop.theme_background(theme="dark") == "#17191d"


# ---------------------------------------------------------------------------
# CLI dispatch
# ---------------------------------------------------------------------------


@pytest.fixture
def launches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple[Any, ...]]:
    """Records which UI the CLI starts, on a machine where the desktop window is available."""
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setenv("DIFFLENS_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(desktop, "desktop_unavailable_reason", lambda: None)
    monkeypatch.setattr(desktop, "run_desktop", lambda run_id, port=0: calls.append(("desktop", run_id, port)) or True)
    monkeypatch.setattr(
        "difflens.cli.launch.start_server",
        lambda host, port, no_browser=False, initial_hash="": calls.append(("server", host, port, no_browser, initial_hash)),
    )
    return calls


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], ("desktop", None, 0)),
        (["--port", "9001"], ("desktop", None, 9001)),
        (["--browser"], ("server", "127.0.0.1", 7842, False, "")),
        (["--no-open"], ("server", "127.0.0.1", 7842, True, "")),
        (["--no-browser"], ("server", "127.0.0.1", 7842, True, "")),
        (["--browser", "--no-open"], ("server", "127.0.0.1", 7842, True, "")),
        (["--host", "0.0.0.0"], ("server", "0.0.0.0", 7842, False, "")),
        (["serve"], ("server", "127.0.0.1", 7842, False, "")),
        (["serve", "--no-open"], ("server", "127.0.0.1", 7842, True, "")),
        (["serve", "--no-browser"], ("server", "127.0.0.1", 7842, True, "")),
        (["open", "run_job"], ("desktop", "run_job", 0)),
        (["open", "run_job", "--browser"], ("server", "127.0.0.1", 7842, False, "#run/run_job")),
        (["open", "run_job", "--no-open"], ("server", "127.0.0.1", 7842, True, "#run/run_job")),
    ],
)
def test_cli_dispatch(
    launches: list[tuple[Any, ...]], store: RunStore, sleeping_job: Any, args: list[str], expected: tuple[Any, ...]
) -> None:
    result = runner.invoke(cli_app, args)
    assert result.exit_code == 0, result.output
    assert launches == [expected]


def test_cli_open_checks_the_run_first(launches: list[tuple[Any, ...]]) -> None:
    result = runner.invoke(cli_app, ["open", "run_missing"])
    assert result.exit_code == EXIT_RUNTIME_ERROR
    assert launches == []


def test_cli_falls_back_to_browser(launches: list[tuple[Any, ...]], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(desktop, "desktop_unavailable_reason", lambda: "this is an SSH session")
    result = runner.invoke(cli_app, [])
    assert result.exit_code == 0
    assert "this is an SSH session" in result.output
    assert launches == [("server", "127.0.0.1", 7842, False, "")]


def test_cli_falls_back_when_toolkit_does_not_load(launches: list[tuple[Any, ...]], monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(run_id: str | None, port: int = 0) -> bool:
        raise desktop.DesktopUnavailableError("no GTK")

    monkeypatch.setattr(desktop, "run_desktop", fail)
    result = runner.invoke(cli_app, [])
    assert result.exit_code == 0
    assert launches == [("server", "127.0.0.1", 7842, False, "")]


def test_cli_reports_used_port(launches: list[tuple[Any, ...]], monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(run_id: str | None, port: int = 0) -> bool:
        raise OSError("Address already in use")

    monkeypatch.setattr(desktop, "run_desktop", fail)
    result = runner.invoke(cli_app, ["--port", "9001"])
    assert result.exit_code == EXIT_RUNTIME_ERROR
    assert "Address already in use" in result.output
    assert launches == []


def test_module_entry_shows_errors_from_the_app_bundle(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    alerts: list[list[str]] = []
    monkeypatch.setattr(desktop, "desktop_unavailable_reason", lambda: "no display")
    monkeypatch.setattr(desktop.subprocess, "run", lambda cmd, **_: alerts.append(cmd))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("DIFFLENS_APP_LOG", raising=False)
    assert desktop.main([]) == EXIT_RUNTIME_ERROR
    assert alerts == []

    monkeypatch.setenv("DIFFLENS_APP_LOG", "/logs/desktop.log")
    assert desktop.main([]) == EXIT_RUNTIME_ERROR
    assert alerts[0][0] == "/usr/bin/osascript"
    assert "no display" in alerts[0][-1] and "/logs/desktop.log" in alerts[0][-1]
    assert "no display" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# App icon and bundle
# ---------------------------------------------------------------------------


def _png_pixels(data: bytes) -> tuple[int, list[bytes]]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, size, idat = 8, 0, b""
    while pos < len(data):
        length, kind = struct.unpack(">I4s", data[pos : pos + 8])
        body = data[pos + 8 : pos + 8 + length]
        assert struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0] == zlib.crc32(kind + body)
        if kind == b"IHDR":
            size = struct.unpack(">I", body[:4])[0]
        if kind == b"IDAT":
            idat += body
        pos += length + 12
    raw, stride = zlib.decompress(idat), size * 4 + 1
    return size, [raw[y * stride + 1 : (y + 1) * stride] for y in range(size)]


def test_icon_has_transparent_corners_and_an_orange_lens() -> None:
    size, rows = _png_pixels(app_install.render_icon_png(64))
    assert size == 64
    assert rows[0][:4] == b"\x00\x00\x00\x00"
    assert rows[32][32 * 4 : 33 * 4] == bytes([217, 119, 58, 255])


def test_icns_entries_match_their_sizes() -> None:
    data = app_install.render_icon_icns()
    assert data[:4] == b"icns" and struct.unpack(">I", data[4:8])[0] == len(data)
    pos, found = 8, {}
    while pos < len(data):
        kind, length = struct.unpack(">4sI", data[pos : pos + 8])
        found[kind] = struct.unpack(">I", data[pos + 24 : pos + 28])[0]
        pos += length
    assert found == app_install._ICNS_TYPES


@pytest.fixture
def trusted_python(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_install, "_check_bundle_python", lambda python: None)


@pytest.fixture
def macos(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bundle is only files, so any system can build it."""
    monkeypatch.setattr(sys, "platform", "darwin")


def test_install_app_builds_a_complete_bundle(
    tmp_path: Path, trusted_python: None, macos: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DIFFLENS_HOME", str(tmp_path / "my home"))
    monkeypatch.delenv("HF_HOME", raising=False)
    venv_python = tmp_path / "my venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(sys.executable)
    result = app_install.install_app(tmp_path / "Apps", python=venv_python)

    bundle = tmp_path / "Apps" / "DiffLens.app"
    assert result["app_path"] == str(bundle)
    assert [p.name for p in (tmp_path / "Apps").iterdir()] == ["DiffLens.app"]
    info = plistlib.loads((bundle / "Contents" / "Info.plist").read_bytes())
    assert info["CFBundleIdentifier"] == app_install.BUNDLE_ID
    assert (bundle / "Contents" / "MacOS" / info["CFBundleExecutable"]) == Path(result["executable"])
    assert (bundle / "Contents" / "Resources" / f"{info['CFBundleIconFile']}.icns").read_bytes()[:4] == b"icns"
    assert os.access(result["executable"], os.X_OK)
    script = Path(result["executable"]).read_text(encoding="utf-8")
    # The symlink must stay, because the resolved interpreter does not see the packages of the virtualenv.
    assert f"PYTHON='{venv_python}'" in script
    assert f"export DIFFLENS_HOME='{tmp_path / 'my home'}'" in script
    assert "HF_HOME" not in script


@pytest.mark.skipif(os.name != "posix", reason="the launcher is a bash script")
def test_launcher_starts_the_desktop_module_with_a_clean_environment(tmp_path: Path, trusted_python: None, macos: None) -> None:
    fake_python = tmp_path / "it's a venv" / "python"
    fake_python.parent.mkdir()
    fake_python.write_text('#!/bin/bash\necho "args: $*"\necho "pythonpath: ${PYTHONPATH-unset}"\necho "path: $PATH"\npwd\n')
    fake_python.chmod(0o755)
    result = app_install.install_app(tmp_path / "Apps", python=fake_python)

    home = tmp_path / "user"
    home.mkdir()
    env = {"HOME": str(home), "PATH": "/usr/bin:/bin", "PYTHONPATH": "/bad"}
    subprocess.run([result["executable"], "run_1"], env=env, check=True, timeout=20)
    log = (home / "Library" / "Logs" / "DiffLens" / "desktop.log").read_text(encoding="utf-8").splitlines()
    assert log[0] == "args: -m difflens.desktop run_1"
    assert log[1] == "pythonpath: unset"
    assert log[2].startswith(f"path: {fake_python.parent}:")
    assert Path(log[3]).resolve() == home.resolve()


def test_install_app_replaces_only_its_own_bundle(tmp_path: Path, trusted_python: None, macos: None) -> None:
    first = app_install.install_app(tmp_path)
    leftover = Path(first["app_path"]) / "Contents" / "old"
    leftover.touch()
    app_install.install_app(tmp_path)
    assert not leftover.exists()

    other = tmp_path / "other" / "DiffLens.app" / "Contents"
    other.mkdir(parents=True)
    (other / "Info.plist").write_bytes(plistlib.dumps({"CFBundleIdentifier": "com.example.other"}))
    with pytest.raises(FileExistsError):
        app_install.install_app(tmp_path / "other")
    assert [p.name for p in other.iterdir()] == ["Info.plist"]


def test_install_app_checks_python_before_it_writes(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="Could not run"):
        app_install.install_app(tmp_path / "Apps", python=tmp_path / "missing")
    assert not (tmp_path / "Apps").exists()


def test_cli_install_app_json(tmp_path: Path, trusted_python: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    result = runner.invoke(cli_app, ["install-app", "--dest", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert Path(payload["executable"]).is_file()
    assert payload["python"] == os.path.abspath(sys.executable)

    plain = runner.invoke(cli_app, ["install-app", "--dest", str(tmp_path)])
    assert plain.exit_code == 0 and "Installed" in plain.stdout


def test_cli_install_app_errors(tmp_path: Path, trusted_python: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    (tmp_path / "DiffLens.app").mkdir()
    result = runner.invoke(cli_app, ["install-app", "--dest", str(tmp_path), "--json"])
    assert result.exit_code == EXIT_RUNTIME_ERROR
    assert json.loads(result.stdout)["error"]["error_code"] == "APP_INSTALL_FAILED"

    monkeypatch.setattr(sys, "platform", "win32")
    result = runner.invoke(cli_app, ["install-app", "--json"])
    assert result.exit_code == EXIT_USAGE_ERROR
    assert json.loads(result.stdout)["error"]["error_code"] == "UNSUPPORTED_PLATFORM"


def test_linux_menu_entry(tmp_path: Path, trusted_python: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.setenv("DIFFLENS_HOME", str(tmp_path / "100% mine"))
    monkeypatch.delenv("HF_HOME", raising=False)
    result = app_install.install_app(python=tmp_path / "my venv" / "python")
    assert result["app_path"] == str(tmp_path / "share" / "applications" / "difflens.desktop")
    entry = dict(line.split("=", 1) for line in Path(result["app_path"]).read_text(encoding="utf-8").splitlines()[1:])
    python = tmp_path / "my venv" / "python"
    assert entry["Exec"] == f'"env" "DIFFLENS_HOME={tmp_path}/100%% mine" "{python}" "-m" "difflens.desktop"'
    assert Path(entry["Icon"]).read_bytes()[:4] == b"\x89PNG"
    assert app_install._desktop_entry_argument('a$b"c') == r'"a\\$b\\"c"'


def test_linux_menu_entry_uses_the_browser_without_a_window(monkeypatch: pytest.MonkeyPatch) -> None:
    served: list[tuple[Any, ...]] = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(desktop, "desktop_unavailable_reason", lambda: "no Qt")
    monkeypatch.setattr("difflens.cli.launch.start_server", lambda *args, **options: served.append((*args, options)))
    assert desktop.main(["run_1"]) == EXIT_OK
    assert served == [("127.0.0.1", 7842, {"initial_hash": "#run/run_1"})]
