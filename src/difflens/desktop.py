"""Native desktop window for DiffLens (pywebview) and the macOS `DiffLens.app` bundle."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import platform
import plistlib
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import webbrowser
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlencode, urlsplit

from difflens import EXIT_OK, EXIT_RUNTIME_ERROR, __version__
from difflens.api import WEB_DIR, create_app, unload_active_engine
from difflens.storage import _atomic_write_json, get_difflens_home, load_prefs

logger = logging.getLogger(__name__)

APP_NAME = "DiffLens"
BUNDLE_ID = "local.difflens.desktop"
LOOPBACK_HOST = "127.0.0.1"
DEFAULT_WIDTH, DEFAULT_HEIGHT = 1440, 960
# Small, because a window that cannot get as small as the tile of a tiling manager covers the window next to it.
MIN_WIDTH, MIN_HEIGHT = 400, 320
FALLBACK_BACKGROUND = "#0e0f11"
WINDOW_STATE_PATH = Path("~/.config/difflens/window.json")

# The page area that moves the window. Keep this a plain class selector so pywebview's
# global mousedown handler does a fast class lookup instead of running a complex `:not(:is(...))`
# query across the DOM on every click. `DRAG_REGION_DIRECT_TARGET_ONLY = True` ensures child
# controls inside a drag bar never start a window drag.
# pywebview puts this in a JavaScript string with single quotes, so it must not contain one.
DRAG_SELECTOR = ".pywebview-drag-region"


class DesktopUnavailableError(RuntimeError):
    """Raised when this machine or session cannot show a native window."""


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------


def desktop_unavailable_reason() -> str | None:
    """Return why a native window cannot open here, or None when it can."""
    if sys.platform.startswith("linux"):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return "no display was found (DISPLAY and WAYLAND_DISPLAY are not set)"
        if not any(importlib.util.find_spec(name) for name in ("gi", "PyQt6", "PySide6", "PyQt5", "PySide2")):
            return "pywebview needs GTK (PyGObject) or Qt on Linux"
    elif os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        # macOS and Windows would open the window on the screen of the remote machine.
        return "this is an SSH session"

    try:
        import webview  # noqa: F401
    except Exception as exc:
        return f"pywebview cannot be imported ({exc})"

    if sys.platform == "darwin" and not _has_macos_window_session():
        return "this process has no access to the macOS window server"
    return None


def _has_macos_window_session() -> bool:
    try:
        import Quartz

        return Quartz.CGSessionCopyCurrentDictionary() is not None
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Window size and position
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowBounds:
    """Window frame in points. `x` and `y` are measured from the top left of the primary screen."""

    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    x: int | None = None
    y: int | None = None


@dataclass(frozen=True)
class ScreenRect:
    x: int
    y: int
    width: int
    height: int


def load_window_bounds(path: Path | None = None) -> WindowBounds:
    """Read the saved bounds. A missing or damaged file gives the default bounds."""
    source = (path or WINDOW_STATE_PATH).expanduser()
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
        width, height = int(raw["width"]), int(raw["height"])
        x, y = raw.get("x"), raw.get("y")
        if x is None or y is None:
            return WindowBounds(width, height)
        return WindowBounds(width, height, int(x), int(y))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return WindowBounds()


def save_window_bounds(bounds: WindowBounds, path: Path | None = None) -> None:
    try:
        _atomic_write_json((path or WINDOW_STATE_PATH).expanduser(), asdict(bounds))
    except OSError as exc:
        logger.warning("Could not save the window position: %s", exc)


def clamp_window_bounds(bounds: WindowBounds, screens: list[ScreenRect]) -> WindowBounds:
    """Fit the bounds inside the screen they overlap most. Drop the position when they overlap none."""

    def overlap(s: ScreenRect) -> int:
        if bounds.x is None or bounds.y is None:
            return 0
        w = min(bounds.x + bounds.width, s.x + s.width) - max(bounds.x, s.x)
        h = min(bounds.y + bounds.height, s.y + s.height) - max(bounds.y, s.y)
        return max(0, w) * max(0, h)

    if not screens:
        return WindowBounds(max(bounds.width, MIN_WIDTH), max(bounds.height, MIN_HEIGHT))

    screen = max(screens, key=overlap)
    width = max(MIN_WIDTH, min(bounds.width, screen.width))
    height = max(MIN_HEIGHT, min(bounds.height, screen.height))
    if bounds.x is None or bounds.y is None or overlap(screen) == 0:
        return WindowBounds(width, height)
    x = max(screen.x, min(bounds.x, screen.x + screen.width - width))
    y = max(screen.y, min(bounds.y, screen.y + screen.height - height))
    return WindowBounds(width, height, x, y)


def _screen_rects(screens: list[Any]) -> list[ScreenRect]:
    """Convert pywebview screens. The first one is the primary screen."""
    if sys.platform != "darwin":
        return [ScreenRect(s.x, s.y, s.width, s.height) for s in screens]
    # Cocoa measures `y` upward from the bottom of the primary screen.
    return [ScreenRect(s.x, screens[0].height - (s.y + s.height), s.width, s.height) for s in screens]


def _macos_window_bounds(window: Any) -> WindowBounds | None:
    """Read the frame of the native window. Returns None in full screen. Call this on the main thread."""
    from AppKit import NSScreen, NSWindowStyleMaskFullScreen

    if window.native.styleMask() & NSWindowStyleMaskFullScreen:
        return None
    frame = window.native.frame()
    primary = NSScreen.screens()[0].frame()
    return WindowBounds(
        width=int(frame.size.width),
        height=int(frame.size.height),
        x=int(frame.origin.x),
        y=int(primary.size.height - frame.origin.y - frame.size.height),
    )


class _MacosBounds:
    """Saves the frame of the native window, but only at a size that the user or DiffLens chose.

    A tiling manager resizes the window from outside. Its tile would be an odd size on the next start, and the manager
    may not run then, so the last chosen size stays saved.
    """

    def __init__(self, window: Any) -> None:
        self._window = window
        self._size: tuple[int, int] | None = None

    def track(self) -> None:
        """Take the first size, and follow each resize by hand. Call this on the main thread, before the window shows."""
        from AppKit import NSWindowDidEndLiveResizeNotification
        from Foundation import NSNotificationCenter

        nswin = self._window.native
        # AppKit makes a window that is too tall for its screen shorter when it shows. That is our size, too.
        nswin.setFrame_display_(nswin.constrainFrameRect_toScreen_(nswin.frame(), nswin.screen()), False)
        self._keep_size()
        # Only a drag of the window edge sends this. A resize through the accessibility API does not.
        NSNotificationCenter.defaultCenter().addObserverForName_object_queue_usingBlock_(
            NSWindowDidEndLiveResizeNotification, nswin, None, lambda _: self._keep_size()
        )

    def _keep_size(self) -> None:
        current = _macos_window_bounds(self._window)
        if current is not None:
            self._size = (current.width, current.height)

    def save(self) -> None:
        """Call this on the main thread."""
        current = _macos_window_bounds(self._window)
        if current is None:
            return
        if (current.width, current.height) == self._size or self._window.native.isZoomed():
            save_window_bounds(current)


# ---------------------------------------------------------------------------
# JavaScript bridge: `window.pywebview.api`
# ---------------------------------------------------------------------------


def _is_web_url(url: Any) -> bool:
    # urlsplit() drops tabs and newlines, so look for them first.
    if not isinstance(url, str) or re.search(r"[\s\x00-\x1f\x7f]", url):
        return False
    try:
        parts = urlsplit(url)
        return parts.scheme in {"http", "https"} and bool(parts.hostname)
    except ValueError:
        return False


def _dialog_directory(start_dir: str | None) -> str:
    """Return the nearest existing folder for a dialog, or "" for the system default."""
    if not start_dir:
        return ""
    path = Path(start_dir).expanduser()
    if path.is_file():
        path = path.parent
    return str(path) if path.is_dir() else ""


class DesktopBridge:
    """Native functions for the page. pywebview exposes every public method as an async JS function."""

    def __init__(self) -> None:
        self._window: Any = None
        self._dialog_lock = threading.Lock()

    def _attach(self, window: Any) -> None:
        self._window = window

    def _file_dialog(self, dialog_type: Any, **options: Any) -> str | None:
        """Show one dialog at a time. Returns None when the user cancels or a dialog is already open."""
        if self._window is None or not self._dialog_lock.acquire(blocking=False):
            return None
        try:
            result = self._window.create_file_dialog(dialog_type, **options)
        finally:
            self._dialog_lock.release()
        # pywebview returns a string or a sequence, which depends on the platform and the dialog type.
        if not result:
            return None
        return str(result if isinstance(result, str) else result[0])

    def is_desktop(self) -> bool:
        return True

    def get_platform(self) -> dict[str, Any]:
        return {"platform": sys.platform, "desktop": True, "version": __version__}

    def pick_directory(self, title: str = "Select Checkpoint Folder", start_dir: str | None = None) -> str | None:
        """Ask for a folder. pywebview has no dialog title option, so `title` is not shown."""
        import webview

        return self._file_dialog(webview.FileDialog.FOLDER, directory=_dialog_directory(start_dir))

    def pick_file(
        self,
        title: str = "Select File",
        file_types: list[str] | None = None,
        start_dir: str | None = None,
    ) -> str | None:
        """Ask for a file. `file_types` entries look like `"JSON Lines (*.jsonl;*.json)"`. `title` is not shown."""
        import webview

        filters = tuple(file_types or ())
        # The macOS dialog rejects the empty extension list that pywebview builds for `*.*`.
        if sys.platform == "darwin" and any("*.*" in f for f in filters):
            filters = ()
        return self._file_dialog(
            webview.FileDialog.OPEN, directory=_dialog_directory(start_dir), file_types=filters
        )

    def save_file(self, default_name: str, content: str, file_types: list[str] | None = None) -> str | None:
        """Ask where to save, then write `content` as UTF-8. Returns the path, or None on cancel."""
        import webview

        name = Path(str(default_name).replace("\\", "/")).name or "untitled.txt"
        target = self._file_dialog(
            webview.FileDialog.SAVE,
            directory=_dialog_directory("~/Downloads"),
            save_filename=name,
            file_types=tuple(file_types or ()),
        )
        if target is None:
            return None
        with open(target, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        return target

    def set_title(self, title: str) -> None:
        if self._window is not None:
            self._window.set_title(str(title).strip() or APP_NAME)

    def set_theme(self, theme: str) -> None:
        """Update the native window appearance immediately on macOS."""
        if theme not in {"system", "light", "dark"}:
            return
        if sys.platform == "darwin":
            try:
                from PyObjCTools import AppHelper

                AppHelper.callAfter(_set_macos_dark_appearance, theme)
            except Exception:
                pass

    def titlebar_double_click(self) -> None:
        """Do what macOS does after a double click in a titlebar. The page calls this for its own titlebar."""
        if self._window is None or sys.platform != "darwin":
            return
        from PyObjCTools import AppHelper

        AppHelper.callAfter(_run_macos_titlebar_double_click, self._window)

    def open_external(self, url: str) -> bool:
        """Open an `http` or `https` URL in the default browser."""
        return _is_web_url(url) and bool(webbrowser.open(url))

    def reveal_in_finder(self, path: str) -> bool:
        """Select an existing absolute path in Finder. Returns False on other platforms."""
        if sys.platform != "darwin" or not isinstance(path, str):
            return False
        try:
            target = Path(path).expanduser()
            # An absolute path starts with "/", so `open` can never read it as an option.
            if not target.is_absolute() or not target.exists():
                return False
            result = subprocess.run(["/usr/bin/open", "-R", str(target)], capture_output=True, timeout=10, check=False)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            return False
        return result.returncode == 0


# ---------------------------------------------------------------------------
# In-process server and shutdown
# ---------------------------------------------------------------------------


class DesktopServer:
    """Runs the DiffLens API on a loopback port in a background thread."""

    def __init__(self, app: Any, port: int = 0) -> None:
        import uvicorn

        self.app = app
        # Bind here and give the open socket to uvicorn, so no other process can take the port in between.
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if os.name == "posix":
                self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._socket.bind((LOOPBACK_HOST, port))
        except OSError:
            self._socket.close()
            raise
        self.port: int = self._socket.getsockname()[1]
        self._server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2))
        self._thread = threading.Thread(
            target=self._server.run, kwargs={"sockets": [self._socket]}, name="difflens-server", daemon=True
        )

    @property
    def base_url(self) -> str:
        return f"http://{LOOPBACK_HOST}:{self.port}"

    @property
    def is_running(self) -> bool:
        return self._thread.is_alive()

    def window_url(self, run_id: str | None = None) -> str:
        params = {"token": self.app.state.auth_token, "desktop": 1}
        if sys.platform == "darwin":
            params["inset"] = 1  # The page leaves room for the window buttons, which are on top of it.
        query = urlencode(params)
        return f"{self.base_url}/?{query}" + (f"#run/{quote(run_id, safe='')}" if run_id else "")

    def start(self, timeout_sec: float = 15.0) -> None:
        """Start the server and wait until it answers `/api/health`."""
        self._thread.start()
        # A proxy from the environment must never receive loopback requests.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + timeout_sec
        while self._thread.is_alive() and time.monotonic() < deadline:
            try:
                with opener.open(f"{self.base_url}/api/health", timeout=1) as res:
                    if res.status == 200:
                        return
            except OSError:
                time.sleep(0.05)
        self.stop()
        raise RuntimeError(f"The DiffLens server did not start on {self.base_url}")

    def stop(self, timeout_sec: float = 5.0) -> bool:
        """Stop the server. Returns False if its thread is still alive after the timeout."""
        self.app.state.is_closing = True  # ends the open event streams, which uvicorn would wait for
        if self._thread.is_alive():
            self._server.should_exit = True
            self._thread.join(timeout_sec)
            if self._thread.is_alive():
                self._server.force_exit = True
                self._thread.join(1.0)
        self._socket.close()
        return not self._thread.is_alive()


def _running_jobs() -> dict[str, subprocess.Popen[Any]]:
    """Diff jobs that this process started and that still run. Jobs from other processes are not included."""
    from difflens.jobs import _SPAWNED_PROCS

    return {run_id: proc for run_id, proc in list(_SPAWNED_PROCS.items()) if proc.poll() is None}


def _cancel_running_jobs(store: Any) -> None:
    from difflens.jobs import cancel_job

    for run_id, proc in _running_jobs().items():
        try:
            cancel_job(run_id, store=store)
        except Exception:
            logger.exception("Could not cancel run %s", run_id)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class _Shutdown:
    """Stops the server, its diff jobs, and the live engine. Safe to call more than once."""

    def __init__(self, server: DesktopServer) -> None:
        self._server = server
        self._lock = threading.Lock()
        self._clean: bool | None = None

    def __call__(self) -> bool:
        """Returns False when a request still runs, so the caller must end the process to free its memory."""
        with self._lock:
            if self._clean is None:
                # Stop the server first, so no new request can load an engine or start a job.
                stopped = self._server.stop()
                _cancel_running_jobs(self._server.app.state.store)
                try:
                    unloaded = unload_active_engine(self._server.app)
                except Exception:
                    logger.exception("Could not unload the live engine")
                    unloaded = False
                self._clean = stopped and unloaded
            return self._clean


def finish_process(*, clean: bool, code: int = EXIT_OK, grace_sec: float = 1.0) -> None:
    """End the process if anything could keep it alive after the window closed.

    A bridge call that was active when the window closed waits forever for the page, in a non-daemon thread.
    """
    deadline = time.monotonic() + grace_sec
    lingering = [t for t in threading.enumerate() if not t.daemon and t is not threading.current_thread()]
    for thread in lingering:
        thread.join(max(0.0, deadline - time.monotonic()))
    if clean and not any(t.is_alive() for t in lingering):
        return
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


# ---------------------------------------------------------------------------
# macOS integration
# ---------------------------------------------------------------------------


def _set_macos_app_name() -> None:
    """Name the app menu "DiffLens" instead of "Python". Must run before pywebview loads Cocoa."""
    from Foundation import NSBundle, NSProcessInfo

    info = NSBundle.mainBundle().infoDictionary()
    if info is not None:
        info["CFBundleName"] = APP_NAME
        info["CFBundleShortVersionString"] = __version__
    NSProcessInfo.processInfo().setProcessName_(APP_NAME)


def _macos_system_is_dark() -> bool:
    """Return True when macOS is currently using Dark appearance (defaulting to True on failure)."""
    if sys.platform != "darwin":
        return True
    try:
        from Foundation import NSUserDefaults

        style = NSUserDefaults.standardUserDefaults().stringForKey_("AppleInterfaceStyle")
        return str(style or "").lower() == "dark"
    except Exception:
        return True


def _set_macos_dark_appearance(theme: str = "system") -> None:
    """Apply saved theme appearance on macOS; leave 'system' untouched so it follows macOS."""
    from AppKit import NSAppearance, NSApplication, NSAppearanceNameAqua, NSAppearanceNameDarkAqua

    app = NSApplication.sharedApplication()
    if theme == "dark":
        app.setAppearance_(NSAppearance.appearanceNamed_(NSAppearanceNameDarkAqua))
    elif theme == "light":
        app.setAppearance_(NSAppearance.appearanceNamed_(NSAppearanceNameAqua))
    else:
        app.setAppearance_(None)


def _configure_macos_inset_titlebar(window: Any) -> None:
    """Extend the page under a transparent titlebar, and keep the native window buttons. Runs on the main thread."""
    from AppKit import (
        NSColor,
        NSToolbar,
        NSWindowDidExitFullScreenNotification,
        NSWindowStyleMaskFullSizeContentView,
        NSWindowTitleHidden,
        NSWindowToolbarStyleUnifiedCompact,
        NSWindowWillEnterFullScreenNotification,
    )
    from Foundation import NSNotificationCenter

    nswin = window.native
    frame = nswin.frame()
    nswin.setStyleMask_(nswin.styleMask() | NSWindowStyleMaskFullSizeContentView)
    # An empty compact toolbar makes the titlebar 38px high, so the window buttons are centered in the top bar.
    toolbar = NSToolbar.alloc().initWithIdentifier_("main")
    nswin.setToolbarStyle_(NSWindowToolbarStyleUnifiedCompact)
    nswin.setToolbar_(toolbar)
    # The new style keeps the content size, which makes the window shorter by the height of the titlebar.
    nswin.setFrame_display_(frame, True)
    nswin.setTitlebarAppearsTransparent_(True)
    nswin.setTitleVisibility_(NSWindowTitleHidden)
    # pywebview paints this view, the titlebar, in the system window color. That would cover the top of the page.
    nswin.contentView().superview().subviews().lastObject().setBackgroundColor_(NSColor.clearColor())

    def set_titlebar(is_inset: bool) -> None:
        nswin.setToolbar_(toolbar if is_inset else None)
        script = f"document.documentElement.dataset.inset = '{int(is_inset)}'"
        # Not `evaluate_js` of pywebview, which waits for the main thread.
        nswin.contentView().evaluateJavaScript_completionHandler_(script, None)

    # In full screen, macOS moves the toolbar to a window of its own, which covers the top bar and takes its clicks. The
    # window buttons are gone, too, so the page needs no room for them.
    center = NSNotificationCenter.defaultCenter()
    center.addObserverForName_object_queue_usingBlock_(
        NSWindowWillEnterFullScreenNotification, nswin, None, lambda _: set_titlebar(False)
    )
    # AppKit drops a toolbar that is set before the exit ends.
    center.addObserverForName_object_queue_usingBlock_(
        NSWindowDidExitFullScreenNotification, nswin, None, lambda _: set_titlebar(True)
    )


def _let_tab_reach_all_controls(window: Any) -> None:
    """Without this, the Tab key in WebKit stops only at text fields, and skips links and buttons. Runs on the main thread."""
    window.native.contentView().configuration().preferences().setTabFocusesLinks_(True)


def _run_macos_titlebar_double_click(window: Any) -> None:
    """Zoom or minimize the window, as set in System Settings. Runs on the main thread."""
    from Foundation import NSUserDefaults

    action = NSUserDefaults.standardUserDefaults().stringForKey_("AppleActionOnDoubleClick")
    if action == "Minimize":
        window.native.performMiniaturize_(None)
    elif action != "None":
        window.native.performZoom_(None)


def _extend_macos_menu(edit_title: str) -> None:
    """Add Undo and Redo to the Edit menu of pywebview, and add a Window menu. Runs on the main thread."""
    from AppKit import NSApplication, NSMenu, NSMenuItem

    app = NSApplication.sharedApplication()
    main_menu = app.mainMenu()
    submenus = [item.submenu() for item in main_menu.itemArray() if item.submenu() is not None]
    edit_menu = next((menu for menu in submenus if menu.title() == edit_title), None)
    if edit_menu is not None:
        # An uppercase key equivalent means Shift+Command.
        edit_menu.insertItemWithTitle_action_keyEquivalent_atIndex_("Undo", "undo:", "z", 0)
        edit_menu.insertItemWithTitle_action_keyEquivalent_atIndex_("Redo", "redo:", "Z", 1)
        edit_menu.insertItem_atIndex_(NSMenuItem.separatorItem(), 2)

    window_menu = NSMenu.alloc().initWithTitle_("Window")
    window_menu.addItemWithTitle_action_keyEquivalent_("Minimize", "performMiniaturize:", "m")
    window_menu.addItemWithTitle_action_keyEquivalent_("Zoom", "performZoom:", "")
    window_menu.addItemWithTitle_action_keyEquivalent_("Close Window", "performClose:", "w")
    window_item = NSMenuItem.alloc().init()
    window_item.setSubmenu_(window_menu)
    main_menu.addItem_(window_item)
    app.setWindowsMenu_(window_menu)


def _activate_macos_window(window: Any) -> None:
    """Bring the app and window into active key focus on macOS (including macOS 14+ when launched from CLI)."""
    from AppKit import (
        NSApplication,
        NSApplicationActivateAllWindows,
        NSApplicationActivateIgnoringOtherApps,
        NSApplicationActivationPolicyRegular,
        NSRunningApplication,
    )

    app = NSApplication.sharedApplication()
    try:
        app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    except Exception:
        pass
    try:
        NSRunningApplication.currentApplication().activateWithOptions_(
            NSApplicationActivateAllWindows | NSApplicationActivateIgnoringOtherApps
        )
    except Exception:
        pass
    if hasattr(app, "activate"):
        try:
            app.activate()
        except Exception:
            pass
    try:
        app.activateIgnoringOtherApps_(True)
    except Exception:
        pass
    nswin = getattr(window, "native", None)
    if nswin is not None:
        nswin.makeKeyAndOrderFront_(None)
        content = nswin.contentView()
        if content is not None:
            nswin.makeFirstResponder_(content)


class _LaunchFocus:
    """Gives the window the focus at launch, and never again.

    macOS can ignore the first calls, so `take` is called at each step of the launch. After the app was active once, a
    call does nothing: the user, or a tiling manager, can have moved the focus to another app by then.
    """

    def __init__(self, window: Any) -> None:
        self._window = window
        self._was_active = False

    def observe(self) -> list[Any]:
        """Keep the returned observers alive."""
        from AppKit import NSApplicationDidBecomeActiveNotification, NSApplicationDidFinishLaunchingNotification
        from Foundation import NSNotificationCenter

        center = NSNotificationCenter.defaultCenter()
        return [
            center.addObserverForName_object_queue_usingBlock_(name, None, None, block)
            for name, block in (
                (NSApplicationDidBecomeActiveNotification, lambda _: self._note_active()),
                (NSApplicationDidFinishLaunchingNotification, lambda _: self.take()),
            )
        ]

    def _note_active(self) -> None:
        self._was_active = True

    def take(self) -> None:
        """Call this on the main thread."""
        if not self._was_active:
            _activate_macos_window(self._window)


def _observe_macos_quit(shutdown: Callable[[], bool]) -> Any:
    """Shut down on Command+Q, Quit in the Dock, logout, and Ctrl+C.

    These end the process inside Cocoa, so `webview.start()` never returns. Keep the returned observer alive.
    """
    from AppKit import NSApplicationWillTerminateNotification
    from Foundation import NSNotificationCenter

    def on_quit(_notification: Any) -> None:
        clean = shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        if not clean:
            os._exit(EXIT_OK)

    return NSNotificationCenter.defaultCenter().addObserverForName_object_queue_usingBlock_(
        NSApplicationWillTerminateNotification, None, None, on_quit
    )


# ---------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------


def theme_background(theme: str | None = None, *, home: str | Path | None = None) -> str:
    """Read the page background from tokens.css (or base.css), matching the active theme."""
    active_theme = theme if theme in {"system", "light", "dark"} else load_prefs(home).get("theme", "system")
    want_dark = True if active_theme == "dark" else (False if active_theme == "light" else _macos_system_is_dark())

    tokens_path = WEB_DIR / "tokens.css"
    if tokens_path.is_file():
        try:
            css = tokens_path.read_text(encoding="utf-8")
            m_ld = re.search(
                r"--bg-window:\s*light-dark\(\s*(#[0-9a-fA-F]{3,6})\s*,\s*(#[0-9a-fA-F]{3,6})\s*\)\s*;",
                css,
            )
            if m_ld:
                return m_ld.group(2) if want_dark else m_ld.group(1)
            m_plain = re.search(r"--bg-window:\s*(#[0-9a-fA-F]{3,6})\s*;", css)
            if m_plain:
                return m_plain.group(1)
        except OSError:
            pass

    try:
        css = (WEB_DIR / "base.css").read_text(encoding="utf-8")
    except OSError:
        return FALLBACK_BACKGROUND
    match = re.search(r"--bg:\s*(#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3})\s*;", css)
    return match.group(1) if match else FALLBACK_BACKGROUND


def _icon_file() -> str | None:
    """Return the path of the cached app icon, and draw it on first use."""
    path = get_difflens_home() / f"app-icon-{__version__}.png"
    try:
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(render_icon_png(512))
            os.replace(tmp, path)
        return str(path)
    except OSError as exc:
        logger.warning("Could not write the app icon: %s", exc)
        return None


def _guard_closing(window: Any, save_bounds: Callable[[], None]) -> Callable[[], bool]:
    """Build the `closing` handler: save the bounds, and ask first when a diff job would be cancelled."""
    asking = threading.Lock()
    confirmed = threading.Event()

    def ask() -> None:
        with asking:
            count = len(_running_jobs())
            runs = "A comparison is" if count == 1 else f"{count} comparisons are"
            stop = "it" if count == 1 else "them"
            # macOS shows only the message, so it must say everything.
            if count == 0 or window.create_confirmation_dialog(
                "Quit DiffLens?", f"{runs} still running. Quit DiffLens and stop {stop}?"
            ):
                confirmed.set()
                window.destroy()

    def on_closing() -> bool:
        save_bounds()
        if confirmed.is_set() or not _running_jobs():
            return True
        # This handler runs on the GUI thread, where a pywebview dialog would deadlock.
        if not asking.locked():
            threading.Thread(target=ask, name="difflens-confirm-quit", daemon=True).start()
        return False

    return on_closing


def run_desktop(run_id: str | None = None, *, port: int = 0, store: Any | None = None) -> bool:
    """Open the DiffLens window and block until it closes. Must run on the main thread.

    Returns False when a request was still running at shutdown. Pass the result to `finish_process`.
    """
    is_macos = sys.platform == "darwin"
    try:
        if is_macos:
            _set_macos_app_name()
        import webview

        screens = list(webview.screens)  # Loads the GUI toolkit.
    except Exception as exc:
        raise DesktopUnavailableError(f"the GUI toolkit did not load ({exc})") from exc

    bounds = clamp_window_bounds(load_window_bounds(), _screen_rects(screens))
    store_home = getattr(store, "home", None) if store is not None else None
    saved_theme = load_prefs(store_home).get("theme", "system")
    server = DesktopServer(create_app(store=store), port)
    shutdown = _Shutdown(server)
    try:
        server.start()
        bridge = DesktopBridge()
        webview.settings["ALLOW_DOWNLOADS"] = True
        # Other platforms keep their own titlebar, so there the page must not move the window.
        webview.settings["DRAG_REGION_SELECTOR"] = DRAG_SELECTOR if is_macos else ":not(*)"
        webview.settings["DRAG_REGION_DIRECT_TARGET_ONLY"] = True
        window = webview.create_window(
            APP_NAME,
            server.window_url(run_id),
            js_api=bridge,
            width=bounds.width,
            height=bounds.height,
            x=bounds.x,
            y=bounds.y,
            # Cocoa reads positions relative to this screen. The bounds and page drags are relative to the primary one.
            screen=screens[0] if is_macos else None,
            min_size=(MIN_WIDTH, MIN_HEIGHT),
            resizable=True,
            background_color=theme_background(saved_theme, home=store_home),
            text_select=True,
            # Only the question before quitting has these buttons. "Cancel" could also mean the comparison.
            localization={"global.ok": "Quit", "global.cancel": "Keep Running"},
        )
        bridge._attach(window)

        if is_macos:
            from PyObjCTools import AppHelper

            macos_bounds = _MacosBounds(window)
            save_bounds = macos_bounds.save
            focus = _LaunchFocus(window)
            quit_observer = _observe_macos_quit(shutdown)  # noqa: F841 - keeps the observer alive
            launch_observers = focus.observe()  # noqa: F841 - keeps the observers alive
            window.events.before_show += lambda: _set_macos_dark_appearance(saved_theme)
            window.events.before_show += lambda: _configure_macos_inset_titlebar(window)
            window.events.before_show += macos_bounds.track
            window.events.shown += lambda: AppHelper.callAfter(focus.take)
            window.events.shown += lambda: AppHelper.callAfter(
                _extend_macos_menu, window.localization["cocoa.menu.edit"]
            )
            window.events.loaded += lambda: AppHelper.callAfter(focus.take)
            window.events.loaded += lambda: AppHelper.callAfter(_let_tab_reach_all_controls, window)  # the page is in the window now
        else:
            frame = asdict(bounds)
            window.events.resized += lambda width, height: frame.update(width=int(width), height=int(height))
            window.events.moved += lambda x, y: frame.update(x=int(x), y=int(y))

            def save_bounds() -> None:
                save_window_bounds(WindowBounds(**frame))

        window.events.closing += _guard_closing(window, save_bounds)
        webview.start(icon=_icon_file())
    finally:
        clean = shutdown()
    return clean


# ---------------------------------------------------------------------------
# App icon
# ---------------------------------------------------------------------------


def _encode_png(rgba: Any) -> bytes:
    height, width, _ = rgba.shape

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\x00" + rgba[y].tobytes() for y in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")


def render_icon_png(size: int) -> bytes:
    """Draw the icon: circle A and circle B overlap, and the lens between them is the diff."""
    import numpy as np

    axis = (np.arange(size) + 0.5) / size * 2 - 1
    x, y = np.meshgrid(axis, axis)
    pixel = 2 / size
    canvas = np.zeros((size, size, 4))

    def paint(distance: Any, color: Any) -> None:
        """Blend a shape. `distance` is negative inside it, and the edge is one pixel wide."""
        alpha = np.clip(0.5 - distance / pixel, 0, 1)[..., None]
        canvas[..., :3] = canvas[..., :3] * (1 - alpha) + np.asarray(color) / 255 * alpha
        canvas[..., 3:] = canvas[..., 3:] * (1 - alpha) + alpha

    # macOS icon grid: an 824 px rounded square on a 1024 px canvas.
    half, corner = 824 / 1024, 0.36
    qx, qy = np.abs(x) - half + corner, np.abs(y) - half + corner
    tile = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - corner
    shade = np.clip((y + half) / (2 * half), 0, 1)[..., None]
    paint(tile, np.array([44, 50, 60]) * (1 - shade) + np.array([14, 16, 19]) * shade)

    offset, radius, stroke = 0.2, 0.36, 0.034
    circle_a = np.hypot(x + offset, y) - radius
    circle_b = np.hypot(x - offset, y) - radius
    paint(np.maximum(circle_a, circle_b), [217, 119, 58])
    paint(np.abs(circle_a) - stroke, [176, 184, 196])
    paint(np.abs(circle_b) - stroke, [79, 143, 232])

    # The canvas started transparent black, so undo that blend on the edge of the tile.
    alpha = canvas[..., 3:]
    canvas[..., :3] = np.where(alpha > 0, canvas[..., :3] / np.maximum(alpha, 1e-6), 0)
    return _encode_png((np.clip(canvas, 0, 1) * 255 + 0.5).astype(np.uint8))


# ICNS entry types that hold PNG data, with their pixel sizes. The `@2x` types share a size with a 1x type.
_ICNS_TYPES = {
    b"ic11": 32,
    b"ic12": 64,
    b"ic07": 128,
    b"ic13": 256,
    b"ic08": 256,
    b"ic14": 512,
    b"ic09": 512,
    b"ic10": 1024,
}


def render_icon_icns() -> bytes:
    images = {size: render_icon_png(size) for size in set(_ICNS_TYPES.values())}
    entries = b"".join(kind + struct.pack(">I", len(images[size]) + 8) + images[size] for kind, size in _ICNS_TYPES.items())
    return b"icns" + struct.pack(">I", len(entries) + 8) + entries


# ---------------------------------------------------------------------------
# macOS app bundle
# ---------------------------------------------------------------------------

_LAUNCHER_TEMPLATE = """\
#!/bin/bash
# Generated by `difflens install-app`. Run that command again to update this file.
PYTHON={python}
LOG_DIR="$HOME/Library/Logs/DiffLens"

unset PYTHONHOME PYTHONPATH PYTHONSTARTUP
export PATH={path}
export LANG="${{LANG:-en_US.UTF-8}}"
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1
export DIFFLENS_APP_LOG="$LOG_DIR/desktop.log"
{exports}
cd "$HOME" || exit 1
mkdir -p "$LOG_DIR"

if [ ! -x "$PYTHON" ]; then
  echo "Python was not found at $PYTHON" > "$DIFFLENS_APP_LOG"
  /usr/bin/osascript -e 'display alert "DiffLens could not start" message "Its Python environment was moved or deleted. Run difflens install-app again." as critical'
  exit 1
fi

exec "$PYTHON" -m difflens.desktop "$@" > "$DIFFLENS_APP_LOG" 2>&1
"""


def _launcher_script(python: Path) -> str:
    # Finder starts apps with a minimal PATH and without the variables from the shell profile.
    path = [str(python.parent), "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    exports = [
        f"export {name}={shlex.quote(str(Path(os.environ[name]).expanduser().absolute()))}"
        for name in ("DIFFLENS_HOME", "HF_HOME")
        if os.environ.get(name)
    ]
    return _LAUNCHER_TEMPLATE.format(
        python=shlex.quote(str(python)), path=shlex.quote(":".join(path)), exports="\n".join(exports)
    )


def _info_plist() -> dict[str, Any]:
    return {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleDisplayName": APP_NAME,
        "CFBundleExecutable": APP_NAME,
        "CFBundleIconFile": APP_NAME,
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": APP_NAME,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": __version__,
        "CFBundleVersion": __version__,
        "LSApplicationCategoryType": "public.app-category.developer-tools",
        # macOS cannot read an architecture from a script, and would start it with Rosetta.
        "LSArchitecturePriority": [platform.machine()],
        "LSMinimumSystemVersion": "11.0",
        "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        "NSHighResolutionCapable": True,
    }


def _check_bundle_python(python: Path) -> None:
    """Check that `python` can start DiffLens with the clean environment that the launcher uses."""
    try:
        result = subprocess.run(
            [str(python), "-I", "-c", "import difflens.desktop, webview"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Could not run {python}: {exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr.strip().splitlines() or ["unknown error"])[-1]
        raise RuntimeError(f"{python} cannot start the DiffLens desktop app: {detail}")


def _is_difflens_bundle(path: Path) -> bool:
    try:
        with (path / "Contents" / "Info.plist").open("rb") as f:
            return plistlib.load(f).get("CFBundleIdentifier") == BUNDLE_ID
    except (OSError, ValueError, plistlib.InvalidFileException):
        return False


def install_app(dest_dir: Path | None = None, *, python: Path | None = None) -> dict[str, str]:
    """Create `DiffLens.app` in `dest_dir` (default `~/Applications`), or replace an earlier one."""
    # Keep the symlink of the virtualenv: the resolved interpreter does not see its packages.
    python_path = Path(os.path.abspath(python or sys.executable))
    _check_bundle_python(python_path)

    dest = (dest_dir or Path("~/Applications")).expanduser().absolute()
    dest.mkdir(parents=True, exist_ok=True)
    bundle = dest / f"{APP_NAME}.app"
    if os.path.lexists(bundle) and not _is_difflens_bundle(bundle):
        raise FileExistsError(f"{bundle} exists and was not created by DiffLens. Move it, or choose another --dest.")

    # Build beside the target and then rename, so a failure never leaves a partial app.
    staging = Path(tempfile.mkdtemp(prefix=".difflens-app-", dir=dest))
    try:
        contents = staging / "new.app" / "Contents"
        (contents / "MacOS").mkdir(parents=True)
        (contents / "Resources").mkdir()
        with (contents / "Info.plist").open("wb") as f:
            plistlib.dump(_info_plist(), f)
        (contents / "Resources" / f"{APP_NAME}.icns").write_bytes(render_icon_icns())
        launcher = contents / "MacOS" / APP_NAME
        launcher.write_text(_launcher_script(python_path), encoding="utf-8")
        launcher.chmod(0o755)

        previous = staging / "previous.app"
        if bundle.exists():
            bundle.rename(previous)
        try:
            (staging / "new.app").rename(bundle)
        except OSError:
            if previous.exists():
                previous.rename(bundle)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    return {
        "app_path": str(bundle),
        "executable": str(bundle / "Contents" / "MacOS" / APP_NAME),
        "icon_path": str(bundle / "Contents" / "Resources" / f"{APP_NAME}.icns"),
        "python": str(python_path),
        "log_path": str(Path("~/Library/Logs/DiffLens/desktop.log").expanduser()),
        "bundle_id": BUNDLE_ID,
        "version": __version__,
    }


# ---------------------------------------------------------------------------
# `python -m difflens.desktop` (used by DiffLens.app)
# ---------------------------------------------------------------------------


def _show_start_error(message: str) -> None:
    """DiffLens.app has no terminal, so show the error in a native alert."""
    log_path = os.environ.get("DIFFLENS_APP_LOG")
    if not log_path or sys.platform != "darwin":
        return
    script = 'on run argv\ndisplay alert "DiffLens could not start" message (item 1 of argv) as critical\nend run'
    subprocess.run(["/usr/bin/osascript", "-e", script, f"{message}\n\nLog: {log_path}"], check=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m difflens.desktop", description="Open the DiffLens desktop window.")
    parser.add_argument("run_id", nargs="?", help="Run ID to open.")
    parser.add_argument("--port", type=int, default=0, help="Loopback port (default: any free port).")
    args = parser.parse_args(argv)
    try:
        reason = desktop_unavailable_reason()
        if reason is not None:
            raise DesktopUnavailableError(reason)
        clean = run_desktop(args.run_id, port=args.port)
    except Exception as exc:
        traceback.print_exc()
        _show_start_error(str(exc))
        return EXIT_RUNTIME_ERROR
    finish_process(clean=clean)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
