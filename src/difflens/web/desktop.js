"use strict";

/*
 * Native window features. A thin wrapper over DesktopBridge in desktop.py, with the same argument order.
 *
 * Each call resolves to undefined when the page has no native window (a browser), so the caller can use its own
 * fallback. The pickers and `saveFile` resolve to null when the user cancels. A native error rejects the promise.
 */
FL.desktop = (() => {
  // pywebview adds `api` first and its methods later. Look a method up on each call, and never keep it.
  const method = (name) => {
    const api = window.pywebview?.api;
    return typeof api?.[name] === "function" ? api[name].bind(api) : null;
  };
  const call = async (name, ...args) => method(name)?.(...args);

  return {
    /** True when native calls work now. It is false for a short time after the page loads in the native window. */
    get available() { return method("is_desktop") !== null; },

    /** Run `fn` once, as soon as native calls work. In a browser it never runs. */
    onReady(fn) {
      if (this.available) fn();
      else window.addEventListener("pywebviewready", () => fn(), { once: true });
    },

    isDesktop: async () => (await call("is_desktop")) === true,
    /** `{ platform, desktop, version }` */
    getPlatform: () => call("get_platform"),
    /** Absolute path of a folder. */
    pickDirectory: (title = "Select Checkpoint Folder", startDir = null) => call("pick_directory", title, startDir),
    /** Absolute path of a file. `fileTypes` entries look like "JSON Lines (*.jsonl;*.json)". */
    pickFile: (title = "Select File", fileTypes = null, startDir = null) => call("pick_file", title, fileTypes, startDir),
    /** Ask where to save, then write the text. Resolves to the saved path. */
    saveFile: (defaultName, content, fileTypes = null) => call("save_file", defaultName, content, fileTypes),
    setTitle: (title) => call("set_title", title),
    setTheme: (theme) => call("set_theme", theme),
    /** What a double click on a title bar does. The bridge follows the macOS setting: zoom, minimize, or nothing. */
    zoomWindow: () => call("titlebar_double_click"),
    /** Open a web page in the default browser. Resolves to false if the URL is not allowed. */
    openExternal: (url) => call("open_external", url),
    /** Resolves to false if the path does not exist or the platform is not macOS. */
    revealInFinder: (path) => call("reveal_in_finder", path),
  };
})();
