"use strict";

/* Live app: session, sidebar, top bar, routes, SSE updates, and the command palette. */
(() => {
  const { h, icon, fill, timeAgo, kbd, shortcut, glide, prefs } = FL;
  const byId = (id) => document.getElementById(id);
  const appEl = document.querySelector(".app");
  const workspace = document.querySelector(".workspace");
  const sidebar = document.querySelector(".sidebar");
  const LIVE = new Set(["queued", "running"]);
  const FILTER_FROM = 12; // the run list gets a filter above this many runs

  // ---------------------------------------------------------------- session

  // The server sets an HttpOnly cookie for `/?token=`. Keep the token out of the address bar after that,
  // and hold it in memory in case the browser blocks the cookie. core.js already used `inset`.
  const query = new URLSearchParams(location.search);
  let token = query.get("token") || "";
  if (query.has("token") || query.has("inset")) {
    query.delete("token");
    query.delete("inset");
    history.replaceState(null, "", `${location.pathname}${query.size ? `?${query}` : ""}${location.hash}`);
  }

  function errorText(payload, status) {
    const detail = payload?.detail ?? payload;
    if (Array.isArray(detail)) return detail.map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("; ");
    const text = detail?.message ?? detail; // engine errors are objects
    return typeof text === "string" && text ? text : `The server answered with HTTP ${status}`;
  }

  const sizes = new WeakMap(); // an answer of the server to its size in bytes

  /** Resolves to the answer of the server. An error of the server has its HTTP code in `status`. */
  async function api(path, { method = "GET", body, signal } = {}) {
    const headers = {};
    if (token) headers["X-DiffLens-Token"] = token;
    if (body) headers["Content-Type"] = "application/json";
    let res;
    try {
      res = await fetch(path, { method, headers, signal, credentials: "same-origin", body: body && JSON.stringify(body) });
    } catch (err) {
      if (err.name === "AbortError") throw err;
      setSession("offline");
      throw new Error("Cannot reach the DiffLens server. Check that it is still running.");
    }
    const isJson = (res.headers.get("content-type") || "").includes("application/json");
    const payload = isJson ? await res.json() : await res.text();
    if (res.status === 401) {
      setSession("locked");
      throw Object.assign(new Error("This page needs a session token."), { status: res.status });
    }
    setSession("ok");
    if (!res.ok) throw Object.assign(new Error(errorText(payload, res.status)), { status: res.status });
    if (isJson && payload) sizes.set(payload, Number(res.headers.get("content-length")) || 0);
    return payload;
  }
  prefs.connect(api);

  let session = null; // "ok", "locked" or "offline"
  function setSession(next) {
    if (session === next) return;
    session = next;
    renderHost();
    renderSessionBar();
    clearTimeout(retryTimer);
    if (next === "offline") retrySoon(2000);
    const panel = byId("host-panel");
    if (panel.matches(":popover-open")) renderHostPanel();
    else if (next === "locked") panel.showPopover();
  }

  function renderSessionBar() {
    const [text, action, run] = {
      offline: ["The DiffLens server is offline. This page connects again when it is back.", "Try again", reconnect],
      locked: ["This page needs a session token.", "Enter token", () => byId("host-panel").showPopover()],
    }[session] || [];
    byId("session-bar").hidden = !text;
    fill(byId("session-bar"), text && [icon("alert"), h("span", null, text), h("button", { type: "button", class: "btn", onclick: run }, action)]);
  }

  let retryTimer = null;
  /** Ask again until the server answers. A hidden page waits, and asks when it shows again. */
  function retrySoon(delay) {
    clearTimeout(retryTimer);
    retryTimer = setTimeout(async () => {
      if (document.hidden) return;
      const isBack = await fetch("/api/health").then((res) => res.ok, () => false);
      if (session !== "offline") return;
      if (isBack) reconnect();
      else retrySoon(Math.min(delay * 2, 10_000));
    }, delay);
  }

  function reconnect() {
    runsLoaded = false; // the list can be old by now
    return start();
  }

  // ---------------------------------------------------------------- toasts

  const toasts = new Map(); // "error" or "message" to the toast on the page, `{ el, timer }`

  /**
   * Show a small card over the page. A newer one of the same kind takes the place of the older one. `detail` is for the tooltip.
   * An error, and a message with `isOfPage`, goes when the user opens another page.
   */
  function notify(text, kind, { detail, isOfPage = kind === "bad" } = {}) {
    const look = { bad: ["alert", "is-bad"], good: ["check", "is-good"] }[kind] || ["info", "muted"];
    const slot = kind === "bad" ? "error" : "message";
    const isNew = !toasts.has(slot);
    if (isNew) {
      // Someone who moves the pointer on it reads it. A toast that only came up under the pointer still leaves in time.
      const el = h("div", { class: `toast is-${slot}`, onpointermove: (ev) => { if (ev.movementX || ev.movementY) toasts.get(slot).isRead = true; }, onpointerleave: () => { toasts.get(slot).isRead = false; } });
      toasts.set(slot, { el, timer: null, isRead: false });
    }
    const toast = toasts.get(slot);
    toast.page = isOfPage ? pageOf() : null;
    fill(toast.el, icon(...look), h("span", { title: detail }, text));
    if (isNew) byId("toasts").append(toast.el);
    else if (toast.el.classList.contains("is-leaving")) FL.comeBack(toast.el);
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => dismiss(slot), kind === "bad" ? 9000 : 4000);
  }

  /** `#new` or `#run/<id>`, without the prompt. */
  const pageOf = () => location.hash.split("/").slice(0, 2).join("/");

  function dismissOfPage() {
    for (const [slot, toast] of toasts) if (toast.page !== null && toast.page !== pageOf()) { toast.isRead = false; dismiss(slot); }
  }

  async function dismiss(slot) {
    const toast = toasts.get(slot);
    clearTimeout(toast.timer);
    if (toast.isRead) { toast.timer = setTimeout(() => dismiss(slot), 1000); return; }
    if (!await FL.leave(toast.el)) return; // a newer text took it over
    toasts.delete(slot);
    toast.el.remove();
  }

  const notifyOfPage = (text, kind) => notify(text, kind, { isOfPage: true });
  const notifyError = (err) => { if (session === "ok") notify(err.message, "bad", { detail: err.detail }); }; // the sidebar shows a lost session

  // ---------------------------------------------------------------- sidebar: machine

  let machine = { name: "This computer", gpus: [] };
  let version = "";

  async function loadHosts() {
    const { hosts, local_gpus: gpus } = await api("/api/hosts");
    machine = { name: gpus.some((g) => g.backend === "mps") ? "This Mac" : "This computer", gpus };
    renderHost();
    launcher.setHosts(hosts, machine.name);
  }

  function renderHost() {
    const button = byId("host");
    const [gpu] = machine.gpus;
    const isOff = session === "locked" || session === "offline";
    const text = { locked: "Token needed", offline: "Server is offline" }[session] || machine.name;
    // Apple Silicon shares its memory with every other app, so a free amount says little there. The card has the numbers.
    const hasOwnMemory = gpu?.backend !== "mps" && gpu?.total_vram_gb > 0;
    const meta = !gpu ? "" : hasOwnMemory ? `${Math.round(gpu.free_vram_gb)} GB free` : gpu.backend.toUpperCase();
    button.classList.toggle("is-off", isOff);
    button.title = [text, !isOff && gpu?.name, !isOff && hasOwnMemory && meta].filter(Boolean).join(", ");
    fill(button, h("i", { class: "host-dot" }), h("span", { class: "truncate" }, text), !isOff && meta && h("span", { class: "host-meta" }, `· ${meta}`));
  }

  let report = null; // the package versions, from the last time the panel was open

  function renderHostPanel() {
    const panel = byId("host-panel");
    if (session === "locked") { fill(panel, tokenForm()); panel.querySelector("input").focus(); return; }
    if (session === "offline") {
      fill(panel, h("h3", null, "Server is offline"), h("p", null, "Start DiffLens again, and then try again here."),
        h("div", { class: "host-actions" }, h("button", { type: "button", class: "btn", onclick: () => { panel.hidePopover(); reconnect(); } }, "Try again")));
      return;
    }
    // Each row has its place from the start, so the panel does not grow when the report comes in.
    const packages = ["torch", "transformers", "peft"].map((name) => [h("dt", null, name), h("dd", null, report ? report.packages?.[name] || "not installed" : "…")]);
    const unloadButton = h("button", { type: "button", class: "btn", onclick: () => unload(unloadButton) }, "Unload models");
    fill(panel, h("h3", null, machine.name),
      h("dl", { class: "host-facts" },
        machine.gpus.length ? machine.gpus.map((g) => [h("dt", { class: "truncate", title: g.name }, g.name), h("dd", null, `${FL.num(g.free_vram_gb, 1)} of ${FL.num(g.total_vram_gb, 1)} GB free`)])
          : [h("dt", null, "GPU"), h("dd", null, "None, runs on the CPU")],
        report && !report.ok && [h("dt", null, "Problem"), h("dd", { class: "is-warn" }, report.error || "Not ready")],
        packages,
        version && [h("dt", null, "DiffLens"), h("dd", null, version)]),
      h("div", { class: "host-actions" }, unloadButton),
      h("p", { class: "hint" }, "X-ray keeps both models in memory."));
  }

  function updateHostPanel() {
    const panel = byId("host-panel");
    if (!panel.matches(":popover-open") || session !== "ok") return;
    const hadFocus = panel.contains(document.activeElement);
    renderHostPanel();
    if (hadFocus) panel.querySelector("button").focus();
  }

  async function openHostPanel() {
    renderHostPanel();
    if (session !== "ok") return;
    try {
      [report] = await Promise.all([api("/api/hosts/local/doctor"), loadHosts()]);
      updateHostPanel();
    } catch { /* `api` shows a lost session in the panel, and the panel is complete without the package versions. */ }
  }

  function tokenForm() {
    const input = h("input", { type: "password", class: "input mono", placeholder: "Token", autocomplete: "off", "aria-label": "Session token" });
    const error = h("p", { class: "is-bad", role: "alert", hidden: true });
    return h("form", {
      class: "token-form",
      onsubmit: async (ev) => {
        ev.preventDefault();
        token = input.value.trim();
        error.hidden = true;
        try {
          await fetch(`/?token=${encodeURIComponent(token)}`, { credentials: "same-origin" }); // sets the cookie
          await api("/api/runs?limit=1");
          byId("host-panel").hidePopover();
          start();
        } catch (err) {
          error.textContent = session === "locked" ? "That token does not match this server." : err.message;
          error.hidden = false;
        }
      },
    }, h("h3", null, "Connect to DiffLens"), h("p", null, "Paste the token from the address that ", h("code", null, "difflens"), " printed."),
    input, error, h("button", { type: "submit", class: "btn btn-primary" }, "Connect"));
  }

  async function unload(button) {
    const hadFocus = button && document.activeElement === button;
    if (button) button.disabled = true;
    try {
      const { unloaded } = await api("/api/worker/unload", { method: "POST" });
      notify(unloaded ? "The models are unloaded" : "No models are loaded", unloaded ? "good" : undefined);
      const free = () => machine.gpus.map((g) => g.free_vram_gb).join();
      const before = free();
      await loadHosts();
      updateHostPanel();
      if (unloaded && free() === before) setTimeout(() => loadHosts().then(updateHostPanel).catch(notifyError), 1000); // the system can need a moment
    } catch (err) {
      notifyError(err);
    } finally {
      if (button) button.disabled = false;
      // A disabled button drops the focus, and the panel has a new button by now.
      if (hadFocus && document.activeElement === document.body) (button.isConnected ? button : byId("host-panel").querySelector("button"))?.focus();
    }
  }

  // ---------------------------------------------------------------- sidebar: settings

  const label = (button, text) => { button.title = text; button.setAttribute("aria-label", text); };
  const THEMES = { system: "System", light: "Light", dark: "Dark" };
  const setTheme = (theme) => prefs.set("theme", theme);

  // The sidebar has its own column, or it opens over the page as a drawer in a narrow window. A run has a list of its own, so
  // the sidebar starts hidden there, until the user shows it. shell.css has the same rules.
  const narrow = matchMedia("(max-width: 900px)");
  const narrowForRun = matchMedia("(max-width: 1239px)");
  const hasRoomForSidebar = () => !narrow.matches && (appEl.dataset.page !== "run" || !narrowForRun.matches);

  const DRAWER_OUT = { opacity: 0, translate: "-12px 0" };

  /** Fade the sidebar in, in its column or as a drawer. The page never moves with it. */
  function enterSidebar() {
    const shown = { opacity: 1, translate: "0 0" };
    if (appEl.dataset.drawer) glide(sidebar, shown, "--enter"); // it is on its way out
    else sidebar.animate([DRAWER_OUT, shown], FL.timing("--enter"));
  }

  function openDrawer() {
    enterSidebar();
    appEl.dataset.drawer = "open";
    (byId("run-list").querySelector('[aria-current="page"]') || byId("new-comparison")).focus({ preventScroll: true });
  }

  function closeDrawer() {
    if (appEl.dataset.drawer === "open") exitSidebar();
  }

  /** Fade the sidebar out over the page, which has its new place already. */
  async function exitSidebar() {
    if (sidebar.contains(document.activeElement)) byId("toggle-sidebar").focus({ preventScroll: true });
    appEl.dataset.drawer = "closing";
    if (!await glide(sidebar, DRAWER_OUT, "--exit")) return; // it is open again
    dropDrawer();
  }

  function dropDrawer() {
    delete appEl.dataset.drawer;
    sidebar.getAnimations().forEach((motion) => motion.cancel());
  }

  function toggleSidebar() {
    if (appEl.dataset.drawer === "open") { closeDrawer(); return; }
    if (!hasRoomForSidebar()) { openDrawer(); return; }
    if (appEl.dataset.page === "run") dock(() => appEl.toggleAttribute("data-runs-docked"));
    else dock(() => prefs.set("sidebar", prefs.get("sidebar") === "full" ? "hidden" : "full"));
  }

  /** `change` can give the sidebar its column or take it. The page has its new size at once. */
  function dock(change) {
    const isDocked = () => workspace.offsetLeft > 0;
    const before = isDocked();
    change();
    if (before && !isDocked()) exitSidebar();
    if (!before && isDocked()) {
      enterSidebar();
      delete appEl.dataset.drawer;
    }
  }

  // ---------------------------------------------------------------- sidebar: runs

  let runs = [];
  let runsLoaded = false;
  let pollTimer = null;
  const drawnRuns = new Map(); // run_id to its row in the list, `{ key, el, share }`
  const runCache = new FL.RunCache();
  const runHash = (runId, ...rest) => `#run/${[runId, ...rest].filter(Boolean).map(encodeURIComponent).join("/")}`;

  function cacheRun(run) {
    if (!run?.run_id) return;
    if (LIVE.has(run.status)) runCache.delete(run.run_id);
    else runCache.set(run, sizes.get(run));
  }

  function markSidebarRun(runId) {
    const target = runId ? runHash(runId) : null;
    for (const el of byId("run-list").querySelectorAll(".run-item")) {
      if (el.getAttribute("href") === target) el.setAttribute("aria-current", "page");
      else el.removeAttribute("aria-current");
    }
    holdTabStop();
  }

  /** The list is one stop for the Tab key: the open run, or the first one. The arrow keys move inside. */
  function holdTabStop(at = null) {
    const rows = [...byId("run-list").querySelectorAll(".run-item")];
    const stop = at || rows.find((el) => el.hasAttribute("aria-current")) || rows[0];
    for (const el of rows) {
      el.tabIndex = el === stop ? 0 : -1;
      if (el.nextElementSibling) el.nextElementSibling.tabIndex = el.tabIndex; // its delete button
    }
  }

  function moveInRuns(ev) {
    const rows = [...byId("run-list").querySelectorAll(".run-item")];
    const at = rows.indexOf(document.activeElement);
    if (at >= 0 && (ev.key === "Delete" || ev.key === "Backspace")) { ev.preventDefault(); rows[at].nextElementSibling?.click(); return; }
    const to = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: rows.length - 1 }[ev.key];
    if (at < 0 || to === undefined || ev.metaKey || ev.ctrlKey || ev.altKey) return;
    ev.preventDefault();
    ev.stopPropagation(); // the run view also uses the arrow keys
    const next = rows[Math.max(0, Math.min(rows.length - 1, to))];
    holdTabStop(next);
    next.focus();
  }

  async function loadRuns() {
    const before = new Map(runs.map((row) => [row.run_id, row.status]));
    ({ runs } = await api("/api/runs?limit=100"));
    runsLoaded = true;
    for (const row of runs) {
      if (LIVE.has(row.status)) runCache.delete(row.run_id);
    }
    renderRuns();
    launcher.setRuns(runs);
    for (const row of runs) {
      if (LIVE.has(before.get(row.run_id)) && !LIVE.has(row.status) && row.run_id !== current?.run_id) {
        const { names, headline, tone } = FL.explain.summarizeRunRow(row);
        notify(`${names.a} → ${names.b}: ${headline}`, tone === "bad" ? "bad" : undefined);
      }
    }
    pollSoon(3000);
    return runs;
  }

  /** The open run has its own stream. */
  const hasLiveRuns = () => runs.some((row) => LIVE.has(row.status) && row.run_id !== current?.run_id);

  function pollSoon(delay) {
    clearTimeout(pollTimer);
    if (hasLiveRuns() && !document.hidden) pollTimer = setTimeout(pollRuns, delay); // `resume` starts it again
  }

  /** Follow the runs that are not on screen. Asking for the status also marks a run as failed if its process died. */
  async function pollRuns() {
    const others = runs.filter((row) => LIVE.has(row.status) && row.run_id !== current?.run_id);
    await Promise.allSettled(others.map((row) => api(`/api/runs/${encodeURIComponent(row.run_id)}/status`)));
    loadRuns().catch(() => pollSoon(10_000));
  }

  /** Color of the dot of a run. A run is never green just because it finished, and a run without a result has only a ring. The line under the name says the same in words. */
  const runTone = (row, tone) => (LIVE.has(row.status) ? "is-live" : ["failed", "cancelled"].includes(row.status) ? "is-off" : { bad: "is-bad", warn: "is-warn", change: "is-warn", good: "is-good" }[tone] || "muted");

  /** `detail` is what tells this run from the ones that look the same, or empty. `share` is how much of a live run is done. */
  function runItem(row, detail, when, share) {
    const { names, headline, tone } = FL.explain.summarizeRunRow(row);
    const isLive = LIVE.has(row.status);
    const line = [detail, headline].filter(Boolean).join(" · "); // the end can be cut off, so the part that tells it apart comes first
    const link = h("a", { class: "run-item", href: runHash(row.run_id), title: `${names.a} → ${names.b}\n${headline}\n${row.run_id}, ${new Date(row.created_at).toLocaleString()}` },
      h("i", { class: `run-dot ${runTone(row, tone)}` }),
      h("span", { class: "run-name truncate" }, names.b), h("span", { class: "run-when" }, isLive ? "" : when.replace(/^just | ago$/g, "")),
      h("span", { class: "run-line truncate" }, line),
      isLive && h("div", { class: `meter ${share ? "" : "is-waiting"}` }, h("i", { style: { width: `${100 * share}%` } })));
    return h("div", { class: "run-row" }, link,
      !isLive && h("button", { type: "button", class: "btn btn-icon run-delete", title: "Delete this run", "aria-label": `Delete the run ${names.a} → ${names.b}`, onclick: () => confirmDelete(row) }, icon("trash")));
  }

  /** For runs with the same Model B, name Model A if it differs, and give the first fact of the run that differs. */
  function detailOf(row, allNames) {
    const { a, b } = FL.explain.summarizeRunRow(row).names;
    const sameB = runs.filter((_, i) => allNames[i].b === b);
    if (sameB.length < 2) return "";
    const count = (r) => (r.status === "completed" ? r.total_prompts : 0); // before the end it is what is done, and the headline has the plan
    const twins = runs.filter((_, i) => allNames[i].b === b && allNames[i].a === a);
    // A run from before the list had its settings has none here, and then there is nothing to compare.
    const facts = [
      [count, (n) => FL.plural(n, "prompt")],
      [(r) => r.settings?.max_new_tokens, (n) => `limit ${FL.plural(n, "token")}`],
      [(r) => r.settings?.sampling, (mode) => mode],
      [(r) => DTYPES[r.settings?.dtype] || r.settings?.dtype, (dtype) => dtype],
    ];
    const fact = facts.find(([of]) => of(row) && twins.some((r) => of(r) && of(r) !== of(row)));
    return [twins.length < sameB.length && `vs ${a}`, fact && fact[1](fact[0](row))].filter(Boolean).join(" · ");
  }

  const CLOCKS = [{ month: "short", day: "numeric" }, { hour: "numeric", minute: "2-digit" }, { hour: "numeric", minute: "2-digit", second: "2-digit" }]
    .map((form) => new Intl.DateTimeFormat(undefined, form)).map((clock) => (iso) => (Number.isNaN(Date.parse(iso)) ? "" : clock.format(new Date(iso))));

  /** What each run shows in the list: `{ detail, when }`. Runs that would look the same get a date or a time instead of the age. */
  function describeRuns() {
    const allNames = runs.map((row) => FL.explain.summarizeRunRow(row).names);
    const shown = new Map(runs.map((row) => [row, { detail: detailOf(row, allNames), when: timeAgo(row.created_at) }]));
    const alike = Map.groupBy(runs, (row) => JSON.stringify([allNames[runs.indexOf(row)].b, FL.explain.summarizeRunRow(row).headline, shown.get(row).detail]));
    for (const rows of alike.values()) {
      const isTold = (form) => new Set(rows.map((row) => form(row.created_at))).size === rows.length;
      const form = [timeAgo, ...CLOCKS].find(isTold) || timeAgo;
      for (const row of rows) shown.get(row).when = form(row.created_at);
    }
    return shown;
  }

  /** A deleted run cannot be made again without its models, so ask first. */
  function confirmDelete(row) {
    const { names, headline } = FL.explain.summarizeRunRow(row);
    const dialog = byId("confirm");
    const cancel = h("button", { type: "button", class: "btn", onclick: () => dialog.close() }, "Cancel");
    fill(dialog,
      h("div", { class: "confirm-body" }, h("h2", { id: "confirm-title" }, "Delete this run?"),
        h("p", null, `${names.a} → ${names.b}`, h("br"), h("span", { class: "muted" }, `${headline}, ${new Date(row.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}`)),
        h("p", null, "This removes its answers and measurements from the disk. The models stay.")),
      h("div", { class: "dialog-foot" }, h("div", { class: "spacer" }), cancel,
        h("button", { type: "button", class: "btn btn-danger", onclick: () => { dialog.close(); deleteRun(row); } }, "Delete")));
    dialog.showModal();
    cancel.focus();
  }

  async function deleteRun({ run_id: runId }) {
    try {
      await api(`/api/runs/${encodeURIComponent(runId)}`, { method: "DELETE" });
    } catch (err) {
      notifyError(err);
      return;
    }
    const at = runs.findIndex((row) => row.run_id === runId);
    runCache.delete(runId);
    runs = runs.filter((row) => row.run_id !== runId);
    const next = runs[Math.min(at, runs.length - 1)];
    if (page === "run" && current?.run_id === runId) location.replace(next ? runHash(next.run_id) : "#new"); // Back must not lead to the deleted run
    renderRuns();
    if (next) byId("run-list").querySelector(`[href="${CSS.escape(runHash(next.run_id))}"]`)?.focus();
    notify("The run is deleted");
    loadRuns().catch(notifyError);
  }

  const runText = (row) => { const { names, headline } = FL.explain.summarizeRunRow(row); return `${names.a} ${names.b} ${headline} ${row.run_id}`.toLowerCase(); };

  /** Draw the list. A row that did not change keeps its element, so a poll does not move the focus or the tooltip. */
  function renderRuns() {
    const list = byId("run-list");
    const filter = byId("run-filter");
    filter.hidden = runs.length <= FILTER_FROM;
    const words = filter.hidden ? [] : filter.value.toLowerCase().split(/\s+/).filter(Boolean);
    const shown = runs.filter((row) => words.every((w) => runText(row).includes(w)));
    shown.sort((a, b) => LIVE.has(b.status) - LIVE.has(a.status)); // the sort is stable, so the newest stay first
    const described = describeRuns();
    const focused = list.contains(document.activeElement) ? document.activeElement.getAttribute("href") : null;
    const rows = shown.map((row) => {
      const { detail, when } = described.get(row);
      const key = JSON.stringify([row, detail, when]);
      const drawn = drawnRuns.get(row.run_id);
      if (drawn?.key === key) return drawn.el;
      const share = Math.max(drawn?.share || 0, FL.explain.progressShare(row.progress)); // no step back while a model loads between two passes
      const el = runItem(row, detail, when, share);
      drawnRuns.set(row.run_id, { key, el, share });
      return el;
    });
    if (!rows.length && runsLoaded) rows.push(h("p", { class: "run-empty" }, runs.length ? "No matches." : "No runs yet."));
    rows.forEach((el, i) => { if (list.children[i] !== el) list.insertBefore(el, list.children[i] || null); });
    while (list.children.length > rows.length) list.lastChild.remove();
    if (drawnRuns.size > runs.length) for (const id of [...drawnRuns.keys()]) if (!runs.some((row) => row.run_id === id)) drawnRuns.delete(id);
    markSidebarRun(page === "run" ? current?.run_id : null);
    if (focused && document.activeElement === document.body) [...list.querySelectorAll(".run-item")].find((el) => el.getAttribute("href") === focused)?.focus();
  }

  /** Put the state of the open run into its row, without a request. */
  function updateRow(run) {
    const row = runs.find((r) => r.run_id === run.run_id);
    if (!row) return;
    Object.assign(row, { status: run.status, progress: run.progress });
    renderRuns();
  }

  // ---------------------------------------------------------------- open run

  let current = null; // the run on screen
  let view = null; // its FL.RunView
  let stream = null;
  let refreshTimer = null;
  let loadTurn = 0; // changes when the user goes to another page, so a late answer is dropped
  let isBehind = false; // the open run changed while the page was hidden

  function stopStream() {
    stream?.close();
    stream = null;
    clearTimeout(refreshTimer);
    refreshTimer = null;
  }

  function closeRun() {
    stopStream();
    view?.destroy();
    view = null;
    current = null;
    byId("view-run").replaceChildren();
    byId("view-run").className = "run";
    appEl.dataset.xray = "closed";
  }

  /** Get a run. A file that cannot be read gives an error of the parser, which says nothing to a person, so it is the `detail`. */
  async function fetchRun(runId) {
    try {
      return await api(`/api/runs/${encodeURIComponent(runId)}`);
    } catch (err) {
      if (err.status !== 400 && !(err.status >= 500)) throw err;
      throw Object.assign(new Error(`This run cannot be read: ${runId}`), { status: err.status, detail: err.message });
    }
  }

  let early = null; // `{ runId, answer }` of the run that is about to open

  /** Ask for a run when the button goes down, because the click comes about 80 ms later. */
  function askEarly(ev) {
    const link = ev.target.closest(".run-item");
    const runId = link && ev.button === 0 && decodeURIComponent(link.hash.split("/")[1]);
    if (!runId || runCache.has(runId) || runId === current?.run_id) return;
    const answer = fetchRun(runId);
    early = { runId, answer };
    answer.catch(() => {}).finally(() => setTimeout(() => { if (early?.answer === answer) early = null; }, 1000)); // it can be old after that
  }

  /** Load a run and show it. Does nothing if the user went to another page in the meantime. */
  async function openRun(runId, promptId, ref) {
    const turn = ++loadTurn;
    // Highlight the clicked sidebar item immediately so navigation feels instant.
    markSidebarRun(runId);
    const cached = runCache.get(runId);
    const slow = setTimeout(() => { if (turn === loadTurn) workspace.setAttribute("aria-busy", "true"); }, 150);
    let run;
    try {
      run = cached || await (early?.runId === runId ? early.answer : fetchRun(runId));
    } finally {
      clearTimeout(slow);
      if (turn === loadTurn) workspace.removeAttribute("aria-busy");
    }
    if (turn !== loadTurn) return;
    cacheRun(run);
    closeRun();
    current = run;
    showPage("run"); // before the view, because charts measure their width
    view = new FL.RunView(byId("view-run"), run, {
      mode: "live", api, notify: notifyOfPage,
      onXray: (open) => { appEl.dataset.xray = open ? "open" : "closed"; },
      onRunChange: (updated) => {
        if (updated.run_id !== current?.run_id) return;
        current = updated;
        cacheRun(updated);
        updateRow(updated);
        renderTopbar();
        loadRuns().catch(notifyError);
      },
      onSelect: (id, tokenRef) => history.replaceState(null, "", runHash(run.run_id, id, tokenRef)),
      onExport: () => exportRun(run.run_id),
      onRerunRegressions: rerunRegressions,
      onEditRun: editRun,
      unload,
    });
    showSelection(promptId, ref);
    if (LIVE.has(run.status)) subscribe(run.run_id);
  }

  /** Show the prompt and token of the address. A token without saved layers only selects its prompt, because its X-ray loads both models. */
  function showSelection(promptId, ref) {
    if (!promptId) { view.showOverview(); return; }
    const prompt = (current.prompts || []).find((p) => p.prompt_id === promptId);
    if (ref && prompt?.internals?.[ref]) view.openToken(ref);
    else view.selectPrompt(promptId);
  }

  function setRun(run) {
    current = run;
    cacheRun(run);
    view.update(run);
    updateRow(run);
    renderTopbar();
  }

  /** Read the open run again. The view keeps the selection. */
  async function refreshRun() {
    const turn = loadTurn;
    try {
      const run = await fetchRun(current.run_id);
      if (turn !== loadTurn) return;
      setRun(run);
      if (LIVE.has(run.status)) return;
      stopStream();
      await loadRuns(); // the row needs the counts of the finished run
    } catch (err) {
      if (turn === loadTurn) notifyError(err);
    }
  }

  /** Several prompts can finish together, so join their refreshes. */
  function refreshSoon(delay = 250) {
    refreshTimer ??= setTimeout(() => { refreshTimer = null; refreshRun(); }, delay);
  }

  /** Add a prompt that is done to the live run. The whole run can be large, so it loads again only at the end. */
  async function addPrompt(source, promptId) {
    const isKnown = () => (current.prompts || []).some((p) => p.prompt_id === promptId);
    if (isKnown()) return;
    try {
      const prompt = await api(`/api/runs/${encodeURIComponent(current.run_id)}/prompts/${encodeURIComponent(promptId)}`);
      if (stream === source && !isKnown()) setRun({ ...current, prompts: [...(current.prompts || []), prompt] });
    } catch {
      if (stream === source) refreshSoon(); // it is not saved yet
    }
  }

  function subscribe(runId) {
    const source = stream = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events${token ? `?token=${encodeURIComponent(token)}` : ""}`);
    source.addEventListener("progress", (ev) => {
      const data = JSON.parse(ev.data);
      if (stream !== source) return;
      if (document.hidden) { isBehind = true; return; }
      if (current.status !== data.status) refreshSoon(0);
      else setRun({ ...current, progress: data.progress });
    });
    source.addEventListener("prompt", (ev) => {
      const { prompt_id: id } = JSON.parse(ev.data);
      if (document.hidden) isBehind = true;
      else if (stream === source) addPrompt(source, id);
    });
    source.addEventListener("done", () => { if (stream === source) { stopStream(); refreshRun(); } });
    source.addEventListener("error", () => {
      // The browser connects again by itself unless the server refused the stream. Poll in that case.
      if (stream !== source || source.readyState !== EventSource.CLOSED) return;
      const poll = async () => {
        if (stream !== source) return;
        if (!document.hidden) await refreshRun();
        if (stream === source) setTimeout(poll, 2000);
      };
      poll();
    });
  }

  async function exportRun(runId) {
    const name = `difflens-${runId}.html`;
    try {
      const html = await api(`/api/runs/${encodeURIComponent(runId)}/export.html`);
      const saved = await FL.desktop.saveFile(name, html);
      if (saved === null) return; // the user cancelled
      if (saved === undefined) {
        const url = URL.createObjectURL(new Blob([html], { type: "text/html" }));
        h("a", { href: url, download: name }).click();
        setTimeout(() => URL.revokeObjectURL(url), 10_000);
      }
      notify(`Saved ${saved || name}. It opens offline.`, "good");
    } catch (err) {
      notify(`The report was not saved. ${err.message || err}`, "bad");
    }
  }

  /**
   * Open the launcher with the models, options and prompts of a run. `options` replaces options of the run, such as
   * `{ sequential: true }`. Returns false if the run did not load.
   */
  async function editRun(runId, prompts = "same", options = {}) {
    try {
      const run = current?.run_id === runId ? current : await fetchRun(runId);
      location.hash = "#new";
      launcher.prefillFromRun(run, run.prompts?.length ? prompts : "smoke", options); // a run that failed early has no prompts
      return true;
    } catch (err) {
      notifyError(err);
      return false;
    }
  }

  /** Start at once. If the setup check finds a problem, the launcher stays open and shows it. */
  async function rerunRegressions(runId) {
    if (await editRun(runId, "run")) await launcher.launch();
  }

  // ---------------------------------------------------------------- pages and routes

  const launcher = new FL.Launcher(byId("view-new"), {
    api, notify: notifyOfPage, openRun: (id) => { location.hash = runHash(id); }, onMode: () => { if (page === "new") renderTopbar(); },
  });

  let page = null;
  function showPage(name) {
    const isChange = page !== null && page !== name;
    page = name;
    appEl.dataset.page = name; // the sidebar comes or goes with the page, which has its own fade
    dropDrawer();
    for (const id of ["new", "run"]) byId(`view-${id}`).hidden = id !== name;
    if (name === "new") { loadTurn++; closeRun(); workspace.removeAttribute("aria-busy"); }
    FL.hideTip();
    if (name === "new") byId("new-comparison").setAttribute("aria-current", "page");
    else byId("new-comparison").removeAttribute("aria-current");
    renderTopbar();
    renderRuns();
    pollSoon(3000); // a live run that was open a moment ago is now one of the others
    // The next Tab goes on from the top of the new page, and not from the link or the button that opened it.
    if (isChange) byId("main").focus({ preventScroll: true });
    requestAnimationFrame(() => { appEl.dataset.started = ""; }); // from now on, a page fades in
  }

  const DTYPES = { bf16: "bfloat16", fp16: "float16", fp32: "float32" };

  /** Where and how the models run. The device is not known before the end of the run. */
  function runtime(run) {
    if (run.mode === "results_diff") return { where: "eval files" };
    const plan = run.preflight?.execution_plan;
    const meta = run.metadata || {};
    const dtype = String(meta.dtype || plan?.dtype || "").replace("torch.", "");
    const join = (...parts) => parts.filter(Boolean).join(" · ");
    const host = plan?.host || run.model_a.host;
    const where = join(host || "local", meta.device || plan?.device);
    return { isHere: !host || host === "local", where, detail: join(where, DTYPES[dtype] || dtype) };
  }

  function setTitle(text) {
    const title = `DiffLens — ${text}`;
    if (document.title === title) return;
    document.title = title;
    FL.desktop.setTitle(title)?.catch?.(() => {}); // the window keeps its old title
  }

  let drawnTopbar = "";
  function renderTopbar() {
    // A live run calls this for each prompt. Draw only what is new, so a button keeps its focus.
    const key = JSON.stringify(page === "run" ? [current.run_id, LIVE.has(current.status), !current.prompts?.length, runtime(current)] : [page, launcher.mode]);
    if (key === drawnTopbar) return;
    drawnTopbar = key;
    const search = h("button", { type: "button", class: "search", "aria-label": "Search", title: `Search (${shortcut("K")})`, onclick: openPalette }, icon("search"), h("span", null, "Search"), kbd(shortcut("K")));
    if (page !== "run") {
      setTitle("New comparison");
      fill(byId("topbar"), FL.controls.segmented("Compare", [["checkpoints", "Models"], ["results", "Eval files", "Compare two JSONL output files without loading models"]], launcher.mode, (mode) => launcher.setMode(mode)),
        h("div", { class: "spacer pywebview-drag-region" }), search);
      return;
    }
    const { a, b } = FL.explain.names(current);
    const { where, detail = where, isHere = false } = runtime(current);
    setTitle(`${a} → ${b}`);
    const model = (side, name, ref) => h("span", { class: "pair-model", title: `Model ${side.toUpperCase()}: ${ref.raw}` },
      h("span", { class: `side is-${side}`, "aria-hidden": "true" }, side.toUpperCase()), h("span", { class: "truncate" }, name));
    const pair = [model("a", a, current.model_a), h("span", { class: "pair-arrow" }, "→"), model("b", b, current.model_b)];
    const canEdit = current.mode === "gpu_diff" && !LIVE.has(current.status);
    const action = (name, text, title, run, isOff = false) => h("button", { type: "button", class: "btn btn-icon", title, "aria-label": text, disabled: isOff, onclick: run }, icon(name));
    fill(byId("topbar"),
      h("div", { class: "pair" }, pair),
      // This computer is the usual place, and the run settings say it.
      !isHere && h("span", { class: "topbar-meta pywebview-drag-region", title: detail }, where),
      h("div", { class: "spacer pywebview-drag-region" }),
      action("search", "Search", `Search (${shortcut("K")})`, openPalette),
      canEdit && action("again", "Run again", "Run again with the same or other models and options", () => editRun(current.run_id)),
      action("save", "Export", "Export as one HTML file", () => exportRun(current.run_id), !current.prompts?.length));
  }

  async function route() {
    closeDrawer();
    dismissOfPage();
    const [name, ...rest] = location.hash.slice(1).split("/");
    const args = rest.map((part) => { try { return decodeURIComponent(part); } catch { return part; } });
    try {
      if (name === "run" && args[0]) {
        if (args[0] === current?.run_id) { showSelection(args[1], args[2]); return; }
        await openRun(...args);
        if (!runsLoaded || !runs.some((r) => r.run_id === args[0])) loadRuns().catch(notifyError);
      } else if (name === "new") {
        showPage("new");
        if (!runsLoaded) await loadRuns();
      } else {
        // The first start, and old links to the run list, open the newest run. The list is in the sidebar.
        const turn = ++loadTurn;
        const [newest] = await loadRuns();
        if (turn !== loadTurn) return;
        history.replaceState(null, "", newest ? runHash(newest.run_id) : "#new");
        await route();
      }
    } catch (err) {
      notifyError(err);
      if (page === null) showPage("new");
      else renderRuns(); // marks the page that stays
      if (!runsLoaded && session === "ok") loadRuns().catch(notifyError); // the run of the address is gone, and the others are not
      // Without a session, keep the address, because `start` opens it after the user connects.
      if (session === "ok") history.replaceState(null, "", page === "run" ? runHash(current.run_id) : "#new");
    }
  }

  // ---------------------------------------------------------------- command palette

  /** `text` is what a command shows. `search` is a longer text to find it by, such as a whole prompt. */
  function commands() {
    const list = [];
    const add = (group, text, run, note, key) => list.push({ group, text, run, note, key });
    if (page === "run") list.push(...(view?.searchCommands?.() || []));
    const openRow = page === "run" && !LIVE.has(current.status) && runs.find((row) => row.run_id === current.run_id);
    if (openRow) list.splice(list.findLastIndex((c) => c.group === "This run") + 1, 0, { group: "This run", text: "Delete this run", run: () => confirmDelete(openRow) });
    add("Go to", "New comparison", () => { location.hash = "#new"; });
    add("Go to", "Compare eval files", () => { location.hash = "#new"; launcher.setMode("results"); });
    add("Go to", "Keyboard shortcuts", openShortcuts, "", "?");
    for (const [theme, name] of Object.entries(THEMES)) if (theme !== prefs.get("theme")) add("Settings", `Use the ${name.toLowerCase()} theme`, () => setTheme(theme));
    add("Settings", "Show or hide the sidebar", toggleSidebar, "", shortcut("\\"));
    add("Settings", "Unload models", () => unload(), "Frees GPU memory (VRAM)");
    for (const row of runs) {
      const { names, headline } = FL.explain.summarizeRunRow(row);
      add("Runs", `${names.a} → ${names.b}`, () => { location.hash = runHash(row.run_id); }, `${headline}, ${timeAgo(row.created_at)}`);
    }
    return list;
  }

  function openPalette() {
    const dialog = byId("palette");
    if (dialog.open) { dialog.close(); return; }
    if (document.querySelector("dialog[open]")) return;
    loadRuns().then(() => { if (dialog.open) { all = commands(); draw(); } }).catch(() => {});
    let all = commands();
    let shown = [];
    let at = 0;
    const input = h("input", { class: "palette-input", placeholder: page === "run" ? "Search runs, commands, and the prompts of this run" : "Search runs and commands", role: "combobox", "aria-expanded": "true", "aria-controls": "palette-list", "aria-label": "Search", autocomplete: "off", spellcheck: "false" });
    const list = h("ul", { id: "palette-list", class: "palette-list", role: "listbox", "aria-label": "Results" });
    const choose = (item) => { dialog.close(); item?.run(); };
    const mark = () => {
      list.querySelectorAll("[role=option]").forEach((el, i) => {
        el.setAttribute("aria-selected", String(i === at));
        if (i === at) { el.scrollIntoView({ block: "nearest" }); input.setAttribute("aria-activedescendant", el.id); }
      });
    };
    const draw = () => {
      const words = input.value.toLowerCase().split(/\s+/).filter(Boolean);
      for (const c of all) c.words ??= `${c.group} ${c.text} ${c.note || ""} ${c.search || ""}`.toLowerCase();
      shown = all.filter((c) => words.every((w) => c.words.includes(w))).slice(0, 80);
      at = Math.min(at, Math.max(0, shown.length - 1));
      fill(list, shown.length === 0 && h("li", { class: "empty" }, "Nothing matches."), shown.map((c, i) => [
        (i === 0 || shown[i - 1].group !== c.group) && h("li", { class: "palette-group", role: "presentation" }, c.group),
        h("li", { class: "palette-item", role: "option", id: `palette-${i}`, onclick: () => choose(c), onpointermove: () => { if (at !== i) { at = i; mark(); } } },
          h("span", { class: "palette-text truncate" }, c.text), c.note && h("span", { class: "palette-note truncate" }, c.note), c.key && kbd(c.key)),
      ]));
      mark();
    };
    input.addEventListener("input", () => { at = 0; draw(); });
    input.addEventListener("keydown", (ev) => {
      const move = { ArrowDown: 1, ArrowUp: -1 }[ev.key];
      if (move && shown.length) { ev.preventDefault(); at = (at + move + shown.length) % shown.length; mark(); }
      if (ev.key === "Enter") { ev.preventDefault(); choose(shown[at]); }
    });
    fill(dialog, input, list);
    dialog.showModal();
    input.focus();
    draw();
  }

  function openShortcuts() {
    const dialog = byId("shortcuts");
    const keys = [[shortcut("K"), "Search"], FL.desktop.available && [shortcut("N"), "New comparison"], [shortcut("\\"), "Show or hide the sidebar"], ...FL.RunView.KEYS, ["?", "Show this list"]].filter(Boolean);
    fill(dialog,
      h("div", { class: "dialog-head" }, h("h2", null, "Keyboard shortcuts"), h("div", { class: "spacer" }), h("button", { type: "button", class: "btn btn-icon", "aria-label": "Close", onclick: () => dialog.close() }, icon("close"))),
      h("dl", null, keys.map(([key, text]) => [h("dt", null, key.split(" / ").map((k) => [kbd(k), " "])), h("dd", null, text)])));
    dialog.showModal();
  }

  // ---------------------------------------------------------------- start

  async function start() {
    await route();
    if (session !== "ok") return;
    launcher.load();
    loadHosts().catch(notifyError);
  }

  fill(byId("toggle-sidebar"), icon("sidebar"));
  fill(byId("theme"), icon("theme"));
  fill(byId("new-comparison"), icon("plus"), h("span", null, "New comparison"));
  byId("new-comparison").title = "New comparison";
  fill(byId("new-tool"), icon("plus"));
  label(byId("new-tool"), "New comparison");
  label(byId("theme"), "Switch between light and dark");
  label(byId("toggle-sidebar"), `Show or hide the sidebar (${shortcut("\\")})`);
  // The native window takes this key. A browser keeps it for itself.
  FL.desktop.onReady(() => byId("new-comparison").append(kbd(shortcut("N"))));
  // An empty part of these bars moves the native window. pywebview also starts a move from what is inside, so stop that.
  // A double click does what a title bar does.
  const isControl = (ev) => ev.target.closest("a, button, input, .select");
  for (const bar of [document.querySelector(".sidebar-head"), byId("topbar")]) {
    bar.classList.add("pywebview-drag-region");
    bar.addEventListener("mousedown", (ev) => { if (isControl(ev)) ev.stopPropagation(); });
    bar.addEventListener("dblclick", (ev) => { if (!isControl(ev)) FL.desktop.zoomWindow().catch(() => {}); }); // the window keeps its size
  }
  renderHost();

  byId("toggle-sidebar").addEventListener("click", toggleSidebar);
  byId("theme").addEventListener("click", prefs.flipTheme);
  for (const query of [narrow, narrowForRun]) query.addEventListener("change", dropDrawer);
  // A link to the page that is open changes no address.
  sidebar.addEventListener("click", (ev) => { if (ev.target.closest("a[href]")) closeDrawer(); });
  appEl.dataset.page = location.hash === "#new" ? "new" : "run"; // so the sidebar does not show and go while a run loads
  document.addEventListener("pointerdown", (ev) => { if (!sidebar.contains(ev.target) && !ev.target.closest(".shell-tools, [popover], dialog")) closeDrawer(); });
  // At the window, before the page: Escape closes the sidebar, and not the X-ray under it.
  window.addEventListener("keydown", (ev) => {
    if (ev.key !== "Escape" || appEl.dataset.drawer !== "open" || document.querySelector(":popover-open, dialog[open]")) return;
    ev.stopPropagation();
    closeDrawer();
  }, { capture: true });
  byId("run-filter").addEventListener("input", () => renderRuns());
  byId("run-list").addEventListener("keydown", moveInRuns);
  byId("run-list").addEventListener("pointerdown", askEarly);
  byId("skip").addEventListener("click", () => byId("main").focus());
  FL.controls.popover(byId("host"), byId("host-panel"), { beforeOpen: openHostPanel });
  // Safari does not focus a button on a click, so a dialog has nothing to give the focus back to. Remember the button for it.
  let pressed = null;
  document.addEventListener("pointerdown", (ev) => { pressed = ev.target.closest("a, button"); }, { capture: true });
  document.addEventListener("keydown", () => { pressed = null; }, { capture: true });
  for (const dialog of document.querySelectorAll("dialog")) {
    let openedAt = 0;
    let opener = null;
    dialog.addEventListener("beforetoggle", (ev) => {
      openedAt = ev.timeStamp;
      if (ev.newState === "open") opener = document.activeElement === document.body ? pressed : document.activeElement;
    });
    // The focus stays in the dialog while it fades out, and is lost with it.
    dialog.addEventListener("close", () => {
      const at = document.activeElement;
      if (dialog.open || (at !== document.body && !dialog.contains(at))) return;
      const canTake = opener?.isConnected && !opener.closest("dialog") && opener.checkVisibility({ visibilityProperty: true });
      (canTake ? opener : byId("main")).focus({ preventScroll: true });
    });
    // The second half of a double click on the button that opened it must not close it, or hit a button in it.
    dialog.addEventListener("click", (ev) => { if (ev.detail > 1 && ev.timeStamp - openedAt < 500) { ev.preventDefault(); ev.stopPropagation(); } }, { capture: true });
    dialog.addEventListener("click", (ev) => { if (ev.target === dialog) dialog.close(); });
  }

  document.addEventListener("keydown", (ev) => {
    const isCommand = FL.isCommand(ev);
    if (isCommand && ev.key.toLowerCase() === "k") { ev.preventDefault(); openPalette(); return; }
    if (document.querySelector("dialog[open]")) return;
    if (isCommand && ev.key === "\\") { ev.preventDefault(); toggleSidebar(); return; }
    if (isCommand && ev.key.toLowerCase() === "n" && FL.desktop.available) { ev.preventDefault(); location.hash = "#new"; return; }
    if (ev.key === "?" && !FL.isTyping(ev.target)) openShortcuts();
  });
  window.addEventListener("hashchange", route);
  FL.desktop.onReady(() => FL.desktop.setTitle(document.title).catch(() => {})); // the first title came before the native calls worked

  // The times in the list. A hidden page does no work, and catches up when it shows again.
  let clock = null;
  function tick() {
    clearTimeout(clock);
    renderRuns();
    clock = setTimeout(tick, 60_000);
  }
  function resume() {
    tick();
    if (session === "offline") retrySoon(0);
    else if (hasLiveRuns()) loadRuns().catch(notifyError);
    if (isBehind && stream) refreshSoon(0);
    isBehind = false;
  }
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) { resume(); return; }
    clearTimeout(clock);
    clearTimeout(pollTimer);
  });
  clock = setTimeout(tick, 60_000);

  fetch("/api/health").then((r) => r.json()).then((d) => { version = d.version; }).catch(() => {});
  start();
})();
