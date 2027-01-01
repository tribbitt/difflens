"use strict";

/*
 * DiffLens UI core: DOM builders, icons, number and token formatting, text diff, tooltip, saved settings.
 *
 * Shared by the live app (index.html) and the offline report (export_html.py inlines this file).
 * Dynamic strings only reach the page as text nodes or attribute values. Do not add innerHTML here
 * or in the files that build on this one: prompts and completions are untrusted.
 */
const FL = (() => {
  // Read the namespace from the parser so the offline report carries no external URL.
  const SVG_NS = new DOMParser().parseFromString("<svg></svg>", "text/html").querySelector("svg").namespaceURI;

  // desktop.py opens the page with `?inset=1` when it draws under the macOS title bar. CSS then leaves room for the window
  // buttons. app.js removes the parameter from the address, so sessionStorage keeps the answer for a reload.
  const isInset = (() => {
    const isAsked = new URLSearchParams(globalThis.location?.search ?? "").get("inset") === "1";
    try {
      if (isAsked) sessionStorage.setItem("difflens.inset", "1");
      return sessionStorage.getItem("difflens.inset") === "1";
    } catch {
      return isAsked; // storage is missing or blocked
    }
  })();
  if (isInset) document.documentElement.dataset.inset = "1";

  const isMac = /Mac|iPhone|iPad/.test(globalThis.navigator?.platform ?? "");
  /** A shortcut as this system writes it: ⌘K on a Mac, and Ctrl+K on another system. */
  const shortcut = (key) => (isMac ? `⌘${key}` : `Ctrl+${key}`);
  /** True if only the command key of this system is down. Control on a Mac edits text, and Alt with Ctrl types a character. */
  const isCommand = (ev) => (isMac ? ev.metaKey && !ev.ctrlKey : ev.ctrlKey && !ev.metaKey) && !ev.altKey && !ev.shiftKey;

  function applyProps(el, props) {
    for (const [key, value] of Object.entries(props || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
      else if (key === "style") Object.entries(value).forEach(([k, v]) => el.style.setProperty(k, v));
      else if (key === "value") el.value = value;
      else el.setAttribute(key, value === true ? "" : String(value));
    }
    return el;
  }

  function append(el, children) {
    for (const child of children.flat(Infinity)) {
      if (child === null || child === undefined || child === false) continue;
      el.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return el;
  }

  /** Build an HTML element. `on<event>` props add listeners. String children become text nodes. */
  const h = (tag, props, ...children) => {
    const el = document.createElement(tag);
    append(el, children); // before props, so `value` on a <select> can match its options
    return applyProps(el, props);
  };
  /** Build an SVG element with the same rules as `h`. */
  const s = (tag, props, ...children) => append(applyProps(document.createElementNS(SVG_NS, tag), props), children);

  /** Replace the children of `el`, with the same rules as `h` for lists and empty values. */
  const fill = (el, ...children) => { el.replaceChildren(); return append(el, children); };

  /** Icon paths on a 16 by 16 grid. */
  const ICONS = {
    close: "M4 4l8 8M12 4l-8 8",
    search: "M7 12A5 5 0 1 0 7 2a5 5 0 0 0 0 10zM10.8 10.8L14 14",
    chevron: "M6 4l4 4-4 4",
    up: "M8 13V3M4 7l4-4 4 4",
    swap: "M5 2v11M2 10l3 3 3-3M11 14V3M8 6l3-3 3 3",
    folder: "M2 4h4l1.5 2H14v7H2z",
    check: "M3 8.5l3.5 3.5L13 4.5",
    alert: "M8 2L14.5 13.5h-13zM8 6.5v3.2M8 11.6v.2",
    info: "M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12zM8 7.3V11M8 5v.2",
    branch: "M4 3v4.5a3 3 0 0 0 3 3h6M10 7.5l3 3-3 3",
    plus: "M8 3v10M3 8h10",
    dash: "M4 8h8",
    equal: "M4 6h8M4 10h8",
    changed: "M2.5 9.5c1.8-4 3.6-4 5.5-1.5s3.7 2.5 5.5-1.5",
    updown: "M5 6.5l3-3 3 3M5 9.5l3 3 3-3",
    "cross-circle": "M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12zM6 6l4 4M10 6l-4 4",
    "check-circle": "M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12zM5.5 8.2l1.8 1.8 3.3-3.6",
    sidebar: "M2.5 3h11v10h-11zM6.5 3v10",
    options: "M2.5 5h6M11.5 5h2M10 3.3v3.4M2.5 11h2M7.5 11h6M6 9.3v3.4",
    sort: "M4 4h8M5.5 8h5M7 12h2",
    scan: "M2.5 5.5v-3h3M10.5 2.5h3v3M13.5 10.5v3h-3M5.5 13.5h-3v-3M4.5 8h7",
    layers: "M8 2l6 3-6 3-6-3zM2 8l6 3 6-3M2 11l6 3 6-3",
    theme: "M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12zM8 2v12M8 5h4.5M8 8h6M8 11h4.5",
    save: "M8 2.5v7.5M5 7.2l3 3 3-3M3 13h10",
    again: "M13.2 8.2A5.2 5.2 0 1 1 11.6 4.3L13.2 5.8M13.3 2.6v3.3H10",
    trash: "M2.5 4.5h11M6 4.5V3h4v1.5M4 4.5l.6 8.5h6.8l.6-8.5M6.7 7v3.5M9.3 7v3.5",
    copy: "M5.5 5.5h8v8h-8zM10.5 5.5v-3h-8v8h3",
    pin: "M6 2.5h4M7 2.5v4L4.5 9.5h7L9 6.5v-4M8 9.5v4",
    note: "M3 13l.7-3L10.5 3.2l2.3 2.3L6 12.3z",
  };
  const icon = (name, cls) =>
    s("svg", { class: `icon ${cls || ""}`, viewBox: "0 0 16 16", "aria-hidden": "true" }, s("path", { d: ICONS[name] }));

  // ---------------------------------------------------------------- formatting

  const isNum = (v) => typeof v === "number" && Number.isFinite(v);
  const num = (v, digits = 2) => (isNum(v) ? v.toFixed(digits).replace("-", "−") : "–");
  const signed = (v, digits = 2) => (isNum(v) ? (v > 0 ? "+" : "") + num(v, digits) : "–");

  /** KL spans about five decades, so keep two significant digits below 0.1. */
  function kl(v) {
    if (!isNum(v)) return "–";
    if (v <= 0) return "0";
    if (v < 1e-4) return "<0.0001";
    if (v < 0.1) return String(Number(v.toPrecision(2)));
    return v.toFixed(v < 10 ? 2 : 1);
  }

  function pct(p) {
    if (!isNum(p)) return "–";
    const v = p * 100;
    if (v === 0) return "0%";
    if (v < 0.01) return "<0.01%";
    return `${v.toFixed(v < 1 ? 2 : 1)}%`;
  }

  /** Backend text writes arrows as "->". */
  const arrows = (text) => String(text ?? "").replace(/->/g, "\u2192");
  const plural = (n, one, many) => `${n} ${n === 1 ? one : many || `${one}s`}`;

  /** Make whitespace visible so a token chip never looks empty. */
  function tokenText(text) {
    const t = String(text ?? "");
    if (t === "") return "∅";
    return t
      .replace(/\n/g, "↵")
      .replace(/\r/g, "␍")
      .replace(/\t/g, "⇥")
      .replace(/^ +| +$/g, (m) => "·".repeat(m.length));
  }

  /** `org/name` of a model in the Hugging Face cache, or null for any other path or name. */
  function hubName(raw) {
    const [, org, name] = String(raw ?? "").match(/models--([^/]+?)--([^/]+)\/snapshots\//) || [];
    return org ? `${org}/${name}` : null;
  }

  /** A model as path parts, from the machine to the name. The commit of a cached or pinned model has 7 characters. */
  function modelParts(raw) {
    const text = String(raw ?? "");
    const [, urlHost, host, rest] = text.match(/^(?:ssh:\/\/([^/]+)\/|([\w.@-]{2,}):)(.*)$/) || [];
    const commit = text.match(/\/snapshots\/([0-9a-f]{7})/)?.[1];
    const cached = hubName(text);
    const path = cached ? `${cached}${commit ? `@${commit}` : ""}` : (rest ?? text).replace(/@([0-9a-f]{7})[0-9a-f]{33}$/, "@$1");
    return [urlHost || host ? `${urlHost || host}:` : "", ...path.split("/").filter(Boolean)];
  }

  /**
   * The name of a model, everywhere in the app: the last part of its path or of its Hugging Face name. A folder such as
   * `checkpoint-500` also has its parent. If `other` has the same name and is another model, the name starts at the first
   * part that differs.
   */
  function modelName(raw, other = null) {
    const short = (ref) => {
      const parts = modelParts(ref).slice(1);
      const last = hubName(ref) ? hubName(ref).split("/").pop() : parts.at(-1) ?? "";
      const isGeneric = /^(checkpoint|epoch|step|global_step|iter)[-_]?\d+$|^(final|merged|latest|best|adapter)$/i.test(last);
      return isGeneric && parts.length > 1 ? `${parts.at(-2)}/${last}` : last;
    };
    const name = short(raw);
    if (other === null || short(other) !== name) return name;
    const [mine, theirs] = [modelParts(raw), modelParts(other)];
    const start = mine.findIndex((part, i) => part !== theirs[i]);
    return start < 0 ? name : mine.slice(start).join("/");
  }

  function timeAgo(iso) {
    const then = Date.parse(iso);
    if (Number.isNaN(then)) return "";
    const sec = Math.max(0, (Date.now() - then) / 1000);
    if (sec < 60) return "just now";
    if (sec < 3600) return `${Math.floor(sec / 60)}m ago`;
    if (sec < 86400) return `${Math.floor(sec / 3600)}h ago`;
    if (sec < 86400 * 14) return `${Math.floor(sec / 86400)}d ago`;
    return new Date(then).toLocaleDateString();
  }

  function duration(sec) {
    if (!isNum(sec) || sec <= 0) return "";
    return sec < 60 ? `${Math.round(sec)}s` : `${Math.floor(sec / 60)}m ${Math.round(sec % 60)}s`;
  }

  // ---------------------------------------------------------------- small parts

  const chip = (text, cls, title) => h("span", { class: `chip ${cls || ""}`, title }, text);
  const kbd = (key) => h("kbd", null, key);
  const tokenChip = (text, cls) => h("code", { class: `tok-chip ${cls || ""}`, title: JSON.stringify(String(text ?? "")) }, tokenText(text));

  /**
   * Segmented control. `options` is a list of `[value, label, title]`. The element has `value`. Tab moves to the
   * chosen part, and the arrow keys, Home and End choose another one.
   */
  function segmented(label, options, current, onPick) {
    const parts = options.map(([value, text, title]) =>
      h("button", { type: "button", role: "radio", title, onclick: () => pick(value) }, text));
    const root = h("div", { class: "segmented", role: "radiogroup", "aria-label": label, onkeydown: onKey }, parts);

    function show(next) {
      current = next;
      const at = options.findIndex(([value]) => value === current);
      parts.forEach((part, i) => {
        part.setAttribute("aria-checked", String(i === at));
        part.tabIndex = i === Math.max(0, at) ? 0 : -1;
      });
    }
    function pick(next) {
      if (next === current) return;
      const hadFocus = root.contains(document.activeElement);
      show(next);
      onPick?.(next);
      // A view that draws itself again replaces this control. Give the focus to the new one.
      if (!hadFocus || root.isConnected) return;
      [...document.querySelectorAll(".segmented")].find((el) => el.getAttribute("aria-label") === label)
        ?.querySelector('[aria-checked="true"]')?.focus();
    }
    function onKey(ev) {
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      const at = parts.indexOf(ev.target);
      const to = { ArrowRight: at + 1, ArrowDown: at + 1, ArrowLeft: at - 1, ArrowUp: at - 1, Home: 0, End: parts.length - 1 }[ev.key];
      if (at < 0 || to === undefined) return;
      ev.preventDefault();
      ev.stopPropagation(); // the workspace also uses the arrow keys
      const index = (to + parts.length) % parts.length;
      parts[index].focus();
      pick(options[index][0]);
    }

    Object.defineProperty(root, "value", { get: () => current, set: show });
    show(current);
    return root;
  }

  // ---------------------------------------------------------------- text diff

  const DIFF_WORD = /<\|[^|>\n]*\|>|<\/?[\w]+>|\n|[^\S\n]+|[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]/gu;
  const MAX_DIFF_CELLS = 2_000_000;
  const MAX_DIFF_EDITS = 1500;
  const diffCache = new Map();
  const MAX_DIFF_CACHE = 40;

  /** The longest common words of two short parts, by table. */
  function diffWords(left, right, a0, a1, b0, b1, push) {
    const [n, m] = [a1 - a0, b1 - b0];
    const width = m + 1;
    const lcs = new Uint32Array((n + 1) * width);
    for (let i = n - 1; i >= 0; i--) {
      for (let j = m - 1; j >= 0; j--) {
        lcs[i * width + j] = left[a0 + i] === right[b0 + j] ? lcs[(i + 1) * width + j + 1] + 1 : Math.max(lcs[(i + 1) * width + j], lcs[i * width + j + 1]);
      }
    }
    let i = 0;
    let j = 0;
    while (i < n || j < m) {
      if (i < n && j < m && left[a0 + i] === right[b0 + j]) { push("=", left, a0 + i, a0 + i + 1); i++; j++; }
      else if (j >= m || (i < n && lcs[(i + 1) * width + j] >= lcs[i * width + j + 1])) { push("-", left, a0 + i, a0 + i + 1); i++; }
      else { push("+", right, b0 + j, b0 + j + 1); j++; }
    }
  }

  /**
   * The matching words of two long parts that differ in few words, in order, as `[index in left, index in right]`, or null
   * when there are more than `MAX_DIFF_EDITS` edits. The greedy diff of Myers: its time grows with the edits and not with
   * the square of the length.
   */
  function commonByEdits(left, right, a0, a1, b0, b1) {
    const [n, m] = [a1 - a0, b1 - b0];
    const middle = MAX_DIFF_EDITS + 1;
    const far = new Int32Array(2 * middle + 1); // how far each diagonal reaches in `left`
    const steps = []; // `far` before each round, only the part that the round reads
    for (let edits = 0; edits <= MAX_DIFF_EDITS; edits++) {
      steps.push(far.slice(middle - edits - 1, middle + edits + 2));
      for (let k = -edits; k <= edits; k += 2) {
        let x = k === -edits || (k !== edits && far[middle + k - 1] < far[middle + k + 1]) ? far[middle + k + 1] : far[middle + k - 1] + 1;
        while (x < n && x - k < m && left[a0 + x] === right[b0 + x - k]) x++;
        far[middle + k] = x;
        if (x < n || x - k < m) continue;
        // Back from the end, one edit at a time.
        const pairs = [];
        let y = x - k;
        for (let round = edits; round >= 0; round--) {
          const before = steps[round];
          const at = (diagonal) => before[diagonal + round + 1];
          const diagonal = x - y;
          const from = diagonal === -round || (diagonal !== round && at(diagonal - 1) < at(diagonal + 1)) ? diagonal + 1 : diagonal - 1;
          const [px, py] = round ? [at(from), at(from) - from] : [0, 0];
          while (x > px && y > py) { x--; y--; pairs.push([a0 + x, b0 + y]); }
          [x, y] = [px, py];
        }
        return pairs.reverse();
      }
    }
    return null;
  }

  /**
   * Places where two long parts surely match, in order, as `[index in left, index in right]`: words, or else groups of
   * words, that each part has once (patience diff). The parts between them are then short enough for a table.
   */
  function commonAnchors(left, right, a0, a1, b0, b1) {
    for (const size of [1, 5, 15]) {
      /** Each group that is there once, with its place. */
      const once = (words, from, to) => {
        const places = new Map();
        for (let i = from; i + size <= to; i++) {
          const group = size === 1 ? words[i] : words.slice(i, i + size).join("\0");
          places.set(group, places.has(group) ? -1 : i);
        }
        return places;
      };
      const inRight = once(right, b0, b1);
      const pairs = [...once(left, a0, a1)].filter(([group, i]) => i >= 0 && inRight.get(group) >= 0).map(([group, i]) => [i, inRight.get(group)]);
      if (!pairs.length) continue;
      // The longest run of pairs that go up on both sides.
      const tails = [];
      const before = pairs.map((pair, at) => {
        let [low, high] = [0, tails.length];
        while (low < high) { const mid = (low + high) >> 1; if (pairs[tails[mid]][1] < pair[1]) low = mid + 1; else high = mid; }
        tails[low] = at;
        return low ? tails[low - 1] : -1;
      });
      const run = [];
      for (let at = tails[tails.length - 1]; at >= 0; at = before[at]) run.push(pairs[at]);
      return run.reverse();
    }
    return [];
  }

  /** Word diff. Returns `[op, text]` runs where op is "=", "-" (A only) or "+" (B only). */
  function diffText(a, b) {
    const sa = String(a ?? "");
    const sb = String(b ?? "");
    const cacheable = sa.length + sb.length <= 24_000;
    const key = cacheable ? `${sa.length}:${sa}\0${sb}` : null;
    if (key !== null && diffCache.has(key)) {
      const hit = diffCache.get(key);
      diffCache.delete(key);
      diffCache.set(key, hit);
      return hit;
    }
    const left = sa.match(DIFF_WORD) || [];
    const right = sb.match(DIFF_WORD) || [];
    const runs = [];
    const push = (op, words, from, to) => {
      if (from >= to) return;
      const text = words.slice(from, to).join("");
      if (runs.length && runs[runs.length - 1][0] === op) runs[runs.length - 1][1] += text;
      else runs.push([op, text]);
    };
    // Parts that are left to compare, the first one on top. A list and not a recursion, so a long text cannot fill the stack.
    const todo = [[0, left.length, 0, right.length]];
    while (todo.length) {
      const part = todo.pop();
      if (part.length === 2) { push("=", left, ...part); continue; } // a word that both have
      let [a0, a1, b0, b1] = part;
      const start = a0;
      while (a0 < a1 && b0 < b1 && left[a0] === right[b0]) { a0++; b0++; }
      push("=", left, start, a0);
      const end = a1;
      while (a1 > a0 && b1 > b0 && left[a1 - 1] === right[b1 - 1]) { a1--; b1--; }
      if (a1 < end) todo.push([a1, end]);
      if ((a1 - a0) * (b1 - b0) <= MAX_DIFF_CELLS) { diffWords(left, right, a0, a1, b0, b1, push); continue; }
      const anchors = commonByEdits(left, right, a0, a1, b0, b1) ?? commonAnchors(left, right, a0, a1, b0, b1);
      if (!anchors.length) { push("-", left, a0, a1); push("+", right, b0, b1); continue; }
      const parts = [];
      for (const [i, j] of anchors) { parts.push([a0, i, b0, j], [i, i + 1]); a0 = i + 1; b0 = j + 1; }
      parts.push([a0, a1, b0, b1]);
      todo.push(...parts.reverse());
    }
    if (key !== null) {
      diffCache.set(key, runs);
      if (diffCache.size > MAX_DIFF_CACHE) diffCache.delete(diffCache.keys().next().value);
    }
    return runs;
  }

  // ---------------------------------------------------------------- tooltip

  let tip = null;
  /** Show `content` next to a viewport rect. Prefers above the rect, and stays inside the window. */
  function showTip(content, rect) {
    if (!tip) tip = document.body.appendChild(h("div", { class: "tip", role: "tooltip" }));
    tip.replaceChildren(content);
    tip.classList.add("is-open");
    const box = tip.getBoundingClientRect();
    const left = Math.min(Math.max(8, rect.left), window.innerWidth - box.width - 8);
    const above = rect.top - box.height - 8;
    tip.style.left = `${Math.max(8, left)}px`;
    tip.style.top = `${above >= 8 ? above : Math.min(rect.bottom + 8, window.innerHeight - box.height - 8)}px`;
  }
  const hideTip = () => tip && tip.classList.remove("is-open");

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      return false;
    }
  }

  const isTyping = (target) =>
    target instanceof HTMLElement && (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName));

  // ---------------------------------------------------------------- motion

  /** `--enter: 140ms cubic-bezier(...)` of tokens.css as options for `animate`. It is 0 for a user who wants no motion. */
  function timing(token) {
    const [duration, ...easing] = getComputedStyle(document.documentElement).getPropertyValue(token).trim().split(" ");
    return { duration: parseFloat(duration) * (duration.endsWith("ms") ? 1 : 1000), easing: easing.join(" ") || "linear" };
  }

  /**
   * Move `el` from how it looks now to `end`, also in the middle of another motion, so a fast second click shows no jump.
   * Resolves to true at the end, or to false if a newer motion took over.
   */
  async function glide(el, end, token) {
    const { opacity, translate } = getComputedStyle(el);
    el.getAnimations().forEach((motion) => motion.cancel());
    const motion = el.animate([{ opacity, translate }, end], { ...timing(token), fill: "forwards" });
    return motion.finished.then(() => true, () => false);
  }

  /**
   * Play the way out of `el` from how it looks now. The caller takes it away after that. To show it again, before or after
   * that, call `comeBack` or remove the class.
   */
  function leave(el) {
    const { opacity, translate } = getComputedStyle(el);
    el.getAnimations().forEach((motion) => motion.cancel());
    el.style.setProperty("--from-opacity", opacity);
    el.style.setProperty("--from-translate", translate);
    el.classList.add("is-leaving");
    return Promise.all(el.getAnimations().map((motion) => motion.finished)).then(() => true, () => false);
  }

  /** Take back a `leave`, from how `el` looks now. */
  function comeBack(el) {
    const { opacity, translate } = getComputedStyle(el);
    el.classList.remove("is-leaving");
    el.animate([{ opacity, translate }, { opacity: 1, translate: "0 0" }], timing("--enter"));
  }

  // Safari drops a dialog or a popover when it closes, also if CSS has a transition for that. So keep each one with its own
  // `display` until it is out. For the page it is closed at once: the focus, the keys and the clicks do not wait.
  globalThis.document?.addEventListener("beforetoggle", async (ev) => {
    const el = ev.target;
    if (ev.newState === "closed") {
      el.style.display = getComputedStyle(el).display;
      if (!await leave(el)) return; // it is open again
      el.style.display = "";
      el.classList.remove("is-leaving");
    } else if (el.classList.contains("is-leaving")) {
      comeBack(el);
      el.style.display = "";
    }
  }, { capture: true });

  /** Change the colors of the whole page in one frame. Without this, the parts that fade on hover keep their old colors longer. */
  function swapColors(change) {
    const root = document.documentElement;
    root.classList.add("is-swapping");
    change();
    void root.offsetWidth; // draws the new colors with no transition
    root.classList.remove("is-swapping");
  }
  globalThis.matchMedia?.("(prefers-color-scheme: dark)").addEventListener("change", () => swapColors(() => {}));

  // ---------------------------------------------------------------- saved settings

  /**
   * Settings: `theme` ("system", "light", "dark"), `sidebar` ("full", "hidden") and `view`, the names of the view options
   * that are on, with spaces between them. `shows(name)` and `show(name, isOn)` read and change one of those.
   *
   * The current value is on <html> as `data-theme`, `data-sidebar` and `data-view`, and CSS reads it
   * there. The live server puts the saved values there when it sends the page. The offline report has no server, so it
   * reads localStorage. The native window clears localStorage when it closes, so the live app must call `connect`.
   */
  const prefs = (() => {
    const KNOWN = { theme: ["system", "light", "dark"], sidebar: ["full", "hidden"], view: ["list side"] }; // default first
    const VIEW = ["runs", "list", "side", "pinned", "chart", "flips", "think", "stats"]; // VIEW_OPTIONS in storage.py has the same names
    const data = globalThis.document?.documentElement.dataset ?? {}; // the tests load this file without a page
    const values = {};
    const listeners = new Set();
    let request = null;
    let unsaved = {};
    let isSaving = false;

    const inView = (value) => VIEW.filter((name) => value.split(" ").includes(name)).join(" ");
    const known = (key, value) => (key === "view" ? (typeof value === "string" ? inView(value) : undefined) : KNOWN[key].includes(value) ? value : undefined);
    // Storage can be missing or blocked (private window, file page), so each access can fail.
    const stored = (key) => { try { return localStorage.getItem(`difflens.${key}`); } catch { return null; } };
    const store = (key, value) => { try { localStorage.setItem(`difflens.${key}`, value); } catch { /* The setting lasts until the page closes. */ } };

    for (const key of Object.keys(KNOWN)) {
      values[key] = known(key, data[key]) ?? known(key, stored(key)) ?? KNOWN[key][0];
      data[key] = values[key];
    }

    /** Send the unsaved settings, one request at a time, so an old value never replaces a newer one. */
    async function save() {
      const send = request ?? FL.api;
      if (!send || isSaving) return;
      isSaving = true;
      while (Object.keys(unsaved).length) {
        const updates = unsaved;
        unsaved = {};
        try {
          await send("/api/prefs", { method: "PUT", body: updates });
        } catch (err) {
          unsaved = { ...updates, ...unsaved }; // the next change or `connect` tries again
          console.warn("DiffLens could not save the settings.", err);
          break;
        }
      }
      isSaving = false;
    }

    return {
      get: (key) => values[key],
      all: () => ({ ...values }),
      set(key, value) {
        if (!KNOWN[key] || known(key, value) !== value) throw new RangeError(`Unknown setting: ${key} = ${value}`);
        if (values[key] === value) return;
        values[key] = value;
        if (key === "theme") swapColors(() => { data[key] = value; });
        else data[key] = value;
        store(key, value);
        if (key === "theme") FL.desktop?.setTheme?.(value);
        listeners.forEach((fn) => fn(key, value));
        unsaved[key] = value;
        save();
      },
      /** Whether a view option is on. */
      shows: (name) => values.view.split(" ").includes(name),
      show(name, isOn) { prefs.set("view", inView(isOn ? `${values.view} ${name}` : values.view.split(" ").filter((other) => other !== name).join(" "))); },
      /** From dark to light or back, so each click shows a change. "system" stays in the command palette. */
      flipTheme() {
        const isDark = values.theme === "system" ? matchMedia("(prefers-color-scheme: dark)").matches : values.theme === "dark";
        prefs.set("theme", isDark ? "light" : "dark");
      },
      /** Save to the server from now on. `api(path, { method, body })` must add the session token and reject on failure. */
      connect(api) { request = api; save(); },
      /** Call `fn(key, value)` after each change. Returns a function that stops it. */
      subscribe(fn) { listeners.add(fn); return () => listeners.delete(fn); },
    };
  })();

  return {
    h, s, fill, icon, ICONS, isNum, num, signed, kl, pct, arrows, plural, tokenText, hubName, modelName, timeAgo, duration,
    chip, kbd, tokenChip, segmented, diffText, showTip, hideTip, copyText, isTyping, shortcut, isCommand, timing, glide, leave, comeBack, prefs,
  };
})();
