"use strict";

/*
 * Model picker: one field that searches models, goes through folders, and accepts a typed path, org/model or host:path.
 *
 * Closed, the field shows the name of the model and a line of facts. Open, it is a combobox: the text box keeps the
 * focus, and `aria-activedescendant` names the marked row. `FL.models` has the texts about a model.
 */
FL.ICONS.machine = "M2.5 3.5h11v7h-11zM8 10.5V13M5.5 13h5";

FL.models = (() => {
  const HF_URL = /^\w+:\/\/huggingface\.co\/([^/\s]+\/[^/?#\s]+)(?:\/tree\/([^/?#\s]+))?.*$/;
  // The same rules as `parse_model_ref` in specs.py.
  const SSH_URL = /^(ssh:\/\/([^/\s]+)\/)(.*)$/;
  const HOST_PATH = /^(((?:[\w.-]+@)?[A-Za-z0-9][\w.-]+):)(?!\/\/)(.*)$/;
  const LOCAL_PATH = /^(?:[~/]|\.\.?(?:\/|$))/;
  const HUB_NAME = /^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*(?:@\S+)?$/;

  /** Split a path into the machine, the text before the path, and the path. Returns null for a name. */
  function parsePath(text) {
    const remote = text.match(SSH_URL) || text.match(HOST_PATH);
    if (remote) return { host: remote[2], prefix: remote[1], path: remote[3] };
    return LOCAL_PATH.test(text) ? { host: "local", prefix: "", path: text } : null;
  }

  /** The machine that has the files of a model, or null for a Hugging Face name, which works on any machine. */
  const hostOf = (ref) => parsePath(ref)?.host ?? null;

  const shortPath = (path) => path.replace(/^\/(?:Users|home)\/[^/]+(?=\/|$)/, "~");

  /** Where a model is: its owner on Hugging Face, or its parent folder. */
  function place(ref, repo) {
    const name = repo || (hostOf(ref) === null ? ref : null);
    if (name) return name.split("/")[0];
    const { host, path } = parsePath(ref);
    const folder = shortPath(path).replace(/\/+$/, "").replace(/\/?[^/]*$/, "");
    return host === "local" ? folder || "/" : [host, folder].filter(Boolean).join(":");
  }

  /** The end of a place, from the first folder that differs from `others`, the places of models with the same name. */
  function ownPlace(text, others = []) {
    const parts = text.split("/");
    const starts = others.filter((x) => x !== text).map((other) => parts.findIndex((part, i) => part !== other.split("/")[i])).filter((i) => i >= 0);
    return parts.slice(Math.min(parts.length - 1, ...starts)).join("/");
  }

  /** A long place without its first folders. The last two stay, and all that `ownPlace` has. */
  function nearPlace(text, others) {
    const parts = text.split("/");
    const start = Math.min(parts.length - 2, parts.length - ownPlace(text, others).split("/").length);
    if (start < 2) return text;
    return `${text.match(/^[^/]+:/)?.[0] ?? ""}…/${parts.slice(start).join("/")}`;
  }

  /** The line under a name. */
  function factLine(list, text, others) {
    return [
      list.length > 0 && FL.h("span", { class: "truncate" }, list.join(" · ")),
      text && FL.h("span", { class: "place truncate" }, list.length > 0 && "· ", nearPlace(text, others)),
    ];
  }

  function size(bytes) {
    if (!bytes) return null;
    if (bytes < 1000) return FL.plural(bytes, "byte");
    const [value, unit] = bytes >= 1e9 ? [bytes / 1e9, "GB"] : bytes >= 1e6 ? [bytes / 1e6, "MB"] : [bytes / 1e3, "KB"];
    return `${value.toFixed(value < 10 ? 1 : 0)} ${unit}`;
  }

  const PROBLEMS = {
    missing: "No folder at this path", file: "This is a file. Choose its folder", not_a_model: "No model in this folder",
    bad_config: "The config file can’t be read", no_weights: "No weights in this folder", partial: "Some weight files are missing",
  };
  /** What stops a model from loading, or null. A cached model with missing files downloads them. */
  const problem = (model) => (model?.kind === "hf_hub" ? null : PROBLEMS[model?.state] || null);

  const params = (billions) => (billions ? `${billions < 1 ? `${Math.round(billions * 1000)}M` : `${FL.num(billions, 1)}B`} parameters` : null);

  /**
   * The facts that tell one model from another, as short texts. Adapters of one base have the same size and layers, so
   * they get the base and the rank. The rest goes in the hover text.
   */
  function facts(model) {
    return [
      ...(model.is_lora ? [`Adapter${model.base ? ` on ${FL.modelName(model.base)}` : ""}`, model.rank && `rank ${model.rank}`]
        : [model.model_type, size(model.size_bytes) || params(model.params_b)]),
      model.kind === "hf_hub" && { not_downloaded: "Not downloaded", partial: "Partly downloaded", no_weights: "Weights not downloaded" }[model.state],
    ].filter(Boolean);
  }

  /** A Hugging Face model as another machine sees it. The size and the download are facts about this one. */
  const elsewhere = (model) => (model.kind === "hf_hub" ? { ...model, state: "unknown", size_bytes: null } : model);

  /** An SSH error in one short line, with the original as `detail`. */
  function sshProblem(host, detail) {
    const isOffline = /^ssh:|connection (?:refused|closed|reset|timed out)|timed out|could not resolve|no route to host|permission denied \(|host key/i.test(detail);
    return { text: isOffline ? `Can’t reach ${host}` : `${host} gave an error`, detail };
  }

  return { HF_URL, HUB_NAME, parsePath, hostOf, shortPath, place, ownPlace, nearPlace, factLine, size, params, problem, facts, elsewhere, sshProblem };
})();

FL.ModelPicker = class ModelPicker {
  static RECENT = 5; // more would push the other groups out of the first view
  static count = 0;

  /**
   * `source` has the lists: `models(picker)`, `hosts()`, `hostName(host)`, `takenBy(ref, picker)`, `reload()` and
   * `api(path)`. `limit(picker)` is the machine that the other model needs, or null. It leaves out models on other machines.
   * `onPick(ref)` gets each new choice, and `onEnter()` runs for Enter on a closed field that has a model.
   * An `isOptional` field has a button that empties it.
   */
  constructor({ label, source, placeholder = "Choose a model", hint = "Search, or type a folder, org/model, or host:path", isOptional = false, onPick, onEnter }) {
    const { h, icon } = FL;
    Object.assign(this, { label, source, placeholder, hint, onPick, onEnter });
    this.id = `picker-${++ModelPicker.count}`;
    this.ref = "";
    this.facts = { line: [], isBad: false }; // what `show` got for the line under the name
    this.isOpen = false;
    this.isTyped = false; // the text comes from the keyboard or a paste, and not from a click on a folder
    this.view = "models"; // or "hosts"
    this.folders = new Map(); // answers of /browse while the list is open
    this.described = new Map(); // answers of /api/models/describe while the list is open
    this.rows = [];
    this.at = -1;

    this.input = h("input", {
      class: "picker-input", role: "combobox", "aria-label": label, "aria-expanded": "false", "aria-controls": `${this.id}-list`, "aria-autocomplete": "list",
      "aria-describedby": `${this.id}-facts`, placeholder, spellcheck: "false", autocomplete: "off", autocapitalize: "off",
    });
    this.factsLine = h("div", { class: "picker-facts", id: `${this.id}-facts` }, hint);
    this.copyButton = h("button", { type: "button", class: "btn btn-icon picker-copy", hidden: true, onclick: () => this.copy() }, icon("copy"));
    this.clearButton = isOptional && h("button", { type: "button", class: "btn btn-icon", title: "Clear", "aria-label": `Clear ${label}`, hidden: true, onclick: () => this.pick("") }, icon("close"));
    this.field = h("div", { class: "picker-field" },
      h("div", { class: "picker-text" }, this.input, this.factsLine), this.copyButton, this.clearButton, icon("updown", "picker-arrow"));
    this.message = h("div", { class: "picker-message", role: "status", hidden: true });
    this.scroller = h("div", { class: "picker-scroll", role: "presentation" });
    this.actions = h("div", { class: "picker-actions", role: "group", "aria-label": "More" });
    this.list = h("div", { id: `${this.id}-list`, role: "listbox", "aria-label": label }, this.scroller, this.actions);
    this.panel = h("div", { class: "picker-panel", hidden: true }, this.message, this.list);
    this.el = h("div", { class: "picker" }, this.field, this.panel);
    this.bind();
  }

  bind() {
    const { input, field, panel } = this;
    field.addEventListener("click", (ev) => {
      if (ev.target.closest("button") || ev.detail > 1) return;
      // A click on the text box closes the list, too, if there is no text to edit. A list that opened by itself stays for
      // the first click, because that click wants it open.
      const isDone = ev.target !== input || (input.value === "" && this.isClicked);
      if (!this.isOpen) this.open(); else if (isDone) this.close();
      this.isClicked = true;
      input.focus();
    });
    input.addEventListener("focus", () => { if (!this.isOpen) input.select(); });
    input.addEventListener("input", () => {
      const text = input.value.replace(FL.models.HF_URL, (_, name, revision) => (revision ? `${name}@${revision}` : name));
      if (text !== input.value) input.value = text;
      this.isTyped = true;
      this.view = "models";
      if (this.isOpen) this.draw(); else this.open(input.value);
    });
    input.addEventListener("keydown", (ev) => this.onKey(ev));
    input.addEventListener("copy", (ev) => {
      if (this.isOpen || !this.ref) return; // the closed field shows a name, but the path is what is useful
      ev.preventDefault();
      ev.clipboardData.setData("text/plain", this.ref);
    });
    this.el.addEventListener("focusout", () => { if (document.hasFocus()) this.leave(); }); // another app in front changes nothing
    // The text box keeps the focus.
    this.el.addEventListener("mousedown", (ev) => { if (ev.target !== input) ev.preventDefault(); });
    panel.addEventListener("click", (ev) => {
      const row = this.rows[ev.target.closest("[role=option]")?.dataset.index];
      if (row) ModelPicker.ignoreRepeat();
      if (row) (ev.target.closest(".picker-into") ? row.into : row.run)();
    });
    panel.addEventListener("pointermove", (ev) => {
      const index = ev.target.closest("[role=option]")?.dataset.index;
      if (index !== undefined && Number(index) !== this.at) this.mark(Number(index), false);
    });
  }

  /**
   * Drop the second half of a double click on a row. By then the row is gone, and something else is under the pointer: the
   * list of the other model, or a button of the page.
   */
  static ignoreRepeat() {
    const done = new AbortController();
    const drop = (ev) => {
      if (ev.detail < 2) { done.abort(); return; }
      ev.preventDefault();
      ev.stopPropagation();
    };
    for (const type of ["mousedown", "click", "dblclick"]) window.addEventListener(type, drop, { capture: true, signal: done.signal });
  }

  onKey(ev) {
    if (ev.isComposing) return;
    const { input } = this;
    if (!this.isOpen) {
      if (ev.key === "Enter") {
        ev.preventDefault();
        if (this.ref) this.onEnter?.(); else this.open();
      } else if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
        ev.preventDefault();
        this.open();
      }
      return;
    }
    const step = { ArrowDown: 1, ArrowUp: -1, PageDown: 8, PageUp: -8 }[ev.key];
    if (step && !ev.metaKey && !ev.altKey) {
      ev.preventDefault();
      this.move(step);
    } else if (ev.key === "Enter") {
      ev.preventDefault();
      if (this.rows[this.at]) this.rows[this.at].run(); else if (this.typedRef()) this.pick(this.typedRef());
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      ev.stopPropagation();
      this.close();
      input.select();
    } else if (ev.key === "Tab" && !ev.shiftKey && this.rows[this.at]?.complete) {
      ev.preventDefault();
      this.rows[this.at].complete();
    }
  }

  // ---------------------------------------------------------------- the closed field

  nameOf(ref) { return ref ? FL.modelName(ref) : ""; }

  /** True for an entry of a folder that is a choice. Another one opens. */
  isChoice(entry) { return Boolean(entry.is_checkpoint); }

  get value() { return this.ref; }
  set value(ref) { this.show(ref); }

  /** Show a model. `line` goes under the name, `more` is only in the hover text, and `isBad` marks a problem. */
  show(ref, line = [], { isBad = false, more = [] } = {}) {
    const { input } = this;
    this.ref = ref;
    const name = this.nameOf(ref);
    this.field.title = [ref, more.join(" · ")].filter(Boolean).join("\n");
    this.el.classList.toggle("is-filled", Boolean(ref));
    this.copyButton.hidden = !ref;
    const what = FL.models.parsePath(ref) || !FL.models.HUB_NAME.test(ref) ? "path" : "name";
    this.copyButton.title = `Copy the ${what}`;
    this.copyButton.setAttribute("aria-label", `Copy the ${what} of ${this.label}`);
    if (this.clearButton) this.clearButton.hidden = !ref;
    input.placeholder = this.isOpen && name ? name : this.placeholder;
    if (!this.isOpen && input.value !== name) input.value = name;
    this.facts = { line, isBad };
    this.showFacts();
  }

  /** The line under the name is about the chosen model, so with other text in the box it is the hint. */
  showFacts() {
    const { line, isBad } = this.facts;
    const isShown = Boolean(this.ref) && !(this.isOpen && this.input.value);
    FL.fill(this.factsLine, isShown ? line : this.hint);
    this.factsLine.classList.toggle("is-bad", isShown && isBad);
  }

  async copy() {
    const isCopied = await FL.copyText(this.ref);
    FL.fill(this.copyButton, FL.icon(isCopied ? "check" : "alert"));
    setTimeout(() => FL.fill(this.copyButton, FL.icon("copy")), 1200);
  }

  focus() { this.input.focus(); }

  // ---------------------------------------------------------------- open and close

  open(text = "") {
    if (this.isOpen) return;
    this.isOpen = true;
    this.isClicked = false;
    this.view = "models";
    this.isTyped = text !== "";
    this.folders.clear();
    this.described.clear();
    const { input, panel, el } = this;
    if (input.value !== text) input.value = text;
    input.placeholder = this.nameOf(this.ref) || this.placeholder;
    input.setAttribute("aria-expanded", "true");
    el.classList.add("is-open");
    if (panel.classList.contains("is-leaving")) FL.comeBack(panel); else panel.hidden = false;
    this.draw();
    this.source.reload();
    this.whileOpen = new AbortController();
    window.addEventListener("resize", () => this.fit(), { signal: this.whileOpen.signal });
    this.fit();
    if (document.activeElement !== input) input.focus();
  }

  /** Give the list the space under the field. In a very short window the page scrolls to it. */
  fit() {
    const room = innerHeight - this.field.getBoundingClientRect().bottom - 20;
    this.panel.style.maxHeight = `${Math.max(220, Math.min(420, room))}px`;
    if (room < 220) this.panel.scrollIntoView({ block: "nearest" });
  }

  close() {
    if (!this.isOpen) return;
    this.isOpen = false;
    this.whileOpen.abort();
    this.turn = null; // drop late answers
    clearTimeout(this.timer);
    // It is closed at once. Only the panel stays for its way out.
    FL.leave(this.panel).then((isOut) => {
      if (!isOut) return; // it is open again
      this.panel.hidden = true;
      this.panel.classList.remove("is-leaving");
    });
    this.el.classList.remove("is-open");
    this.input.setAttribute("aria-expanded", "false");
    this.input.removeAttribute("aria-activedescendant");
    this.input.placeholder = this.placeholder;
    this.input.value = this.nameOf(this.ref);
    this.showFacts();
  }

  /** The user went to another control. A path or a name that was typed in full is a choice. Search words are not. */
  leave() {
    if (!this.isOpen) return;
    const ref = this.isTyped ? this.typedRef() : null;
    this.close();
    if (ref && ref !== this.ref) this.onPick(ref);
  }

  pick(ref) {
    this.close();
    this.focus();
    this.onPick(ref);
  }

  /** The typed text as a model, or null if it is a search, the top of a disk, or a folder that is known to have no model. */
  typedRef() {
    const text = this.input.value.trim();
    const where = FL.models.parsePath(text);
    if (!where) return FL.models.HUB_NAME.test(text) ? text : null;
    if (/^(?:|~|\/|\.\.?)\/?$/.test(where.path)) return null;
    const ref = text.replace(/(.)\/+$/, "$1");
    return this.isPlainFolder(ref) ? null : ref;
  }

  isPlainFolder(ref) {
    const { folder, name } = ModelPicker.split(FL.models.parsePath(ref).path);
    const entry = this.folders.get(FL.models.parsePath(ref).prefix + folder)?.entries?.find((e) => e.name === name);
    return Boolean(entry && !this.isChoice(entry));
  }

  /** The folder of a path with its last slash, and the name after it. */
  static split(path) {
    if (path === "~" || path === "." || path === "..") return { folder: `${path}/`, name: "" };
    const at = path.lastIndexOf("/") + 1;
    return { folder: path.slice(0, at), name: path.slice(at) };
  }

  // ---------------------------------------------------------------- the list

  /** Draw the list again if it is open, because the models or hosts changed. */
  refresh() { if (this.isOpen) this.draw({ keep: true }); }

  /** Put `text` in the box, as if a folder was opened. */
  go(text) {
    this.isTyped = false;
    this.view = "models";
    this.input.value = text;
    this.draw();
    this.input.scrollLeft = this.input.scrollWidth;
  }

  draw({ keep = false } = {}) {
    const text = this.input.value.trim();
    const where = FL.models.parsePath(text);
    const isKnown = where && this.source.hosts().some((x) => x.host === where.host);
    const marked = keep ? this.rows[this.at]?.key : undefined;
    this.turn = {};
    clearTimeout(this.timer);
    this.showFacts();
    const { message = null, isBad = false, groups, first = groups.some((g) => g.rows.length) ? 0 : -1 } = this.view === "hosts" ? this.hostGroups() : isKnown ? this.folderGroups(where) : this.searchGroups(text, where);
    this.say(message, isBad);
    this.render(groups);
    const again = marked === undefined ? -1 : this.rows.findIndex((row) => row.key === marked);
    this.mark(again >= 0 ? again : first);
  }

  /** Show a line above the list. `message` is a text, or `{ text, detail }` with a detail that opens on a click. */
  say(message, isBad = false) {
    const { h, icon } = FL;
    FL.fill(this.message, message && [isBad && icon("alert"), message.detail
      ? h("details", null, h("summary", null, message.text, icon("chevron", "twist")), h("p", { class: "finding-text" }, message.detail)) : message]);
    this.message.hidden = !message;
    this.message.classList.toggle("is-bad", isBad);
  }

  render(groups) {
    const { h } = FL;
    const actions = this.actionRows();
    this.rows = [...groups.flatMap((g) => g.rows), ...actions];
    this.places = new Map(); // of the rows that share a name
    for (const { name, place } of this.rows) if (place) this.places.set(name, [...(this.places.get(name) || []), place]);
    let index = 0;
    const draw = (row) => this.rowElement(row, index++);
    FL.fill(this.scroller, groups.filter((g) => g.rows.length).map(({ title, rows }) => (title
      ? h("div", { role: "group", "aria-label": title }, h("div", { class: "picker-group", "aria-hidden": "true" }, title), rows.map(draw)) : rows.map(draw))));
    FL.fill(this.actions, actions.map(draw));
    this.scroller.scrollTop = 0;
  }

  rowElement(row, index) {
    const { h, icon } = FL;
    const props = { role: "option", id: `${this.id}-${index}`, "data-index": index, "aria-selected": String(Boolean(row.isChosen)), title: row.title };
    if (row.isAction) return h("div", { class: "picker-action", ...props }, icon(row.icon), row.name);
    return h("div", { class: "picker-row", ...props },
      row.icon && icon(row.icon),
      h("div", { class: "picker-row-text" },
        h("div", { class: "picker-row-name truncate" }, row.name),
        (row.facts?.length > 0 || row.place) && h("div", { class: "picker-facts" }, FL.models.factLine(row.facts, row.place, this.places.get(row.name)))),
      row.takenBy && h("span", { class: `side is-${row.takenBy}`, title: `Model ${row.takenBy.toUpperCase()}` }, row.takenBy.toUpperCase()),
      row.when && h("span", { class: "tag" }, row.when),
      row.isChosen && icon("check", "picker-check"),
      row.into && h("span", { class: "picker-into", title: "Open this folder", "aria-hidden": "true" }, icon("chevron")));
  }

  mark(index, canScroll = true) {
    const { list, input } = this;
    list.querySelector(".is-at")?.classList.remove("is-at");
    this.at = index < 0 ? -1 : Math.min(index, this.rows.length - 1);
    const row = this.at >= 0 && list.querySelector(`[data-index="${this.at}"]`);
    if (!row) { input.removeAttribute("aria-activedescendant"); return; }
    row.classList.add("is-at");
    if (canScroll) row.scrollIntoView({ block: "nearest" });
    input.setAttribute("aria-activedescendant", row.id);
  }

  /** One step goes round at both ends, so the actions at the bottom are one key away. */
  move(step) {
    const last = this.rows.length - 1;
    const to = this.at + step;
    this.mark(Math.abs(step) === 1 ? (to < 0 ? last : to > last ? 0 : to) : Math.max(0, Math.min(last, to)));
  }

  // ---------------------------------------------------------------- rows

  modelRow(entry) {
    const { models, timeAgo } = FL;
    const model = this.isRemote ? models.elsewhere(entry) : entry;
    const when = model.last_used ? timeAgo(model.last_used) : model.kind === "local" && !model.repo && model.saved_at ? `saved ${timeAgo(model.saved_at)}` : "";
    const problem = models.problem(model);
    return {
      key: model.ref, name: FL.modelName(model.ref), title: model.ref, facts: [...models.facts(model), problem].filter(Boolean), place: models.place(model.ref, model.repo), when,
      isChosen: model.ref === this.ref, takenBy: this.source.takenBy(model.ref, this), run: () => this.pick(model.ref),
    };
  }

  actionRows() {
    const hosts = this.source.hosts().filter((x) => x.host !== "local");
    const where = FL.models.parsePath(this.ref);
    return [
      { name: "Choose folder…", icon: "folder", run: () => this.chooseFolder() },
      hosts.length > 0 && { name: hosts.length === 1 ? `Folders on ${hosts[0].host}` : "SSH machines", icon: "machine", run: () => (hosts.length === 1 ? this.go(`${hosts[0].host}:~/`) : this.showHosts()) },
      where && { name: "Edit current path", icon: "note", run: () => { this.go(this.ref); this.isTyped = true; } },
    ].filter(Boolean).map((row) => ({ ...row, key: row.name, isAction: true }));
  }

  hostRow({ host }) { return { key: `${host}:`, name: host, icon: "machine", facts: ["Go through its folders over SSH"], run: () => this.go(`${host}:~/`) }; }

  showHosts() {
    this.view = "hosts";
    this.input.value = "";
    this.draw();
  }

  hostGroups() { return { groups: [{ title: "SSH machines", rows: this.source.hosts().filter((x) => x.host !== "local").map((x) => this.hostRow(x)) }] }; }

  /** The system dialog only sees this machine. A browser has no such dialog, so there the list shows the folders. */
  async chooseFolder() {
    const where = FL.models.parsePath(this.ref);
    const parent = where?.host === "local" ? ModelPicker.split(where.path.replace(/\/+$/, "")).folder : this.constructor.lastFolder || "~/";
    if (!FL.desktop.available) { this.go(parent); return; }
    this.close();
    try {
      const chosen = await FL.desktop.pickDirectory(`Choose ${this.label}`, parent);
      if (chosen) this.pick(chosen); else this.focus();
    } catch (err) {
      this.open();
      this.say(`The system folder dialog did not open. ${err.message || err}`, true);
    }
  }

  // ---------------------------------------------------------------- search

  /** All models in groups, or the ones that match each word of `text`. `where` is set for a machine that is not in the SSH config. */
  searchGroups(text, where) {
    const models = this.source.models(this);
    const limit = this.source.limit(this);
    this.isRemote = limit !== null && limit !== "local";
    const note = models.length < this.source.models().length ? `Only models that ${this.source.hostName(limit)} can use, because the other model is there.` : null;
    if (!text) return this.allGroups(models, note);
    const words = text.toLowerCase().split(/\s+/);
    const isExact = where || FL.models.HUB_NAME.test(text);
    const found = [];
    for (const model of models) {
      const name = FL.modelName(model.ref).toLowerCase();
      const all = `${name} ${model.ref} ${model.repo || ""} ${model.model_type || ""} ${model.is_lora ? "adapter lora" : ""}`.toLowerCase();
      if (!words.every((w) => all.includes(w))) continue;
      const isSame = model.ref === text || model.repo === text;
      found.push([isSame ? 0 : name.startsWith(words[0]) ? 1 : words.every((w) => name.includes(w)) ? 2 : 3, model]);
    }
    found.sort((a, b) => a[0] - b[0]); // stable, so the last used stay first
    const hosts = where ? [] : this.source.hosts().filter((x) => x.host !== "local" && words.every((w) => x.host.toLowerCase().includes(w)));
    // A full name is a choice of its own, unless the first row already is that model. One word can be a folder.
    const canUse = isExact ? found[0]?.[0] !== 0 : !found.length && !hosts.length && words.length === 1;
    const typed = canUse && this.typedRow(text, where, Boolean(isExact));
    const rows = [...found.map(([, m]) => this.modelRow(m)), ...hosts.map((x) => this.hostRow(x))];
    return {
      message: rows.length || typed ? note : `No model here matches “${text}”. Type org/model to use one from Hugging Face.`,
      groups: [{ rows: typed ? [typed, ...rows] : rows }],
      // Enter does not pick the model of the other side, unless its full name was typed.
      first: typed || isExact || !rows.length ? undefined : Math.max(0, rows.findIndex((row) => !row.takenBy)),
    };
  }

  allGroups(models, note) {
    const recent = models.filter((m) => m.last_used).slice(0, ModelPicker.RECENT);
    const rest = models.filter((m) => !recent.includes(m));
    const isHere = (m) => m.kind !== "ssh";
    const groups = [
      ["Recent", recent], [this.isRemote ? "From Hugging Face" : `On ${this.source.hostName("local").replace(/^This/, "this")}`, rest.filter((m) => isHere(m) && !m.is_lora)],
      ["Adapters", rest.filter((m) => isHere(m) && m.is_lora)], ["On SSH machines", rest.filter((m) => !isHere(m))],
    ].map(([title, list]) => ({ title, rows: list.map((m) => this.modelRow(m)) }));
    const rows = groups.flatMap((g) => g.rows);
    const chosen = rows.findIndex((row) => row.isChosen);
    return {
      message: models.length || note ? note : "No models found on this machine. Choose a folder, or type org/model to use one from Hugging Face.",
      groups, first: chosen >= 0 ? chosen : Math.max(0, rows.findIndex((row) => !row.takenBy)),
    };
  }

  /** What this machine knows about the typed text, or undefined until the answer comes. The list then draws again. */
  lookUp(text) {
    if (!this.described.has(text)) {
      const { turn } = this;
      this.timer = setTimeout(async () => {
        const answer = await this.source.api(`/api/models/describe?ref=${encodeURIComponent(text)}`).catch(() => ({ kind: "error" }));
        this.described.set(text, answer);
        if (turn === this.turn) this.draw({ keep: true });
      }, 120);
    }
    return this.described.get(text);
  }

  /** The row for a name that was typed in full. Returns null while it is not known if a single word is a folder. */
  typedRow(text, where, isExact) {
    const known = where ? { kind: "ssh" } : this.lookUp(text);
    const isFolder = known?.kind === "local";
    if (!isExact && (!isFolder || known.state === "missing")) return null;
    const { models } = FL;
    const facts = !known ? ["From Hugging Face"] : where ? [`On ${where.host}. It is checked after you pick it`]
      : isFolder ? [...models.facts(known), models.problem(known)] : ["From Hugging Face", ...models.facts(this.isRemote ? models.elsewhere(known) : known)];
    return { key: "typed", name: `Use ${isFolder ? models.shortPath(known.ref) : text}`, icon: isFolder ? "folder" : "plus", title: isFolder ? known.ref : text, facts: facts.filter(Boolean), run: () => this.pick(isFolder ? known.ref : text) };
  }

  // ---------------------------------------------------------------- folders

  /** The folders at a typed path. The part after the last slash filters them. */
  folderGroups({ host, prefix, path }) {
    const { models } = FL;
    const { folder, name } = ModelPicker.split(path);
    const base = prefix + folder;
    const here = `${host === "local" ? "" : `${host}:`}${models.shortPath(folder.replace(/(.)\/$/, "$1")) || "~"}`;
    const listing = this.folders.get(base);
    if (!listing) {
      this.readFolder(base, host, folder || "~");
      return { message: `Reading ${here}`, groups: [] };
    }
    if (host === "local") this.constructor.lastFolder = folder;

    if (listing.error) {
      const ref = this.typedRef();
      return { message: host === "local" ? listing.error : models.sshProblem(host, listing.error), isBad: true, groups: [{ rows: ref ? [this.useRow(ref, ["The folder could not be read"], `Use ${ref}`)] : [] }] };
    }
    if (listing.exists === false) {
      const near = listing.nearest.replace(/\/?$/, "/");
      const open = { key: "near", name: `Open ${models.shortPath(listing.nearest)}`, icon: "folder", title: listing.nearest, run: () => this.go(near) };
      return { message: `There is no folder ${here}`, isBad: true, groups: [{ rows: [open] }] };
    }

    const typed = name.toLowerCase();
    const shown = listing.entries.filter((e) => name.startsWith(".") || !e.name.startsWith("."));
    const starts = shown.filter((e) => e.name.toLowerCase().startsWith(typed));
    const matches = starts.length ? starts : shown.filter((e) => e.name.toLowerCase().includes(typed));
    matches.sort((a, b) => (b.name === name) - (a.name === name) || this.isChoice(b) - this.isChoice(a) || a.name.localeCompare(b.name, undefined, { numeric: true }));
    const rows = matches.map((entry) => this.folderRow(entry, base, name));
    if (!name) return this.openFolder({ listing, prefix, folder, rows });
    return rows.length ? { groups: [{ rows }] } : this.noFolder({ listing, host, path, base, name, here });
  }

  useRow(ref, facts, title) { return { key: "typed", name: title, icon: "plus", title: ref, facts, run: () => this.pick(ref) }; }

  /** One folder in the list. A model is a choice, and its arrow goes into it. Another folder opens. */
  folderRow(entry, base, typed) {
    const { models } = FL;
    const ref = base + entry.name;
    const into = () => this.go(`${ref}/`);
    const row = { key: ref, name: entry.name, title: ref, isChosen: ref === this.ref, takenBy: this.source.takenBy(ref, this), complete: typed && entry.name !== typed ? into : null };
    if (!entry.is_checkpoint) return { ...row, icon: "folder", facts: [], run: into };
    return {
      ...row, icon: "layers", when: entry.saved_at ? `saved ${FL.timeAgo(entry.saved_at)}` : "", run: () => this.pick(ref), into,
      facts: [...models.facts({ ...entry, kind: "local" }), models.problem(entry), !entry.state && !entry.is_lora && "Model"].filter(Boolean),
    };
  }

  /** The list for a path that ends with a slash: the folder itself if it can be a model, the way up, and what is inside. */
  openFolder({ listing, prefix, folder, rows }) {
    const { models } = FL;
    const self = (prefix + folder).replace(/(.)\/$/, "$1");
    // Another machine does not describe the open folder, but the list of its parent does, if it was open before.
    const up = ModelPicker.split(folder.slice(0, -1));
    const entry = this.folders.get(prefix + up.folder)?.entries?.find((e) => e.name === up.name);
    const facts = listing.folder || (entry?.is_checkpoint ? { ...entry, kind: "ssh" } : null);
    const isModel = Boolean(facts && facts.state !== "not_a_model" && (facts.is_lora || facts.model_type || entry?.is_checkpoint));
    const isRoot = /^(?:|~|\/|\.\.?)\/?$/.test(folder);
    const use = !isRoot && facts?.state !== "not_a_model"
      && this.useRow(self, isModel ? [facts.is_lora ? null : "This is a model", ...models.facts(facts), models.problem(facts)].filter(Boolean) : [], "Use this folder");
    const parent = folder !== "/" && { key: "up", name: "Parent folder", icon: "up", run: () => this.go(prefix + ModelPicker.parentOf(folder)) };
    const top = [isModel && use, parent].filter(Boolean);
    return {
      message: rows.length || isRoot || isModel ? null : listing.exists ? "No folders inside" : "No folders inside, or the path does not exist",
      groups: [{ rows: [...top, ...rows, !isModel && use].filter(Boolean) }], first: isModel || !rows.length ? 0 : top.length,
    };
  }

  /** The answer for a name that no folder has. It can be a file, and only this machine can say so. */
  noFolder({ listing, host, path, base, name, here }) {
    const known = host === "local" ? this.lookUp(path) : { state: "missing" };
    if (!known) return { groups: [] };
    if (known.state !== "file") return { message: `There is no folder “${name}” in ${here}`, isBad: true, groups: [] };
    const isModel = listing.folder && !["not_a_model", "unknown"].includes(listing.folder.state);
    const parent = base.replace(/(.)\/$/, "$1");
    const rows = isModel ? [this.useRow(parent, FL.models.facts(listing.folder), `Use ${FL.models.shortPath(parent)}`)] : [];
    return { message: `“${name}” is a file. Choose the folder of the model.`, isBad: !isModel, groups: [{ rows }] };
  }

  static parentOf(folder) {
    return /^(?:|~|(?:.*\/)?\.\.?)\/$/.test(folder) ? `${folder}../` : folder.replace(/[^/]*\/$/, "") || (folder.startsWith("/") ? "/" : "~/");
  }

  browseUrl(host, path) { return `/api/hosts/${encodeURIComponent(host)}/browse?path=${encodeURIComponent(path)}`; }

  async readFolder(base, host, path) {
    if (this.reading?.has(base)) return;
    (this.reading ??= new Set()).add(base);
    let listing;
    try {
      listing = await this.source.api(this.browseUrl(host, path));
    } catch (err) {
      listing = { error: err.message };
    }
    this.reading.delete(base);
    this.folders.set(base, listing);
    this.refresh();
  }
};
