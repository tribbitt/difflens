"use strict";

/*
 * New comparison: two models or two eval files, the prompts, and the setup check.
 *
 * `app` gives it `api(path, options)`, `notify(text, kind)`, `openRun(id)` and `onMode(mode)`. The app owns the
 * host list and calls `setHosts`. Two modes share the page: "checkpoints" and "results".
 */
FL.Launcher = class Launcher {
  /** Names of the prompt kinds in the smoke pack. */
  static KINDS = {
    json: "JSON output", format: "Following a format", math: "Math", code: "Code", instruction: "Instructions", factual: "Facts",
    overrefusal: "Safe questions", extraction: "Extracting data", reasoning: "Reasoning", tool_format: "Tool calls",
    code_debug: "Debugging", conciseness: "Short answers", planning: "Planning",
  };
  static MAX_PICKS = 4; // chips in one card. The menu in the input has all recent models.
  static MAX_PAIRS = 2; // more would cut the names

  constructor(root, dialog, app) {
    this.root = root;
    this.app = app;
    this.dialog = dialog;
    this.mode = "checkpoints";
    this.hosts = [{ host: "local", kind: "local", gpus: [] }];
    this.localName = "This computer";
    this.gpus = [];
    this.recent = [];
    this.runs = [];
    this.fromRun = null; // the run whose prompts the next run repeats
    this.checked = null; // { key, report } of the last finished setup check
    this.pending = null; // { key, promise } of the setup check that runs now
    this.checkError = null;
    this.isLaunching = false;
    this.checkTurn = 0;
    this.doctorTurn = 0;
    this.build();
    // The native window adds its file dialog after the page loads. A browser cannot give the path of a file.
    FL.desktop.onReady(() => root.querySelectorAll(".pick-file").forEach((button) => { button.hidden = false; }));
  }

  // ---------------------------------------------------------------- layout

  build() {
    const { h, icon } = FL;
    const { select, segmented } = FL.controls;
    const el = this.el = {};
    const path = (name, label, placeholder, cls = "") => (el[name] = h("input", {
      class: `input mono ${cls}`, placeholder, "aria-label": label, spellcheck: "false", autocomplete: "off", autocapitalize: "off",
    }));
    const number = (name, label, placeholder, props) => h("label", { class: "field" }, h("span", { class: "field-label" }, label),
      el[name] = h("input", { class: "input", type: "number", placeholder, ...props }));
    const toggle = (name, label, note) => h("label", { class: "switch" }, el[name] = h("input", { type: "checkbox", role: "switch" }),
      h("span", null, label, h("span", { class: "hint option-note" }, note)));
    /** An input with its buttons inside, at the end. */
    const box = (input, ...tools) => h("div", { class: "box" }, input, h("div", { class: "box-tools" }, tools));
    const tool = (name, title, onclick) => h("button", { type: "button", class: "btn btn-icon", title, "aria-label": title, onclick }, icon(name));
    /** One side of a comparison: its name, its input, and a line under it. */
    const side = (letter, title, role, ...rest) => h("section", { class: "model", "aria-label": title },
      h("h2", null, h("span", { class: `side is-${letter}`, "aria-hidden": "true" }, letter.toUpperCase()), title, h("span", { class: "tag" }, role)), rest);
    const pair = (first, second, label, onclick) => h("div", { class: "card" }, first,
      h("div", { class: "model-divider" }, h("button", { type: "button", class: "btn swap", title: "Swap A and B", "aria-label": label, onclick }, icon("swap"))), second);
    const head = (title, note, ...rest) => h("div", { class: "launch-head" },
      h("div", null, h("h1", { class: "launch-title" }, title), typeof note === "string" ? h("p", { class: "guide-note" }, note) : note), h("div", { class: "spacer" }), rest);

    // Models
    el.host = select({ label: "Run on", options: [["local", this.localName]], value: "local", cls: "is-quiet", onChange: () => this.changeHost() });
    el.hostText = h("span", null, this.localName);
    el.hostNote = h("p", { class: "hint host-note", hidden: true });
    const model = (name, letter, role) => {
      const title = `Model ${letter.toUpperCase()}`;
      const input = path(name, title, "Folder, org/model, or host:path", "is-large");
      const field = box(input);
      const recent = tool("updown", `Recent models for ${title}`);
      const menu = el[`${name}Recent`] = FL.controls.menu(recent, { label: `Recent models for ${title}`, anchor: field, items: () => this.recentItems(name) });
      menu.hidden = true; // until there are recent models
      field.lastChild.append(menu, tool("folder", `Choose a folder for ${title}`, () => this.browse(name)));
      input.addEventListener("keydown", (ev) => { if (ev.key === "ArrowDown" && !menu.hidden) { ev.preventDefault(); recent.click(); } });
      return side(letter, title, role, field, el[`${name}Info`] = h("div", { class: "model-info" }));
    };
    el.pairs = h("div", { class: "pairs", role: "group", "aria-label": "Recent pairs", hidden: true });
    el.pairNote = h("div", { class: "pair-note" });

    // Prompts
    el.suiteKind = h("div");
    el.suiteTitle = h("h2");
    el.suiteNote = h("p", { class: "hint" });
    el.packNote = h("p", { class: "notice is-info", hidden: true }, icon("info"), "These prompts expect chat models. A base model often fails them.");
    el.suiteField = h("div", { class: "prompt-set-body", hidden: true },
      box(path("suite", "Suite file", "/path/to/prompts.jsonl or difflens.yaml", "is-large"), this.fileButton("suite", "Choose a suite file", ["Suite files (*.jsonl;*.json;*.yaml;*.yml)"])),
      h("p", { class: "hint example" }, "One line of a .jsonl suite: ", h("code", null, '{"id": "refund-1", "prompt": "…", "tag": "guard", "checks": ["json"]}')));
    el.pack = h("div", { class: "pack" }, h("p", { class: "empty" }, "Loading prompts"));
    el.preview = h("details", { class: "preview" }, h("summary", null, icon("chevron", "twist"), "Preview prompts"), el.pack);
    this.suiteKind = "smoke";

    // Advanced options
    el.dtype = select({ label: "Number format", options: [["bf16", "bf16"], ["fp16", "fp16"], ["fp32", "fp32"]], value: "bf16", onChange: () => this.changed() });
    el.gpu = select({ label: "GPU", options: [["", "Automatic"]], value: "", onChange: () => this.changed() });
    el.sampling = segmented("Sampling", [["", "Default"], ["greedy", "Greedy"], ["sampled", "Sampled"]], "", () => this.renderAdvanced());
    el.samplingNote = h("p", { class: "hint" });
    el.sampledFields = h("div", { class: "number-fields", hidden: true },
      number("samples", "Answers per prompt", "1", { min: 1, max: 64, step: 1 }),
      number("temperature", "Temperature", "0.6", { min: 0, max: 5, step: "any" }),
      number("topP", "Top-p", "0.95", { min: 0, max: 1, step: "any" }),
      number("seed", "Seed", "42", { step: 1 }));
    el.advancedTitle = h("span", null, "Advanced options");
    el.advanced = h("details", { class: "advanced" },
      h("summary", null, icon("chevron", "twist"), el.advancedTitle),
      h("div", { class: "advanced-body" },
        h("div", { class: "number-fields" },
          h("div", { class: "field" }, h("span", { class: "field-label" }, "Number format"), el.dtype),
          h("div", { class: "field" }, h("span", { class: "field-label" }, "GPU"), el.gpu),
          number("maxTokens", "Max tokens per answer", "256", { min: 1, max: 32768, step: 1 })),
        h("p", { class: "hint" }, "Longer answers are cut off."),
        h("div", { class: "field" }, h("span", { class: "field-label" }, "Sampling"), h("div", null, el.sampling), el.samplingNote, el.sampledFields),
        h("div", { class: "switches" },
          toggle("sequential", "Load one model at a time", "Uses less memory, but is slower. Same results."),
          toggle("force", "Ignore saved results", "Run again even if this comparison is saved."),
          toggle("trustRemoteCode", "Trust remote code", "Runs Python code from the model. Only for models you trust.")),
        h("div", { class: "field" }, h("span", { class: "field-label" }, "Base model of the adapter", FL.helpButton("adapter")),
          box(path("base", "Base model", "Only if the base was not found"), tool("folder", "Choose a folder for the base model", () => this.browse("base"))))));

    // Setup check
    el.checkHead = h("div", { class: "setup-head" });
    el.checkBody = h("div", { class: "setup-body", "aria-live": "polite" });
    el.launchNote = h("p", { class: "launch-note", role: "status" });
    el.launch = h("button", { type: "submit", class: "btn btn-primary btn-large" }, "Compare");
    el.setup = h("aside", { class: "card setup", "aria-label": "Setup" }, el.checkHead, el.checkBody,
      h("div", { class: "setup-foot" }, el.launchNote, el.launch));

    el.checkpoints = h("form", { class: "launch-form", novalidate: true, onsubmit: (ev) => { ev.preventDefault(); this.launch(); } },
      head("Compare two models", "Model A is your baseline. Model B is the change you want to test.",
        h("div", { class: "run-on" }, h("span", { class: "hint" }, "Run on"), el.hostText, el.host)),
      h("div", { class: "launch-main" },
        el.hostNote,
        el.pairs,
        pair(model("modelA", "a", "Baseline"), model("modelB", "b", "Candidate"), "Swap Model A and Model B", () => this.swap()),
        el.pairNote,
        h("section", { class: "card prompt-set", "aria-label": "Prompts to test" },
          h("div", { class: "prompt-set-head" }, h("div", null, el.suiteTitle, el.suiteNote), el.suiteKind),
          el.suiteField, el.preview),
        el.packNote,
        el.advanced),
      el.setup);

    // Eval files
    const evalFile = (name, letter, role) => {
      const title = `Eval file ${letter.toUpperCase()}`;
      return side(letter, title, role, box(path(name, title, `/path/to/results_${letter}.jsonl`, "is-large"), this.fileButton(name, `Choose eval file ${letter.toUpperCase()}`, ["JSON Lines (*.jsonl;*.json)"])));
    };
    el.resultsNote = h("p", { class: "launch-note", role: "status" });
    el.launchResults = h("button", { type: "submit", class: "btn btn-primary btn-large" }, "Compare");
    el.results = h("form", { class: "launch-form", novalidate: true, hidden: true, onsubmit: (ev) => { ev.preventDefault(); this.launchResults(); } },
      head("Compare eval files", h("p", { class: "hint" }, "Compare two JSONL output files without loading models")),
      h("div", { class: "launch-main" },
        pair(evalFile("resultsA", "a", "Baseline"), evalFile("resultsB", "b", "Candidate"), "Swap eval file A and eval file B", () => this.swap("resultsA", "resultsB")),
        h("section", { class: "card prompt-set", "aria-label": "Checks" },
          h("div", { class: "prompt-set-head" }, h("div", null, h("h2", null, "Checks", h("span", { class: "tag" }, " · Optional")),
            h("p", { class: "hint" }, "Add checks from a suite file, or use the results in the files."))),
          h("div", { class: "prompt-set-body" }, box(path("resultsSuite", "Suite file", "/path/to/prompts.jsonl or difflens.yaml", "is-large"),
            this.fileButton("resultsSuite", "Choose a suite file", ["Suite files (*.jsonl;*.json;*.yaml;*.yml)"]))))),
      h("aside", { class: "card setup", "aria-label": "File format" },
        h("div", { class: "setup-head" }, h("h2", null, "File format")),
        h("div", { class: "setup-body" },
          h("p", { class: "hint" }, "One JSON object per line, matched by ", h("code", null, "id"), "."),
          h("dl", { class: "file-fields" },
            h("dt", null, h("code", null, "id")), h("dd", null, "Same in both files"),
            h("dt", null, h("code", null, "output")), h("dd", null, "Required. The answer"),
            h("dt", null, h("code", null, "prompt")), h("dd", null, "The question"),
            h("dt", null, h("code", null, "tag")), h("dd", null, "guard (must keep working) or target (should improve)"),
            h("dt", null, h("code", null, "passed")), h("dd", null, "true or false, if already scored")),
          h("pre", { class: "text-block" }, '{"id": "q1", "prompt": "…",\n "output": "…", "passed": true}'),
          h("p", { class: "hint" }, "Eval files have no X-ray.")),
        h("div", { class: "setup-foot" }, el.resultsNote, el.launchResults)));

    FL.fill(this.root, el.checkpoints, el.results);
    this.bind();
    this.renderHost();
    this.renderSuite();
    this.changed();
    this.renderResults();
  }

  bind() {
    const { el } = this;
    /** Go to the empty model, or start. `launch` waits for the setup check and stops if it finds a problem. */
    const enter = (name) => {
      this.changed();
      const other = el[{ modelA: "modelB", modelB: "modelA" }[name]];
      if (!other) return;
      if (other.value.trim()) this.launch(); else other.focus();
    };
    for (const name of ["modelA", "modelB", "base"]) {
      // The setup check can connect to a host over SSH, so it starts on commit (blur, Enter, pick) and not on each key.
      el[name].addEventListener("input", () => this.changed({ check: false }));
      el[name].addEventListener("change", () => this.changed());
      el[name].addEventListener("paste", () => setTimeout(() => this.changed()));
      el[name].addEventListener("keydown", (ev) => { if (ev.key === "Enter") { ev.preventDefault(); enter(name); } });
    }
    el.sequential.addEventListener("change", () => this.changed());
    for (const name of ["maxTokens", "samples", "temperature", "topP", "seed", "force", "trustRemoteCode"]) el[name].addEventListener("input", () => { this.launchError = null; this.renderAdvanced(); this.renderLaunch(); });
    el.suite.addEventListener("input", () => { this.launchError = null; this.renderLaunch(); });
    for (const name of ["resultsA", "resultsB", "resultsSuite"]) el[name].addEventListener("input", () => { this.resultsError = null; this.renderResults(); });
  }

  /** A button that fills one input with the system file dialog. It stays hidden in a browser. */
  fileButton(name, title, types) {
    const pick = async () => {
      const input = this.el[name];
      try {
        const chosen = await FL.desktop.pickFile(title, types, input.value.trim() || null);
        if (!chosen) return;
        input.value = chosen;
        input.dispatchEvent(new Event("input", { bubbles: true }));
      } catch (err) {
        this.app.notify(`The file dialog did not open. Type the path. ${err.message || err}`, "bad");
      }
    };
    return FL.h("button", { type: "button", class: "btn btn-icon pick-file", hidden: true, title, "aria-label": title, onclick: pick }, FL.icon("folder"));
  }

  /** Show "checkpoints" or "results". */
  setMode(mode) {
    this.mode = mode;
    const { el } = this;
    el.checkpoints.hidden = mode !== "checkpoints";
    el.results.hidden = mode !== "results";
    this.app.onMode(mode);
  }

  // ---------------------------------------------------------------- hosts

  /** Called by the app when it knows the hosts. `localName` is "This Mac" or "This computer". */
  setHosts(hosts, localName) {
    this.hosts = hosts;
    this.localName = localName;
    this.el.host.setOptions(hosts.map((x) => [x.host, this.hostName(x.host)]));
    if (this.el.host.value === "local") this.setGpus(hosts.find((x) => x.host === "local")?.gpus || []);
    this.renderHost();
    this.changed();
  }

  hostName(host) { return host === "local" ? this.localName : host; }

  renderHost() {
    const isAlone = this.hosts.length < 2;
    this.el.hostText.textContent = this.localName;
    this.el.hostText.hidden = !isAlone;
    this.el.host.hidden = isAlone;
  }

  setGpus(gpus) {
    this.gpus = gpus;
    this.el.gpu.setOptions([["", "Automatic"], ...gpus.map((g) => [g.index, `${g.index}: ${g.name}`, `${FL.num(g.free_vram_gb, 1)} of ${FL.num(g.total_vram_gb, 1)} GB free`])]);
  }

  changeHost() {
    if (this.el.host.value === "local") {
      this.doctorTurn++;
      this.el.hostNote.hidden = true;
      this.setGpus(this.hosts.find((x) => x.host === "local")?.gpus || []);
    } else {
      this.checkHost();
    }
    this.changed();
  }

  /** Check a remote machine, and say in one line if it is ready. */
  async checkHost() {
    const { el } = this;
    const host = el.host.value;
    const turn = ++this.doctorTurn;
    const say = (text, cls = "") => { el.hostNote.className = `hint host-note ${cls}`; el.hostNote.textContent = text; el.hostNote.hidden = false; };
    this.setGpus([]);
    say(`Connecting to ${host}`);
    let report;
    try {
      report = await this.app.api(`/api/hosts/${encodeURIComponent(host)}/doctor`);
    } catch (err) {
      report = { ok: false, error: err.message };
    }
    if (turn !== this.doctorTurn) return;
    this.setGpus(report.gpus || []);
    if (!report.ok) { say(report.error || `${host} is not ready`, "is-warn"); return; }
    const gpu = report.gpus?.length ? FL.plural(report.gpus.length, "GPU") : "no GPU, so it runs on the CPU";
    say(`${host} is ready: ${[gpu, report.packages?.torch && `torch ${report.packages.torch}`, FL.isNum(report.free_disk_gb) && `${Math.round(report.free_disk_gb)} GB of disk free`].filter(Boolean).join(", ")}.`);
  }

  /** A path typed for a remote host gets the `host:` prefix. Hugging Face names and explicit hosts stay as typed. */
  resolve(value) {
    const text = value.trim();
    const host = this.el.host.value;
    return host !== "local" && /^(~|\/|\.\.?\/)/.test(text) ? `${host}:${text}` : text;
  }

  // ---------------------------------------------------------------- models

  /**
   * The model of a run, as text for an input. A run that started in a terminal can have a relative path. That means
   * another folder here, or a Hugging Face name, so use the full path that the run saved.
   */
  static inputOf(model) { return model.kind === "local" && !/^[~/]/.test(model.raw) ? model.path : model.raw; }

  /** The same for a name from the run list, which has no full paths. The run itself has them. */
  async fullRef(ref) {
    const row = /^[~/]|^[\w.@-]{2,}:/.test(ref) ? null : this.runs.find((r) => r.model_a === ref || r.model_b === ref);
    if (!row) return ref;
    try {
      const run = await this.app.api(`/api/runs/${encodeURIComponent(row.run_id)}`);
      return FL.Launcher.inputOf(row.model_a === ref ? run.model_a : run.model_b);
    } catch {
      return ref; // the setup check says if this is not a model
    }
  }

  setModel(name, value) {
    this.el[name].value = value;
    this.changed();
  }

  swap(a = "modelA", b = "modelB") {
    const [first, second] = [this.el[a], this.el[b]];
    [first.value, second.value] = [second.value, first.value];
    if (a === "modelA") this.changed(); else this.renderResults();
  }

  /** What makes a model the same one. A Hugging Face model can be a cache path or a name. Two folders can share a name. */
  idOf(ref) {
    const full = this.resolve(ref);
    return /models--[^/]+\/snapshots\//.test(full) ? FL.modelName(full) : full.replace(/(.)\/+$/, "$1");
  }

  /** The name without the Hugging Face owner. */
  shortName(ref) { return FL.modelName(ref).split("/").pop(); }

  async loadRecent() {
    let models;
    try {
      ({ models } = await this.app.api("/api/models/recent"));
    } catch {
      return; // the page works without this list
    }
    const seen = new Set();
    this.recent = models.filter((m) => { const id = this.idOf(m.ref); return !seen.has(id) && seen.add(id); });
    for (const name of ["modelA", "modelB"]) this.el[`${name}Recent`].hidden = this.recent.length === 0;
    this.renderModels();
    this.renderPairs();
  }

  /** Called by the app when it has the list of runs. */
  setRuns(runs) {
    this.runs = runs;
    this.renderPairs();
  }

  /** The last pairs of models that still exist. A click fills both cards, and Enter then starts. */
  renderPairs() {
    const { h } = FL;
    const { el } = this;
    const known = new Set(this.recent.map((m) => this.idOf(m.ref)));
    const pairs = new Map();
    for (const { model_a: a, model_b: b, mode } of this.runs) {
      const ids = [this.idOf(a), this.idOf(b)];
      if (mode !== "results_diff" && ids.every((id) => known.has(id)) && !pairs.has(ids.join("\n"))) pairs.set(ids.join("\n"), [a, b]);
    }
    const pick = async (a, b) => {
      [el.modelA.value, el.modelB.value] = await Promise.all([this.fullRef(a), this.fullRef(b)]);
      this.changed();
      el.launch.focus();
    };
    const side = (letter) => h("span", { class: `side is-${letter}`, "aria-hidden": "true" }, letter.toUpperCase());
    el.pairs.hidden = pairs.size === 0;
    FL.fill(el.pairs, h("span", { class: "hint" }, "Recent"), [...pairs.values()].slice(0, FL.Launcher.MAX_PAIRS).map(([a, b]) =>
      h("button", { type: "button", class: "pick pair-pick", title: `${FL.modelName(a)} → ${FL.modelName(b)}`, onclick: () => pick(a, b) },
        side("a"), h("span", { class: "truncate" }, this.shortName(a)), side("b"), h("span", { class: "truncate" }, this.shortName(b)))));
  }

  /** The recent models for one card, without the model that the other card already has. */
  recentFor(name) {
    const other = this.idOf(this.el[name === "modelA" ? "modelB" : "modelA"].value);
    return this.recent.filter((m) => this.idOf(m.ref) !== other);
  }

  recentItems(name) {
    const chosen = this.idOf(this.el[name].value);
    return this.recentFor(name).map((m) => ({
      text: FL.modelName(m.ref), note: m.is_lora ? "adapter" : m.model_type, checked: this.idOf(m.ref) === chosen, onPick: async () => this.setModel(name, await this.fullRef(m.ref)),
    }));
  }

  /** Quick picks for an empty card. A pick moves the focus to what is left to do, because its chip goes away. */
  picks(name) {
    const { h } = FL;
    const pick = async (m) => {
      const ref = await this.fullRef(m.ref);
      // An adapter is almost always compared with the model it was trained on.
      if (name === "modelB" && m.is_lora && m.base && !this.el.modelA.value.trim()) this.el.modelA.value = m.base;
      this.setModel(name, ref);
      const { modelA, modelB, launch } = this.el;
      ([modelA, modelB].find((input) => !input.value.trim()) || launch).focus();
    };
    return this.recentFor(name).slice(0, FL.Launcher.MAX_PICKS).map((m) =>
      h("button", { type: "button", class: "pick", title: m.ref, onclick: () => pick(m) }, this.shortName(m.ref), m.is_lora && h("span", { class: "tag" }, "adapter")));
  }

  /** The line under each model, and what both models say together. */
  renderModels() {
    const { h, icon } = FL;
    const { el } = this;
    const report = this.isCurrent ? this.checked.report : null;
    for (const [name, side] of [["modelA", "model_a"], ["modelB", "model_b"]]) {
      const typed = el[name].value.trim();
      const full = this.resolve(typed);
      const info = report?.[side];
      const known = this.recent.find((m) => m.ref === typed);
      const base = info?.base_model_name_or_path || known?.base;
      const facts = info?.exists || info?.architecture
        ? [info.lora_r && `rank ${info.lora_r}`, info.model_type || info.architecture, info.num_hidden_layers && `${info.num_hidden_layers} layers`, info.estimated_params_b && `${FL.num(info.estimated_params_b, 2)}B parameters`]
        : [known?.is_lora ? null : known?.model_type];
      const isAdapter = info?.format === "lora_adapter" || known?.is_lora;
      el[name].title = full;
      const isMissing = info && !facts.some(Boolean) && !isAdapter && this.isBlocked(report);
      FL.fill(el[`${name}Info`], !typed ? this.picks(name) : [
        h("b", { class: "truncate", title: full }, FL.modelName(full)),
        h("span", { class: `truncate ${isMissing ? "is-bad" : ""}` }, [isAdapter && `Adapter${base ? ` on ${FL.modelName(base)}` : ""}`, ...facts].filter(Boolean).join(", ") || (isMissing ? "Not found, or not a model" : "Not checked yet")),
      ]);
    }

    const [a, b] = [this.resolve(el.modelA.value), this.resolve(el.modelB.value)];
    const adapter = this.recent.find((m) => m.ref === el.modelB.value.trim() && m.is_lora && m.base);
    const codes = new Set((report?.findings || []).map((f) => f.code));
    const needsBase = report && [report.model_a, report.model_b].some((m) => m.format === "lora_adapter" && !m.base_model_name_or_path && !m.ref?.base_model);
    const say = (text, action, run) => h("div", { class: "notice is-info" }, icon("info"), h("span", null, text), action && h("button", { type: "button", class: "link", onclick: run }, action));
    FL.fill(el.pairNote,
      a && a === b && say("Model A and Model B are the same."),
      !a && adapter && say("Model B is an adapter.", `Use ${FL.modelName(adapter.base)} as Model A`, () => this.setModel("modelA", adapter.base)),
      (needsBase || codes.has("LORA_BASE_MISMATCH")) && !el.base.value.trim() && say(needsBase ? "The base model of the adapter was not found." : "The adapter was trained on a different base model.", "Set the base model", () => { el.advanced.open = true; el.base.focus(); }));
    el.packNote.hidden = this.suiteKind !== "smoke" || !report || ![report.model_a, report.model_b].some((m) => m.has_chat_template === false);
  }

  // ---------------------------------------------------------------- prompts

  setSuiteKind(kind) {
    this.suiteKind = kind;
    this.launchError = null;
    this.renderSuite();
    this.renderModels();
    this.renderLaunch();
    if (kind === "file") this.el.suite.focus();
  }

  renderSuite() {
    const { h } = FL;
    const { el, suiteKind: kind } = this;
    const from = this.fromRun?.prompts || [];
    const regressed = from.filter((p) => p.check_delta === "pass->fail");
    FL.fill(el.suiteKind, FL.controls.segmented("Prompts", [["smoke", "Built-in"], ["file", "Suite file"], ...(from.length ? [["same", "Same prompts"]] : []), ...(regressed.length ? [["run", "Regressions"]] : [])], kind, (next) => this.setSuiteKind(next)));
    const prompts = kind === "run" || kind === "same" ? (kind === "run" ? regressed : from).map((p) => p.original_prompt || { id: p.prompt_id, prompt: p.prompt_text, tag: p.tag, category: p.category, checks: [] }) : this.packPrompts;
    const count = (tag) => prompts.filter((p) => p.tag === tag).length;
    const title = { smoke: "Built-in prompts", file: "Suite file", same: "Same prompts", run: "Regressions" }[kind];
    FL.fill(el.suiteTitle, title, kind !== "file" && prompts && h("span", { class: "tag" }, ` · ${prompts.length}`));
    el.suiteNote.textContent = {
      smoke: prompts ? `${count("guard")} must keep working · ${count("target")} should improve` : "Loading prompts",
      file: "Your own prompts and checks.",
      same: this.fromRun && `From ${this.shortName(this.fromRun.model_a.raw)} → ${this.shortName(this.fromRun.model_b.raw)}`,
      run: "Prompts that passed in A and failed in B.",
    }[kind];
    el.suiteField.hidden = kind !== "file";
    el.preview.hidden = kind === "file";
    if (prompts) this.renderPack(prompts);
  }

  async loadPack() {
    try {
      this.packPrompts = (await this.app.api("/api/smoke-pack")).prompts;
      this.renderSuite();
    } catch (err) {
      FL.fill(this.el.pack, FL.h("p", { class: "empty" }, err.message));
    }
  }

  /** Get the prompts and the recent models. The app calls this once it has a session. */
  load() {
    if (!this.packPrompts) this.loadPack();
    this.loadRecent();
  }

  renderPack(prompts) {
    const { h, icon } = FL;
    const { KINDS } = FL.Launcher;
    const textOf = (p) => p.prompt || (p.messages || []).map((m) => m.content).join("\n");
    const row = (p) => h("details", { class: "pack-row" },
      h("summary", null, icon("chevron", "twist"), h("span", { class: "pack-kind" }, KINDS[p.category] || p.category || p.id), h("span", { class: "truncate muted" }, textOf(p))),
      h("div", { class: "pack-detail" }, h("p", { class: "prompt-text" }, textOf(p)),
        (p.checks || []).length > 0 && h("ul", { class: "pack-checks" }, this.checkText(p).map((text) => h("li", null, icon("check"), text)))));
    const groups = [["guard", "Must keep working", "keep"], ["target", "Should improve", "improve"], ["neutral", "Just watching"]]
      .map(([tag, title, help]) => ({ title, help, list: prompts.filter((p) => p.tag === tag) })).filter((g) => g.list.length);
    FL.fill(this.el.pack, groups.map(({ title, help, list }) => h("section", { "aria-label": title },
      h("h3", { class: "pack-title" }, title, h("span", { class: "tag" }, list.length), help && FL.helpButton(help)), list.map(row))));
  }

  /** The checks of a prompt in words, from the same text as the run view. */
  checkText(p) {
    const outcomes = p.checks.map((c) => ({ name: c.name || c.type, passed: true }));
    return FL.explain.checkRows({ original_prompt: p, checks_a: outcomes, checks_b: [] }).map((r) => r.asks);
  }

  /** Set the form from a finished run. `prompts` is "run" for its regressions or "same" for all of its prompts. */
  prefillFromRun(run, prompts) {
    const { el } = this;
    this.setMode("checkpoints");
    this.fromRun = run;
    const host = [run.model_a, run.model_b].find((m) => m.kind === "ssh")?.host || "local";
    if (host !== el.host.value && this.hosts.some((x) => x.host === host)) { el.host.value = host; this.changeHost(); }
    const { inputOf } = FL.Launcher;
    el.modelA.value = inputOf(run.model_a);
    el.modelB.value = inputOf(run.model_b);
    // The base is saved as it was typed. It is often Model A, whose full path is known.
    const base = run.model_b.base_model || run.model_a.base_model || "";
    el.base.value = base === run.model_a.raw ? el.modelA.value : base;
    const meta = run.metadata || {};
    const dtype = { "torch.bfloat16": "bf16", "torch.float16": "fp16", "torch.float32": "fp32" }[meta.dtype] || meta.dtype; // the engine stores the torch name
    if (["bf16", "fp16", "fp32"].includes(dtype)) el.dtype.value = dtype;
    el.sequential.checked = (meta.strategy || run.preflight?.execution_plan?.strategy) === "sequential" || Boolean(meta.sequential);
    el.trustRemoteCode.checked = Boolean(meta.trust_remote_code);
    const { sampling } = run;
    if (sampling) {
      el.maxTokens.value = sampling.max_new_tokens;
      el.sampling.value = sampling.mode;
      const isSampled = sampling.mode === "sampled";
      for (const [name, key] of [["samples", "k"], ["temperature", "temperature"], ["topP", "top_p"], ["seed", "seed"]]) el[name].value = isSampled ? sampling[key] : "";
    }
    // The models have the same path after a new training run, so a saved result can look current.
    el.force.checked = true;
    this.setSuiteKind(prompts);
    this.changed();
  }

  // ---------------------------------------------------------------- setup check

  request() {
    const { el } = this;
    return {
      model_a: this.resolve(el.modelA.value), model_b: this.resolve(el.modelB.value), base_model: this.resolve(el.base.value) || null,
      dtype: el.dtype.value, gpu_index: el.gpu.value === "" ? null : Number(el.gpu.value), sequential: el.sequential.checked,
    };
  }

  get key() { return JSON.stringify(this.request()); }

  /** True when the last setup check fits the inputs as they are now. */
  get isCurrent() { return this.checked !== null && this.checked.key === this.key; }

  isBlocked(report) { return Boolean(report && (!report.ok || FL.explain.summarizePreflight(report).counts.blocks > 0)); }

  /** An input that the setup check reads has changed. `check` starts a new check. */
  changed({ check = true } = {}) {
    this.launchError = null;
    if (check) this.preflight();
    this.renderAdvanced();
    this.renderAll();
  }

  renderAll() {
    this.renderModels();
    this.renderCheck();
    this.renderLaunch();
  }

  /** Check the current inputs. Returns the report, or null if an input is missing or a newer check replaced this one. */
  async preflight() {
    const body = this.request();
    const key = this.key;
    if (this.isCurrent) return this.checked.report;
    if (this.pending?.key === key) return this.pending.promise;
    this.checkError = null;
    this.pending = null;
    const turn = ++this.checkTurn;
    if (!body.model_a || !body.model_b) { this.checked = null; return null; }
    const promise = (async () => {
      let report = null;
      let error = null;
      try {
        report = await this.app.api("/api/preflight", { method: "POST", body });
      } catch (err) {
        error = err.message;
      }
      if (turn !== this.checkTurn) return null;
      this.pending = null;
      this.checked = report && { key, report };
      this.checkError = error;
      this.renderAll();
      return report;
    })();
    this.pending = { key, promise };
    return promise;
  }

  checkAgain() {
    this.checked = null;
    this.preflight();
    this.renderAll();
  }

  renderCheck() {
    const { h, icon } = FL;
    const { el, checked } = this;
    const report = checked?.report;
    const isBusy = this.pending !== null;
    const isStale = Boolean(report) && !this.isCurrent;
    el.setup.classList.toggle("is-stale", isStale);
    FL.fill(el.checkHead, h("h2", null, "Setup"), FL.helpButton("setup"), h("div", { class: "spacer" }),
      isBusy ? h("span", { class: "hint" }, "Checking") : (report || this.checkError) && h("button", { type: "button", class: "btn btn-quiet", onclick: () => this.checkAgain() }, isStale ? "Check now" : "Check again"));

    const meter = isBusy && h("div", { class: "meter is-waiting", role: "progressbar", "aria-label": "Checking the models" }, h("i"));
    if (!report) {
      const steps = [["Model files", "Config and weights", "The config and weights are there and complete."], ["Chat format", "Tags and stop token", "Different chat tags or stop tokens can change answers with no change in training."],
        ["Adapter", "Fit with its base", "A LoRA fits its base, and its weights are not zero."], ["Memory", "Room for both models", "Both models fit, or DiffLens loads one at a time."]];
      FL.fill(el.checkBody, meter,
        this.checkError && h("p", { class: "notice is-bad" }, icon("alert"), this.checkError),
        h("p", { class: "guide-note" }, FL.explain.GUIDE_NOTES.setup),
        h("ul", { class: "steps" }, steps.map(([title, aim, text]) => h("li", { title: text }, title, h("span", { class: "tag" }, aim)))));
      return;
    }

    const summary = FL.explain.summarizePreflight(report);
    const [mark, tone] = { bad: ["cross-circle", "is-bad"], warn: ["alert", "is-warn"], neutral: ["check-circle", "is-good"] }[summary.tone];
    // Memory has its own section, so findings about loading go there.
    const speed = summary.groups.find((g) => g.scope === "speed");
    FL.fill(el.checkBody, meter,
      h("p", { class: "setup-verdict" }, icon(mark, tone), summary.headline),
      h("p", { class: "guide-note" }, FL.explain.GUIDE_NOTES.setup),
      summary.groups.filter((g) => g !== speed).map((g) => this.findingGroup(g)),
      this.memory(report, speed),
      this.fileTable(report.model_a, report.model_b));
  }

  /** Findings that share a reason, one line each. */
  findingGroup({ scope, title, findings }) {
    const { h } = FL;
    const [mark, tone] = { blocks: ["cross-circle", "is-bad"], comparison: ["alert", "is-warn"] }[scope] || ["info", "muted"];
    return h("section", { class: "setup-group", "aria-label": title }, h("h3", null, title), h("ul", null, findings.map((f) => this.finding(f, mark, tone, scope === "blocks"))));
  }

  /** One finding. A click shows what it means. One that stops the run is open from the start, because the user must act on it. */
  finding(f, mark, tone, isOpen = false) {
    const { h, icon } = FL;
    return h("li", null, h("details", { class: "finding", open: isOpen },
      h("summary", null, icon(mark, tone), h("span", null, f.title), icon("chevron", "twist")),
      h("div", { class: "finding-body" },
        f.meaning && h("p", { class: "finding-text" }, f.meaning),
        f.fix && f.fix !== f.meaning && h("p", { class: `finding-text ${isOpen ? "" : "is-raw"}` }, f.fix),
        h("p", { class: "finding-text is-raw" }, h("code", null, f.code), " ", FL.arrows(f.raw)))));
  }

  memory(report, speed) {
    const { h, num } = FL;
    // Without both models the estimate is too low, so show it only for a run that can start or that needs too much memory.
    const isUseful = report.execution_plan?.estimated_peak_vram_gb > 0 && (!this.isBlocked(report) || report.vram_error);
    const plan = isUseful ? report.execution_plan : null;
    if (!plan && !speed) return null;
    const strategies = { dual: "Loads both models at once.", lora_hot_swap: "Loads the base once and switches the adapter.", sequential: "Loads one model at a time.", cpu: "Runs on the CPU, which is slow." };
    const share = plan?.free_vram_gb > 0 ? Math.min(1, plan.estimated_peak_vram_gb / plan.free_vram_gb) : null;
    const remedies = [...new Map([...(report.vram_error?.remedies || []), ...(plan?.remedies || [])].map((r) => [r.flag, r])).values()];
    return h("section", { class: "setup-group memory", "aria-label": "Memory" },
      h("h3", null, "Memory"),
      plan && [
        h("div", { class: "memory-line", title: plan.note }, h("span", null, `Needs about ${num(plan.estimated_peak_vram_gb, 1)} GB`), FL.isNum(plan.free_vram_gb) && h("span", { class: "tag" }, `${num(plan.free_vram_gb, 1)} GB free`)),
        share !== null && h("div", { class: `meter ${plan.safe === false ? "is-over" : ""}`, role: "img", "aria-label": `${Math.round(share * 100)}% of the free memory` }, h("i", { style: { width: `${share * 100}%` } })),
        h("p", { class: "hint", title: [plan.host || this.localName, plan.device, plan.dtype].filter(Boolean).join(", ") }, strategies[plan.strategy]),
      ],
      remedies.length > 0 && h("ul", { class: "memory-options" }, remedies.map((r) => this.remedy(r))),
      speed && h("ul", null, speed.findings.map((f) => this.finding(f, "info", "muted"))));
  }

  /** A way to use less memory. One that maps to an option on this page gets a button that sets it. */
  remedy(r) {
    const { h } = FL;
    const { el } = this;
    const gpu = r.flag.match(/--gpu (\d+)/)?.[1];
    const dtype = r.flag.match(/--dtype (\w+)/)?.[1];
    const isSequential = r.flag.includes("--sequential");
    const canApply = (!gpu || this.gpus.some((g) => String(g.index) === gpu)) && Boolean(gpu || dtype || isSequential);
    const title = [gpu && `Use GPU ${gpu}`, isSequential && "Load one model at a time", dtype && `Use ${dtype}`].filter(Boolean).join(". ") || r.flag;
    const apply = () => {
      if (gpu) el.gpu.value = gpu;
      if (dtype) el.dtype.value = dtype;
      if (isSequential) el.sequential.checked = true;
      this.changed();
    };
    return h("li", null, h("div", null, h("b", { title: r.flag }, title), h("p", { class: "finding-text" }, `${r.note} ${r.preserves_measurement ? "The results stay the same." : "This can change the results."}`)),
      canApply && h("button", { type: "button", class: "btn", onclick: apply }, "Apply"));
  }

  fileTable(a, b) {
    const { h, num } = FL;
    const rows = [
      ["Format", (m) => m.format], ["Architecture", (m) => m.architecture], ["Layers", (m) => m.num_hidden_layers], ["Hidden size", (m) => m.hidden_size],
      ["Vocabulary", (m) => m.vocab_size], ["Parameters", (m) => (m.estimated_params_b ? `${num(m.estimated_params_b, 2)}B` : null)],
      ["Chat format", (m) => m.chat_template_hash?.slice(0, 8) || (m.has_chat_template === false ? "none" : null)],
      ["Stop token", (m) => (m.eos_token_id === null ? null : [m.eos_token_id].flat().join(", "))],
      ["LoRA", (m) => (m.lora_r ? `rank ${m.lora_r}, alpha ${m.lora_alpha}` : null)], ["Base", (m) => m.base_model_name_or_path && FL.modelName(m.base_model_name_or_path)],
    ].map(([label, get]) => [label, get(a) ?? "–", get(b) ?? "–"]).filter(([, x, y]) => x !== "–" || y !== "–");
    return rows.length > 0 && h("details", { class: "files" }, h("summary", null, FL.icon("chevron", "twist"), "Compare the model files"),
      h("table", { class: "file-table" },
        h("thead", null, h("tr", null, h("th", null, h("span", { class: "sr" }, "Property")), h("th", null, "A"), h("th", null, "B"))),
        h("tbody", null, rows.map(([label, x, y]) => h("tr", { class: String(x) === String(y) ? "" : "is-changed" }, h("th", null, label), h("td", null, x), h("td", null, y))))));
  }

  // ---------------------------------------------------------------- advanced options

  /** Count the options that are not at their default, so a closed section never hides a changed one. */
  renderAdvanced() {
    const { el } = this;
    const isSampled = el.sampling.value === "sampled";
    const changed = [
      el.dtype.value !== "bf16", el.gpu.value !== "", el.maxTokens.value !== "", el.sampling.value !== "",
      ...(isSampled ? [el.samples, el.temperature, el.topP, el.seed].map((input) => input.value !== "") : []),
      el.sequential.checked, el.force.checked, el.trustRemoteCode.checked, el.base.value.trim() !== "",
    ].filter(Boolean).length;
    el.advancedTitle.textContent = changed ? `Advanced options (${changed} changed)` : "Advanced options";
    el.sampledFields.hidden = !isSampled;
    el.samplingNote.textContent = {
      "": "Uses the suite file. Without one, each model always picks its most likely token.",
      greedy: "Each model always picks its most likely token. The same run gives the same answers.",
      sampled: "Each model picks tokens at random by their odds. Use more answers per prompt to get pass rates.",
    }[el.sampling.value];
  }

  sampling() {
    const { el } = this;
    const out = {};
    const read = (input, name) => { if (input.value !== "") out[name] = Number(input.value); };
    read(el.maxTokens, "max_new_tokens");
    if (el.sampling.value) out.mode = el.sampling.value;
    if (out.mode === "sampled") {
      read(el.samples, "k");
      read(el.temperature, "temperature");
      read(el.topP, "top_p");
      read(el.seed, "seed");
    }
    return Object.keys(out).length ? out : null;
  }

  /** Open the section and show the browser's message if a number is out of range. */
  hasValidNumbers() {
    const { el } = this;
    const names = ["maxTokens", ...(el.sampling.value === "sampled" ? ["samples", "temperature", "topP", "seed"] : [])];
    const wrong = names.map((name) => el[name]).find((input) => !input.checkValidity());
    if (!wrong) return true;
    el.advanced.open = true;
    wrong.reportValidity();
    return false;
  }

  // ---------------------------------------------------------------- launch

  /** Why the button is off, or null when it is on. */
  get blocker() {
    const { el } = this;
    const [a, b] = [el.modelA.value.trim(), el.modelB.value.trim()];
    if (!a || !b) return a ? "Choose Model B." : b ? "Choose Model A." : "Choose two models.";
    if (this.isCurrent && this.isBlocked(this.checked.report)) {
      const { counts } = FL.explain.summarizePreflight(this.checked.report);
      return counts.blocks ? `${FL.plural(counts.blocks, "problem")} to fix above.` : "The check failed.";
    }
    if (this.suiteKind === "file" && !el.suite.value.trim()) return "Choose a suite file.";
    if (this.suiteKind === "run" && !this.fromRun.prompts.some((p) => p.check_delta === "pass->fail")) return "That run has no regressions. Choose other prompts.";
    return null;
  }

  renderLaunch() {
    const { el, blocker } = this;
    el.launch.disabled = this.isLaunching || blocker !== null;
    el.launch.textContent = this.isLaunching ? (this.pending ? "Checking" : "Starting") : "Compare";
    el.launchNote.classList.toggle("is-bad", Boolean(this.launchError));
    el.launchNote.textContent = this.launchError || blocker || "";
  }

  async launch() {
    if (this.isLaunching || this.blocker || !this.hasValidNumbers()) return;
    this.launchError = null;
    this.isLaunching = true;
    try {
      const checking = this.preflight();
      this.renderAll();
      const report = await checking;
      if (!report) { this.launchError = this.checkError || "The models changed. Try again."; return; }
      if (this.isBlocked(report)) return;
      this.renderLaunch();
      const isFromRun = this.suiteKind === "run" || this.suiteKind === "same";
      const run = await this.app.api("/api/runs/diff", {
        method: "POST",
        body: {
          ...this.request(), suite: this.suiteKind === "file" ? this.el.suite.value.trim() : null,
          from_run: isFromRun ? this.fromRun.run_id : null, only_regressions: this.suiteKind === "run",
          force: this.el.force.checked, trust_remote_code: this.el.trustRemoteCode.checked, sampling: this.sampling(),
        },
      });
      this.app.openRun(run.run_id);
    } catch (err) {
      this.launchError = err.message;
    } finally {
      this.isLaunching = false;
      this.renderLaunch();
    }
  }

  renderResults() {
    const { el } = this;
    const [a, b] = [el.resultsA.value.trim(), el.resultsB.value.trim()];
    const blocker = !a || !b ? (a ? "Choose eval file B." : b ? "Choose eval file A." : "Choose two eval files.") : null;
    el.launchResults.disabled = this.isLaunching || blocker !== null;
    el.launchResults.textContent = this.isLaunching ? "Comparing" : "Compare";
    el.resultsNote.classList.toggle("is-bad", Boolean(this.resultsError));
    el.resultsNote.textContent = this.resultsError || blocker || "";
  }

  async launchResults() {
    const { el } = this;
    if (this.isLaunching || !el.resultsA.value.trim() || !el.resultsB.value.trim()) return;
    this.resultsError = null;
    this.isLaunching = true;
    this.renderResults();
    try {
      const run = await this.app.api("/api/runs/results-diff", {
        method: "POST",
        body: { results_a_path: el.resultsA.value.trim(), results_b_path: el.resultsB.value.trim(), suite_path: el.resultsSuite.value.trim() || null },
      });
      this.app.openRun(run.run_id);
    } catch (err) {
      this.resultsError = err.message;
    } finally {
      this.isLaunching = false;
      this.renderResults();
      this.renderLaunch();
    }
  }

  // ---------------------------------------------------------------- folder dialog

  /** Choose a folder for one input. The system dialog only sees this machine, so SSH hosts use the in-app dialog. */
  async browse(name) {
    const typed = this.el[name].value.trim();
    const label = { modelA: "Model A", modelB: "Model B", base: "the base model" }[name];
    const remote = typed.match(/^([\w.@-]{2,}):(.*)$/);
    const isPath = /^[~/.]/.test(remote ? remote[2] : typed);
    const start = isPath ? (remote ? remote[2] : typed) : this.lastFolder || null;
    if (this.el.host.value === "local" && !remote) {
      try {
        const chosen = await FL.desktop.pickDirectory(`Choose ${label}`, start);
        if (chosen === null) return;
        if (chosen !== undefined) { this.setModel(name, chosen); return; }
      } catch (err) {
        this.app.notify(`The system folder dialog did not open. ${err.message || err}`, "bad");
      }
    }
    // A model folder has no folders inside, so show it in its parent.
    this.openFolders(name, label, isPath ? Launcher.parentOf(start) : start || "~", remote?.[1]);
  }

  static parentOf(path) {
    return /^~\/?$|(^|\/)\.\.?$/.test(path) ? `${path.replace(/\/$/, "")}/..` : path.replace(/\/+$/, "").replace(/\/[^/]*$/, "") || "/";
  }

  openFolders(name, label, start, remoteHost) {
    const { h, icon } = FL;
    const { dialog } = this;
    const isKnown = this.hosts.some((x) => x.host === remoteHost);
    const host = FL.controls.select({
      label: "Machine", options: this.hosts.map((x) => [x.host, this.hostName(x.host)]), value: isKnown ? remoteHost : this.el.host.value, onChange: () => open("~"),
    });
    host.hidden = this.hosts.length < 2;
    const path = h("input", { class: "input mono", spellcheck: "false", autocomplete: "off", "aria-label": "Folder path" });
    const list = h("ul", { class: "folder-list" });
    let folder = start;
    let turn = 0;

    const pick = (chosen) => {
      const useHost = host.value;
      if (useHost !== this.el.host.value) { this.el.host.value = useHost; this.changeHost(); }
      this.lastFolder = folder;
      dialog.close();
      this.setModel(name, useHost === "local" ? chosen : `${useHost}:${chosen}`);
    };
    const row = (entry) => h("li", { class: "folder-row" }, icon("folder"),
      h("button", { type: "button", class: "folder-name truncate", title: entry.path, onclick: () => open(entry.path) }, entry.name),
      entry.is_checkpoint && h("span", { class: "badge" }, entry.is_lora ? "Adapter" : "Model"),
      h("button", { type: "button", class: `btn ${entry.is_checkpoint ? "" : "btn-quiet"}`, "aria-label": `Use ${entry.name}`, onclick: () => pick(entry.path) }, "Use"));
    const open = async (next) => {
      const mine = ++turn;
      folder = path.value = next;
      list.setAttribute("aria-busy", "true");
      let content;
      try {
        const { entries } = await this.app.api(`/api/hosts/${encodeURIComponent(host.value)}/browse?path=${encodeURIComponent(next)}`);
        const isHidden = (e) => e.name.startsWith(".");
        const sorted = entries.filter((e) => e.is_dir !== false).sort((x, y) => isHidden(x) - isHidden(y) || y.is_checkpoint - x.is_checkpoint);
        content = sorted.length ? sorted.map(row) : h("li", { class: "empty" }, "There are no folders here, or the path does not exist.");
      } catch (err) {
        content = h("li", { class: "notice is-bad" }, icon("alert"), err.message);
      }
      if (mine !== turn) return;
      list.removeAttribute("aria-busy");
      list.scrollTop = 0;
      FL.fill(list, content);
    };

    FL.fill(dialog,
      h("div", { class: "dialog-head" }, h("h2", null, `Choose ${label}`), h("div", { class: "spacer" }), h("button", { type: "button", class: "btn btn-icon", "aria-label": "Close", onclick: () => dialog.close() }, icon("close"))),
      h("form", { class: "folder-path", onsubmit: (ev) => { ev.preventDefault(); open(path.value.trim() || "~"); } },
        host, h("button", { type: "button", class: "btn btn-icon", title: "Parent folder", "aria-label": "Parent folder", onclick: () => open(Launcher.parentOf(folder)) }, icon("up")), path, h("button", { type: "submit", class: "btn" }, "Open")),
      list,
      h("div", { class: "dialog-foot" }, h("span", { class: "hint" }, "Folders with a model are at the top."), h("div", { class: "spacer" }), h("button", { type: "button", class: "btn", onclick: () => pick(folder) }, "Use this folder")));
    dialog.showModal();
    path.focus();
    open(start);
  }
};
