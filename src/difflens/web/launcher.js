"use strict";

/*
 * New comparison: two models or two eval files, the prompts, and the setup check.
 *
 * `app` gives it `api(path, options)`, `notify(text, kind)`, `openRun(id)` and `onMode(mode)`. The app owns the
 * host list and calls `setHosts`. Two modes share the page: "checkpoints" and "results".
 */
FL.Launcher = class Launcher {
  static WIDE_FROM = 1040; // the width that gives the side column its place. launcher.css has the same one
  static MAX_PAIRS = 2; // more would cut the names
  /** Two small open models, for a machine with none: 269 MB each. */
  static EXAMPLE = ["HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M-Instruct"];

  constructor(root, app) {
    this.root = root;
    this.app = app;
    this.mode = "checkpoints";
    this.hosts = [{ host: "local", kind: "local", gpus: [] }];
    this.localName = "local";
    this.gpus = [];
    this.models = []; // from /api/models/recent
    this.files = new Map(); // what the server says about each chosen file, by its kind and path
    this.known = new Map(); // what this machine knows about each model, by its text
    this.asked = new Map(); // the requests for `known` that still run
    this.machine = "local"; // where the models are, or null when they are on two machines
    this.machineNote = null; // { text, isBad } about a remote machine
    this.runs = [];
    this.fromRun = null; // the run whose prompts the next run repeats
    this.defaults = []; // the measures that new comparisons start with, from the settings
    this.runOptions = null; // the options of the run that this form started from
    this.overrides = new Set(); // the options that a fix for a failed run changed, until the user changes them
    this.checked = null; // { key, report } of the last finished setup check
    this.pending = null; // { key, promise } of the setup check that runs now
    this.checkError = null;
    this.isLaunching = false;
    this.checkTurn = 0;
    this.doctorTurn = 0;
    this.build();
    window.addEventListener("pointerdown", () => { this.isPressed = true; }, true);
    for (const type of ["pointerup", "pointercancel"]) window.addEventListener(type, () => setTimeout(() => {
      this.isPressed = false;
      if (this.isLate) { this.isLate = false; this.renderAll(); }
    }), true);
    // An empty page starts in Model A. The app shows the page by changing `hidden`.
    // A run view can change the saved measures, so read them each time the page shows.
    new MutationObserver(() => { this.focusFirst(); this.reveal(); if (!root.hidden) this.loadMeasures(); }).observe(root, { attributes: true, attributeFilter: ["hidden"] });
  }

  // ---------------------------------------------------------------- layout

  build() {
    const { h, icon } = FL;
    const { select, segmented } = FL.controls;
    const el = this.el = {};
    /** A file field, and a line under it that says what is wrong with the file. */
    const file = (name, label, kind, options) => {
      const types = kind === "suite" ? ["Suite files (*.jsonl;*.json;*.yaml;*.yml)"] : ["JSON Lines (*.jsonl;*.json)"];
      el[name] = new FL.FilePicker({ label, kind, types, api: this.app.api, onPick: (path) => this.pickFile(name, path), ...options });
      return [el[name].el, el[`${name}Error`] = h("p", { class: "launch-note is-bad", role: "alert" })];
    };
    const number = (name, label, placeholder, props, note) => h("label", { class: "field" }, h("span", { class: "field-label" }, label),
      el[name] = h("input", { class: "input", type: "number", placeholder, ...props }), note && h("span", { class: "hint" }, note));
    const toggle = (name, label, note) => h("label", { class: "switch" }, el[name] = h("input", { type: "checkbox", role: "switch" }),
      h("span", null, label, el[`${name}Mark`], h("span", { class: "hint option-note" }, note)));
    for (const name of ["dtype", "gpu", "sequential"]) el[`${name}Mark`] = h("span", { class: "badge option-mark", hidden: true }, "Changed");
    const choose = (name) => () => { this.overrides.delete(name); this.changed(); };
    /** One side of a comparison: its name, its input, and a line under it. */
    const side = (letter, title, role, ...rest) => h("section", { class: "model", "aria-label": title },
      h("h2", null, h("span", { class: `side is-${letter}`, "aria-hidden": "true" }, letter.toUpperCase()), title, h("span", { class: "tag" }, role)), rest);
    const pair = (first, second, label, onclick) => h("div", { class: "models" }, first,
      h("div", { class: "model-divider" }, h("button", { type: "button", class: "btn swap", title: "Swap A and B", "aria-label": label, onclick }, icon("swap"))), second);
    /** The title, and one line under it. Both forms have both, so their fields start at the same place. */
    const head = (title, line, side) => h("div", { class: "launch-head" },
      h("div", { class: "launch-title-row" }, h("h1", { class: "launch-title" }, title), side), h("div", { class: "launch-line" }, line));

    // Models
    el.machine = h("p", { class: "hint run-on" });
    const source = {
      models: (picker) => { const host = picker ? this.limitOf(picker) : null; return host ? this.models.filter((m) => m.repo || FL.models.hostOf(m.ref) === host) : this.models; },
      limit: (picker) => this.limitOf(picker), hosts: () => this.hosts, hostName: (host) => this.hostName(host), api: this.app.api, reload: () => this.loadModels(),
      takenBy: (ref, picker) => [["modelA", "a"], ["modelB", "b"]].find(([name]) => el[name] !== picker && el[name].value === ref)?.[1],
    };
    const model = (name, letter, role) => {
      const title = `Model ${letter.toUpperCase()}`;
      el[name] = new FL.ModelPicker({ label: title, source, onPick: (ref) => this.pick(name, ref), onEnter: () => this.next() });
      return side(letter, title, role, el[name].el);
    };
    el.base = new FL.ModelPicker({ label: "Base model of the adapter", source, placeholder: "From the adapter", hint: "Choose one only if it was not found", isOptional: true, onPick: (ref) => this.setModel("base", ref) });
    el.pairs = h("div", { class: "pairs", role: "group", "aria-label": "Recent pairs", hidden: true });
    el.lead = h("p", { class: "hint" }, "Compare two checkpoints on the same prompts");
    el.pairNote = h("div", { class: "pair-note" });

    // Prompts
    el.suiteKind = h("div");
    el.suiteTitle = h("h2");
    el.suiteNote = h("p", { class: "hint" });
    el.packNote = h("p", { class: "hint prompt-note", hidden: true }, icon("info"), "These prompts expect chat models. A base model often fails them.");
    el.suiteField = h("div", { class: "prompt-set-body", hidden: true },
      file("suite", "Suite file", "suite", { hint: "A .jsonl or .json file, or a difflens.yaml", onEnter: () => this.next() }));
    const code = (text) => h("code", null, text);
    /** A part of the side column that folds. It is open while it has a column of its own. */
    const fold = (title, ...rest) => h("details", { class: "aside-fold" }, h("summary", null, icon("chevron", "twist"), title), rest);
    /** The fields of a line in a file, and an example. */
    const format = (title, line, fields, example, ...rest) => fold(title, h("div", { class: "file-format" }, h("p", { class: "hint" }, line),
      h("dl", { class: "file-fields" }, fields.map(([name, text]) => [h("dt", null, code(name)), h("dd", null, text)])), h("pre", { class: "text-block" }, example), rest));
    el.suiteFormat = format("File format", "One JSON object per line.", [["id", "A name, to find the prompt again"], ["prompt", "Required. The text, or messages for a chat"], ["tag", "guard (must still pass) or target (is meant to improve)"], ["category", "A group for the results"],
      ["checks", ["json, contains:", h("i", null, "text"), ", not_contains:", h("i", null, "text"), ", regex:", h("i", null, "pattern"), " or no_loop"]]], '{"id": "refund-1", "prompt": "…",\n "tag": "guard", "checks": ["json"]}');
    el.pack = h("div", { class: "pack" }, h("p", { class: "empty" }, "Loading prompts"));
    el.previewTitle = h("span");
    el.preview = fold(el.previewTitle, el.pack);
    el.measures = h("div", { class: "measures-line", hidden: true });
    el.resultsMeasures = h("div", { class: "measures-line", hidden: true });
    this.suiteKind = "smoke";

    // Advanced options
    el.dtype = select({ label: "dtype", options: [["bf16", "bf16"], ["fp16", "fp16"], ["fp32", "fp32"]], value: "bf16", onChange: choose("dtype") });
    el.gpu = select({ label: "GPU", options: [["", "Automatic"]], value: "", onChange: choose("gpu") });
    el.sampling = segmented("Sampling", [["", "Default"], ["greedy", "Greedy"], ["sampled", "Sampled"]], "", () => this.renderAdvanced());
    el.samplingNote = h("p", { class: "hint" });
    el.sampledFields = h("div", { class: "number-fields", hidden: true },
      number("samples", "k", "1", { min: 1, max: 64, step: 1 }, "Answers per prompt."),
      number("temperature", "temperature", "0.6", { min: 0, max: 5, step: "any" }),
      number("topP", "top_p", "0.95", { min: 0, max: 1, step: "any" }),
      number("seed", "seed", "42", { step: 1 }));
    el.advancedTitle = h("span", null, "Advanced options");
    el.advanced = h("details", { class: "advanced" },
      h("summary", null, icon("chevron", "twist"), el.advancedTitle),
      h("div", { class: "advanced-body" },
        h("div", { class: "switches" },
          toggle("sequential", "sequential", "Loads one model at a time. Uses less memory, but is slower. Same answers."),
          toggle("force", "force", "Runs again even if this comparison is saved."),
          toggle("trustRemoteCode", "trust_remote_code", "Runs Python code from the model. Only for models you trust."))));
    el.baseField = h("div", { class: "field", hidden: true }, h("span", { class: "field-label" }, "Base model of the adapter", FL.helpButton("adapter")), el.base.el);
    el.options = h("section", { class: "options", "aria-label": "Generation" }, h("h2", null, "Generation"),
      h("div", { class: "option-fields" },
        h("div", { class: "field" }, h("span", { class: "field-label" }, "Sampling"), el.sampling),
        number("maxTokens", "max_new_tokens", "256", { min: 1, max: 32768, step: 1 }),
        h("div", { class: "field" }, h("span", { class: "field-label" }, "dtype", el.dtypeMark), el.dtype),
        el.gpuField = h("div", { class: "field", hidden: true }, h("span", { class: "field-label" }, "GPU", el.gpuMark), el.gpu)),
      el.samplingNote, el.sampledFields);

    // Setup check
    el.checkHead = h("div", { class: "setup-head" });
    el.checkBody = h("div", { class: "setup-body", "aria-live": "polite" });
    el.launchNote = h("p", { class: "launch-note", role: "status" });
    el.launch = h("button", { type: "submit", class: "btn btn-primary btn-large" }, "Compare");
    el.setup = h("section", { class: "setup", "aria-label": "Preflight", hidden: true }, el.checkHead, el.checkBody);

    el.checkpoints = h("form", { class: "launch-form", novalidate: true, onsubmit: (ev) => { ev.preventDefault(); this.launch(); } },
      head("Compare two models", [el.pairs, el.lead], el.machine),
      h("div", { class: "launch-main" },
        pair(model("modelA", "a", "Baseline"), model("modelB", "b", "Candidate"), "Swap Model A and Model B", () => this.swap()),
        el.pairNote, el.baseField,
        h("section", { class: "prompt-set", "aria-label": "Prompts to test" },
          h("div", { class: "prompt-set-head" }, h("div", null, el.suiteTitle, el.suiteNote), el.suiteKind),
          el.packNote, el.suiteField, el.measures),
        el.options, el.advanced),
      h("div", { class: "launch-aside" }, el.setup, el.preview, el.suiteFormat),
      h("div", { class: "launch-foot" }, el.launchNote, el.launch));

    this.buildResults({ file, side, pair, head, format });
    FL.fill(this.root, el.checkpoints, el.results);
    let isWide = null;
    new ResizeObserver(([{ contentRect: { width } }]) => {
      if (!width || isWide === (width >= FL.Launcher.WIDE_FROM)) return;
      isWide = width >= FL.Launcher.WIDE_FROM;
      for (const part of this.root.querySelectorAll(".aside-fold")) part.open = isWide;
    }).observe(this.root);
    this.bind();
    this.renderSuite();
    this.changed();
    this.renderFiles();
  }

  /** The form for eval files. It uses the same parts as the form for models. */
  buildResults({ file, side, pair, head, format }) {
    const { h } = FL;
    const { el } = this;
    const evalFile = (name, letter, role) => {
      const title = `Eval file ${letter.toUpperCase()}`;
      const takenBy = (ref, picker) => [["resultsA", "a"], ["resultsB", "b"]].find(([other]) => el[other] !== picker && el[other]?.value === ref)?.[1];
      return side(letter, title, role, file(name, title, "results", { takenBy, onEnter: () => this.nextFile() }));
    };
    el.resultsNote = h("p", { class: "launch-note", role: "status" });
    el.launchResults = h("button", { type: "submit", class: "btn btn-primary btn-large" }, "Compare");
    el.results = h("form", { class: "launch-form", novalidate: true, hidden: true, onsubmit: (ev) => { ev.preventDefault(); this.launchResults(); } },
      head("Compare eval files", h("p", { class: "hint" }, "Compare two JSONL output files without loading models")),
      h("div", { class: "launch-main" },
        pair(evalFile("resultsA", "a", "Baseline"), evalFile("resultsB", "b", "Candidate"), "Swap eval file A and eval file B", () => this.swap("resultsA", "resultsB")),
        h("section", { class: "prompt-set", "aria-label": "Checks" },
          h("div", { class: "prompt-set-head" }, h("div", null, h("h2", null, "Checks", h("span", { class: "tag" }, " · Optional")),
            h("p", { class: "hint" }, "Add checks from a suite file, or use the results in the files."))),
          h("div", { class: "prompt-set-body" }, file("resultsSuite", "Suite file", "suite", { hint: "A .jsonl or .json file, or a difflens.yaml", isOptional: true })), el.resultsMeasures)),
      h("div", { class: "launch-aside" }, format("File format", ["One JSON object per line, matched by ", h("code", null, "id"), "."],
        [["id", "Same in both files"], ["output", "Required. The answer"], ["prompt", "The question"], ["tag", "guard (must still pass) or target (is meant to improve)"], ["passed", "true or false, if already scored"]],
        '{"id": "q1", "prompt": "…",\n "output": "…", "passed": true}', h("p", { class: "hint" }, "Eval files have no token scores."))),
      h("div", { class: "launch-foot" }, el.resultsNote, el.launchResults));
  }

  bind() {
    const { el } = this;
    el.sequential.addEventListener("change", () => { this.overrides.delete("sequential"); this.changed(); });
    for (const name of ["maxTokens", "samples", "temperature", "topP", "seed", "force", "trustRemoteCode"]) el[name].addEventListener("input", () => { this.launchError = null; this.renderAdvanced(); this.renderLaunch(); });
  }

  // ---------------------------------------------------------------- files

  /** A choice in a file field. The focus then goes to what is left to do. */
  pickFile(name, path) {
    this.el[name].value = path;
    this.launchError = this.resultsError = null;
    this.files.delete(this.fileKey(name)); // the file can be different now
    this.renderFiles();
    if (!path || !this.el[name].el.contains(document.activeElement)) return;
    if (name === "suite") this.next({ canStart: false }); else if (name !== "resultsSuite") this.nextFile({ canStart: false });
  }

  fileKey(name) { return `${this.el[name].kind}\n${this.el[name].value}`; }

  /** What the server says about the file in a field: undefined while it is not known, and null if it could not be asked. */
  fileOf(name) {
    const { kind, value } = this.el[name];
    if (!value) return undefined;
    const key = this.fileKey(name);
    if (!this.files.has(key)) {
      this.files.set(key, undefined);
      this.app.api(`/api/files/describe?kind=${kind}&path=${encodeURIComponent(value)}`).catch(() => null)
        .then((file) => { this.files.set(key, file); this.renderFiles(); });
    }
    return this.files.get(key);
  }

  renderFiles() {
    if (this.isPressed) { this.isLate = true; return; }
    const { el } = this;
    for (const name of ["suite", "resultsA", "resultsB", "resultsSuite"]) {
      const file = this.fileOf(name);
      const path = el[name].value;
      const rows = file?.count && FL.plural(file.count, el[name].kind === "suite" ? "prompt" : "row");
      const isTwin = name === "resultsA" || name === "resultsB";
      const twins = isTwin ? [el.resultsA.value, el.resultsB.value].filter(Boolean).map((ref) => FL.models.place(ref)) : [];
      el[name].show(path, path ? FL.models.factLine([rows, file?.note].filter(Boolean), FL.models.place(path), twins) : []);
      el[`${name}Error`].textContent = file?.problem || "";
    }
    this.renderCheck();
    this.renderLaunch();
    this.renderResults();
  }

  /** What is wrong with the suite file as `{ text, isBad }`, or null when the prompts are ready. */
  get suiteProblem() {
    if (this.suiteKind !== "file") return null;
    if (!this.el.suite.value) return { text: "Choose a suite file" };
    return this.fileOf("suite")?.problem ? { text: "Fix the suite file", isBad: true } : null;
  }

  /** Go to the empty eval file, or start. */
  nextFile({ canStart = true } = {}) {
    const empty = [this.el.resultsA, this.el.resultsB].find((picker) => !picker.value);
    if (empty) empty.open(); else if (canStart) this.launchResults(); else this.el.launchResults.focus();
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

  /** Called by the app when it knows the hosts. `localName` is what this machine is called. */
  setHosts(hosts, localName) {
    this.hosts = hosts;
    this.localName = localName;
    if (this.machine === "local") this.setGpus(hosts.find((x) => x.host === "local")?.gpus || []);
    for (const name of ["modelA", "modelB", "base"]) this.el[name].refresh();
    this.changed();
  }

  /** The machine that has the files of the other models, or null when they work on any machine. */
  limitOf(picker) {
    const { modelA, modelB } = this.el;
    return [modelA, modelB].filter((other) => other !== picker).map((other) => FL.models.hostOf(other.value)).find(Boolean) ?? null;
  }

  hostName(host) { return host === "local" ? this.localName : host; }

  setGpus(gpus) {
    this.gpus = gpus;
    const chosen = this.el.gpu.value;
    // A fix can name a GPU before the machine answers. It stays, and the setup check says if it does not exist.
    const isUnlisted = chosen !== "" && !gpus.some((g) => g.index === chosen);
    this.el.gpu.setOptions([["", "Automatic"], ...gpus.map((g) => [g.index, `${g.index}: ${g.name}`, `${FL.num(g.free_vram_gb, 1)} of ${FL.num(g.total_vram_gb, 1)} GB free`]), ...(isUnlisted ? [[chosen, `GPU ${chosen}`]] : [])]);
  }

  /** The run goes to the machine that has the model files. A Hugging Face name works on any machine. */
  findMachine() {
    const [a, b] = ["modelA", "modelB"].map((name) => FL.models.hostOf(this.el[name].value));
    const next = a && b && a !== b ? null : a || b || "local";
    if (next === this.machine) return;
    this.machine = next;
    this.doctorTurn++;
    this.machineNote = null;
    this.el.gpu.value = ""; // the number means another GPU there
    this.overrides.delete("gpu");
    this.setGpus((next === "local" && this.hosts.find((x) => x.host === "local")?.gpus) || []);
    if (next && next !== "local") this.checkHost(next);
  }

  /** Check a remote machine, and say in one line if it is ready. */
  async checkHost(host) {
    const turn = this.doctorTurn;
    this.machineNote = { text: "Connecting" };
    let report;
    try {
      report = await this.app.api(`/api/hosts/${encodeURIComponent(host)}/doctor`);
    } catch (err) {
      report = { ok: false, error: err.message };
    }
    if (turn !== this.doctorTurn) return;
    this.setGpus(report.gpus || []);
    const gpu = report.gpus?.length ? FL.plural(report.gpus.length, "GPU") : "no GPU, so it runs on the CPU";
    this.machineNote = report.ok
      ? { text: ["Ready", gpu, report.packages?.torch && `torch ${report.packages.torch}`, FL.isNum(report.free_disk_gb) && `${Math.round(report.free_disk_gb)} GB of disk free`].filter(Boolean).join(", ") }
      : { ...FL.models.sshProblem(host, report.error || "Not ready"), isBad: true };
    this.renderMachine();
    this.renderAdvanced();
  }

  renderMachine() {
    const { h } = FL;
    const { machine, machineNote: note } = this;
    // Without SSH machines there is no question, and the sidebar has the name of this one.
    this.el.machine.hidden = machine === null || (machine === "local" && this.hosts.length < 2);
    FL.fill(this.el.machine, note?.isBad ? h("span", { class: "is-warn", title: note.detail }, note.text)
      : ["Runs on ", h("b", null, this.hostName(machine)), note && ` · ${note.text}`]);
  }

  // ---------------------------------------------------------------- models

  /**
   * The model of a run, as text for a picker. A run that started in a terminal can have a relative path. That means
   * another folder here, or a Hugging Face name, so use the full path that the run saved.
   */
  static inputOf(model) { return model.kind === "local" && !/^[~/]/.test(model.raw) ? model.path : model.raw; }

  /** The same for a name from the run list, which has no full paths. The run itself has them. */
  async fullRef(ref) {
    const row = FL.models.parsePath(ref) ? null : this.runs.find((r) => r.model_a === ref || r.model_b === ref);
    if (!row) return ref;
    try {
      const run = await this.app.api(`/api/runs/${encodeURIComponent(row.run_id)}/manifest`);
      return FL.Launcher.inputOf(row.model_a === ref ? run.model_a : run.model_b);
    } catch {
      return ref; // the setup check says if this is not a model
    }
  }

  setModel(name, ref) {
    this.el[name].value = ref;
    this.changed();
  }

  /** Get what this machine knows about a model, from the list or from the server. */
  learn(ref) {
    if (!ref || this.known.has(ref)) return this.known.get(ref);
    const ask = async () => {
      let model = null;
      try {
        model = await this.app.api(`/api/models/describe?ref=${encodeURIComponent(ref)}`);
      } catch { /* the setup check says what is wrong */ }
      this.asked.delete(ref);
      this.known.set(ref, model);
      this.matchBase();
      this.renderAll();
      this.renderAdvanced();
      return model;
    };
    if (!this.asked.has(ref)) this.asked.set(ref, ask());
    return this.asked.get(ref);
  }

  /** The name that the list has for the files at `ref`, so that a cache folder of an old run becomes its Hugging Face name. */
  listed(ref) { return this.models.find((m) => m.kind === "hf_hub" && m.path === ref)?.ref ?? ref; }

  /**
   * Write the base of an adapter the way the adapter does, if both texts mean the same files. The setup check compares
   * the texts, so without this it says that the adapter has a different base.
   */
  matchBase() {
    const { modelA, modelB } = this.el;
    for (const [adapter, other] of [[modelB, modelA], [modelA, modelB]]) {
      const base = this.known.get(adapter.value)?.base;
      if (!base || !other.value || other.value === base) continue;
      const path = this.known.get(other.value)?.path;
      const known = this.learn(base);
      if (path && known?.path === path) { other.value = base; this.changed(); }
    }
  }

  /** Forget the models that were not complete, because a download or a training run can finish them. */
  forget() { for (const [ref, model] of this.known) if (model?.state !== "ready") this.known.delete(ref); }

  /** A choice in a picker. The focus then goes to what is left to do. */
  async pick(name, chosen) {
    const { el } = this;
    const other = el[name === "modelA" ? "modelB" : "modelA"];
    let ref = this.listed(await this.fullRef(chosen));
    this.forget();
    const cached = this.known.get(ref);
    // Another machine does not have this cache folder, but it can get the same revision from Hugging Face.
    if (cached?.repo && cached.kind === "local" && ![null, "local"].includes(FL.models.hostOf(other.value))) ref = `${cached.repo}@${cached.path.split("/").pop()}`;
    this.setModel(name, ref);
    const model = await this.learn(ref);
    // An adapter is almost always compared with the model it was trained on.
    if (name === "modelB" && model?.is_lora && model.base && !el.modelA.value) this.setModel("modelA", model.base);
    if (el[name].value === ref && el[name].el.contains(document.activeElement)) this.next({ canStart: false });
  }

  /** Put the focus in Model A of an empty page, unless the user is somewhere else. */
  focusFirst() {
    if (document.querySelector(":popover-open")) return; // such as the form for the session token
    const { modelA, modelB } = this.el;
    const isFree = document.activeElement === document.body || document.activeElement?.closest("#main, #new-comparison") === document.activeElement;
    if (!this.root.hidden && this.mode === "checkpoints" && !modelA.value && !modelB.value && isFree) modelA.focus();
  }

  /** Go to the empty model, or start. `launch` waits for the setup check and stops if it finds a problem. */
  next({ canStart = true } = {}) {
    const empty = [this.el.modelA, this.el.modelB].find((picker) => !picker.value);
    if (empty) empty.open(); else if (canStart) this.launch(); else this.el.launch.focus();
  }

  swap(a = "modelA", b = "modelB") {
    const [first, second] = [this.el[a], this.el[b]];
    [first.value, second.value] = [second.value, first.value];
    if (a === "modelA") this.changed(); else this.renderFiles();
  }

  /** What makes a model the same one in two runs. A Hugging Face model can be a cache path or a name. */
  static idOf(ref) { return FL.hubName(ref) ?? ref.replace(/(.)\/+$/, "$1").replace(/@[0-9a-f]{40}$/, ""); }

  /** Called at the start and each time a picker opens, because a training run can add models at any time. */
  async loadModels() {
    let models;
    try {
      ({ models } = await this.app.api("/api/models/recent"));
    } catch {
      return; // the page works without this list
    }
    if (!models.length && !this.isEmptyMachine) { this.isEmptyMachine = true; this.renderPairs(); }
    if (JSON.stringify(models) === JSON.stringify(this.models)) return;
    this.models = models;
    for (const model of this.models) this.known.set(model.ref, model);
    for (const name of ["modelA", "modelB", "base"]) this.el[name].refresh();
    this.renderModels();
    this.renderPairs();
  }

  /** Called by the app when it has the list of runs. */
  setRuns(runs) {
    this.runs = runs;
    this.renderPairs();
  }

  /** The last pairs of models that still exist, or an example on a machine with no models. A click fills both models, and Enter then starts. */
  renderPairs() {
    const { h } = FL;
    const { el } = this;
    const { idOf } = FL.Launcher;
    const known = new Set(this.models.map((m) => idOf(m.ref)));
    const pairs = new Map();
    for (const { model_a: a, model_b: b, mode } of this.runs) {
      const ids = [idOf(a), idOf(b)];
      if (mode !== "results_diff" && ids.every((id) => known.has(id)) && !pairs.has(ids.join("\n"))) pairs.set(ids.join("\n"), [a, b]);
    }
    const isExample = Boolean(this.isEmptyMachine && !this.models.length && !this.runs.length);
    if (isExample) pairs.set("", FL.Launcher.EXAMPLE);
    const pick = async (a, b) => {
      [el.modelA.value, el.modelB.value] = (await Promise.all([this.fullRef(a), this.fullRef(b)])).map((ref) => this.listed(ref));
      this.changed();
      el.launch.focus();
    };
    const side = (letter) => h("span", { class: `side is-${letter}`, "aria-hidden": "true" }, letter.toUpperCase());
    el.pairs.hidden = pairs.size === 0;
    el.lead.hidden = pairs.size > 0;
    FL.fill(el.pairs, h("span", { class: "hint" }, isExample ? "Try" : "Recent"), h("div", { class: "pair-list" }, [...pairs.values()].slice(0, FL.Launcher.MAX_PAIRS).map(([a, b]) =>
      h("button", { type: "button", class: "pick pair-pick", title: `${idOf(a)} → ${idOf(b)}`, onclick: () => pick(a, b) },
        side("a"), h("span", { class: "truncate" }, FL.modelName(a, b)), side("b"), h("span", { class: "truncate" }, FL.modelName(b, a)))),
      isExample && h("span", { class: "hint" }, "540 MB download")));
  }

  /** True for a Hugging Face model whose files are not all here, so the setup check could not read them. */
  isUnchecked(ref) {
    const model = this.known.get(ref);
    return this.machine === "local" && model?.kind === "hf_hub" && ["not_downloaded", "partial", "no_weights"].includes(model.state);
  }

  /** What is known about one model: from its files, and from the setup check when that is done. `more` is for the hover text. */
  factsOf(ref, info, side) {
    const { models } = FL;
    const isHub = models.hostOf(ref) === null;
    const local = this.known.get(ref) || {};
    const known = this.machine === "local" ? local : models.elsewhere(local);
    const isRead = Boolean(info && (info.architecture || info.model_type || info.format === "lora_adapter"));
    const isMissing = info && !info.exists && this.checked.report.findings.some((f) => f.code === "CHECKPOINT_NOT_FOUND" && f.side === side);
    const problem = models.problem(known) || (isMissing && !isHub ? "No folder at this path" : null);
    if (problem) return { problem, facts: [problem] };
    const model = { ...known, ...(isRead && {
      is_lora: info.format === "lora_adapter", base: info.base_model_name_or_path || known.base, rank: info.lora_r || known.rank,
      model_type: info.model_type || info.architecture, params_b: info.estimated_params_b,
    }) };
    return {
      facts: models.facts(model),
      more: [this.isUnchecked(ref) && "Checked when the run starts", models.size(model.size_bytes), info?.num_hidden_layers && `${info.num_hidden_layers} layers`, models.params(model.params_b)].filter(Boolean),
    };
  }

  /** The line under each model, and what both models say together. */
  renderModels() {
    const { h, icon } = FL;
    const { el } = this;
    const { models } = FL;
    const report = this.isCurrent ? this.checked.report : null;
    const [a, b] = [el.modelA.value, el.modelB.value];
    const places = [a, b].map((ref) => (ref ? models.place(ref, this.known.get(ref)?.repo) : ""));
    const isTwin = a && b && FL.modelName(a) === FL.modelName(b);
    [[el.modelA, report?.model_a, places[0], "a"], [el.modelB, report?.model_b, places[1], "b"], [el.base]].forEach(([picker, info, place, side]) => {
      const { facts, more = [], problem } = this.factsOf(picker.value, info, side);
      picker.show(picker.value, models.factLine(facts, place ?? (picker.value && models.place(picker.value)), isTwin ? places : []), { isBad: Boolean(problem), more });
    });

    const adapter = this.known.get(b);
    const suggested = !a && adapter?.is_lora && adapter.base;
    const codes = new Set((report?.findings || []).map((f) => f.code));
    const needsBase = report && [report.model_a, report.model_b].some((m) => m.format === "lora_adapter" && !m.base_model_name_or_path && !m.ref?.base_model);
    const say = (text, action, run) => h("div", { class: "notice is-info" }, icon("info"), h("span", null, text), action && h("button", { type: "button", class: "link", onclick: run }, action));
    FL.fill(el.pairNote,
      a && a === b && say("Model A and Model B are the same."),
      suggested && say("Model B is an adapter.", `Use ${FL.modelName(suggested)} as Model A`, () => this.setModel("modelA", suggested)),
      (needsBase || codes.has("LORA_BASE_MISMATCH")) && !el.base.value && say(needsBase ? "The base model of the adapter was not found." : "The adapter was trained on a different base model.", "Set the base model", () => { el.baseField.hidden = false; el.base.open(); }));
    el.packNote.hidden = this.suiteKind !== "smoke" || !report || ![report.model_a, report.model_b].some((m) => m.has_chat_template === false);
  }

  // ---------------------------------------------------------------- prompts

  setSuiteKind(kind) {
    this.suiteKind = kind;
    this.launchError = null;
    this.renderSuite();
    this.renderModels();
    this.renderLaunch();
    this.renderCheck();
  }

  renderSuite() {
    const { h } = FL;
    const { el, suiteKind: kind } = this;
    const from = this.fromRun?.prompts || [];
    const regressed = from.filter((p) => p.check_delta === "pass->fail");
    FL.fill(el.suiteKind, FL.controls.segmented("Prompts", [["smoke", "Built-in"], ["file", "Suite file"], ...(from.length ? [["same", "Same prompts"]] : []), ...(regressed.length ? [["run", "Regressions"]] : [])], kind, (next) => this.setSuiteKind(next)));
    const prompts = kind === "run" || kind === "same" ? (kind === "run" ? regressed : from).map((p) => ({ id: p.prompt_id, prompt: p.prompt_text, tag: p.tag, category: p.category, checks: [], ...p.original_prompt })) : this.packPrompts;
    const count = (tag) => prompts.filter((p) => p.tag === tag).length;
    const title = { smoke: "Built-in prompts", file: "Suite file", same: "Same prompts", run: "Regressions" }[kind];
    FL.fill(el.suiteTitle, title, kind !== "file" && prompts && h("span", { class: "tag" }, ` · ${prompts.length}`));
    el.suiteNote.textContent = {
      smoke: prompts ? `${count("guard")} guard · ${count("target")} target` : "Loading prompts",
      file: "Your own prompts and checks.",
      same: this.fromRun && `From ${FL.modelName(this.fromRun.model_a.raw)} → ${FL.modelName(this.fromRun.model_b.raw)}`,
      run: "Prompts that passed in A and failed in B.",
    }[kind];
    el.suiteField.hidden = kind !== "file";
    el.preview.hidden = kind === "file";
    el.suiteFormat.hidden = kind !== "file";
    el.previewTitle.textContent = title;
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

  // ---------------------------------------------------------------- measures

  async loadMeasures() {
    try {
      this.defaults = await FL.measures.loadDefaults(this.app.api);
    } catch (err) {
      console.warn("DiffLens could not read the saved measures.", err);
    }
    this.renderMeasures();
  }

  /** The measures of the run this form started from. The server also carries them when the run repeats its prompts. */
  get carried() { return (this.fromRun?.measures || []).map(FL.measures.specOf); }

  /** The measures of the next comparison: those of the earlier run, then the saved ones. A name counts once. */
  measureSpecs({ withCarried = true } = {}) {
    const carried = withCarried ? this.carried : [];
    return [...carried, ...this.defaults.filter((d) => !carried.some((c) => FL.measures.sameName(c.name, d.name)))];
  }

  /** One quiet line under the prompts: the measures that the next comparison starts with. Nothing without any. */
  renderMeasures() {
    const { h, icon } = FL;
    const draw = (box, withCarried) => {
      const carried = withCarried ? this.carried : [];
      const saved = this.measureSpecs({ withCarried }).slice(carried.length);
      box.hidden = !carried.length && !saved.length;
      if (box.hidden) { FL.fill(box); return; }
      const drop = (names) => this.dropMeasures(names);
      FL.fill(box, h("span", { class: "measures-line-label" }, "Metrics"),
        carried.length > 0 && h("span", { class: "measure-pick is-carried", title: "From the run that this comparison starts from" }, `${carried.map((m) => m.name).join(", ")} (from the earlier run)`),
        saved.map((m) => h("span", { class: "measure-pick", title: FL.measures.howText(m) }, h("span", { class: "truncate" }, m.name),
          h("button", { type: "button", class: "btn btn-icon", title: `Stop using ${m.name} in new comparisons`, "aria-label": `Stop using ${m.name} in new comparisons`, onclick: () => drop([m.name]) }, icon("close")))),
        saved.length > 1 && h("button", { type: "button", class: "link", title: "Stop using these metrics in new comparisons", onclick: () => drop(saved.map((m) => m.name)) }, "Remove all"));
    };
    draw(this.el.measures, true);
    draw(this.el.resultsMeasures, false);
  }

  /** Take measures out of the saved ones, so this and later comparisons start without them. */
  async dropMeasures(names) {
    const box = [this.el.measures, this.el.resultsMeasures].find((el) => el.contains(document.activeElement));
    const before = this.defaults;
    this.defaults = before.filter((m) => !names.some((name) => FL.measures.sameName(name, m.name)));
    // The button that had the focus is gone. The first one in the line takes it, else the main button.
    const draw = () => {
      this.renderMeasures();
      if (box) (box.querySelector("button") || (box === this.el.measures ? this.el.launch : this.el.launchResults)).focus();
    };
    draw();
    try {
      this.defaults = await FL.measures.saveDefaults(this.app.api, this.defaults);
    } catch (err) {
      this.defaults = before;
      this.app.notify(err.message, "bad");
    }
    draw();
  }

  /** Get the prompts and the recent models. The app calls this once it has a session. */
  load() {
    this.loadMeasures();
    if (!this.packPrompts) this.loadPack();
    this.loadModels();
    this.focusFirst();
  }

  renderPack(prompts) {
    const { h, icon } = FL;
    const textOf = (p) => p.prompt || (p.messages || []).map((m) => m.content).join("\n");
    const row = (p) => h("details", { class: "pack-row" },
      h("summary", null, icon("chevron", "twist"), h("span", { class: "pack-kind" }, p.category || p.id), h("span", { class: "truncate muted" }, textOf(p))),
      h("div", { class: "pack-detail" }, h("p", { class: "prompt-text" }, textOf(p)),
        (p.checks || []).length > 0 && h("ul", { class: "pack-checks" }, this.checkText(p).map((text) => h("li", null, icon("check"), text)))));
    const groups = [["guard", "guard", "keep"], ["target", "target", "improve"], ["neutral", "neutral"]]
      .map(([tag, title, help]) => ({ title, help, list: prompts.filter((p) => p.tag === tag) })).filter((g) => g.list.length);
    FL.fill(this.el.pack, groups.map(({ title, help, list }) => h("section", { "aria-label": title },
      h("h3", { class: "pack-title" }, title, h("span", { class: "tag" }, list.length), help && FL.helpButton(help)), list.map(row))));
  }

  /** The checks of a prompt in words, from the same text as the run view. */
  checkText(p) {
    const outcomes = p.checks.map((c) => ({ name: c.name || c.type, passed: true }));
    return FL.explain.checkRows({ original_prompt: p, checks_a: outcomes, checks_b: [] }).map((r) => r.asks);
  }

  /**
   * Set the form from a run. `prompts` is "run" for its regressions or "same" for all of its prompts. `options` replaces
   * options of the run after a failure. It has `sequential`, `dtype` and `gpu_index`, as in the request.
   */
  prefillFromRun(run, prompts, options = {}) {
    const { el } = this;
    this.setMode("checkpoints");
    this.fromRun = run;
    const { inputOf } = FL.Launcher;
    el.modelA.value = inputOf(run.model_a);
    el.modelB.value = inputOf(run.model_b);
    // The base is saved as it was typed. It is often Model A, whose full path is known.
    const base = run.model_b.base_model || run.model_a.base_model || "";
    el.base.value = base === run.model_a.raw ? el.modelA.value : base;
    const meta = run.metadata || {};
    const dtype = { "torch.bfloat16": "bf16", "torch.float16": "fp16", "torch.float32": "fp32" }[meta.dtype] || meta.dtype; // the engine stores the torch name
    el.dtype.value = ["bf16", "fp16", "fp32"].includes(dtype) ? dtype : "bf16";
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
    this.applyOptions(options);
    // A run that failed early has no prompts.
    const hasPrompts = (run.prompts || []).length > 0;
    if (!hasPrompts) this.app.notify("That run has no saved prompts, so the built-in prompts are set.");
    this.setSuiteKind(hasPrompts ? prompts : "smoke");
    this.renderMeasures();
    this.changed();
  }

  /** Set the options of a fix, mark the ones that are new, and open their section. */
  applyOptions({ sequential, dtype, gpu_index: gpu }) {
    const { el } = this;
    this.overrides.clear();
    // The run saved the GPU that it got, also when the choice was automatic. So only a fix sets one.
    el.gpu.value = "";
    this.findMachine(); // before the GPU, because another machine clears it
    this.runOptions = this.options();
    if (sequential !== undefined && sequential !== el.sequential.checked) { el.sequential.checked = sequential; this.overrides.add("sequential"); }
    if (["bf16", "fp16", "fp32"].includes(dtype) && dtype !== el.dtype.value) { el.dtype.value = dtype; this.overrides.add("dtype"); }
    if (Number.isInteger(gpu)) {
      el.gpu.setOptions([[gpu, `GPU ${gpu}`]], gpu);
      this.setGpus(this.gpus);
      this.overrides.add("gpu");
    }
    if (this.overrides.has("sequential")) el.advanced.open = true;
    this.isRevealing = this.overrides.size > 0;
    this.reveal();
  }

  /** Scroll to the options that a fix changed. The app can set the form before it shows this page. */
  reveal() {
    if (!this.isRevealing || this.root.hidden) return;
    this.isRevealing = false;
    this.renderAdvanced();
    // From the last one to the first, so all of them show if there is room.
    for (const mark of [...this.root.querySelectorAll(".option-mark:not([hidden])")].reverse()) mark.closest(".field, .switch").scrollIntoView({ block: "nearest" });
  }

  // ---------------------------------------------------------------- setup check

  request() {
    const { el } = this;
    return {
      model_a: el.modelA.value, model_b: el.modelB.value, base_model: el.base.value || null,
      dtype: el.dtype.value, gpu_index: el.gpu.value === "" ? null : Number(el.gpu.value), sequential: el.sequential.checked,
    };
  }

  get key() { return JSON.stringify(this.request()); }

  /** True when the last setup check fits the inputs as they are now. */
  get isCurrent() { return this.checked !== null && this.checked.key === this.key; }

  isBlocked(report) { return Boolean(report && (!report.ok || FL.explain.summarizePreflight(report).counts.blocks > 0)); }

  /** An input that the setup check reads has changed. */
  changed() {
    this.launchError = null;
    this.findMachine();
    for (const name of ["modelA", "modelB", "base"]) this.learn(this.el[name].value);
    this.matchBase();
    this.preflight();
    this.renderAdvanced();
    this.renderAll();
  }

  renderAll() {
    // The text box of a picker commits when the mouse goes down on another control. That control must stay until the click.
    if (this.isPressed) { this.isLate = true; return; }
    this.renderMachine();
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
    this.forget();
    this.files.clear();
    this.changed();
    this.renderFiles();
  }

  renderCheck() {
    const { h, icon } = FL;
    const { el, checked } = this;
    const report = checked?.report;
    const isBusy = this.pending !== null;
    const isStale = Boolean(report) && !this.isCurrent;
    el.setup.classList.toggle("is-stale", isStale);
    el.setup.hidden = !report && !isBusy && !this.checkError; // nothing to say before two models are there
    FL.fill(el.checkHead, h("h2", null, "Preflight"), FL.helpButton("setup"), h("div", { class: "spacer" }),
      isBusy ? h("span", { class: "hint" }, "Checking") : (report || this.checkError) && h("button", { type: "button", class: "btn btn-quiet", onclick: () => this.checkAgain() }, isStale ? "Check now" : "Check again"));

    const meter = isBusy && h("div", { class: "meter is-waiting", role: "progressbar", "aria-label": "Checking the models" }, h("i"));
    if (!report) {
      FL.fill(el.checkBody, meter,
        this.checkError && h("p", { class: "notice is-bad" }, icon("alert"), this.checkError));
      return;
    }

    // For a model that is not here, the line at the top says more than the finding.
    const summary = FL.explain.summarizePreflight({ ...report, findings: report.findings.filter((f) => f.code !== "HF_HUB_UNVERIFIED_OFFLINE") });
    const waiting = [["Model A", el.modelA.value], ["Model B", el.modelB.value]].filter(([, ref]) => this.isUnchecked(ref)).map(([name]) => name);
    const suite = summary.tone !== "bad" && this.suiteProblem;
    const isWaiting = waiting.length > 0 && summary.tone !== "bad" && !suite;
    const notes = summary.groups.reduce((n, g) => n + g.findings.length, 0); // all of them, because the list has all of them
    const [mark, tone] = suite ? (suite.isBad ? ["cross-circle", "is-bad"] : ["info", "muted"]) : isWaiting ? ["info", "muted"] : { bad: ["cross-circle", "is-bad"], warn: ["alert", "is-warn"], neutral: ["check-circle", "is-good"] }[summary.tone];
    // Memory has its own section, so findings about loading go there.
    const speed = summary.groups.find((g) => g.scope === "speed");
    FL.fill(el.checkBody, meter,
      h("p", { class: "setup-verdict" }, icon(mark, tone), suite ? suite.text : isWaiting ? `${waiting.join(" and ")} ${waiting.length > 1 ? "need" : "needs"} a download` : summary.tone !== "bad" && notes ? `Ready · ${FL.plural(notes, "note")}` : summary.headline),
      isWaiting && h("p", { class: "hint" }, `${waiting.length > 1 ? "They are" : "It is"} downloaded and checked when the run starts.`),
      summary.groups.filter((g) => g !== speed).map((g) => this.findingGroup(g)),
      this.memory(report, speed),
      this.fileTable(report.model_a, report.model_b));
  }

  /** Findings that share a reason, one line each. */
  findingGroup({ scope, title, findings }) {
    const { h } = FL;
    const [mark, tone] = { blocks: ["cross-circle", "is-bad"], comparison: ["alert", "is-warn"] }[scope] || ["info", "muted"];
    // The line at the top already says that these come first.
    return h("section", { class: "setup-group", "aria-label": title }, scope !== "blocks" && h("h3", null, title), h("ul", null, findings.map((f) => this.finding(f, mark, tone, scope === "blocks"))));
  }

  /** One finding. A click shows what it means. One that stops the run is open from the start, because the user must act on it. */
  finding(f, mark, tone, isOpen = false) {
    const { h, icon } = FL;
    const hasNoFix = f.code === "VRAM_INSUFFICIENT" && !this.checked?.report?.vram_error?.remedies?.length;
    return h("li", null, h("details", { class: "finding", open: isOpen },
      h("summary", null, icon(mark, tone), h("span", null, f.title), icon("chevron", "twist")),
      h("div", { class: "finding-body" },
        h("p", { class: "finding-text" }, hasNoFix ? "Free some memory, or choose smaller models." : f.meaning || f.fix),
        h("details", { class: "finding-raw" }, h("summary", null, icon("chevron", "twist"), "Details"),
          h("p", { class: "finding-text is-raw" }, h("code", null, f.code), " ", FL.arrows(f.raw))))));
  }

  memory(report, speed) {
    const { h, num } = FL;
    // Without both models the estimate is too low, so show it only for a run that can start or that needs too much memory.
    const isPartial = report.execution_plan?.estimate_partial || report.findings.some((f) => f.code === "VRAM_ESTIMATE_UNKNOWN");
    const isUseful = (!isPartial || report.vram_error) && report.execution_plan?.estimated_peak_vram_gb > 0 && (!this.isBlocked(report) || report.vram_error);
    const plan = isUseful ? report.execution_plan : null;
    if (!plan && !speed) return null;
    const strategies = { dual: "Loads both models at once.", lora_hot_swap: "Loads the base once and switches the adapter.", sequential: "Loads one model at a time.", cpu: "Runs on the CPU, which is slow." };
    // When both models do not fit, the plan is the one of the fix. `requested` is the need of the options as they are. A report
    // of an older version on another machine has it only in the error.
    const detail = report.vram_error?.details || {};
    const requested = plan?.requested_peak_vram_gb ?? detail.dual_peak_vram_gb;
    const need = requested ?? plan?.estimated_peak_vram_gb;
    const strategy = plan?.strategy === "sequential" && need > plan.estimated_peak_vram_gb ? "dual" : plan?.strategy;
    const usable = plan?.usable_vram_gb ?? detail.usable_vram_gb ?? null;
    const free = plan?.free_vram_gb;
    const room = usable ?? free;
    const reserve = usable !== null && free > usable && `${num(free, 1)} GB is free, and ${num(free - usable, 1)} GB of it stays in reserve`;
    const isOver = Boolean(report.vram_error) && FL.isNum(room) && need > room;
    const remedies = [...new Map([...(report.vram_error?.remedies || []), ...(plan?.remedies || [])].map((r) => [r.flag, r])).values()];
    return h("section", { class: "setup-group memory", "aria-label": "Memory" },
      h("h3", null, "Memory"),
      plan && [
        h("div", { class: "memory-line" }, h("span", null, `Needs ${isPartial ? "at least" : "about"} ${num(need, 1)} GB`), FL.isNum(room) && h("span", { class: "tag" }, `${num(room, 1)} GB ${usable === null ? "free" : "usable"}`)),
        isOver ? h("div", { class: "meter is-split", role: "img", "aria-label": `${num(need - room, 1)} GB too much` }, h("i", { style: { width: `${(100 * room) / need}%` } }), h("i", { class: "over" }))
          : room > 0 && h("div", { class: "meter", role: "img", "aria-label": `${Math.round((100 * need) / room)}% of the ${usable === null ? "free" : "usable"} memory` }, h("i", { style: { width: `${Math.min(100, (100 * need) / room)}%` } })),
        h("p", { class: "hint", title: [plan.host || this.localName, plan.device, plan.dtype, !isOver && reserve].filter(Boolean).join(", ") }, strategies[strategy], isOver && reserve && ` ${reserve}.`),
      ],
      remedies.length > 0 && h("ul", { class: "memory-options" }, remedies.map((r) => this.remedy(r, report))),
      speed && h("ul", null, speed.findings.map((f) => this.finding(f, "info", "muted"))));
  }

  /** A way to use less memory. One that maps to an option on this page gets a button that sets it. */
  remedy(r, report) {
    const { h, num } = FL;
    const { el } = this;
    const gpu = r.flag.match(/--gpu (\d+)/)?.[1];
    const dtype = r.flag.match(/--dtype (\w+)/)?.[1];
    const isSequential = r.flag.includes("--sequential");
    const canApply = (!gpu || this.gpus.some((g) => String(g.index) === gpu)) && Boolean(gpu || dtype || isSequential);
    const title = [gpu && `Use GPU ${gpu}`, isSequential && "Use sequential", dtype && `Use ${dtype}`].filter(Boolean).join(". ") || r.flag;
    const card = (report.gpus || []).find((g) => String(g.index) === gpu);
    const less = report.vram_error?.details?.sequential_peak_vram_gb;
    const text = [
      card && (FL.isNum(card.usable_vram_gb) ? `It has ${num(card.usable_vram_gb, 1)} GB usable.` : `It has ${num(card.free_vram_gb, 1)} GB free.`),
      isSequential && `Needs ${FL.isNum(less) ? `about ${num(less, 1)} GB` : "less memory"}, but takes longer.`,
      dtype && `Needs less memory than ${el.dtype.value}.`,
      r.preserves_measurement ? "The results stay the same." : "This can change the results.",
    ].filter(Boolean).join(" ");
    const apply = () => {
      if (gpu) el.gpu.value = gpu;
      if (dtype) el.dtype.value = dtype;
      if (isSequential) el.sequential.checked = true;
      this.changed();
    };
    return h("li", null, h("div", null, h("b", { title: r.flag }, title), h("p", { class: "finding-text" }, gpu || dtype || isSequential ? text : r.note)),
      canApply && h("button", { type: "button", class: "btn", onclick: apply }, "Apply"));
  }

  fileTable(a, b) {
    const { h, num } = FL;
    /** Text that breaks between its parts, as in `hf_|safetensors` and `Llama|For|Causal|LM`. */
    const breakable = (text) => String(text).split(/(?<=[_/-])|(?<=[a-z])(?=[A-Z])/).flatMap((part, i) => (i ? [h("wbr"), part] : [part]));
    const rows = [
      ["Format", (m) => m.format], ["Architecture", (m) => m.architecture], ["Layers", (m) => m.num_hidden_layers], ["Hidden size", (m) => m.hidden_size],
      ["Vocabulary", (m) => m.vocab_size], ["Parameters", (m) => (m.estimated_params_b ? `${num(m.estimated_params_b, 2)}B` : null)],
      ["Chat template", (m) => m.chat_template_hash?.slice(0, 8) || (m.has_chat_template === false ? "none" : null)],
      ["EOS token", (m) => (m.eos_token_id === null ? null : [m.eos_token_id].flat().join(", "))],
      ["LoRA", (m) => (m.lora_r ? `rank ${m.lora_r}, alpha ${m.lora_alpha}` : null)], ["Base", (m) => m.base_model_name_or_path && (FL.hubName(m.base_model_name_or_path) ?? m.base_model_name_or_path)],
    ].map(([label, get]) => [label, get(a) ?? "–", get(b) ?? "–"]).filter(([, x, y]) => x !== "–" || y !== "–");
    return rows.length > 0 && h("details", { class: "files" }, h("summary", null, FL.icon("chevron", "twist"), "Compare the model files"),
      h("table", { class: "file-table" },
        h("thead", null, h("tr", null, h("th", null, h("span", { class: "sr" }, "Property")), h("th", null, "A"), h("th", null, "B"))),
        h("tbody", null, rows.map(([label, x, y]) => h("tr", { class: String(x) === String(y) ? "" : "is-changed" }, h("th", null, label), h("td", null, breakable(x)), h("td", null, breakable(y)))))));
  }

  // ---------------------------------------------------------------- advanced options

  /** The options as texts, "" for off. The numbers for sampling count only while they are in use. */
  options() {
    const { el } = this;
    const out = {};
    for (const name of ["dtype", "gpu", "sampling", "maxTokens", "base"]) out[name] = String(el[name].value);
    for (const name of ["sequential", "force", "trustRemoteCode"]) out[name] = el[name].checked ? "on" : "";
    if (el.sampling.value === "sampled") for (const name of ["samples", "temperature", "topP", "seed"]) out[name] = el[name].value;
    return out;
  }

  /**
   * Count the options of the closed section that the user or a fix changed, so it never hides one. After a run they count
   * from the options of that run, and else from the defaults.
   */
  renderAdvanced() {
    const { el } = this;
    const isSampled = el.sampling.value === "sampled";
    const options = this.options();
    const changed = ["sequential", "force", "trustRemoteCode"].filter((name) => options[name] !== (this.runOptions?.[name] ?? "")).length;
    for (const name of ["dtype", "gpu", "sequential"]) el[`${name}Mark`].hidden = !this.overrides.has(name);
    el.advancedTitle.textContent = changed ? `Advanced options (${changed} changed)` : "Advanced options";
    el.sampledFields.hidden = !isSampled;
    el.gpuField.hidden = this.gpus.length < 2 && el.gpu.value === "";
    const report = this.isCurrent ? this.checked.report : null;
    el.baseField.hidden = !el.base.value && !["modelA", "modelB"].some((name) => this.known.get(el[name].value)?.is_lora) && ![report?.model_a, report?.model_b].some((m) => m?.format === "lora_adapter");
    el.samplingNote.textContent = {
      "": "Uses the suite file. Without one, greedy.",
      greedy: "Each model always takes its top-1 token. The same run gives the same answers.",
      sampled: "Each model samples its tokens. Set k above 1 to get pass rates.",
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

  /** Show the browser's message if a number is out of range. */
  hasValidNumbers() {
    const { el } = this;
    const names = ["maxTokens", ...(el.sampling.value === "sampled" ? ["samples", "temperature", "topP", "seed"] : [])];
    const wrong = names.map((name) => el[name]).find((input) => !input.checkValidity());
    if (!wrong) return true;
    wrong.reportValidity();
    return false;
  }

  // ---------------------------------------------------------------- launch

  /** Why the button is off, or null when it is on. */
  get blocker() {
    const { el } = this;
    const [a, b] = [el.modelA.value, el.modelB.value];
    if (!a || !b) return a ? "Choose Model B." : b ? "Choose Model A." : "Choose two models.";
    if (this.isCurrent && this.isBlocked(this.checked.report)) {
      const { counts } = FL.explain.summarizePreflight(this.checked.report);
      return counts.blocks ? `${FL.plural(counts.blocks, "problem")} to fix above.` : "The check failed.";
    }
    if (this.suiteProblem) return `${this.suiteProblem.text}.`;
    if (this.suiteKind === "same" && !this.fromRun.prompts?.length) return "That run has no prompts. Choose other prompts.";
    if (this.suiteKind === "run" && !this.fromRun.prompts.some((p) => p.check_delta === "pass->fail")) return "That run has no regressions. Choose other prompts.";
    return null;
  }

  renderLaunch() {
    const { el, blocker } = this;
    // Not `disabled`, because that drops the focus when the setup check finds a problem. `launch` has the same rule.
    el.launch.setAttribute("aria-disabled", String(this.isLaunching || blocker !== null));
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
          ...this.request(), suite: this.suiteKind === "file" ? this.el.suite.value : null,
          from_run: isFromRun ? this.fromRun.run_id : null, only_regressions: this.suiteKind === "run",
          force: this.el.force.checked, trust_remote_code: this.el.trustRemoteCode.checked, sampling: this.sampling(),
          measures: this.measureSpecs(),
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
    el.launchResults.setAttribute("aria-disabled", String(this.isLaunching || this.resultsBlocker !== null));
    el.launchResults.textContent = this.isLaunching ? "Comparing" : "Compare";
    const at = this.resultsError && this.fieldOf(this.resultsError);
    if (at) el[`${at}Error`].textContent = this.resultsError;
    el.resultsNote.classList.toggle("is-bad", Boolean(this.resultsError) && !at);
    el.resultsNote.textContent = at ? "Fix the file above." : this.resultsError || this.resultsBlocker || "";
  }

  /** Why the button for eval files is off, or null when it is on. */
  get resultsBlocker() {
    const { el } = this;
    const [a, b] = [el.resultsA.value, el.resultsB.value];
    if (!a || !b) return a ? "Choose eval file B." : b ? "Choose eval file A." : "Choose two eval files.";
    const bad = [["resultsA", "eval file A"], ["resultsB", "eval file B"], ["resultsSuite", "the suite file"]].filter(([name]) => this.fileOf(name)?.problem);
    return bad.length ? `Fix ${bad.map(([, text]) => text).join(" and ")}.` : null;
  }

  /** The field whose file an error names, by its path or else by its file name. Null when that is not clear. */
  fieldOf(error) {
    const files = ["resultsA", "resultsB", "resultsSuite"].map((name) => [name, this.el[name].value]).filter(([, path]) => path);
    for (const textOf of [(path) => path, (path) => path.split("/").pop()]) {
      const named = files.filter(([, path]) => textOf(path) && error.includes(textOf(path)));
      if (named.length === 1) return named[0][0];
    }
    return null;
  }

  async launchResults() {
    const { el } = this;
    if (this.isLaunching || this.resultsBlocker) return;
    this.resultsError = null;
    this.isLaunching = true;
    this.renderResults();
    try {
      const run = await this.app.api("/api/runs/results-diff", {
        method: "POST",
        body: { results_a_path: el.resultsA.value, results_b_path: el.resultsB.value, suite_path: el.resultsSuite.value || null, measures: this.measureSpecs({ withCarried: false }) },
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
};
