"use strict";

/*
 * Run view: the story of a run, its prompts, and one prompt in detail. internals.js has the X-ray panel.
 * The live app and the offline report both use it. All sentences come from explainer.js and insights.js.
 *
 * `new FL.RunView(container, run, host)`. `host` is what the page can do:
 *   mode                 "live" or "report"
 *   api(path, options)   request to the server. Null in a report, which hides every control that needs it
 *   notify(text, kind)   short message
 *   onXray(isOpen)       the X-ray panel opened or closed
 *   onRunChange(run)     the view itself changed the run, or loaded it again. Not called for `update`
 *   onRerunRegressions(runId)   run the prompts that regressed again
 *   onEditRun(runId)     set up a new comparison from this run
 *   onSelect(promptId, ref)     the selected prompt or X-ray token changed
 *   onExport()           save the report. Only the command palette uses it, because the page has a button
 *   unload(button)       free the GPU memory that DiffLens holds, and show the new free memory
 */
FL.RunView = class RunView {
  constructor(container, run, host = {}) {
    const { h } = FL;
    this.root = container;
    this.host = host;
    this.run = null;
    this.state = { filter: "all", sort: "impact", skipThink: false, promptId: null, onlyKey: null, pos: null, form: null, panel: undefined }; // `panel` is undefined until the user picks one
    this.openBlocks = new Set(); // keys of the open <think> blocks
    this.markChoices = new Map(); // prompt ID to the user's choice for "Highlight changes"
    this.rows = new Map(); // prompt ID to `{ key, el }` of its row in the list
    this.disagreements = new WeakMap(); // prompt to `{ skipThink, list }`, for the stepper
    this.isRunDetailsOpen = false;
    this.isPromptOpen = false;
    this.isXrayOpen = false;

    this.els = {
      story: h("header", { class: "story" }),
      progress: h("div", { class: "run-progress", hidden: true }),
      prompts: h("nav", { class: "prompts", "aria-label": "Prompts" }),
      detail: h("section", { class: "detail", "aria-label": "Prompt" }),
      xray: h("aside", { class: "xray", "aria-label": "X-ray", hidden: true }),
    };
    const { story, progress, prompts, detail, xray } = this.els;
    container.classList.add("run");
    container.replaceChildren(story, progress, h("div", { class: "run-body" }, prompts, detail, xray));
    this.xray = new FL.XrayPanel(xray, this);

    this.life = new AbortController();
    const { signal } = this.life;
    document.addEventListener("keydown", (ev) => this.handleKey(ev), { signal });
    container.addEventListener("click", (ev) => FL.measures.leaveEditor(this, ev.target), { signal });
    // The hover card does not move with the text under it.
    detail.addEventListener("scroll", FL.hideTip, { signal, passive: true });
    // Scores that an agent saves from outside show when the user comes back to the window.
    window.addEventListener("focus", () => FL.measures.refresh(this), { signal });
    // A tiling window manager can resize the window at any time, and the headline must keep its room.
    this.storySize = new ResizeObserver(() => this.fitStory());
    this.storySize.observe(story);
    // The row of the open prompt stays in view while the list gets a new order or size, until the user scrolls it away
    // (`isRowFollowed`).
    this.listSize = new ResizeObserver(() => this.followRow());
    // The page fades in when a run opens. Parts that open with it do not fade on their own, so there is one fade.
    this.isSettling = true;
    container.classList.add("is-settling");
    requestAnimationFrame(() => requestAnimationFrame(() => { this.isSettling = false; container.classList.remove("is-settling"); }));
    if (run) this.update(run);
  }

  /** Stop the requests and the listeners, and empty the container. */
  destroy() {
    this.life.abort();
    this.storySize.disconnect();
    this.listSize.disconnect();
    this.xray.cancelRequest();
    FL.hideTip();
    // No way out for the panel: WebKit keeps an element that is removed while its own animation runs, about 0.7 MB
    // for each run opened with the X-ray open. The same for a fade that still runs.
    this.isSettling = true;
    this.setXrayOpen(false);
    for (const motion of this.root.getAnimations?.({ subtree: true }) || []) motion.cancel();
    this.root.replaceChildren();
    this.run = null;
  }

  // ---------------------------------------------------------------- data

  /** Show a run. The same run again keeps the selection, so call this for each refresh while a run is live. */
  update(run) {
    const before = this.run;
    const isSame = before?.run_id === run.run_id;
    this.run = run;
    // While a run is live, most updates only move the progress bar. Leave open menus and the focus alone.
    if (isSame && run.prompts === before.prompts && run.status === before.status) { this.renderProgress(); return; }
    if (isSame) {
      this.keepInternals(before);
    } else {
      this.xray.cancelRequest();
      this.setXrayOpen(false);
      Object.assign(this.state, { filter: "all", sort: "impact", skipThink: false, promptId: null, onlyKey: null, pos: null, form: null, panel: undefined });
      this.openBlocks.clear();
      this.markChoices.clear();
      this.rows.clear();
      this.detailKey = null;
      this.progressShare = 0;
      this.isRowFollowed = true;
      this.measureDraft = null;
      this.isMeasureFormOpen = false;
      this.removingMeasure = null;
    }
    // A run that ended with no results has nothing to list or show: the story and its panel take the page.
    this.root.classList.toggle("has-no-results", !this.isRunning && !run.prompts.length);
    const isNewPrompt = !this.promptById(this.state.promptId);
    if (isNewPrompt) Object.assign(this.state, { promptId: this.visiblePrompts()[0]?.prompt_id ?? null, pos: null, form: null });
    this.renderStory();
    this.renderProgress();
    this.renderPrompts();
    // A finished prompt only gains layers, so skip equal ones, and never draw over an open form.
    if (this.detailKey !== this.currentDetailKey() && !this.state.form) this.renderDetail();
    if (isNewPrompt) this.autoOpenXray();
  }

  /** Layers that the user loaded can be missing from a copy of the run that the server read before. */
  keepInternals(before) {
    const byId = new Map(before.prompts.map((o) => [o.prompt_id, o]));
    for (const p of this.run.prompts) {
      const old = byId.get(p.prompt_id);
      if (old) FL.explain.adoptMemos(old, p);
      if (old && old !== p) p.internals = { ...old.internals, ...p.internals };
    }
  }

  currentDetailKey() {
    if (this.state.onlyKey) return `${this.run.run_id}|only|${this.state.onlyKey}`;
    const p = this.prompt;
    // The measures of a live run get their values when it ends.
    const values = FL.measures.list(this.run).map((m) => FL.measures.cellOf(m, p?.prompt_id));
    return p ? [this.run.run_id, p.prompt_id, JSON.stringify(values), p.triage_score, (p.lockstep_tokens || []).length, Object.keys(p.internals || {}).length].join("|") : `${this.run.run_id}|${this.run.status}`;
  }

  promptById(id) { return this.run?.prompts.find((p) => p.prompt_id === id) || null; }
  /** The open prompt, or null while a row of one eval file is open. */
  get prompt() { return this.state.onlyKey ? null : this.promptById(this.state.promptId); }
  get tokens() { return this.prompt?.lockstep_tokens || []; }
  /** The model that wrote the compared text. */
  get side() { return this.prompt?.lockstep_source === "a" ? "a" : "b"; }
  get token() { return this.tokenByPos?.get(this.state.pos) ?? this.tokens.find((t) => t.pos === this.state.pos) ?? null; }
  refOf(token) { return `${this.prompt.prompt_id}.${this.side}.t${token.pos}`; }
  internalsOf(ref) { return this.prompt?.internals?.[ref] || null; }
  levelOf(t) { return FL.insights.level(t.kl, { token: t, noiseFloor: this.run.noise_floor_kl }); }

  /** The models put different tokens first. Leaves out reasoning if the user does. */
  isDisagreement(t) { return t.is_rank1_flip && FL.insights.tokenKl(t) !== null && !(this.state.skipThink && t.segment === "think"); }

  /** When the chat formats differ, what the token scores read, in one sentence. Null otherwise. */
  get formatNote() { return this.prompt && FL.explain.lockstepFormatNote(this.prompt, this.run); }

  /**
   * Whether the server has this run's two models in memory, as far as this page knows: after a Load layers or a Try
   * of the same pair. The server keeps one pair, so another pair, or Unload, takes it out.
   */
  get isWarm() { return RunView.warmPair === this.pairKey; }
  set isWarm(value) { RunView.warmPair = value ? this.pairKey : null; }
  get pairKey() { return this.run && [this.run.model_a?.raw, this.run.model_b?.raw, this.run.model_a?.base_model, this.run.model_b?.base_model].join("\n"); }

  /** What A and B are: two models, or two eval files. */
  get sideWord() { return this.run?.mode === "results_diff" ? "File" : "Model"; }

  /** The name of the measure whose moved prompts the list shows, or null. */
  get measureFilter() { return this.state.filter.startsWith("measure:") ? this.state.filter.slice(8) : null; }
  measureOf(name) { return FL.measures.list(this.run).find((m) => FL.measures.sameName(m.name, name)) || null; }

  get isRunning() { return this.run?.status === "running" || this.run?.status === "queued"; }
  get isLiveHost() { return this.host.mode !== "report" && Boolean(this.host.api); }
  /** Layers and re-branch need a server and two checkpoints. */
  get canCompute() { return this.isLiveHost && this.run.mode === "gpu_diff"; }

  notify(text, kind) { this.host.notify?.(text, kind); }
  call(path, options) { return this.host.api(`/api/runs/${encodeURIComponent(this.run.run_id)}${path}`, options); }
  callToken(ref, action, options) { return this.call(`/tokens/${encodeURIComponent(ref)}/${action}`, options); }

  addInternals(ref, data) {
    const prompt = this.run?.prompts.find((p) => ref.startsWith(`${p.prompt_id}.`) && p.lockstep_tokens?.some((t) => ref === `${p.prompt_id}.${p.lockstep_source}.t${t.pos}`));
    if (!prompt) return;
    (prompt.internals ||= {})[ref] = data;
    this.host.onRunChange?.(this.run);
    if (prompt !== this.prompt) return;
    this.detailKey = this.currentDetailKey();
    this.renderMoments();
  }

  // ---------------------------------------------------------------- story

  /** A one-row strip: the headline, the counts, and buttons that open more below it. */
  renderStory() {
    const { h, icon, explain, plural } = FL;
    const { run } = this;
    const measures = FL.measures.list(run);
    const story = explain.summarizeRun(run);
    this.headline = story.headline;
    const marks = { ...RunView.MARKS, neutral: story.level === "unfinished" ? "info" : "equal" };
    const point = ({ text, promptId }) => (promptId
      ? h("button", { type: "button", class: "takeaway", title: text, onclick: () => this.selectPrompt(promptId) }, h("span", null, text), icon("chevron"))
      : h("span", { class: "takeaway" }, text));
    const remedies = run.status === "failed" && this.failure();
    // A run that failed or that gave invalid numbers starts open, because its headline is not enough to act on.
    const panel = this.state.panel === undefined ? (run.status === "failed" || story.level === "unreliable" ? "summary" : null) : this.state.panel;
    this.openPanel = panel;
    // An amber dot says that a note of the setup check can change answers or stopped the run.
    const { counts: notes, groups } = explain.summarizePreflight(run.preflight);
    const findings = run.preflight ? groups.flatMap((group) => group.findings) : [];
    const matters = Boolean(run.preflight) && notes.blocks + (remedies ? 0 : notes.comparison) > 0; // as `details` shows them
    const tab = (key, text, isMarked = false) => h("button", { type: "button", class: "story-tab", "data-panel": key, "aria-expanded": String(panel === key), onclick: () => this.setPanel(panel === key ? null : key, key) },
      text, isMarked && h("span", { class: "tab-mark", role: "img", "aria-label": "A note can change answers", title: "A note can change answers" }), icon("chevron", "caret"));
    const broke = run.prompts.filter((p) => p.check_delta === "pass->fail").length;
    // A run that someone can score has the tab from the start. A report shows it only when the run has measures.
    const hasMeasureTab = run.status === "completed" && run.prompts.length > 0 && (measures.length > 0 || this.isLiveHost);
    const canRerun = this.isLiveHost && run.mode === "gpu_diff" && !this.isRunning && broke > 0 && this.host.onRerunRegressions;
    // A live run draws the strip again for each prompt, so give the focus back to the same control.
    const focused = this.els.story.contains(document.activeElement) && document.activeElement;
    const focusKey = focused && (focused.dataset.panel ? `[data-panel="${focused.dataset.panel}"]` : focused.dataset.filter ? `[data-filter="${focused.dataset.filter}"]`
      : focused.dataset.measure ? `[data-measure="${CSS.escape(focused.dataset.measure)}"]` : null);

    FL.fill(this.els.story,
      h("div", { class: "story-strip" },
        h("span", { class: `story-mark is-${story.tone}` }, icon(marks[story.tone])),
        h("div", { class: "story-head" }, h("h1", { class: "story-title" }, story.headline)),
        run.prompts.length > 0 && this.stats(story),
        h("div", { class: "story-tabs" },
          run.status === "queued" && this.isLiveHost && h("button", { type: "button", class: "btn", onclick: (ev) => { ev.currentTarget.disabled = true; this.cancelRun(); } }, "Cancel run"),
          canRerun && h("button", { type: "button", class: "story-tab", title: `Run ${plural(broke, "prompt")} again with the same settings`, onclick: () => this.host.onRerunRegressions(run.run_id) }, "Re-run regressions"),
          hasMeasureTab && tab("measures", measures.length ? "Measures" : "Add measure"), tab("summary", "Details", matters))),
      // The panel has the same values, so the line goes away while it is open.
      run.prompts.length > 0 && !this.isRunning && panel !== "measures" && FL.measures.row(this),
      panel === "measures" && h("div", { class: `story-panel measures-panel ${this.isPanelEntering ? "is-entering" : ""}` }, FL.measures.panel(this)),
      panel === "summary" && h("div", { class: `story-panel ${this.isPanelEntering ? "is-entering" : ""}` }, this.details(story, findings, point, remedies)));
    if (focusKey) this.els.story.querySelector(focusKey)?.focus({ preventScroll: true });
    this.fitStory();
  }

  /** What the run shows, the notes of its setup check, and its settings. */
  details(story, findings, point, remedies) {
    const { h, icon } = FL;
    // The line of measures and the notes say these in full.
    const said = new Set(["measure", findings.length > 0 && "setup"]);
    const takeaways = story.takeaways.filter((item) => !said.has(item.kind));
    // After an error, only the notes that stop a run are next to its fix. The others wait with the settings.
    const isOpen = (f) => !remedies || f.scope === "blocks";
    const [shown, folded] = [findings.filter(isOpen), findings.filter((f) => !isOpen(f))];
    const settings = [folded.length > 0 && this.setupNotes(folded), this.runDetails()];
    const hasMore = takeaways.length > 0 || shown.length > 0 || Boolean(remedies);
    return [
      takeaways.length > 0 && h("ul", { class: "takeaways" }, takeaways.map((item) => h("li", null, point(item)))),
      shown.length > 0 && this.setupNotes(shown), // a note that stops a run points to the fixes below it
      remedies,
      hasMore ? h("details", { class: "fold", open: this.isRunDetailsOpen, ontoggle: (ev) => { this.isRunDetailsOpen = ev.target.open; } }, h("summary", null, icon("chevron", "twist"), "Run settings"), settings) : settings,
    ];
  }

  /**
   * The counts go under the headline when the headline would get less than 480 px next to them. They and the
   * buttons keep their width, so the headline would otherwise get narrow and tall.
   */
  fitStory() {
    const strip = this.els.story.querySelector(".story-strip");
    if (!strip) return;
    const style = getComputedStyle(strip);
    const sum = (selector) => [...strip.querySelectorAll(selector)].reduce((total, el) => total + el.getBoundingClientRect().width, 0);
    const inner = strip.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    const beside = sum(".story-mark") + sum(".stat") + sum(".story-tabs > *") + 3 * parseFloat(style.columnGap);
    strip.classList.toggle("is-stacked", inner - beside < RunView.TITLE_MIN);
  }

  /** Open one part under the story strip, or none. A part that closes plays its way out first. `from` is the key of the tab that was used. */
  setPanel(panel, from = null) {
    this.state.panel = panel;
    this.removingMeasure = null;
    // It opens at its full size at once, and only its content fades in. It closes at once.
    this.isPanelEntering = Boolean(panel);
    if (panel) this.lastOpened = "panel";
    this.renderStory();
    this.isPanelEntering = false;
    // A click in Safari does not focus a button, so name the tab and do not count on the focus being there. The panel
    // of a run without measures is only the form, so the focus goes into it.
    const name = panel === "measures" && !FL.measures.list(this.run).length && this.els.story.querySelector('.measure-form [name="name"]');
    if (name) name.focus({ preventScroll: true });
    else if (from) this.els.story.querySelector(`[data-panel="${from}"]`)?.focus({ preventScroll: true });
  }

  /**
   * What a failed run can do next, as buttons that open the setup with the fix set. The engine's own text and its
   * command line flags are in the run details. A report has no setup, so it lists the fixes as text.
   */
  failure() {
    const { h, icon, explain } = FL;
    const { run } = this;
    const remedies = run.error?.remedies || [];
    // The engine's own text, which says the cause, at the top. The headline above it is short. For a model that did
    // not load, the engine's message is advice, and its raw error is the cause, so both are here.
    const raw = [...new Set([run.error?.message, run.error?.details?.raw_error].map((t) => String(t || "").trim()).filter(Boolean))].join("\n\n");
    const error = raw && h("div", { class: "error-text" }, h("pre", { class: "text-block" }, raw),
      h("button", { type: "button", class: "btn btn-quiet", onclick: async () => { if (await FL.copyText(raw)) this.notify("Copied the error", "good"); } }, icon("copy"), "Copy"));
    const canEdit = this.isLiveHost && run.mode === "gpu_diff" && this.host.onEditRun;
    if (!canEdit) {
      return [error, remedies.length > 0 && h("ul", { class: "remedies" }, remedies.map((r) => h("li", null, h("code", null, r.flag), ` ${r.note}`)))];
    }
    // The main button fits the cause: a fix from the engine for memory, other models for a model that did not load,
    // and the same setup again for anything else.
    const kind = explain.failureKind(run);
    const isSequential = (run.metadata?.strategy || run.preflight?.execution_plan?.strategy) === "sequential";
    const actions = kind !== "memory" ? [] : [...new Map(remedies.map(explain.remedyAction).filter((a) => a && !(isSequential && Object.keys(a.settings).join() === "sequential"))
      .map((a) => [a.text, a])).values()];
    const canUnload = this.host.unload && remedies.some((r) => r.flag === "POST /api/worker/unload");
    const edit = (text, settings, isMain) => h("button", { type: "button", class: `btn ${isMain ? "btn-primary" : ""}`, onclick: () => this.host.onEditRun(run.run_id, "same", settings) }, text);
    return [error, h("div", { class: "fixes" },
      actions.map((a, i) => edit(a.text, a.settings, i === 0)),
      canUnload && h("button", { type: "button", class: "btn", title: "Free the GPU memory that DiffLens holds", onclick: (ev) => { RunView.warmPair = null; this.host.unload(ev.currentTarget); } }, "Unload models"),
      kind === "again" ? edit("Run again…", undefined, true) : edit("Change models", undefined, !actions.length))];
  }


  /** The run in a few counts, such as "2 regressed, 3 changed, Strong difference". A click on a count filters the prompts. */
  stats(story) {
    const { counts } = story;
    const { h, insights } = FL;
    const { prompts } = this.run;
    const checked = prompts.filter((p) => p.check_delta && p.check_delta !== "none");
    const broke = checked.filter((p) => p.check_delta === "pass->fail").length;
    const kls = prompts.map((p) => insights.promptKl(p)).filter(FL.isNum).sort((a, b) => a - b);
    const median = kls.length ? (kls[(kls.length - 1) >> 1] + kls[kls.length >> 1]) / 2 : null;
    const level = insights.level(median, { noiseFloor: this.run.noise_floor_kl });
    const stat = (value, text, note, tone = "", filter = null) => {
      const body = [value !== null && [h("b", null, value), " "], text];
      return h("li", { class: `stat ${tone}`, title: note }, filter && value > 0
        ? h("button", { type: "button", class: "stat-filter", "data-filter": filter, "aria-pressed": String(this.state.filter === filter), onclick: () => this.toggleFilter(filter) }, body) : body);
    };
    // A failed run has the error as its headline, so say here how far it got.
    const planned = Math.max(prompts.length, this.run.coverage?.total_prompts || this.run.progress?.total_prompts || 0);
    return h("div", { class: "stats" }, h("ul", { class: "stat-list", "aria-label": "Results" },
      this.run.status === "failed" && stat(null, `${prompts.length} of ${planned} done`, "Prompts that finished before the run failed", "is-zero"),
      // A headline that says "No regressions" already has this count.
      checked.length ? !broke && /no regressions/i.test(story.headline) ? null : stat(broke, "regressed", "Passed in A, failed in B", broke ? "is-bad" : "is-zero", "broke")
        : !FL.measures.list(this.run).length && stat(null, "No checks", "No prompt has a check to pass or fail", "is-zero"),
      counts.fixed > 0 && stat(counts.fixed, "fixed", "Failed in A, passed in B", "is-good", "fixed"),
      counts.both_failed > 0 && stat(counts.both_failed, "both failed", "Failed in A and in B", "", "both_failed"),
      counts.changed > 0 && stat(counts.changed, "changed", "The answers differ", "", "changed"),
      // Eval files: rows whose ID is in one file only. They have no result, so they have their own filter. Old runs
      // have no list of them, and then the count is only text.
      ["a", "b"].map((key) => this.run.coverage?.[`unmatched_${key}`] > 0 && stat(this.run.coverage[`unmatched_${key}`], `only in ${key.toUpperCase()}`,
        `Rows that only file ${key.toUpperCase()} has, so they could not be compared`, "is-warn", this.onlyRows(key).length ? `only_${key}` : null)),
      median !== null && stat(...(level.key === "identical" ? [null, "No difference"] : [[null, "Near-zero difference"], ["Tiny", "difference"], ["Noticeable", "difference"], ["Strong", "difference"]][level.step]),
        `Typical prompt: ${level.label.toLowerCase()}, median ${level.klText}`, level.step ? "" : "is-zero")));
  }

  setupNotes(findings) {
    const { h, icon } = FL;
    const look = { blocks: ["alert", "is-bad"], comparison: ["alert", "is-warn"], training: ["info", "muted"], speed: ["info", "muted"] };
    const finding = (f) => h("li", { title: `${f.code}: ${f.raw}` }, icon(...look[f.scope]), h("div", { class: "finding-text" }, h("b", null, f.title), h("p", null, f.meaning)));
    return h("ul", { class: "findings", "aria-label": "Setup" }, findings.map(finding));
  }

  runDetails() {
    const { h, kl } = FL;
    const { run } = this;
    const plan = run.preflight?.execution_plan;
    const { metadata: meta = {}, sampling = {}, thresholds = {} } = run;
    const isGpu = run.mode === "gpu_diff";
    const rows = [
      [`${this.sideWord} A`, run.model_a.raw], run.model_a.base_model && ["Base of A", run.model_a.base_model],
      [`${this.sideWord} B`, run.model_b.raw], run.model_b.base_model && ["Base of B", run.model_b.base_model],
      ["Prompt set", RunView.suiteName(run.coverage?.suite_source)],
      // The same name for this machine as in the sidebar.
      isGpu && ["Ran on", [plan?.host || run.model_a.host || ((meta.device || plan?.device) === "mps" ? "This Mac" : "This computer"), meta.device || plan?.device, String(meta.dtype || plan?.dtype || "").replace("torch.", ""), RunView.STRATEGIES[meta.strategy || plan?.strategy] || meta.strategy || plan?.strategy].filter(Boolean).join(", ")],
      isGpu && ["Sampling", sampling.mode === "sampled"
        ? `${sampling.k} tries, temperature ${sampling.temperature}, top_p ${sampling.top_p}, seed ${sampling.seed}, at most ${sampling.max_new_tokens} tokens`
        : `greedy, at most ${sampling.max_new_tokens} tokens`],
      isGpu && FL.isNum(thresholds.confident_flip_margin) && ["Clear favorite", `A's first choice leads its second by ${Math.round(thresholds.confident_flip_margin * 100)} points or more`],
      isGpu && ["Noise floor", `KL ${kl(run.noise_floor_kl)}. A smaller difference counts as near zero.`],
      run.error && ["Error code", run.error.error_code],
      run.error?.remedies?.length > 0 && ["Fixes for the CLI", run.error.remedies.map((r) => `${r.flag}: ${r.note}`).join("\n")],
      // The engine's note repeats the prompt set and the counts. Its one fixed sentence about what is not tested, in plain words.
      /not covered/.test(run.coverage?.untested_note || "") && ["Not tested", "Long conversations, many turns, and prompts outside this set"],
      // A finished run is saved with the time it finished. Any other run keeps the time it was created.
      ["Run", run.run_id],
      [run.status === "completed" ? "Finished" : "Created", [new Date(run.created_at).toLocaleString(), FL.duration(run.duration_sec) && `took ${FL.duration(run.duration_sec)}`].filter(Boolean).join(", ")],
    ].filter(Boolean);
    return h("dl", { class: "facts" }, rows.map(([name, value]) => [h("dt", null, name), h("dd", null, value || "–")]));
  }

  /**
   * The bar under the story while the run is live. Progress comes often, so the row stays and only its text
   * changes: a rebuilt button would lose a click that is under way, and the focus.
   */
  renderProgress() {
    const { h, duration, num } = FL;
    const box = this.els.progress;
    // A queued run is one line: the story says that it waits, and has the Cancel button.
    box.hidden = !this.isRunning || this.run.status === "queued";
    if (box.hidden) { FL.fill(box); this.progressEls = null; return; }
    if (!this.progressEls) {
      const els = this.progressEls = {
        stage: h("b"), message: h("span", { class: "muted truncate" }), eta: h("span", { class: "muted" }), memory: h("span", { class: "muted" }),
        cancel: this.isLiveHost && h("button", { type: "button", class: "btn", onclick: (ev) => { ev.currentTarget.disabled = true; this.cancelRun(); } }, "Cancel run"),
        meter: h("div", { class: "meter", role: "progressbar", "aria-label": "Run progress", "aria-valuemin": 0 }), bar: h("i"),
      };
      els.meter.append(els.bar);
      FL.fill(box, h("div", { class: "progress-row" }, els.stage, els.message, h("div", { class: "spacer" }), els.eta, els.memory, els.cancel), els.meter);
    }
    const els = this.progressEls;
    const p = this.run.progress || {};
    // The bar never goes back, also while the second model loads between the passes of one model at a time.
    const share = this.progressShare = Math.max(this.progressShare || 0, FL.explain.progressShare(p));
    const isKnown = share > 0;
    const { stage, message } = FL.explain.progressLine(p, this.run);
    // The headline above already says how many prompts are done, or that the run waits.
    els.stage.textContent = stage === this.headline ? "" : stage;
    els.message.textContent = message === stage ? "" : message;
    els.eta.textContent = p.eta_sec > 0 ? `about ${duration(p.eta_sec)} left` : "";
    els.memory.textContent = FL.isNum(p.vram_used_gb) ? `${num(p.vram_used_gb, 1)}${p.vram_total_gb ? ` of ${num(p.vram_total_gb, 1)}` : ""} GB` : "";
    els.meter.classList.toggle("is-waiting", !isKnown);
    els.meter.setAttribute("aria-valuemax", 100);
    if (isKnown) els.meter.setAttribute("aria-valuenow", Math.round(share * 100));
    else els.meter.removeAttribute("aria-valuenow");
    els.bar.style.width = isKnown ? `${share * 100}%` : "100%";
  }

  async cancelRun() {
    const { run } = this;
    try {
      const { cancelled } = await this.call("/cancel", { method: "POST" });
      if (!cancelled) this.notify("The run had already stopped");
      const fresh = await this.call("");
      if (this.run !== run && this.run?.run_id !== run.run_id) return; // another run opened in the meantime
      this.update(fresh);
      this.host.onRunChange?.(fresh);
    } catch (err) {
      this.notify(err.message, "bad");
      if (this.progressEls?.cancel) this.progressEls.cancel.disabled = false;
      if (this.run?.status === "queued") this.renderStory();
    }
  }

  // ---------------------------------------------------------------- prompts

  matches(p) {
    const { filter } = this.state;
    if (this.measureFilter !== null) return FL.measures.hasMoved(this.measureOf(this.measureFilter) || {}, p.prompt_id);
    return filter === "all" || FL.explain.promptStatus(p).key === filter || (filter === "broke" && p.check_delta === "pass->fail");
  }

  visiblePrompts() {
    const byId = (a, b) => RunView.ID_ORDER.compare(a.prompt_id, b.prompt_id);
    const kl = (p) => FL.insights.promptKl(p, this.state) ?? -1;
    const order = {
      impact: (a, b) => (b.triage_score || 0) - (a.triage_score || 0),
      difference: (a, b) => kl(b) - kl(a),
      id: byId,
    }[this.state.sort];
    // The prompts that moved on a measure: the worse ones first, then the larger change, unless the user sorts by ID.
    const m = this.measureFilter !== null && this.state.sort !== "id" && this.measureOf(this.measureFilter);
    const moved = (a, b) => {
      if (!m) return 0;
      const [x, y] = [FL.measures.moveOrder(m, a.prompt_id), FL.measures.moveOrder(m, b.prompt_id)];
      return x[0] - y[0] || x[1] - y[1];
    };
    return (this.run?.prompts || []).filter((p) => this.matches(p)).sort((a, b) => moved(a, b) || order(a, b) || byId(a, b));
  }

  /**
   * Change the filter, the order or "Skip reasoning". A filter that hides the open prompt opens the first one that
   * it shows. A filter that shows none keeps the open prompt, and the list says that nothing matches.
   */
  setView(patch) {
    Object.assign(this.state, patch);
    this.renderPrompts();
    if ("skipThink" in patch) this.renderDetail();
    for (const el of this.els.story.querySelectorAll("[data-filter]")) el.setAttribute("aria-pressed", String(el.dataset.filter === this.state.filter));
    for (const el of this.els.story.querySelectorAll("button[data-measure][aria-pressed]")) el.setAttribute("aria-pressed", String(`measure:${el.dataset.measure}` === this.state.filter));
    if (!("filter" in patch)) return;
    if (this.onlySide) {
      const [first] = this.onlyRows(this.onlySide);
      if (first) this.selectOnly(first);
    } else if (this.state.onlyKey) {
      // Back from the rows of one file: the prompt that was open before, if the filter shows it, else the first.
      this.state.onlyKey = null;
      const before = this.promptById(this.state.promptId);
      const target = before && this.matches(before) ? before : this.visiblePrompts()[0];
      if (target) this.selectPrompt(target.prompt_id, { isForced: true });
    } else if (this.prompt && !this.matches(this.prompt)) {
      const [first] = this.visiblePrompts();
      if (first) this.selectPrompt(first.prompt_id);
    }
  }

  // ---- rows of one eval file only

  /** The side whose rows the list shows, "a" or "b", or null for the compared prompts. */
  get onlySide() { return /^only_[ab]$/.test(this.state.filter) ? this.state.filter.slice(-1) : null; }

  /** The rows that only file `side` has, as the run keeps them: at most 200, each cut. */
  onlyRows(side) { return (this.run?.coverage?.unmatched || []).filter((row) => row.side === side); }

  get onlyRow() {
    const key = this.state.onlyKey;
    return key ? (this.run?.coverage?.unmatched || []).find((row) => `${row.side}:${row.prompt_id}` === key) || null : null;
  }

  /** "200 of 340 shown" under a list that the run keeps only in part. */
  onlyCap(side) {
    const [shown, total] = [this.onlyRows(side).length, this.run.coverage?.[`unmatched_${side}`] || 0];
    return total > shown && FL.h("p", { class: "hint list-cap" }, `${shown} of ${total} shown`);
  }

  onlyRowButton(row) {
    const { h } = FL;
    const key = `${row.side}:${row.prompt_id}`;
    return h("button", {
      type: "button", class: "prompt-row", "data-only": key, "aria-current": String(this.state.onlyKey === key), title: `${row.prompt_id}: ${row.prompt}`, onclick: () => this.selectOnly(row),
    }, h("span", { class: "prompt-title" }, FL.explain.promptTitle({ prompt_text: row.prompt, prompt_id: row.prompt_id }, 90)),
      h("span", { class: "prompt-facts" }, h("span", { class: "badge is-warn" }, `Only in ${row.side.toUpperCase()}`)));
  }

  /** Open a row of one file. It has no result, so the X-ray closes. */
  selectOnly(row) {
    const key = `${row.side}:${row.prompt_id}`;
    for (const el of this.listEls.list.querySelectorAll("[data-only]")) el.setAttribute("aria-current", String(el.dataset.only === key));
    if (this.state.onlyKey === key) return;
    this.state.onlyKey = key;
    this.state.form = null;
    this.setXrayOpen(false);
    this.els.detail.scrollTop = 0;
    this.renderDetail();
    RunView.fadeIn(this.els.detail, this);
  }

  /** A row of one file: its prompt and its one answer. There are no checks and no token scores to show. */
  renderOnly(row) {
    const { h, icon, explain } = FL;
    const side = row.side.toUpperCase();
    const names = explain.names(this.run);
    FL.fill(this.els.detail,
      h("div", { class: "detail-head" }, h("h2", { class: "detail-title", title: row.prompt }, explain.promptTitle({ prompt_text: row.prompt, prompt_id: row.prompt_id }, 160))),
      h("p", { class: "detail-tags tag" }, `${row.prompt_id} · only in file ${side}`),
      h("div", { class: "summary is-warn" }, h("p", { class: "summary-text" }, h("span", { class: "summary-mark", role: "img", "aria-label": `Only in ${side}` }, icon("alert")),
        `Only file ${side} has this row, so it was not compared.`)),
      h("details", { class: "asked" }, h("summary", null, icon("chevron", "twist"), "Full prompt"), h("pre", { class: "text-block prompt-text" }, row.prompt)),
      h("section", { class: "block answers-block is-tall" }, this.sectionHead("Answer", null),
        h("div", { class: "answers is-one" }, h("article", { class: "answer", "aria-label": `Answer of file ${side}` },
          h("div", { class: "answer-head" }, FL.charts.side(row.side), h("b", { class: "truncate", title: this.run[`model_${row.side}`]?.raw }, names[row.side])),
          h("div", { class: "answer-body" }, row.answer || h("span", { class: "muted" }, "Empty answer"))))));
  }

  /** Show only one kind of prompt and open its first one. The same count again shows all prompts. */
  toggleFilter(filter) {
    this.setView({ filter: this.state.filter === filter ? "all" : filter });
  }

  /** The controls and the list stay, so a pick in a menu keeps the focus, and a row that did not change is not drawn again. */
  renderPrompts() {
    const { h, explain, controls } = FL;
    const { prompts } = this.run;
    const { filter, sort } = this.state;
    const counts = { broke: 0 };
    for (const p of prompts) {
      const { key } = explain.promptStatus(p);
      counts[key] = (counts[key] || 0) + 1;
      if (p.check_delta === "pass->fail" && key !== "broke") counts.broke++;
    }
    const filters = [["all", "All prompts", prompts.length], ...[["broke", "Regressed"], ["changed", "Changed"], ["both_failed", "Both failed"], ["fixed", "Fixed"], ["same", "Same"], ["unreliable", "Invalid numbers"]]
      .map(([key, text]) => [key, text, counts[key] || 0]).filter(([key, , n]) => n > 0 || key === filter),
      ...["a", "b"].filter((key) => this.onlyRows(key).length).map((key) => [`only_${key}`, `Only in ${key.toUpperCase()}`, this.run.coverage[`unmatched_${key}`]]),
      ...FL.measures.list(this.run).map((m) => [`measure:${m.name}`, `${m.name}`, prompts.filter((p) => FL.measures.hasMoved(m, p.prompt_id)).length])
        .filter(([key, , n]) => n > 0 || key === filter)];
    if (!this.listEls) {
      const els = this.listEls = {
        filter: controls.select({ label: "Show", cls: "is-quiet", options: filters, value: filter, onChange: (value) => this.setView({ filter: value }) }),
        sort: controls.select({ label: "Sort by", cls: "is-quiet", options: [["impact", "Impact"], ["difference", "Difference"], ["id", "Prompt ID"]], value: sort, onChange: (value) => this.setView({ sort: value }) }),
        list: h("div", { class: "prompt-list" }),
      };
      els.head = h("div", { class: "prompts-head" }, els.filter, els.sort);
      els.list.addEventListener("scroll", () => {
        // A resize scrolls the list, too, before `followRow` runs. That is not the user.
        if (this.listShape === RunView.shapeOf(els.list)) this.isRowFollowed = this.isRowInView();
      }, { passive: true });
      this.listSize.observe(els.list);
      FL.fill(this.els.prompts, els.head, els.list);
    }
    const { head, list } = this.listEls;
    head.hidden = prompts.length < 2;
    this.listEls.filter.setOptions(filters, filter);
    this.listEls.sort.value = sort;
    const rows = this.visiblePrompts();
    const scroll = list.scrollTop;
    const focused = list.contains(document.activeElement) && document.activeElement; // moving a row drops its focus
    const empty = this.isRunning ? "Prompts show here when they finish." : prompts.length ? "No prompt matches this filter." : "No results.";
    const onlySide = this.onlySide;
    if (onlySide) list.replaceChildren(...this.onlyRows(onlySide).map((row) => this.onlyRowButton(row)), this.onlyCap(onlySide) || "");
    else if (rows.length) list.replaceChildren(...rows.map((p) => this.promptRow(p)));
    else FL.fill(list, h("p", { class: "empty" }, empty));
    list.scrollTop = scroll;
    this.followRow();
    if (focused?.isConnected) focused.focus({ preventScroll: true });
    // The count in the bar over the prompt follows the filter and the order.
    const nav = this.els.detail.querySelector(".prompt-nav");
    const next = this.prompt && !this.onlyRow && this.promptNav(this.prompt);
    if (nav) nav.replaceWith(next || "");
    else if (next) this.els.detail.prepend(next);
  }

  static shapeOf(list) { return `${list.clientWidth}x${list.clientHeight}`; }

  /** Whether any of the open prompt's row shows in the list. True for a list that is hidden or has no such row. */
  isRowInView() {
    const row = this.rows.get(this.state.promptId)?.el;
    const list = this.listEls.list;
    if (!row?.isConnected || !list.clientHeight) return true;
    const [box, view] = [row.getBoundingClientRect(), list.getBoundingClientRect()];
    return box.bottom > view.top && box.top < view.bottom;
  }

  followRow() {
    const row = this.rows.get(this.state.promptId)?.el;
    const list = this.listEls.list;
    this.listShape = RunView.shapeOf(list);
    if (this.isRowFollowed && row?.isConnected && list.clientHeight && list.scrollHeight > list.clientHeight) this.reveal(row, list);
  }

  /** A row from the cache if its prompt shows the same, else a new one. */
  promptRow(p) {
    const { h, explain } = FL;
    const level = explain.promptLevel(p, this.run, this.state);
    const status = explain.promptStatus(p);
    const m = this.measureFilter !== null && this.measureOf(this.measureFilter);
    const mark = m && FL.measures.rowMark(m, p);
    const key = [status.key, level.key, level.klText, p.lockstep_source, mark?.textContent, mark?.className].join("|");
    let row = this.rows.get(p.prompt_id);
    if (row?.key !== key) {
      row = {
        key, el: h("button", {
          type: "button", class: "prompt-row", "data-id": p.prompt_id, title: `${p.prompt_id}: ${explain.promptTitle(p, 400)}`, onclick: () => this.selectPrompt(p.prompt_id),
        }, h("span", { class: "prompt-title" }, explain.promptTitle(p, 90)),
          h("span", { class: "prompt-facts" }, this.statusBadge(p), mark, p.lockstep_source !== "none" && FL.charts.klMeter(level))),
      };
      this.rows.set(p.prompt_id, row);
    }
    row.el.setAttribute("aria-current", String(p.prompt_id === this.state.promptId));
    return row.el;
  }

  statusBadge(p) {
    const { label, tone, hint } = FL.explain.promptStatus(p);
    // Only a result that differs between the models has a color, so it stands out in a list where most rows failed in both.
    return FL.h("span", { class: `badge is-${tone === "warn" ? "neutral" : tone}`, title: hint }, label);
  }

  /** Scroll and size reads come before the new prompt is drawn, so the browser lays out the page once, and not again for each read. */
  selectPrompt(id, { isForced = false } = {}) {
    if (!this.promptById(id)) return;
    const row = this.rows.get(id)?.el;
    if (row?.isConnected) this.reveal(row, this.listEls.list);
    this.isRowFollowed = true;
    const wasOnly = Boolean(this.state.onlyKey);
    this.state.onlyKey = null;
    if (id !== this.state.promptId || isForced || wasOnly) {
      if (this.onlySide || !this.matches(this.promptById(id))) this.setView({ filter: "all" });
      this.xray.cancelRequest();
      FL.hideTip();
      this.rows.get(this.state.promptId)?.el.setAttribute("aria-current", "false");
      this.rows.get(id)?.el.setAttribute("aria-current", "true");
      Object.assign(this.state, { promptId: id, pos: null, form: null });
      this.openBlocks.clear();
      this.isPromptOpen = false;
      this.removedNote = null;
      this.editing = null;
      this.editingScore = null;
      this.els.detail.scrollTop = 0;
      this.renderDetail();
      RunView.fadeIn(this.els.detail, this);
      this.autoOpenXray();
      if (matchMedia("(max-width: 760px)").matches) this.els.detail.scrollIntoView();
    }
    this.host.onSelect?.(id, this.isXrayOpen && this.token ? this.refOf(this.token) : null);
  }

  stepPrompt(dir) {
    if (this.onlySide) {
      const rows = this.onlyRows(this.onlySide);
      const at = rows.findIndex((row) => `${row.side}:${row.prompt_id}` === this.state.onlyKey);
      const next = rows[at < 0 ? 0 : at + dir];
      if (next) this.selectOnly(next);
      return;
    }
    const list = this.visiblePrompts();
    const at = list.findIndex((p) => p.prompt_id === this.state.promptId);
    const next = list[at < 0 ? 0 : at + dir];
    if (next) this.selectPrompt(next.prompt_id);
  }

  // ---------------------------------------------------------------- one prompt

  renderDetail() {
    const { h, icon, explain } = FL;
    const p = this.prompt;
    const box = this.els.detail;
    this.detailKey = this.currentDetailKey();
    this.tokenEls = new Map();
    this.tokenByPos = new Map((p?.lockstep_tokens || []).map((t) => [t.pos, t]));
    this.trace = this.stream = this.momentsBox = this.stepLabel = this.hoveredPos = null;
    const only = this.onlyRow;
    if (only) { this.renderOnly(only); return; }
    if (!p) {
      FL.fill(box, h("p", { class: "empty" }, this.isRunning ? "The first result opens here." : this.run.prompts.length ? "Choose a prompt." : "Nothing to compare."));
      return;
    }
    const tag = { guard: "Must keep working", target: "Should improve" }[p.tag];
    const button = (kind, name, text, key, title = text) => h("button", {
      type: "button", class: "btn btn-quiet", title: `${title} (${key})`, "data-form": kind, "aria-expanded": String(this.state.form === kind), onclick: (ev) => this.toggleForm(kind, ev.currentTarget),
    }, icon(name), h("span", null, text));
    const summary = explain.summarizePrompt(p, this.run);
    const format = explain.formatNote(p, this.run);

    const { tone, label } = summary.status;
    FL.fill(box,
      this.promptNav(p),
      h("div", { class: "detail-head" },
        h("h2", { class: "detail-title", title: explain.promptTitle(p, 400) }, explain.promptTitle(p, 160)), h("div", { class: "spacer" }),
        this.isLiveHost && button("pin", "pin", "Pin", "x", "Pin to a suite file, with a check"), this.isLiveHost && button("annotate", "note", "Note", "a")),
      h("p", { class: "detail-tags tag" }, [p.prompt_id, tag, p.category].filter(Boolean).join(" · ")),
      this.state.form && this.renderForm(),
      this.annotationList(p),
      this.needsSentence(p, summary.status) && h("div", { class: `summary is-${tone}` },
        h("p", { class: "summary-text" }, h("span", { class: "summary-mark", role: "img", "aria-label": label, title: label }, icon(RunView.MARKS[tone])), summary.text)),
      summary.note && h("p", { class: "notice" }, icon("alert"), summary.note),
      this.promptBlock(p, format),
      this.scores(p),
      this.answers(p),
      this.tokens.length ? this.tokenSection(p) : h("p", { class: "hint tokens-block" }, this.run.mode === "results_diff" ? "Eval files have no token scores. Compare the models to get them." : "No token scores."));
  }

  /**
   * "Prompt 2 of 3" with previous and next, at the top of the prompt while it scrolls. run.css shows it only when
   * the X-ray takes the place of the prompt list, so the screen still says which prompt this is.
   */
  promptNav(p) {
    const { h, icon, explain } = FL;
    const list = this.visiblePrompts();
    const at = list.indexOf(p);
    if (at < 0 || list.length < 2) return null;
    const step = (dir, word, key, mark) => h("button", {
      type: "button", class: "btn btn-icon", title: `${word} prompt (${key})`, "aria-label": `${word} prompt`, disabled: !list[at + dir], onclick: () => this.stepPrompt(dir),
    }, mark);
    return h("nav", { class: "prompt-nav", "aria-label": "Prompts" },
      step(-1, "Previous", "k", icon("chevron", "is-left")), step(1, "Next", "j", icon("chevron")),
      h("span", { class: "prompt-nav-count" }, `Prompt ${at + 1} of ${list.length}`), h("span", { class: "prompt-nav-title truncate" }, explain.promptTitle(p, 80)));
  }

  /** Whether the outcome needs a sentence. The table of checks and measures, or the one card for two equal answers, can say it all. */
  needsSentence(p, { key }) {
    if (key === "unreliable" || p.k_samples > 1) return true;
    if (key === "same") return !this.isOneAnswer(p);
    return !FL.explain.checkRows(p).length && !FL.measures.list(this.run).length;
  }

  /** The whole prompt, folded. Its line also says when the chat formats differ, because that alone can change every answer. */
  promptBlock(p, format) {
    const { h, icon, plural } = FL;
    const [a, b] = [p.rendered_prompt_a, p.rendered_prompt_b];
    const isDifferent = p.rendered_prompt_match === false && a !== null && b !== null;
    const [countA, countB] = [p.prompt_token_count_a, p.prompt_token_count_b];
    const counts = !countA && !countB ? "" : countA === countB ? plural(countA, "token") : `${countA} tokens in A, ${countB} in B`;
    const messages = p.original_prompt?.messages || [];
    const asked = messages.length > 1 ? messages.map((m) => `${m.role}: ${m.content}`).join("\n\n") : p.prompt_text;
    // The title above is the whole prompt.
    if (!format && !isDifferent && !counts && FL.explain.promptTitle(p, 160) === asked.trim()) return null;
    const text = [
      h("pre", { class: "text-block prompt-text" }, asked),
      format && h("p", { class: "hint" }, [format, this.formatNote].filter(Boolean).join(" ")),
      isDifferent && [
        h("p", { class: "hint" }, "What each model read, with its chat tags. ", h("del", null, "Only A"), " ", h("ins", null, "Only B")),
        h("pre", { class: "text-block prompt-text" }, FL.diffText(a, b).map(([op, text]) => (op === "=" ? text : h(op === "-" ? "del" : "ins", null, text)))),
      ],
    ];
    return h("details", { class: "asked", open: this.isPromptOpen, ontoggle: (ev) => { this.isPromptOpen = ev.target.open; } },
      h("summary", null, icon("chevron", "twist"), "Full prompt", counts && h("span", { class: "tag" }, counts),
        format && h("span", { class: "format-note", title: format }, icon("info"), "Different chat formats")), text);
  }

  sectionHead(title, help, ...controls) {
    const { h } = FL;
    return h("div", { class: "section-head" }, h("h3", null, title), help && FL.helpButton(help), h("div", { class: "spacer" }), controls);
  }

  // ---- answers

  /** Marks help to find a small edit. On two answers that share few words they would cover almost all the text. */
  isMarking(p) { return this.markChoices.get(p.prompt_id) ?? FL.explain.overlap(p) >= RunView.MARK_OVERLAP; }

  /** How one answer ended, in a few words for its header. The full sentence is the tooltip. Null if nobody knows. */
  endOf(p, key) {
    const { kind, text } = FL.explain.ending(p, key);
    const count = p.lockstep_source !== "none" && p[`token_count_${key}`]; // results files only have estimated counts
    // The first part goes away in a narrow header, to leave room for the name.
    const short = { loop: ["stuck in a ", "loop"], cut: ["hit the ", count ? `${count}-token limit` : "token limit"], stopped: count ? ["stopped after ", FL.plural(count, "token")] : ["stopped ", "by itself"] }[kind];
    return short && { kind, short, title: text.charAt(0).toUpperCase() + text.slice(1) };
  }

  endTag({ kind, title }, ...text) { return FL.h("span", { class: `answer-end ${kind === "loop" ? "is-bad" : ""}`, title }, text); }

  /** The words for both answers when they ended the same way, or null. */
  sharedEnd(a, b) {
    if (!a || !b || a.short.join("") !== b.short.join("")) return null;
    return `Both ${a.short.join("").replace("by itself", "by themselves")}`;
  }

  /** Both models wrote the same text and ended the same way, so it shows once. */
  isOneAnswer(p) {
    const [a, b] = [this.endOf(p, "a"), this.endOf(p, "b")];
    return String(p.text_a ?? "") === String(p.text_b ?? "") && Boolean(this.sharedEnd(a, b) || (!a && !b));
  }

  answers(p) {
    const { h, explain } = FL;
    const [a, b] = [String(p.text_a ?? ""), String(p.text_b ?? "")];
    const isSame = a === b;
    const isMarking = !isSame && this.isMarking(p);
    const runs = isMarking ? FL.diffText(a, b) : null;
    const toggle = !isSame && h("label", { class: "switch", title: explain.overlap(p) < RunView.MARK_OVERLAP ? "Off at first, because the answers share few words" : null },
      h("input", { type: "checkbox", role: "switch", checked: isMarking, onchange: (ev) => { this.markChoices.set(p.prompt_id, ev.target.checked); this.renderDetail(); this.els.detail.querySelector(".answers-block .switch input")?.focus({ preventScroll: true }); } }), "Highlight changes");
    const names = explain.names(this.run);
    const ends = { a: this.endOf(p, "a"), b: this.endOf(p, "b") };
    const shared = this.sharedEnd(ends.a, ends.b); // said once, so the cards have room for the names
    const card = (key, text) => h("article", { class: "answer", "aria-label": `Answer of ${this.sideWord.toLowerCase()} ${key.toUpperCase()}` },
      h("div", { class: "answer-head" }, FL.charts.side(key), h("b", { class: "truncate", title: this.run[`model_${key}`].raw }, names[key]), !shared && ends[key] && this.endTag(ends[key], h("span", null, ends[key].short[0]), ends[key].short[1])),
      h("div", { class: "answer-body" }, text ? this.answerText(key, text, p[`segments_${key}`], runs) : h("span", { class: "muted" }, "Empty answer")));
    const isOne = this.isOneAnswer(p);
    const both = isOne && h("article", { class: "answer", "aria-label": "Answer of both models" },
      h("div", { class: "answer-head" }, FL.charts.side("a"), FL.charts.side("b"), h("b", null, "Both models wrote this")),
      h("div", { class: "answer-body" }, b ? this.answerText("b", b, p.segments_b, null) : h("span", { class: "muted" }, "Empty answers")));
    return h("section", { class: `block answers-block ${this.tokens.length ? "" : "is-tall"}` },
      this.sectionHead("Answers", "answers", shared && this.endTag({ kind: ends.a.kind, title: ends.a.title === ends.b.title ? ends.a.title : `A: ${ends.a.title}. B: ${ends.b.title}.` }, shared), toggle),
      h("div", { class: `answers ${isOne ? "is-one" : ""}` }, isOne ? both : [card("a", a), card("b", b)]));
  }

  /** The text of one answer, with changed words marked and its reasoning folded. */
  answerText(key, text, segments, runs) {
    const { h, icon, charts } = FL;
    const [own, tag] = key === "a" ? ["-", "del"] : ["+", "ins"];
    // Ranges of this text that the other answer does not have. A space between two changed words joins them.
    const marks = [];
    let at = 0;
    for (const [op, part] of runs || []) {
      if (op !== "=" && op !== own) continue;
      if (op === own) marks.push([at, at + part.length]);
      at += part.length;
    }
    const joined = [];
    for (const [from, to] of marks) {
      const last = joined[joined.length - 1];
      if (last && /^[^\S\n]*$/.test(text.slice(last[1], from))) last[1] = to;
      else joined.push([from, to]);
    }
    /** `text` from `from` to `to`, with its marks. */
    const slice = (from, to) => {
      const nodes = [];
      let done = from;
      for (const [start, end] of joined) {
        const [s0, s1] = [Math.max(start, done), Math.min(end, to)];
        if (s1 <= s0) continue;
        nodes.push(text.slice(done, s0));
        // A mark on an empty line would show as a colored stub.
        for (const piece of text.slice(s0, s1).split(/(\n+)/)) nodes.push(/^\n*$/.test(piece) ? piece : h(tag, null, piece));
        done = s1;
      }
      nodes.push(text.slice(done, to));
      return nodes;
    };

    // Empty lines at the start look like a layout fault, so show that the model wrote them.
    const lead = text.match(/^\n+/)?.[0].length || 0;
    const nodes = [lead > 0 && h("span", { class: "newline", title: `The answer starts with ${FL.plural(lead, "line break")}` }, "↵".repeat(lead), "\n")];
    let from = 0;
    (segments?.length ? segments : [{ kind: "answer", text }]).forEach((segment, i) => {
      const to = Math.min(text.length, from + segment.text.length);
      const body = slice(Math.max(from, lead), to);
      if (segment.kind === "think") {
        const id = `${key}:${i}`;
        nodes.push(this.thinkButton(id, [FL.plural(segment.text.length, "character")], charts.sparkline(segment.kl_sparkline)), this.openBlocks.has(id) ? h("div", { class: "think-text" }, body) : "\n");
      } else if (segment.kind === "tool") {
        nodes.push(h("span", { class: "tool-text" }, h("span", { class: "tag" }, icon("branch"), "Tool call"), "\n", body));
      } else {
        nodes.push(h("span", null, body));
      }
      from = to;
    });
    if (from < text.length) nodes.push(slice(Math.max(from, lead), text.length));
    return nodes;
  }

  thinkButton(id, facts, spark) {
    const { h, icon } = FL;
    const isOpen = this.openBlocks.has(id);
    return h("button", {
      type: "button", class: "think", "aria-expanded": String(isOpen),
      onclick: (ev) => { ev.stopPropagation(); if (isOpen) this.openBlocks.delete(id); else this.openBlocks.add(id); this.renderDetail(); },
    }, icon("chevron", "twist"), "Reasoning", facts.filter(Boolean).map((text) => h("span", { class: "tag" }, text)), spark);
  }

  // ---- checks and measures

  /** One table: what passed or failed, then the value of each measure, for A and B. Null when there is neither. */
  scores(p) {
    const { h, icon, explain, charts } = FL;
    const checks = explain.checkRows(p);
    const measures = FL.measures.rows(this, p);
    if (!checks.length && !measures.length) return null;
    const cell = (passed, length) => h("td", null, passed === null ? h("span", { class: "muted" }, "not run")
      : h("span", { class: `check ${passed ? "is-good" : "is-bad"}` }, icon(passed ? "check" : "close"), passed ? "Pass" : "Fail", length && h("span", { class: "muted" }, length)));
    const head = (key) => h("th", { scope: "col" }, charts.side(key), h("span", { class: "sr" }, `${this.sideWord} ${key.toUpperCase()}`));
    const title = checks.length && measures.length ? "Checks and measures" : checks.length ? "Checks" : "Measures";
    return h("section", { class: "block scores-block", "aria-label": title },
      h("table", { class: "scores" },
        h("thead", null, h("tr", null, h("th", { scope: "col" }, title), head("a"), head("b"))),
        h("tbody", null,
          checks.map((row) => h("tr", { title: [row.name, row.detail].filter(Boolean).join(": ") }, h("th", { scope: "row" }, row.asks), cell(row.a, row.length_a), cell(row.b, row.length_b))),
          measures)));
  }

  // ---- tokens

  tokenSection(p) {
    const { h, icon, charts, explain, insights, kl } = FL;
    const { skipThink } = this.state;
    const { tokens } = this;
    const steps = tokens.filter((t) => this.isDisagreement(t)).length;
    const reasoning = insights.reasoningHeadline(p);
    const mean = explain.promptLevel(p, this.run, this.state);
    const [writer, other] = this.side === "a" ? ["A", "B"] : ["B", "A"];
    const levels = new Set(tokens.map((t) => this.levelOf(t).step));
    // Flat bars would only look like a fault, and one bar is not a chart. The text above says what changed.
    const isFlat = tokens.length < 2 || (levels.size === 1 && levels.has(0));

    this.trace = isFlat ? null : charts.klTrace(p, {
      selectedPos: this.state.pos, skipThink, levelOf: (t) => this.levelOf(t),
      onHover: (t, rect) => { this.hoverToken(t.pos); RunView.showCard(this.tokenCard(t), rect); },
      onLeave: () => { this.hoverToken(null); FL.hideTip(); },
      onPick: (t) => { FL.hideTip(); this.openToken(this.refOf(t)); },
    });
    this.stream = h("div", {
      class: "stream", tabindex: 0, role: "group",
      "aria-label": `Tokens that model ${writer} wrote. Use the left and right arrow keys to move, and Enter to open the X-ray.`,
    }, this.streamNodes(p));
    this.wireStream(this.stream);
    this.momentsBox = h("div", { class: "moments" });
    this.wireMoments(this.momentsBox);

    // One key for the chart and the text, next to the chart, because both use the same colors.
    const legend = h("div", { class: "legend" },
      [[2, "is-moderate", "Noticeable"], [3, "is-large", "Strong"]]
        .filter(([step]) => levels.has(step)).map(([, cls, text]) => h("span", { class: "legend-item", title: `${text} difference in the odds for the next token` }, h("i", { class: `swatch tok ${cls}` }), text)),
      levels.has(null) && h("span", { class: "legend-item" }, h("i", { class: "swatch tok is-unknown" }), "Not measured"),
      steps > 0 && [
        h("span", { class: "legend-item", title: `The models put different tokens first. In the text, ${other}'s first choice shows in small type above the token.` }, h("i", { class: "swatch is-flip-tick" }), "Disagreement")]);
    const scale = `Each bar is one token. In a narrow chart, one bar can stand for a few tokens next to each other and shows the largest. The height is the KL on a square-root scale, full at KL ${insights.KL_FULL}. The dashed lines mark KL 1 and the tallest bar.`;

    this.stepButtons = [[-1, "Previous", "p", icon("chevron", "is-left")], [1, "Next", "n", icon("chevron")]].map(([dir, word, key, mark]) => h("button", {
      type: "button", class: "btn btn-icon", title: `${word} disagreement (${key})`, "aria-label": `${word} disagreement`, onclick: () => this.stepDisagreement(dir),
    }, mark));
    const node = h("section", { class: `block tokens-block is-from-${this.side}` },
      this.sectionHead(["Token agreement ", h("span", { class: "agreement" }, explain.agreement(p).text, mean.kl !== null && h("span", { class: "muted", title: `${mean.label}. ${mean.detail}` }, ` · KL ${kl(mean.kl)}`))], "lockstep",
        reasoning && h("label", { class: "switch" }, h("input", { type: "checkbox", role: "switch", checked: skipThink, onchange: (ev) => this.setView({ skipThink: ev.target.checked }) }), "Skip reasoning"),
        steps > 0 && h("div", { class: "stepper" },
          this.stepButtons[0],
          this.stepLabel = h("span", { "aria-live": "polite", title: "Tokens where the models put different tokens first" }),
          this.stepButtons[1])),
      reasoning && charts.headline(reasoning),
      h("div", { class: "trace" }, h("div", { class: "trace-head", title: this.trace ? scale : null }, legend, h("span", { class: "hint xray-hint" }, "Click a token to X-ray it")), this.trace),
      this.momentsBox,
      this.stream);
    this.renderMoments();
    this.showStep();
    return node;
  }

  /** Light one token in the text and in the chart, or none. */
  hoverToken(pos) {
    if (pos === this.hoveredPos) return;
    this.tokenEls?.get(this.hoveredPos)?.classList.remove("is-hover");
    this.hoveredPos = pos;
    this.tokenEls?.get(pos)?.classList.add("is-hover");
    this.trace?.light(pos);
  }

  wireMoments(box) {
    box.addEventListener("pointerover", (ev) => {
      const el = ev.target.closest?.(".moment");
      this.hoverToken(el ? Number(el.dataset.pos) : null);
    });
    box.addEventListener("pointerleave", () => this.hoverToken(null));
  }

  /** The tokens to open first, so nobody has to find the X-ray by chance. */
  renderMoments() {
    const { h, icon, explain, insights } = FL;
    if (!this.momentsBox) return;
    const list = insights.moments(this.prompt, this.run, 4, this.state);
    if (!list.length) {
      const top = explain.rankedTokens(this.prompt, this.run)[0];
      FL.fill(this.momentsBox, top && h("p", { class: "calm" }, "No big differences",
        h("button", { type: "button", class: "btn calm-open", "data-pos": top.token.pos, onclick: (ev) => this.openToken(top.ref, { anchor: ev.currentTarget }) }, icon("layers"), `Inspect token ${top.token.pos + 1}`)));
      this.markMoment();
      return;
    }
    /** What a click does. An icon marks the tokens whose layers are saved. */
    const action = (entry) => (entry.isReady ? "Layer details saved — click to inspect" : this.canCompute ? "Load layers" : "Show the odds");
    FL.fill(this.momentsBox,
      h("div", { class: "moment-list", role: "group", "aria-label": list[0].isFirst ? "First disagreement and biggest differences" : "Biggest differences" }, list.map((entry) => {
        const { token: t, change, isFirst } = entry;
        // The first disagreement leads, marked as such. The others are in order of KL.
        const rank = isFirst ? "First" : `#${list.filter((e) => !e.isFirst).indexOf(entry) + 1}`;
        const what = isFirst ? "First disagreement" : entry.level.label;
        // Two forms: A's first choice → B's, or one first choice for both with the odds of each. The arrow means one thing.
        const [pa, pb, name] = [explain.percent(t.top1_prob_a), explain.percent(t.top1_prob_b), explain.tokenName];
        const pair = change === "flip" ? [FL.tokenChip(t.top1_text_a), h("span", { class: "muted" }, "→"), FL.tokenChip(t.top1_text_b)] : [FL.tokenChip(t.top1_text_a), h("span", { class: "tag" }, `A ${pa} · B ${pb}`)];
        const form = change === "flip" ? `A put ${name(t.top1_text_a)} first, B put ${name(t.top1_text_b)} first.` : `Both put ${name(t.top1_text_a)} first, A with ${pa} and B with ${pb}.`;
        return h("button", {
          type: "button", class: `moment ${isFirst ? "is-first" : ""}`, "aria-label": `Token ${t.pos + 1}. ${what}. ${insights.plainText(entry.headline)} ${entry.level.klText}. ${action(entry)}.`,
          title: `Token ${t.pos + 1}: ${what.toLowerCase()}, ${entry.level.klText}. ${form} ${action(entry)}.`, "data-pos": t.pos,
          "aria-current": String(this.isXrayOpen && t.pos === this.state.pos), onclick: (ev) => this.openToken(entry.ref, { anchor: ev.currentTarget }),
        }, h("span", { class: "moment-rank" }, rank), h("span", { class: "moment-pair" }, pair));
      })));
  }

  streamNodes(p) {
    const { h, charts, insights, kl, plural } = FL;
    const nodes = [];
    for (const group of insights.segments(p)) {
      if (group.kind !== "think") { nodes.push(group.tokens.map((t) => this.tokenNode(t))); continue; }
      const id = `stream:${group.tokens[0].pos}`;
      nodes.push(this.thinkButton(id, [plural(group.tokens.length, "token"), group.meanKl !== null && `KL ${kl(group.meanKl)}`], charts.sparkline(group.tokens.map(insights.tokenKl))));
      if (this.openBlocks.has(id)) nodes.push(h("span", { class: "think-text" }, group.tokens.map((t) => this.tokenNode(t))));
      nodes.push("\n");
    }
    // Scores can stop before the end of a long answer. Never drop text.
    const text = String(p[`text_${this.side}`] ?? "");
    const scored = this.tokens.map((t) => t.token_text).join("");
    if (text.length > scored.length && text.startsWith(scored)) nodes.push(h("span", { class: "muted", title: "This part was not scored" }, text.slice(scored.length)));
    return nodes;
  }

  tokenNode(t) {
    const { h, tokenText } = FL;
    const { level, change } = { level: this.levelOf(t), change: FL.insights.change(t) };
    const shown = t.token_text ? t.token_text.replace(/\n/g, "↵\n") : "∅";
    const cut = shown.includes("\n") ? shown.indexOf("\n") : shown.length; // a <ruby> cannot hold a line break
    const isMuted = this.state.skipThink && t.segment === "think";
    const hasAlt = change === "flip" && !isMuted;
    const el = h("span", {
      class: ["tok", !isMuted && level.tintClass, hasAlt && "has-alt", t.pos === this.state.pos && "is-cursor"].filter(Boolean).join(" "), "data-pos": t.pos,
    }, hasAlt ? h("span", { class: "alt" }, h("ruby", null, shown.slice(0, cut), h("rt", null, RunView.clip(tokenText(this.side === "a" ? t.top1_text_b : t.top1_text_a))))) : shown.slice(0, cut));
    this.tokenEls.set(t.pos, el);
    // The line break and what follows it stay outside the box, so its fill and ring sit on one line.
    return cut < shown.length ? [el, shown.slice(cut)] : el;
  }

  wireStream(stream) {
    let hoveredPos = null;
    const tokenAt = (ev) => {
      const el = ev.target.closest?.(".tok");
      if (!el) return [];
      const pos = Number(el.dataset.pos);
      return [this.tokenByPos.get(pos), el, pos];
    };
    stream.addEventListener("pointerover", (ev) => {
      const [t, el, pos] = tokenAt(ev);
      if (!t) { hoveredPos = null; this.hoverToken(null); FL.hideTip(); return; }
      if (pos === hoveredPos) return;
      hoveredPos = pos;
      this.hoverToken(pos);
      RunView.showCard(this.tokenCard(t), el.getClientRects()[0] || el.getBoundingClientRect());
    });
    stream.addEventListener("pointerleave", () => { hoveredPos = null; this.hoverToken(null); FL.hideTip(); });
    stream.addEventListener("click", (ev) => {
      const [t] = tokenAt(ev);
      if (!t || String(getSelection())) return; // the user selected text to copy it
      hoveredPos = null;
      FL.hideTip();
      this.openToken(this.refOf(t));
    });
  }

  /** Hover card: what each model expected at one token. */
  tokenCard(t) {
    const { h, icon, charts, insights } = FL;
    const isSaved = Boolean(this.internalsOf(this.refOf(t)));
    const view = insights.choices(t, null, this.run, { limit: 4, side: this.side });
    const level = this.levelOf(t);
    return h("div", { class: "token-card" }, charts.headline(view.headline), charts.choicesTable(view, { isCompact: true }),
      h("div", { class: "token-card-foot" }, h("span", { class: "xray-pill" }, icon("layers"), "X-ray"), isSaved ? "Click for layers" : this.canCompute ? "Click to load layers" : "Click for all odds", h("span", { class: "spacer" }), `${level.shortLabel}${level.kl === null ? "" : `, ${level.klText}`}`));
  }

  // ---------------------------------------------------------------- pin and annotate

  /** Open or close a form. `opener` is its button; a shortcut leaves it out, and the focus then goes back to where it was. */
  toggleForm(kind, opener = null, { note = null } = {}) {
    const isOpening = this.state.form !== kind || (note && note !== this.editing);
    this.editing = isOpening ? note : null; // the note that the Annotate form changes, or null for a new one
    // The detail draws again, so find the button, or the token text, by a selector.
    const from = opener || document.activeElement;
    const selector = opener?.dataset.noteEdit ? `[data-note-edit="${CSS.escape(opener.dataset.noteEdit)}"]` : opener ? `[data-form="${kind}"]`
      : from?.classList?.contains("stream") ? ".stream" : null;
    if (isOpening) this.formReturn = RunView.focusTarget(from, this.els.detail, selector);
    this.state.form = isOpening ? kind : null;
    this.renderDetail();
    if (isOpening) this.els.detail.querySelector(".inline-form :is(input:not([type=hidden]), textarea)")?.focus();
    else RunView.returnFocus(this.formReturn);
  }

  renderForm() {
    const { h, controls } = FL;
    const p = this.prompt;
    const isPin = this.state.form === "pin";
    const field = (label, control, cls) => h("label", { class: `field ${cls || ""}` }, h("span", { class: "field-label" }, label), control);
    const choice = (label, name, value, options) => h("div", { class: "field" }, h("span", { class: "field-label" }, label), controls.select({ label, name, value, options }));
    const submit = async (ev) => {
      ev.preventDefault();
      const form = ev.currentTarget;
      const data = Object.fromEntries(new FormData(form));
      const button = form.querySelector("[type=submit]");
      const { run_id: runId } = this.run;
      button.disabled = true;
      try {
        if (isPin) {
          const { check, error } = RunView.readCheck(data.check_kind, data.check_value || "");
          if (error) {
            form.querySelector(".check-error").textContent = error;
            form.querySelector("[name=check_value]").focus();
            button.disabled = false;
            return;
          }
          // A check that the prompt has already is kept anyway, so it is not added twice.
          const isKept = (p.original_prompt?.checks || []).some((spec) => RunView.sameCheck(data.check_kind, data.check_value || "", spec));
          const suite = data.suite_path.trim() || "difflens.yaml";
          const saved = await this.call("/pin", { method: "POST", body: { prompt_id: p.prompt_id, suite_path: suite, tag: data.tag, check: isKept ? null : check } });
          RunView.rememberSuite(suite, saved.suite_path);
          this.notify(RunView.pinnedText(saved.prompt_id, suite, saved.suite_path), "good");
        } else if (!data.label) {
          form.querySelector(".form-error").textContent = "Choose what this change is.";
          form.querySelector(".select-button").focus();
          button.disabled = false;
          return;
        } else if (this.editing) {
          const { id } = this.editing;
          const saved = await this.call(`/annotations/${encodeURIComponent(id)}`, { method: "PUT", body: { label: data.label, note: data.note.trim() } });
          this.changeNotes(runId, (list) => list.map((a) => (a.id === id ? saved : a)));
        } else {
          const saved = await this.call("/annotations", { method: "POST", body: { prompt_id: p.prompt_id, label: data.label, note: data.note.trim() } });
          this.changeNotes(runId, (list) => [...list, saved]);
        }
        if (this.run?.run_id !== runId) return;
        this.editing = null;
        this.state.form = null;
        this.renderDetail();
        RunView.returnFocus(this.formReturn);
      } catch (err) {
        button.disabled = false;
        // The server's reason for a pattern that does not compile belongs at the pattern.
        const isPattern = /This pattern does not work/.test(err.message);
        form.querySelector(isPattern ? ".check-error" : ".form-error").textContent = err.message;
        if (isPattern) form.querySelector("[name=check_value]").focus();
      }
    };
    return h("form", { class: "inline-form", onsubmit: submit },
      isPin ? [
        field("Suite file", [h("input", { class: "input", name: "suite_path", value: RunView.lastSuite().suite, spellcheck: "false" }),
          RunView.lastSuite().folder && h("span", { class: "hint field-hint truncate", title: RunView.lastSuite().folder }, `In ${RunView.lastSuite().folder}`)], "is-wide"),
        choice("What to expect", "tag", p.tag, [["guard", "Must keep working"], ["target", "Should improve"], ["neutral", "No expectation"]]),
        // The checks that the prompt has go into the suite file with it.
        (p.original_prompt?.checks || []).length > 0 && h("p", { class: "hint pin-keeps" }, `Keeps: ${p.original_prompt.checks.map((spec) => FL.explain.explainCheck(spec, null).asks).join(", ")}`),
        h("div", { class: "field" }, h("span", { class: "field-label" }, "Add a check"), controls.select({
          label: "Add a check", name: "check_kind", value: "", options: Object.entries(RunView.CHECKS).map(([key, spec]) => [key, spec.label]),
          onChange: () => this.showCheck(this.els.detail.querySelector(".inline-form")),
        })),
        h("label", { class: "field is-wide check-value", hidden: true }, h("span", { class: "field-label" }, "Value"),
          h("input", { class: "input", name: "check_value", spellcheck: "false", autocomplete: "off", oninput: (ev) => { ev.target.form.querySelector(".check-error").textContent = ""; } }),
          h("span", { class: "check-error is-bad", role: "alert" })),
      ] : [
        // The type that fits the outcome, else none: a note must not say "Expected change" about a regression by itself.
        choice("What this change is", "label", this.editing?.label || { broke: "regression", unreliable: "investigate" }[FL.explain.promptStatus(p).key] || "",
          [["", "Choose a type"], ["expected_change", "Expected change"], ["regression", "Regression"], ["noise", "Noise"], ["investigate", "Needs a look"], ["other", "Other"]]),
        // A small text area, so line breaks stay. ⌘ or Ctrl with Return saves.
        field("Note", h("textarea", {
          class: "input note-input", name: "note", rows: 2, placeholder: "Why this changed", value: this.editing?.note,
          onkeydown: (ev) => { if (ev.key === "Enter" && (ev.metaKey || ev.ctrlKey)) { ev.preventDefault(); ev.target.form.requestSubmit(); } },
        }), "is-wide"),
      ],
      h("p", { class: "form-error is-bad", role: "alert" }),
      h("div", { class: "form-actions" },
        h("button", { type: "submit", class: "btn btn-primary" }, isPin ? "Pin prompt" : "Save note"),
        h("button", { type: "button", class: "btn", onclick: () => this.toggleForm(this.state.form) }, "Cancel")));
  }

  /**
   * The check the pin form saves, as the text that prompts.py reads, or an error for the value field. A check that
   * needs a value needs one that is not empty. The check runs in Python, so the server says if a pattern works.
   */
  static readCheck(kind, value) {
    if (!kind) return { check: null };
    if (!RunView.CHECKS[kind].hasValue) return { check: kind };
    if (!value.trim()) return { error: kind === "regex" ? "Write a pattern." : "Write the text to look for." };
    return { check: `${kind}:${value}` };
  }

  /** Show the value field only for a check that needs one, and say there what is wrong with it. */
  showCheck(form) {
    const kind = form.querySelector("[name=check_kind]").value;
    const field = form.querySelector(".check-value");
    const input = field.querySelector("input");
    const spec = RunView.CHECKS[kind];
    field.hidden = !spec?.hasValue;
    if (spec?.hasValue) input.placeholder = spec.placeholder;
    form.querySelector(".check-error").textContent = "";
  }

  /** The notes of a prompt. A live run can change each one in the Annotate form, or remove it with a way back. */
  annotationList(p) {
    const { h, icon } = FL;
    const names = { expected_change: "Expected change", regression: "Regression", noise: "Noise", investigate: "Needs a look", other: "Note" };
    const list = (this.run.annotations || []).filter((a) => a.prompt_id === p.prompt_id);
    const removed = this.removedNote?.prompt_id === p.prompt_id && this.removedNote;
    const actions = (a) => this.isLiveHost && h("span", { class: "note-actions" },
      h("button", { type: "button", class: "btn btn-icon", "data-note-edit": a.id, title: "Edit note", "aria-label": "Edit note", onclick: (ev) => this.toggleForm("annotate", ev.currentTarget, { note: a }) }, icon("note")),
      h("button", { type: "button", class: "btn btn-icon", title: "Remove note", "aria-label": "Remove note", onclick: () => this.removeNote(a) }, icon("trash")));
    return (list.length > 0 || removed) && h("ul", { class: "annotations" },
      list.map((a) => h("li", null,
        h("span", { class: `badge ${a.label === "regression" ? "is-bad" : ""}` }, names[a.label] || a.label), h("span", { class: "note-text" }, a.note), a.author && a.author !== "user" && h("span", { class: "tag" }, a.author), actions(a))),
      removed && h("li", { class: "is-removed" }, h("span", { class: "muted" }, "Note removed."),
        h("button", { type: "button", class: "link note-undo", onclick: () => this.restoreNote() }, "Undo")));
  }

  /**
   * Change the notes of the run `runId` after a request, on the copy that is on screen now. A live run gets a new
   * copy for each progress event, so the copy from before the request can be old. Returns false if another run opened.
   */
  changeNotes(runId, change) {
    const { run } = this;
    if (run?.run_id !== runId) return false;
    run.annotations = change(run.annotations || []);
    this.host.onRunChange?.(run);
    return true;
  }

  /** Remove a note at once. The list keeps a line with Undo until another prompt opens. */
  async removeNote(note) {
    const { run_id: runId } = this.run;
    try {
      await this.call(`/annotations/${encodeURIComponent(note.id)}`, { method: "DELETE" });
    } catch (err) {
      // A 404 means that it is gone already. The API of the app does not give the status yet, so read the text too.
      if (err.status !== 404 && !/not found/i.test(err.message)) { this.notify(err.message, "bad"); return; }
    }
    if (!this.changeNotes(runId, (list) => list.filter((a) => a.id !== note.id))) return;
    this.removedNote = note;
    this.renderDetail();
    this.els.detail.querySelector(".note-undo")?.focus({ preventScroll: true });
  }

  /** Undo: add the removed note again, with its label, text and author. It gets a new ID. */
  async restoreNote() {
    const note = this.removedNote;
    if (!note) return;
    const { run_id: runId } = this.run;
    try {
      const saved = await this.call("/annotations", { method: "POST", body: { prompt_id: note.prompt_id, label: note.label, note: note.note, author: note.author } });
      if (!this.changeNotes(runId, (list) => [...list, saved])) return;
      this.removedNote = null;
      this.renderDetail();
      this.els.detail.querySelector(`[data-note-edit="${CSS.escape(saved.id)}"]`)?.focus({ preventScroll: true });
    } catch (err) {
      this.notify(err.message, "bad");
    }
  }

  // ---------------------------------------------------------------- selected token

  setToken(pos, { reveal = false, card = false } = {}) {
    this.tokenEls.get(this.state.pos)?.classList.remove("is-cursor");
    this.state.pos = pos;
    const t = this.token;
    if (!t) return;
    if (!this.tokenEls.has(pos)) { // inside a closed reasoning block
      const group = FL.insights.segments(this.prompt).find((g) => g.tokens.includes(t));
      this.openBlocks.add(`stream:${group.tokens[0].pos}`);
      this.renderDetail();
    }
    const el = this.tokenEls.get(pos);
    el.classList.add("is-cursor");
    this.trace?.select(pos);
    this.showStep();
    this.markMoment();
    if (reveal) this.reveal(el, this.els.detail);
    if (card) RunView.showCard(this.tokenCard(t), el.getClientRects()[0]);
    if (this.isXrayOpen) this.xray.follow();
  }

  /** Scroll only `pane`. `scrollIntoView` also moves the parts around it, and those must stay in place. */
  reveal(el, pane) {
    const [box, view] = [el.getBoundingClientRect(), pane.getBoundingClientRect()];
    if (pane.scrollHeight <= pane.clientHeight) { // on a phone the page scrolls, and not the pane
      if (box.top < 0 || box.bottom > innerHeight) el.scrollIntoView({ block: "center" });
      return;
    }
    // Only as far as needed, so the rest of the pane moves as little as it can.
    if (box.top < view.top + 24) pane.scrollTop -= view.top + 24 - box.top;
    else if (box.bottom > view.bottom - 24) pane.scrollTop += Math.min(box.bottom - view.bottom + 24, box.top - view.top - 24);
  }

  /** Mark the token that the X-ray shows. A button that would open that same token again hides. */
  markMoment() {
    const isShown = (el) => this.isXrayOpen && Number(el.dataset.pos) === this.state.pos;
    for (const el of this.momentsBox?.querySelectorAll(".moment") || []) el.setAttribute("aria-current", String(isShown(el)));
    for (const el of this.momentsBox?.querySelectorAll(".calm-open") || []) el.hidden = isShown(el);
  }

  /** The label between the arrows, and the arrows themselves, off where there is no next or previous disagreement. */
  showStep() {
    if (!this.stepLabel) return;
    const list = this.disagreementsOf(this.prompt);
    const at = list.findIndex((t) => t.pos === this.state.pos);
    this.stepLabel.textContent = at < 0 ? FL.plural(list.length, "disagreement") : `Disagreement ${at + 1} of ${list.length}`;
    const [prev, next] = this.stepButtons;
    prev.disabled = !this.nextDisagreement(-1);
    next.disabled = !this.nextDisagreement(1);
  }

  /** The disagreements of a prompt, kept per prompt object and per "Skip reasoning". */
  disagreementsOf(p) {
    if (!p) return [];
    const known = this.disagreements.get(p);
    if (known?.skipThink === this.state.skipThink) return known.list;
    const list = (p.lockstep_tokens || []).filter((t) => this.isDisagreement(t));
    this.disagreements.set(p, { skipThink: this.state.skipThink, list });
    return list;
  }

  /** The next or previous disagreement as `{ promptId, pos }`, here or in the next prompts of the list, or null. */
  nextDisagreement(dir) {
    const next = (p, from) => {
      const list = this.disagreementsOf(p);
      return dir > 0 ? list.find((t) => t.pos > from) : list.findLast((t) => t.pos < from);
    };
    const here = this.prompt && next(this.prompt, this.state.pos ?? (dir > 0 ? -1 : Infinity));
    if (here) return { promptId: this.state.promptId, pos: here.pos };
    const list = this.visiblePrompts();
    for (let i = list.findIndex((p) => p.prompt_id === this.state.promptId) + dir; i >= 0 && i < list.length; i += dir) {
      const found = next(list[i], dir > 0 ? -1 : Infinity);
      if (found) return { promptId: list[i].prompt_id, pos: found.pos };
    }
    return null;
  }

  stepToken(dir) {
    const shown = this.tokens.filter((t) => this.tokenEls.has(t.pos));
    const at = shown.findIndex((t) => t.pos === this.state.pos);
    const next = shown[at < 0 ? 0 : Math.min(shown.length - 1, Math.max(0, at + dir))];
    if (next) this.setToken(next.pos, { reveal: true, card: !this.isXrayOpen });
  }

  /** Go to the next or previous disagreement, and on to other prompts past the ends. */
  stepDisagreement(dir) {
    const found = this.nextDisagreement(dir);
    if (!found) { this.notify(dir > 0 ? "No more disagreements" : "No earlier disagreements"); return; }
    const isOnArrow = this.stepButtons?.includes(document.activeElement);
    if (found.promptId !== this.state.promptId) this.selectPrompt(found.promptId);
    this.setToken(found.pos, { reveal: true, card: !this.isXrayOpen });
    // The arrow can be drawn again, or turn off at the end. Keep the focus on an arrow that works.
    if (isOnArrow) {
      const [prev, next] = this.stepButtons;
      const same = dir > 0 ? next : prev;
      (same.disabled ? (dir > 0 ? prev : next) : same).focus({ preventScroll: true });
    }
  }

  // ---------------------------------------------------------------- X-ray panel

  /**
   * The panel takes width from the prompt, so its text wraps again. `anchor` stays where it was on the screen, so the
   * token that the user clicked does not move away under the pointer.
   */
  setXrayOpen(isOpen, anchor = this.tokenEls?.get(this.state.pos), { anchorTop = null } = {}) {
    if (this.isXrayOpen === isOpen) return;
    const pane = this.els.detail;
    const panel = this.els.xray;
    const view = anchor?.isConnected && pane.getBoundingClientRect();
    const top = view && anchor.getBoundingClientRect().top;
    const isInView = view && top >= view.top && top <= view.bottom;
    // On the way out the panel leaves the layout at once, so the prompt takes its new width, and fades where it was,
    // over the prompt and without taking clicks. A new open during that fade takes it back.
    const box = !isOpen && !panel.hidden && !this.isSettling && panel.getBoundingClientRect();
    const outer = box && panel.parentElement.getBoundingClientRect();
    const turn = (this.xrayTurn = (this.xrayTurn || 0) + 1);
    panel.classList.remove("is-leaving");
    panel.removeAttribute("style");
    this.isXrayOpen = isOpen;
    if (isOpen) this.lastOpened = "xray";
    this.xray.skipFade = isOpen; // the panel has its own fade in, so its content does not fade again
    this.root.classList.toggle("has-xray", isOpen);
    if (box) {
      Object.assign(panel.style, { position: "absolute", "z-index": 20, top: `${box.top - outer.top}px`, left: `${box.left - outer.left}px`, width: `${box.width}px`, height: `${box.height}px` });
      FL.leave(panel).then(() => {
        if (this.xrayTurn !== turn) return;
        panel.hidden = true;
        panel.classList.remove("is-leaving");
        panel.removeAttribute("style");
      });
    } else {
      panel.hidden = !isOpen;
    }
    if (isInView) pane.scrollTop += anchor.getBoundingClientRect().top - (anchorTop ?? top);
    this.host.onXray?.(isOpen);
    if (!isOpen) this.markMoment();
  }

  /** Open the X-ray for a token, such as "g2.b.t0". Its odds show at once. Its layers load if they are not saved. */
  /**
   * `anchor` is what the user clicked, such as a chip. It stays where it is while the panel opens, and the token text
   * scrolls only as far as needed. Closing the panel puts it back, unless the user scrolled in between.
   */
  openToken(ref, { anchor = null } = {}) {
    const [, promptId, side, pos] = String(ref).match(/^(.+)\.([ab])\.t(\d+)$/) || [];
    const prompt = this.promptById(promptId);
    if (!prompt?.lockstep_tokens?.some((t) => t.pos === Number(pos)) || (prompt.lockstep_source === "a" ? "a" : "b") !== side) return;
    const wasOpen = this.isXrayOpen;
    if (!wasOpen) {
      this.xrayReturn = RunView.focusTarget(document.activeElement, this.els.detail, ".stream");
      RunView.canAutoOpen = true; // opened again by the user, so it may open by itself again
    }
    if (promptId !== this.state.promptId) this.selectPrompt(promptId);
    const place = anchor?.isConnected ? anchor : this.tokenEls?.get(Number(pos));
    if (!wasOpen) this.xrayPlace = place && { el: place, top: place.getBoundingClientRect().top };
    this.setXrayOpen(true, place);
    this.setToken(Number(pos), { reveal: true });
    if (this.xrayPlace && !wasOpen) this.xrayPlace.scrollTop = this.els.detail.scrollTop;
    this.host.onSelect?.(promptId, ref);
    if (!this.internalsOf(ref)) this.xray.load();
  }

  /**
   * After the prompt changed: show its most important token. On a wide window, a prompt with saved layers opens the
   * panel by itself. This never starts a computation.
   */
  autoOpenXray() {
    const ranked = this.tokens.length ? FL.explain.rankedTokens(this.prompt, this.run) : [];
    const ready = ranked.find((entry) => entry.isReady);
    const entry = this.firstToken(ranked);
    // Only where the panel fits next to the prompt list, so opening it by itself never hides or covers anything.
    const canOpen = RunView.canAutoOpen && ready && this.root.clientWidth >= RunView.PANES.three;
    if (!entry || !(this.isXrayOpen || canOpen)) { this.setXrayOpen(false); return; }
    this.setXrayOpen(true);
    this.setToken(entry.token.pos);
  }

  /** The token to show first: where the models first disagree, else the one with saved layers, else the most different. */
  firstToken(ranked = this.tokens.length ? FL.explain.rankedTokens(this.prompt, this.run) : []) {
    if (!ranked.length) return null;
    return FL.insights.firstDisagreement(this.prompt, this.run, this.state) || ranked.find((entry) => entry.isReady) || ranked[0];
  }

  /** Close the panel for the user. It does not open by itself again, also not for other runs. Returns false if it was closed. */
  closeXray() {
    if (!this.isXrayOpen) return false;
    RunView.canAutoOpen = false;
    this.xray.cancelRequest();
    this.xray.rebranch = null;
    const isLost = this.els.xray.contains(document.activeElement) || document.activeElement === document.body;
    const place = this.xrayPlace;
    this.xrayPlace = null;
    if (place?.el.isConnected && place.scrollTop === this.els.detail.scrollTop) this.setXrayOpen(false, place.el, { anchorTop: place.top });
    else this.setXrayOpen(false);
    if (isLost) RunView.returnFocus(this.xrayReturn || RunView.focusTarget(null, this.els.detail, ".stream"));
    this.host.onSelect?.(this.state.promptId, null);
    return true;
  }

  toggleXray() {
    if (this.closeXray()) return;
    const t = this.token || this.firstToken()?.token;
    if (t) this.openToken(this.refOf(t));
    else this.notify("No token scores to X-ray");
  }

  // ---------------------------------------------------------------- commands and keys

  /** Rows for the command palette: `{ group, text, run, note, key }`, and `search` where the text to search is longer than `text`. */
  searchCommands() {
    if (!this.run) return [];
    const { explain } = FL;
    const { prompts, run_id: runId } = this.run;
    const list = [];
    const add = (text, run, note = "", key = "") => list.push({ group: "This run", text, run, note, key });
    if (this.host.onExport && prompts.length) add("Export", () => this.host.onExport(), "HTML file");
    if (this.isLiveHost && this.isRunning) add("Cancel the run", () => this.cancelRun());
    if (this.tokens.length) add(this.isXrayOpen ? "Close X-ray" : "Open X-ray", () => this.toggleXray(), "", "i");
    if (this.isLiveHost && !this.isRunning && this.host.onRerunRegressions && prompts.some((p) => p.check_delta === "pass->fail")) add("Re-run regressions", () => this.host.onRerunRegressions(runId));
    if (this.isLiveHost && !this.isRunning && this.host.onEditRun && this.run.mode === "gpu_diff") add("Run again", () => this.host.onEditRun(runId));
    // `search` has the whole prompt, because the shown text is cut.
    for (const p of prompts) {
      const messages = (p.original_prompt?.messages || []).map((m) => m.content);
      list.push({ group: "Prompts", text: explain.promptTitle(p), search: [p.prompt_id, p.prompt_text, ...messages].join("\n"), run: () => this.selectPrompt(p.prompt_id), note: `${p.prompt_id}, ${explain.promptStatus(p).label}`, key: "" });
    }
    return list;
  }

  /** The least width of the headline next to the counts. */
  static TITLE_MIN = 480;

  /** Widths of the run pane that hold the prompt list, the prompt and the X-ray, or the prompt and the X-ray. As in run.css. */
  static PANES = { three: 1060, two: 800 };

  /** The model pair that the server has in memory, as far as this page knows. See `isWarm`. */
  static warmPair = null;

  /** Until the user closes the X-ray panel. Each run has its own view, so this is shared and lasts until the window closes. */
  static canAutoOpen = true;

  /**
   * Where the focus goes back to when a form or a panel closes: `el` while it is on the page, else what `selector`
   * finds in `root`, because a new draw can replace `el`. The page itself is no target.
   */
  static focusTarget(el, root, selector = null) {
    return { el: el && el !== document.body ? el : null, root, selector };
  }

  static returnFocus(target) {
    const { el, root, selector } = target || {};
    const next = el?.isConnected ? el : selector && root?.querySelector(selector);
    next?.focus({ preventScroll: true });
  }

  /** At most `max` characters. A long token above the text would push the words under it apart. The hover card has all of it. */
  static clip(text, max = 10) {
    const chars = Array.from(text);
    return chars.length > max ? `${chars.slice(0, max - 1).join("")}…` : text;
  }

  /**
   * The hover card of a token, under `rect` when it fits there, so it does not cover the chart and the list
   * above the text. Above it when there is no room below.
   */
  static showCard(content, rect) {
    FL.showTip(content, { left: rect.left, top: -Infinity, bottom: rect.bottom });
    const card = document.querySelector(".tip.is-open")?.getBoundingClientRect();
    if (card && card.top < rect.bottom) FL.showTip(content, rect);
  }

  /**
   * A short fade for content that changed in place, with the time of --enter, which is 0 for reduced motion. It starts
   * visible, so it never hides what the user asked for.
   */
  static fadeIn(el, view = null) {
    if (view?.isSettling) return;
    const time = FL.timing("--enter");
    if (time.duration > 0) el.animate({ opacity: [0.55, 1] }, time);
  }

  /** Order of prompt IDs, with numbers by value: "p2" before "p10". */
  static ID_ORDER = new Intl.Collator(undefined, { numeric: true });

  /** How the models were loaded, in words, by `execution_plan.strategy`. */
  static STRATEGIES = { dual: "both models loaded together", sequential: "one model at a time", lora_hot_swap: "one base, with the adapter turned on and off", cpu: "on the CPU" };

  /** Where the prompts came from, in words. A file path stays as it is. */
  static suiteName(source) {
    const [, runId, part] = String(source ?? "").match(/^from_run:([^:]+)(?::(\w+))?$/) || [];
    if (runId) return `${part === "regressions" ? "The regressed prompts" : "The prompts"} of run ${runId}`;
    if (/^results_diff\b/.test(String(source ?? ""))) return "The rows that both files have";
    return source === "smoke_pack" ? "Built-in prompts" : source;
  }

  /** Whether a check from the pin menu is the same as `spec`, a check that the prompt has. */
  static sameCheck(kind, value, spec) {
    if (!kind) return false;
    if (kind === "json" || kind === "no_loop") return spec.type === (kind === "json" ? "json" : "stop_reason");
    return spec.type === kind && (kind === "regex" ? spec.pattern ?? spec.value : spec.value ?? spec.pattern) === value;
  }

  /** The suite file that the pin form used last, and the folder the server put it in. Only for this browser. */
  static lastSuite() {
    try {
      return { suite: "difflens.yaml", folder: "", ...JSON.parse(localStorage.getItem("difflens.pin") || "{}") };
    } catch {
      return { suite: "difflens.yaml", folder: "" };
    }
  }

  static rememberSuite(suite, written) {
    try {
      localStorage.setItem("difflens.pin", JSON.stringify({ suite, folder: String(written).replace(/\/[^/]*$/, "") }));
    } catch {
      // A private window can refuse storage. The form then starts with the default again.
    }
  }

  /** "Pinned g1 to difflens_suite.jsonl, the prompt file of difflens.yaml": each file by its own name. */
  static pinnedText(promptId, suite, written) {
    const name = (path) => String(path).split("/").pop();
    const [suiteName, file] = [name(suite), name(written)];
    return `Pinned ${promptId} to ${file}${file !== suiteName ? `, the prompt file of ${suiteName}` : ""}`;
  }

  /** The checks that the pin form offers, with the key that prompts.py reads. */
  static CHECKS = {
    "": { label: "No check" },
    json: { label: "Writes valid JSON" },
    contains: { label: "Contains", hasValue: true, placeholder: "Text to look for" },
    not_contains: { label: "Does not contain", hasValue: true, placeholder: "Text that must not be there" },
    regex: { label: "Matches a pattern", hasValue: true, placeholder: "Regular expression" },
    no_loop: { label: "Stops by itself" },
  };

  /** Icon for each tone of an outcome. */
  static MARKS = { bad: "alert", warn: "alert", good: "check", change: "changed", neutral: "equal" };

  /** Below this share of common words, the changed words are not marked at first. */
  static MARK_OVERLAP = 0.25;

  static KEYS = [
    ["j / k", "Next or previous prompt"], ["n / p", "Next or previous disagreement, where the models put different tokens first"], ["← / →", "Move by one token, or by one layer in a chart"],
    ["i", "Open or close the X-ray"], ["Enter", "X-ray the selected token"], ["e", "Try another token (in the X-ray)"],
    ["x", "Pin the prompt to a suite file"], ["a", "Add a note"], ["Esc", "Close the open form or panel"],
  ];

  /** Handle a shortcut. The view listens on the page itself, so the host does not need to call this. */
  handleKey(ev) {
    if (!this.run || ev.defaultPrevented || ev.metaKey || ev.ctrlKey || ev.altKey) return;
    // A dialog, or an open card or panel, takes Escape first: the browser closes it, and nothing behind it closes.
    if (this.root.closest("[hidden]") || document.querySelector("dialog[open], :popover-open")) return;
    const isForm = FL.isTyping(ev.target);
    const isControl = ev.target.closest?.("button, summary, a, input");
    const act = {
      // The last thing that opened closes first: the editor of a score, the Try token form, a form, then a story panel or the X-ray.
      Escape: (this.editingScore || this.xray.rebranch || this.state.form || this.openPanel || this.isXrayOpen) && (() => {
        if (this.editingScore) { FL.measures.editScore(this, null); return; }
        if (this.xray.closeRebranch()) return;
        if (this.state.form) this.toggleForm(this.state.form);
        else if (this.openPanel && (this.lastOpened === "panel" || !this.isXrayOpen)) this.setPanel(null, this.openPanel);
        else this.closeXray();
      }),
      j: () => this.stepPrompt(1), k: () => this.stepPrompt(-1),
      n: () => this.stepDisagreement(1), p: () => this.stepDisagreement(-1),
      ArrowLeft: this.tokens.length && (() => this.stepToken(-1)), ArrowRight: this.tokens.length && (() => this.stepToken(1)),
      Enter: !isControl && this.token && (() => this.openToken(this.refOf(this.token))),
      i: () => this.toggleXray(),
      e: this.isXrayOpen && this.canCompute && (() => this.xray.startRebranch()),
      x: this.isLiveHost && this.prompt && (() => this.toggleForm("pin")), a: this.isLiveHost && this.prompt && (() => this.toggleForm("annotate")),
    }[ev.key];
    if (!act || (isForm && ev.key !== "Escape")) return;
    ev.preventDefault();
    FL.hideTip();
    act();
  }
};
