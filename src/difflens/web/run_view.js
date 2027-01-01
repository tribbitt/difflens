"use strict";

/*
 * Run view: a list on the left, and one page on the right: the overview of the run, or one prompt. internals.js has the
 * X-ray panel, which opens only when the user asks for a token.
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
 *   onSelect(promptId, ref)     the selected prompt or X-ray token changed. `promptId` is null on the overview
 *   onExport()           save the report. Only the command palette uses it, because the page has a button
 *   unload(button)       free the GPU memory that DiffLens holds, and show the new free memory
 */
FL.RunView = class RunView {
  constructor(container, run, host = {}) {
    const { h } = FL;
    this.root = container;
    this.host = host;
    this.run = null;
    this.state = { measure: null, subset: null, search: "", sort: "impact", marks: null, skipThink: false, promptId: null, onlyKey: null, pos: null, form: null }; // `marks` is null until the user picks what to highlight
    this.turnedBlocks = new Set(); // keys of the <think> blocks that the user opened, or closed when they start open
    this.rows = new Map(); // prompt ID to `{ key, el }` of its row in the list
    this.disagreements = new WeakMap(); // prompt to `{ skipThink, list }`, for the stepper
    this.isRunDetailsOpen = false;
    this.isPromptOpen = false;
    this.isXrayOpen = false;

    this.els = {
      progress: h("div", { class: "run-progress", hidden: true }),
      prompts: h("nav", { class: "prompts", "aria-label": "Prompts" }),
      detail: h("section", { class: "detail" }),
      xray: h("aside", { class: "xray", "aria-label": "Token details", hidden: true }),
    };
    const { progress, prompts, detail, xray } = this.els;
    container.classList.add("run");
    container.replaceChildren(progress, h("div", { class: "run-body" }, prompts, detail, xray));
    this.xray = new FL.XrayPanel(xray, this);

    this.life = new AbortController();
    const { signal } = this.life;
    document.addEventListener("keydown", (ev) => this.handleKey(ev), { signal });
    container.addEventListener("click", (ev) => FL.measures.leaveEditor(this, ev.target), { signal });
    // The hover card does not move with the text under it.
    detail.addEventListener("scroll", FL.hideTip, { signal, passive: true });
    // Scores that an agent saves from outside show when the user comes back to the window.
    window.addEventListener("focus", () => FL.measures.refresh(this), { signal });
    signal.addEventListener("abort", FL.prefs.subscribe((key) => { if (key === "view") this.applyView(); }));
    this.view = FL.prefs.get("view");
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
      Object.assign(this.state, { measure: null, subset: null, search: "", skipThink: false, promptId: null, onlyKey: null, pos: null, form: null });
      this.turnedBlocks.clear();
      this.rows.clear();
      this.detailKey = null;
      this.progressShare = 0;
      this.isRowFollowed = true;
      this.measureDraft = null;
      this.isMeasureFormOpen = false;
      this.removingMeasure = null;
    }
    // A run that ended with no results has nothing to list, so the overview takes the page.
    this.root.classList.toggle("has-no-results", !this.isRunning && !run.prompts.length);
    if (this.state.promptId && !this.prompt) Object.assign(this.state, { promptId: null, pos: null, form: null });
    this.renderProgress();
    this.renderPrompts();
    // A finished prompt only gains layers, so skip equal ones, and never draw over an open form.
    if (this.detailKey !== this.currentDetailKey() && !this.state.form) this.redrawDetail();
    // The overview has the result, so say it to someone who reads a prompt.
    if (isSame && ["queued", "running"].includes(before.status) && !this.isRunning && !this.onOverview) this.notify(FL.explain.summarizeRun(run).headline, run.status === "failed" ? "bad" : "good");
  }

  /** Draw what a change of the view options shows or hides. */
  applyView() {
    const before = this.view.split(" ");
    this.view = FL.prefs.get("view");
    const isTurned = (name) => before.includes(name) !== FL.prefs.shows(name);
    if (!this.run) return;
    if (isTurned("list")) { this.rows.clear(); this.renderPrompts(); }
    if (isTurned("think")) this.turnedBlocks.clear();
    if (["stats", "chart", "flips", "think"].some(isTurned) && !this.state.form) this.redrawDetail();
    if (isTurned("pinned")) this.followXray();
  }

  isBlockOpen(id) { return this.turnedBlocks.has(id) !== FL.prefs.shows("think"); }
  turnBlock(id) { if (!this.turnedBlocks.delete(id)) this.turnedBlocks.add(id); }

  /** Draw the page again after new data. The focus and the place stay. */
  redrawDetail() {
    const { detail } = this.els;
    const controls = () => [...detail.querySelectorAll("button, input, summary, textarea")];
    const nameOf = (el) => el.name || el.getAttribute("aria-label") || el.textContent;
    const focused = detail.contains(document.activeElement) && nameOf(document.activeElement);
    const top = detail.scrollTop;
    this.renderDetail();
    detail.scrollTop = top;
    if (focused) controls().find((el) => nameOf(el) === focused)?.focus({ preventScroll: true });
  }

  /** Layers that the user loaded can be missing from a copy of the run that the server read before. */
  keepInternals(before) {
    const byId = new Map(before.prompts.map((o) => [o.prompt_id, o]));
    for (const p of this.run.prompts) {
      const old = byId.get(p.prompt_id);
      if (old) FL.explain.adoptMemos(old, p);
      if (!old || old === p) continue;
      // A new manifest has rows again. Keep what was loaded, with the newer values of the row.
      if (p.isRow && !old.isRow) Object.assign(p, { ...old, ...p, isRow: false, original_prompt: old.original_prompt });
      p.internals = { ...old.internals, ...p.internals };
    }
  }

  /** Load the texts and the tokens of a prompt that is only a row so far. Returns false if that fails. */
  async fill(p) {
    if (!p.isRow) return true;
    try {
      p.loading ||= this.call(`/prompts/${encodeURIComponent(p.prompt_id)}`);
      FL.fillPrompt(p, await p.loading);
      return true;
    } catch (err) {
      this.notify(err.message, "bad");
      return false;
    } finally {
      delete p.loading;
    }
  }

  currentDetailKey() {
    if (this.state.onlyKey) return `${this.run.run_id}|only|${this.state.onlyKey}`;
    const p = this.prompt;
    // The measures of a live run get their values when it ends.
    const values = FL.measures.list(this.run).map((m) => FL.measures.cellOf(m, p?.prompt_id));
    return p ? [this.run.run_id, p.prompt_id, p.isRow, JSON.stringify(values), p.triage_score, (p.lockstep_tokens || []).length, Object.keys(p.internals || {}).length].join("|") : [this.run.run_id, this.run.status, this.run.prompts.length, JSON.stringify(FL.measures.list(this.run))].join("|");
  }

  promptById(id) { return this.run?.prompts.find((p) => p.prompt_id === id) || null; }
  /** The open prompt, or null on the overview and on a row of one eval file. */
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

  /** The measure whose moved prompts the list shows, or null. */
  get measure() { return this.state.measure && this.measureOf(this.state.measure); }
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
  }

  // ---------------------------------------------------------------- overview

  /** The page of the run: what came out, the measures, and what can mislead. */
  renderOverview() {
    const { h, icon, explain } = FL;
    const { run } = this;
    const story = explain.summarizeRun(run);
    const remedies = run.status === "failed" && this.failure();
    const findings = run.preflight ? explain.summarizePreflight(run.preflight).groups.flatMap((group) => group.findings) : [];
    // A note that changes nothing in this comparison is with the settings. After an error, so is all that did not stop the run.
    // A run that finished got past what would have stopped it, so that says nothing any more.
    const isOpen = (f) => (f.scope === "blocks" && run.status !== "completed") || (f.scope === "comparison" && !remedies);
    const [shown, folded] = [findings.filter(isOpen), findings.filter((f) => !isOpen(f) && !(f.scope === "blocks" && run.status === "completed"))];
    // The measures and the notes below say these in full.
    const said = new Set(["measure", shown.length > 0 && "setup"]);
    const points = story.takeaways.filter((item) => !said.has(item.kind));
    const canRerun = this.isLiveHost && run.mode === "gpu_diff" && !this.isRunning && this.host.onRerunRegressions && run.prompts.some((p) => p.check_delta === "pass->fail");
    const planned = Math.max(run.prompts.length, run.coverage?.total_prompts || run.progress?.total_prompts || 0);

    const isBlocked = shown.some((f) => f.scope === "blocks");
    const hasResults = run.prompts.length > 0 && !this.isRunning;
    const settings = this.settingsLine();
    const main = h("div", { class: "overview-main" },
      h("div", { class: "overview-head" }, h("h1", { class: "headline-title" }, story.headline), settings && h("p", { class: "hint" }, settings)),
      run.status === "failed" && run.prompts.length > 0 && h("p", { class: "lead" }, `${run.prompts.length} of ${planned} prompts finished before the error.`),
      points.length > 0 && h("div", { class: "points" }, points.map(({ text, promptId }) => h("p", null, text, promptId && [" ", h("button", { type: "button", class: "link", onclick: () => this.selectPrompt(promptId) }, "Open")]))),
      isBlocked && this.setupNotes(shown), // a note that stops a run points to the fixes below it
      remedies,
      run.status === "queued" && this.isLiveHost && h("button", { type: "button", class: "btn", onclick: (ev) => { ev.currentTarget.disabled = true; this.cancelRun(); } }, "Cancel run"),
      canRerun && h("button", { type: "button", class: "btn", title: "Run them again with the same settings", onclick: () => this.host.onRerunRegressions(run.run_id) }, "Re-run regressions"),
      this.isRunning && this.largestChanges(), // there are no results to show yet
      hasResults && FL.measures.section(this, this.resultRows()),
      hasResults && this.categories());
    FL.fill(this.els.detail, h("div", { class: "overview" }, main, h("div", { class: "overview-side" },
      hasResults && this.largestChanges(),
      shown.length > 0 && !isBlocked && h("section", { class: "overview-section" }, h("h2", null, "Preflight"), this.setupNotes(shown)),
      hasResults && this.tokenClusters(),
      h("details", { class: "fold", open: this.isRunDetailsOpen, ontoggle: (ev) => { this.isRunDetailsOpen = ev.target.open; } },
        h("summary", null, icon("chevron", "twist"), "Run settings"), folded.length > 0 && this.setupNotes(folded), this.runDetails()))));
  }

  /** The settings that change the answers, in one line. */
  settingsLine() {
    const { run } = this;
    const count = run.prompts.length > 0 && !this.isRunning && FL.plural(run.prompts.length, run.mode === "results_diff" ? "row" : "prompt");
    if (run.mode !== "gpu_diff") return count || "";
    const { metadata: meta = {}, sampling = {} } = run;
    const plan = run.preflight?.execution_plan;
    return [count, sampling.mode === "sampled" ? `sampled, k ${sampling.k}, temperature ${sampling.temperature}` : sampling.mode && "greedy", sampling.max_new_tokens && `max_new_tokens ${sampling.max_new_tokens}`,
      String(meta.dtype || plan?.dtype || "").replace("torch.", ""), meta.device || plan?.device, FL.duration(run.duration_sec)].filter(Boolean).join(" · ");
  }

  /** The prompts that changed most by one column. A click on the name of a column puts that one first. */
  largestChanges() {
    const { h, explain, kl, signed } = FL;
    const { prompts } = this.run;
    if (prompts.length < 2) return null;
    const length = (p) => (p.token_count_b || 0) - (p.token_count_a || 0);
    const tokens = ["length", "Tokens", "Tokens in the answer of A and of B", (p) => Math.abs(length(p)), (p) => `${p.token_count_a ?? "–"} → ${p.token_count_b ?? "–"}`];
    const columns = prompts.some((p) => p.scored_tokens > 0 || p.lockstep_tokens?.length) ? [
      ["kl", "KL", "Mean KL(A‖B) per token, in nats", (p) => explain.promptKl(p) ?? -1, (p) => kl(explain.promptKl(p))],
      ["flips", "Flips", "Tokens where the most likely token is another one in B", (p) => p.top1_flips || 0, (p) => p.top1_flips ?? "–"],
      prompts.some((p) => p.mean_delta_h) && ["entropy", "ΔH", "Mean change of the entropy, B minus A, in nats", (p) => Math.abs(p.mean_delta_h || 0), (p) => signed(p.mean_delta_h)],
      tokens,
    ].filter(Boolean) : [["words", "Word overlap", "Share of the words that both answers have", (p) => 1 - explain.overlap(p), (p) => `${Math.round(100 * explain.overlap(p))}%`], tokens];
    const chosen = columns.find(([key]) => key === this.changesBy) || columns[0];
    const top = [...prompts].sort((a, b) => chosen[3](b) - chosen[3](a) || RunView.ID_ORDER.compare(a.prompt_id, b.prompt_id)).slice(0, RunView.TOP_CHANGES);
    return h("section", { class: "overview-section" }, h("table", { class: "scores changes" },
      h("thead", null, h("tr", null, h("th", { scope: "col" }, "Largest changes"), columns.map(([key, name, title]) => h("th", { scope: "col", class: `n is-${key}`, "aria-sort": key === chosen[0] ? "descending" : null },
        h("button", { type: "button", class: "sort-head", title, "aria-label": `Largest changes by ${name}`, onclick: () => { this.changesBy = key; this.redrawDetail(); } }, name))))),
      h("tbody", null, top.map((p) => {
        const { label, tone } = explain.promptStatus(p);
        return h("tr", null, h("th", { scope: "row" }, h("button", { type: "button", class: "change-open", title: `${label}: ${explain.promptTitle(p, 400)}`, onclick: () => this.selectPrompt(p.prompt_id) },
          h("i", { class: `status-dot is-${tone}` }), h("span", { class: "sr" }, `${label}: `), h("span", { class: "truncate" }, explain.promptTitle(p, 90)))),
        columns.map(([key, , , , text]) => h("td", { class: `n ${key === chosen[0] ? "" : "muted"}` }, text(p))));
      }))));
  }

  /** The results by the category of the prompts. Only when the categories have a few prompts each, because one prompt says little. */
  categories() {
    const { h, icon, explain, kl, signed } = FL;
    const groups = [...Map.groupBy(this.run.prompts.filter((p) => p.category), (p) => p.category)];
    if (groups.length < 2 || groups.reduce((n, [, list]) => n + list.length, 0) < 2 * groups.length) return null;
    const mean = (list, of) => { const values = list.map(of).filter(FL.isNum); return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null; };
    const rows = groups.map(([name, list]) => {
      const checked = list.filter((p) => p.check_delta && p.check_delta !== "none");
      const passed = (test) => (checked.length ? `${checked.filter((p) => test(p.check_delta)).length} of ${checked.length}` : "–");
      return { name, list, regressed: checked.filter((p) => p.check_delta === "pass->fail").length, kl: mean(list, (p) => explain.promptKl(p)), length: mean(list, (p) => p.token_count_b - p.token_count_a), a: passed((d) => d.startsWith("pass")), b: passed((d) => d.endsWith("pass")) };
    }).sort((x, y) => y.regressed - x.regressed || (y.kl ?? 0) - (x.kl ?? 0));
    const hasKl = rows.some((r) => r.kl !== null);
    return h("section", { class: "overview-section" }, h("table", { class: "scores by-category" },
      h("thead", null, h("tr", null, h("th", { scope: "col" }, "Category"), ["a", "b"].map((side) => h("th", { scope: "col" }, FL.charts.side(side), h("span", { class: "sr" }, `Passed in ${side.toUpperCase()}`))),
        hasKl && h("th", { scope: "col" }, "KL"), h("th", { scope: "col", title: "Mean change of the tokens per answer" }, "Δ tokens"), h("th", { scope: "col" }, h("span", { class: "sr" }, "Prompts")))),
      h("tbody", null, rows.map((r) => h("tr", null, h("th", { scope: "row" }, r.name), h("td", null, r.a), h("td", { class: r.regressed ? "is-bad" : "" }, r.b), hasKl && h("td", null, kl(r.kl)), h("td", null, signed(r.length, 1)),
        h("td", { class: "muted" }, h("button", { type: "button", class: "measure-open", title: "Show these prompts", onclick: () => this.showSubset(r.name, r.list.map((p) => p.prompt_id)) }, FL.plural(r.list.length, "prompt"), icon("chevron"))))))));
  }

  /** Groups of tokens that change together, from the NMF of the engine, with the prompts where they do. */
  tokenClusters() {
    const { h, icon } = FL;
    const clusters = (this.run.summary?.nmf_factors || []).filter((f) => f.variance_share >= 0.05 && f.top_prompt_ids?.length > 1).slice(0, 4);
    if (!clusters.length) return null;
    return h("section", { class: "overview-section clusters" }, h("h2", { title: "Non-negative matrix factorization (NMF) of the change in log p" }, "Token clusters"),
      h("p", { class: "hint" }, "Tokens that became more (+) or less (−) probable together, and their share of the change."),
      h("ul", null, clusters.map((f) => {
        const tokens = f.top_tokens.filter((t) => t.weight >= 0.1).slice(0, 4);
        const name = `Cluster ${f.factor_id + 1}`;
        return h("li", null, h("button", { type: "button", class: "cluster", title: "Show these prompts", onclick: () => this.showSubset(name, f.top_prompt_ids) },
          h("span", { class: "cluster-share" }, `${Math.round(f.variance_share * 100)}%`),
          h("span", { class: "cluster-tokens" }, tokens.map((t) => h("span", { class: "cluster-token" }, t.direction === "promoted" ? "+" : "−", FL.tokenChip(t.token_text)))),
          h("span", { class: "measure-open muted" }, FL.plural(f.top_prompt_ids.length, "prompt"), icon("chevron"))));
      })));
  }

  /** Rows over the measures: how many checks each side passed, by tag, and how often both put the same token first. */
  resultRows() {
    const { h, icon, plural } = FL;
    const { prompts } = this.run;
    const row = (title, hint, cells, text, tone, open) => h("tr", null, h("th", { scope: "row" }, title, hint && h("p", { class: "hint" }, hint)), cells,
      h("td", { class: tone }, open ? h("button", { type: "button", class: "measure-open", title: "Show these prompts", "aria-label": `${title}: ${text}. Show these prompts`, onclick: open }, text, icon("chevron")) : text), this.isLiveHost && h("td"));
    const checks = (title, list) => {
      const of = (test) => list.filter((p) => test(p.check_delta)).length;
      const [broke, fixed] = [of((d) => d === "pass->fail"), of((d) => d === "fail->pass")];
      const first = this.visiblePrompts().find((p) => list.includes(p) && p.check_delta === (broke ? "pass->fail" : "fail->pass"));
      return row(title, null, [of((d) => d.startsWith("pass")), of((d) => d.endsWith("pass"))].map((n) => h("td", null, `${n} of ${list.length}`)),
        [broke && `${broke} regressed`, fixed && `${fixed} fixed`].filter(Boolean).join(", ") || "same", broke ? "is-bad" : fixed ? "is-good" : "muted", first && (() => this.selectPrompt(first.prompt_id)));
    };
    const checked = prompts.filter((p) => p.check_delta && p.check_delta !== "none");
    const tags = [["guard", "Passed, guard"], ["target", "Passed, target"]].map(([tag, title]) => [title, checked.filter((p) => p.tag === tag)]).filter(([, list]) => list.length);
    const { divergences: d, length_and_stops: ends, diversity, shift_ledger: ledger } = this.run.summary || {};
    const { kl, num, signed, isNum } = FL;
    const by = (sort) => () => { this.setSort(sort); this.selectPrompt(this.visiblePrompts()[0].prompt_id); };
    // A run of an older version has no entropy and no KL(B‖A), and zeros in their place.
    const hasAll = d?.total_tokens_scored > 0 && (d.mean_kl_ba > 0 || !(d.mean_kl_ab > 0));
    const td = (a, b) => [h("td", null, a), h("td", null, b)];
    const none = () => [h("td"), h("td")];
    const share = (v) => `${Math.round(v * 100)}%`;
    const points = (a, b) => (share(a) === share(b) ? "same" : `${signed(Math.round((b - a) * 100), 0)} points`);
    /** A share of the answers, only when there are any. */
    const ended = (title, a, b) => (a || b) > 0 && row(title, null, td(share(a), share(b)), points(a, b), "muted", null);
    /** Tokens that one model puts more probability on. Each one shows its prompts. */
    const shifted = (title, hint, list) => list?.length > 0 && h("tr", null, h("th", { scope: "row" }, title, h("p", { class: "hint" }, hint)),
      h("td", { class: "shifted", colspan: this.isLiveHost ? 4 : 3 }, list.slice(0, 10).map((t) => h("button", { type: "button", class: "shifted-token", title: `Δ log p ${signed(t.eb_delta_logp)} on ${plural(t.n_prompts, "prompt")}${isNum(t.q_value) ? `, FDR-adjusted p = ${Number(t.q_value.toPrecision(2))}` : ""}`, onclick: () => this.showSubset(`${title.split(" ")[0]} ${FL.tokenText(t.token_text)}`, t.prompt_ids) }, FL.tokenChip(t.token_text)))));
    const phrases = (title, hint, list) => { const clear = (list || []).filter((g) => Math.abs(g.monroe_z) >= 1.96).slice(0, 6); return clear.length > 0 && h("tr", null, h("th", { scope: "row" }, title, h("p", { class: "hint" }, hint)),
      h("td", { class: "shifted", colspan: this.isLiveHost ? 4 : 3 }, clear.map((g) => h("button", { type: "button", class: "shifted-token", title: `${g.count_a} in A, ${g.count_b} in B, z ${signed(g.monroe_z, 1)}, in ${plural(g.n_prompts, "prompt")}`, onclick: () => this.showSubset(g.ngram, g.prompt_ids) }, FL.tokenChip(g.ngram))))); };
    return [
      // With one tag for all, one row says it.
      checked.length > 0 && (tags.length > 1 || tags[0]?.[1].length === checked.length ? tags.map(([title, list]) => checks(title, list)) : checks("Passed", checked)),
      ...Object.keys(diversity?.pass_at_k_a || {}).map((k) => row(`pass@${k.replace(/\D/g, "")}`, null, td(share(diversity.pass_at_k_a[k]), share(diversity.pass_at_k_b[k])), points(diversity.pass_at_k_a[k], diversity.pass_at_k_b[k]), "muted", null)),
      ends && row("Tokens per answer", null, td(num(ends.mean_tokens_a, 1), num(ends.mean_tokens_b, 1)), signed(ends.mean_tokens_b - ends.mean_tokens_a, 1), "muted", by("length")),
      ends && (ends.mean_think_tokens_a || ends.mean_think_tokens_b) > 0 && row("<think> tokens per answer", null, td(num(ends.mean_think_tokens_a, 1), num(ends.mean_think_tokens_b, 1)), signed(ends.mean_think_tokens_b - ends.mean_think_tokens_a, 1), "muted", null),
      ends && ended("Hit max_tokens", ends.max_tokens_rate_a, ends.max_tokens_rate_b),
      ends && ended("Repetition loop", ends.loop_rate_a, ends.loop_rate_b),
      d?.total_tokens_scored > 0 && [
        row("KL(A‖B)", `Mean per token, in nats. 90% are under ${kl(d.p90_kl_ab)}.${hasAll ? ` KL(B‖A) is ${kl(d.mean_kl_ba)}.` : ""}`, none(), kl(d.mean_kl_ab), "muted", by("difference")),
        row("Top-1 match", "How often the most likely token is the same", none(), `${Math.round(100 * (1 - d.total_top1_flips / d.total_tokens_scored))}% of ${plural(d.total_tokens_scored, "token")}`, "muted", by("flips")),
        hasAll && isNum(d.mean_entropy_a) && row("Entropy", "Mean per token, in nats. Lower is more certain.", td(num(d.mean_entropy_a), num(d.mean_entropy_b)), signed(d.mean_delta_h), "muted", by("entropy"))],
      d?.total_tokens_scored > 0 && this.run.summary.segments?.length > 1 && this.run.summary.segments.map((s) => row(`KL(A‖B), ${FL.insights.segmentName(s.segment)}`, null, none(), `${kl(s.mean_kl_ab)} on ${plural(s.token_count, "token")}`, "muted", null)),
      FL.prefs.shows("stats") && [
        ends && row("Median tokens per answer", `90% are under ${num(ends.p90_tokens_a, 0)} in A and ${num(ends.p90_tokens_b, 0)} in B.`, td(num(ends.median_tokens_a, 0), num(ends.median_tokens_b, 0)), signed(ends.median_tokens_b - ends.median_tokens_a, 0), "muted", null),
        hasAll && [
          row("KL(B‖A)", `Mean per token, in nats. Median ${kl(d.p50_kl_ba)}, 90% are under ${kl(d.p90_kl_ba)}.`, none(), kl(d.mean_kl_ba), "muted", null),
          row("JS divergence", `Mean per token, in nats. Median ${kl(d.p50_js)}, 90% are under ${kl(d.p90_js)}.`, none(), kl(d.mean_js), "muted", null),
          row("Total variation", "Mean per token, from 0 to 1", none(), num(d.mean_tv), "muted", null),
          row("Confident top-1 flips", "The top-1 margin of A is not small", none(), `${share(d.confident_flip_rate)} of ${plural(d.total_tokens_scored, "token")}`, "muted", null),
          row("Top-1 flips, first 16 tokens", null, none(), share(d.early_prefix_flip_rate), "muted", null),
          isNum(d.forking_js_top20) && row("JS, high-entropy tokens", "The 20% of the tokens where the entropy is highest", none(), `${kl(d.forking_js_top20)}, others ${kl(d.non_forking_js_bottom80)}`, "muted", null)]],
      ledger && shifted("Promoted tokens", "More probable in B", ledger.promoted_tokens),
      ledger && shifted("Suppressed tokens", "Less probable in B", ledger.suppressed_tokens),
      // Without token scores, the phrases are the only view of what changed in the words.
      ledger && (!ledger.promoted_tokens?.length || FL.prefs.shows("stats")) && [phrases("Promoted n-grams", "More frequent in B", ledger.promoted_ngrams), phrases("Suppressed n-grams", "Less frequent in B", ledger.suppressed_ngrams)],
    ].flat(2).filter(Boolean);
  }

  /** Open the overview. */
  showOverview() {
    if (this.onOverview) return;
    this.leavePrompt();
    Object.assign(this.state, { promptId: null, onlyKey: null });
    this.showRow();
    this.setXrayOpen(false);
    this.renderDetail();
    RunView.fadeIn(this.els.detail, this);
    this.host.onSelect?.(null, null);
  }

  get onOverview() { return !this.state.promptId && !this.state.onlyKey; }

  /** What belongs to one prompt ends when another page opens. */
  leavePrompt() {
    this.xray.cancelRequest();
    this.xray.rebranch = null;
    FL.hideTip();
    Object.assign(this.state, { pos: null, form: null });
    this.turnedBlocks.clear();
    this.isPromptOpen = false;
    this.removedNote = this.editing = this.editingScore = null;
    this.els.detail.scrollTop = 0;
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


  setupNotes(findings) {
    const { h } = FL;
    return h("div", { class: "points" }, findings.map((f) => h("p", { title: `${f.code}: ${f.raw}` }, h("b", null, `${f.title}.`), ` ${f.meaning}`)));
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
      isGpu && ["Ran on", [plan?.host || run.model_a.host || "local", meta.device || plan?.device, String(meta.dtype || plan?.dtype || "").replace("torch.", ""), RunView.STRATEGIES[meta.strategy || plan?.strategy] || meta.strategy || plan?.strategy].filter(Boolean).join(", ")],
      isGpu && ["Sampling", sampling.mode === "sampled"
        ? `k ${sampling.k}, temperature ${sampling.temperature}, top_p ${sampling.top_p}, seed ${sampling.seed}, max_new_tokens ${sampling.max_new_tokens}`
        : `greedy, max_new_tokens ${sampling.max_new_tokens}`],
      isGpu && FL.isNum(thresholds.confident_flip_margin) && ["Confident flip", `Top-1 margin of A is ${Math.round(thresholds.confident_flip_margin * 100)}% or more`],
      isGpu && ["Noise floor", `KL ${kl(run.noise_floor_kl)}. A smaller KL counts as zero.`],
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
   * The bar at the top while the run is live. Progress comes often, so the row stays and only its text
   * changes: a rebuilt button would lose a click that is under way, and the focus.
   */
  renderProgress() {
    const { h, duration, num } = FL;
    const box = this.els.progress;
    // A queued run waits. The overview says so, and has the Cancel button.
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
    els.stage.textContent = stage;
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
      if (this.run?.status === "queued") this.renderDetail();
    }
  }

  // ---------------------------------------------------------------- list

  /** The prompts in groups, as `[title, prompts]`: by outcome, the worst first, or only those that moved on one measure. */
  promptGroups() {
    const prompts = this.run?.prompts || [];
    const byId = (a, b) => RunView.ID_ORDER.compare(a.prompt_id, b.prompt_id);
    const kl = (p) => FL.insights.promptKl(p, this.state) ?? -1;
    const size = (key) => (a, b) => Math.abs(key(b) ?? 0) - Math.abs(key(a) ?? 0);
    const order = {
      difference: (a, b) => kl(b) - kl(a), flips: size((p) => p.top1_flips), entropy: size((p) => p.mean_delta_h),
      length: size((p) => (p.token_count_b || 0) - (p.token_count_a || 0)), id: () => 0,
    }[this.state.sort] || ((a, b) => (b.triage_score || 0) - (a.triage_score || 0));
    const sorted = (a, b) => order(a, b) || byId(a, b);
    const m = this.measure;
    if (m) {
      const moved = (a, b) => {
        const [x, y] = [FL.measures.moveOrder(m, a.prompt_id), FL.measures.moveOrder(m, b.prompt_id)];
        return x[0] - y[0] || x[1] - y[1];
      };
      return [[m.name, prompts.filter((p) => FL.measures.hasMoved(m, p.prompt_id)).sort((a, b) => moved(a, b) || sorted(a, b))]];
    }
    const { subset, search } = this.state;
    if (subset) return [[subset.title, prompts.filter((p) => subset.ids.includes(p.prompt_id)).sort(sorted)]];
    const words = search.toLowerCase().split(/\s+/).filter(Boolean);
    const textOf = (p) => [p.prompt_id, p.prompt_text, p.tag, p.category].join(" ").toLowerCase();
    const groups = Map.groupBy(words.length ? prompts.filter((p) => { const text = textOf(p); return words.every((word) => text.includes(word)); }) : prompts, (p) => FL.explain.promptStatus(p).key);
    return ["unreliable", "broke", "fixed", "changed", "both_failed", "same"].filter((key) => groups.has(key))
      .map((key) => [FL.explain.promptStatus(groups.get(key)[0]).label, groups.get(key).sort(sorted)]);
  }

  /** The prompts in the order of the list. */
  visiblePrompts() { return this.promptGroups().flatMap(([, prompts]) => prompts); }

  setSort(sort) {
    this.state.sort = this.sortSelect.value = sort;
    this.renderPrompts();
  }

  /** Show only the prompts that moved on a measure, and open the first one. With no name, show all prompts. */
  showMoved(name) {
    Object.assign(this.state, { measure: name, subset: null });
    this.renderPrompts();
    const [first] = name ? this.visiblePrompts() : [];
    if (first) this.selectPrompt(first.prompt_id);
  }

  /** Show only the prompts with these IDs, and open the first one. */
  showSubset(title, ids) {
    Object.assign(this.state, { measure: null, subset: { title, ids } });
    this.renderPrompts();
    const [first] = this.visiblePrompts();
    if (first) this.selectPrompt(first.prompt_id);
  }

  /** Whether the list is cut down to some prompts, and this is not one of them. */
  isOutside(p) { return this.state.subset ? !this.state.subset.ids.includes(p.prompt_id) : Boolean(this.measure) && !FL.measures.hasMoved(this.measure, p.prompt_id); }

  // ---- rows of one eval file only

  /** The rows that only file `side` has, as the run keeps them: at most 200, each cut. */
  onlyRows(side) { return (this.run?.coverage?.unmatched || []).filter((row) => row.side === side); }

  get onlyRow() {
    const key = this.state.onlyKey;
    return key ? (this.run?.coverage?.unmatched || []).find((row) => `${row.side}:${row.prompt_id}` === key) || null : null;
  }

  onlyRowButton(row) {
    const key = `${row.side}:${row.prompt_id}`;
    return FL.h("button", { type: "button", class: "prompt-row", "data-row": `only:${key}`, title: `${row.prompt_id}: ${row.prompt}`, onclick: () => this.selectOnly(row) },
      FL.h("span", { class: "prompt-title" }, FL.explain.promptTitle({ prompt_text: row.prompt, prompt_id: row.prompt_id }, 90)));
  }

  /** Open a row of one file. It has no result, so the X-ray closes. */
  selectOnly(row) {
    const key = `${row.side}:${row.prompt_id}`;
    if (this.state.onlyKey === key) return;
    this.leavePrompt();
    Object.assign(this.state, { promptId: null, onlyKey: key });
    this.showRow();
    this.setXrayOpen(false);
    this.renderDetail();
    RunView.fadeIn(this.els.detail, this);
    this.host.onSelect?.(null, null);
  }

  /** A row of one file: its prompt and its one answer. There are no checks and no token scores to show. */
  renderOnly(row) {
    const { h, icon, explain } = FL;
    const side = row.side.toUpperCase();
    const title = explain.promptTitle({ prompt_text: row.prompt, prompt_id: row.prompt_id }, 160);
    FL.fill(this.els.detail, h("div", { class: "page" }, h("div", { class: "page-main" },
      h("h2", { class: "detail-title" }, title),
      h("p", { class: "outcome" }, h("b", null, `Only in ${side}.`), " It was not compared, because the other file does not have this row."),
      h("details", { class: "fold" }, h("summary", null, icon("chevron", "twist"), "Prompt details"), h("p", { class: "hint" }, row.prompt_id), h("pre", { class: "text-block prompt-text" }, row.prompt)),
      h("div", { class: "answers is-one" }, h("article", { class: "answer", "aria-label": `Answer of file ${side}` },
        h("div", { class: "answer-head" }, FL.charts.side(row.side), h("b", { class: "truncate", title: this.run[`model_${row.side}`]?.raw }, explain.names(this.run)[row.side])),
        h("div", { class: "answer-body" }, row.answer || h("span", { class: "muted" }, "Empty answer")))))));
  }

  /** Draw the list. A row that did not change is not drawn again, so the list keeps its place and its focus. */
  renderPrompts() {
    const { h, icon } = FL;
    const { run, measure } = this;
    if (!this.list) {
      this.list = h("div", { class: "prompt-list" });
      this.list.addEventListener("scroll", () => {
        // A resize scrolls the list, too, before `followRow` runs. That is not the user.
        if (this.listShape === RunView.shapeOf(this.list)) this.isRowFollowed = this.isRowInView();
      }, { passive: true });
      this.listSize.observe(this.list);
      this.els.prompts.append(this.list);
    }
    const { list } = this;
    const scroll = list.scrollTop;
    const focused = list.contains(document.activeElement) && document.activeElement; // moving a row drops its focus
    const group = (title, count, rows, extra = null, isBad = false) => [h("h3", { class: "group-title" }, h("span", { class: `truncate ${isBad ? "is-bad" : ""}` }, title), " ", h("span", { class: "muted" }, count), extra), rows];
    // An old run has only the count of these rows.
    const isCut = Boolean(measure || this.state.subset);
    const only = isCut ? [] : ["a", "b"].map((side) => [side, this.onlyRows(side), run.coverage?.[`unmatched_${side}`] || 0]).filter(([, , count]) => count > 0);
    if (!this.listHead) {
      this.sortSelect = FL.controls.select({ label: "Sort by", cls: "is-quiet sort-select", options: [["impact", "Impact"], ["difference", "KL"], ["flips", "Top-1 flips"], ["entropy", "Entropy change"], ["length", "Length change"], ["id", "Prompt ID"]], value: this.state.sort, onChange: (value) => this.setSort(value) });
      this.listHead = h("div", { class: "list-head" }, h("button", { type: "button", class: "prompt-row", "data-row": "overview", onclick: () => this.showOverview() }, h("span", { class: "prompt-title" }, "Overview")), this.sortSelect);
      this.searchInput = h("input", { class: "input list-search", type: "search", placeholder: "Filter prompts", "aria-label": "Filter prompts by text, ID, tag or category", autocomplete: "off", spellcheck: "false", oninput: (ev) => { this.state.search = ev.target.value; this.renderPrompts(); } });
    }
    this.sortSelect.hidden = run.prompts.length < 2;
    this.searchInput.hidden = run.prompts.length <= RunView.SEARCH_FROM || isCut;
    if (this.searchInput.value !== this.state.search) this.searchInput.value = this.state.search;
    list.replaceChildren(this.listHead, this.searchInput, ...[
      this.promptGroups().map(([title, prompts]) => group(measure ? `Moved on ${title}` : title, prompts.length, prompts.map((p) => this.promptRow(p)),
        isCut && h("button", { type: "button", class: "btn btn-icon", title: "Show all prompts", "aria-label": "Show all prompts", onclick: () => this.showMoved(null) }, icon("close")), !isCut && prompts.length > 0 && FL.explain.promptStatus(prompts[0]).tone === "bad")),
      // The run keeps at most 200 rows of each file.
      only.map(([side, rows, count]) => group(`Only in ${side.toUpperCase()}`, rows.length && count > rows.length ? `${rows.length} of ${count}` : count, rows.map((row) => this.onlyRowButton(row)))),
    ].flat(Infinity));
    this.markRow();
    list.scrollTop = scroll;
    this.followRow();
    if (focused?.isConnected) focused.focus({ preventScroll: true });
    // The count in the bar over the prompt follows the list.
    const nav = this.els.detail.querySelector(".prompt-nav");
    const next = this.prompt && this.promptNav(this.prompt);
    if (nav) nav.replaceWith(next || "");
    else if (next) this.els.detail.prepend(next);
  }

  /** Mark the row of the open page. */
  markRow() {
    const { onlyKey, promptId } = this.state;
    const key = onlyKey ? `only:${onlyKey}` : promptId ? `prompt:${promptId}` : "overview";
    this.row = null;
    for (const el of this.list.querySelectorAll(".prompt-row")) {
      const isOpen = el.dataset.row === key;
      if (isOpen) this.row = el;
      el.setAttribute("aria-current", String(isOpen));
    }
  }

  /** Mark the row of the page that opens, and bring it into view. */
  showRow() {
    this.isRowFollowed = true;
    this.markRow();
    if (this.row) this.reveal(this.row, this.list);
  }

  static shapeOf(list) { return `${list.clientWidth}x${list.clientHeight}`; }

  /** Whether any of the open page's row shows in the list. True for a list that is hidden or has no such row. */
  isRowInView() {
    if (!this.row?.isConnected || !this.list.clientHeight) return true;
    const [box, view] = [this.row.getBoundingClientRect(), this.list.getBoundingClientRect()];
    return box.bottom > view.top && box.top < view.bottom;
  }

  followRow() {
    this.listShape = RunView.shapeOf(this.list);
    if (this.isRowFollowed && this.row?.isConnected && this.list.clientHeight && this.list.scrollHeight > this.list.clientHeight) this.reveal(this.row, this.list);
  }

  /** A row from the cache if its prompt shows the same, else a new one. */
  promptRow(p) {
    const { h, explain } = FL;
    const mark = this.measure && FL.measures.rowMark(this.measure, p);
    const level = explain.promptLevel(p, this.run, this.state);
    const bar = !mark && level.step > 0 && h("i", { class: "kl-bar" }, h("i", { style: { width: `${FL.insights.klFraction(level.kl) * 100}%` } }));
    const details = FL.prefs.shows("list") && this.rowDetails(p);
    const key = [mark?.textContent, mark?.className, level.klText, details?.textContent].join("|");
    let row = this.rows.get(p.prompt_id);
    if (row?.key !== key) {
      row = { key, el: h("button", { type: "button", class: `prompt-row ${details ? "has-details" : ""}`, "data-row": `prompt:${p.prompt_id}`, title: [explain.promptTitle(p, 400), level.step !== null && level.klText].filter(Boolean).join("\n"), onclick: () => this.selectPrompt(p.prompt_id) },
        h("span", { class: "prompt-title" }, explain.promptTitle(p, 90)), mark || bar, details) };
      this.rows.set(p.prompt_id, row);
    }
    return row.el;
  }

  /** The second line of a row: the ID, the numbers and the category, and how B ended if that is a fault that A does not have. */
  rowDetails(p) {
    const { h, explain, insights, kl } = FL;
    const mean = insights.promptKl(p, this.state);
    const isNew = (reason) => p.stop_reason_b === reason && p.stop_reason_a !== reason;
    const fault = p.has_non_finite_logits ? null : isNew("loop") ? ["is-bad", "loop"] : isNew("max_tokens") ? ["is-warn", "max_tokens"] : null;
    const counts = (p.token_count_a || p.token_count_b) > 0 && `${p.token_count_a ?? "–"} → ${p.token_count_b ?? "–"} tok`;
    const hasScores = p.scored_tokens > 0 || p.lockstep_tokens?.length > 0;
    return h("span", { class: "prompt-facts" },
      h("span", { class: "truncate" }, [p.prompt_id, hasScores && mean !== null ? `KL ${kl(mean)}` : p.status !== "same" && `${Math.round(100 * explain.overlap(p))}% word overlap`, counts, !fault && p.category].filter(Boolean).join(" · ")),
      fault && h("span", { class: fault[0] }, fault[1]));
  }

  selectPrompt(id) {
    if (!this.promptById(id)) return;
    if (id !== this.state.promptId) {
      this.leavePrompt();
      Object.assign(this.state, { promptId: id, onlyKey: null });
      if (this.isOutside(this.prompt)) { Object.assign(this.state, { measure: null, subset: null }); this.renderPrompts(); }
      this.showRow();
      this.renderDetail();
      RunView.fadeIn(this.els.detail, this);
      if (this.prompt.isRow) this.fillOpen(); else this.followXray();
      if (matchMedia("(max-width: 760px)").matches) this.els.detail.scrollIntoView();
    }
    this.host.onSelect?.(id, this.isXrayOpen && this.token ? this.refOf(this.token) : null);
  }

  /** Get the rest of the open prompt, and draw it if the user is still there. */
  async fillOpen() {
    const p = this.prompt;
    if (!await this.fill(p) || this.prompt !== p) return;
    if (!this.state.form) this.redrawDetail();
    this.followXray();
  }

  /** Go to the next or previous row of the list. */
  stepPrompt(dir) {
    const rows = [...this.list.querySelectorAll(".prompt-row")];
    rows[rows.indexOf(this.row) + dir]?.click();
  }

  // ---------------------------------------------------------------- one prompt

  renderDetail() {
    const { h, icon, explain } = FL;
    const p = this.prompt;
    const box = this.els.detail;
    FL.hideTip();
    this.detailKey = this.currentDetailKey();
    this.tokenEls = new Map();
    box.setAttribute("aria-label", p ? "Prompt" : this.onlyRow ? "Row of one file" : "Overview");
    this.tokenByPos = new Map((p?.lockstep_tokens || []).map((t) => [t.pos, t]));
    this.stream = this.stepLabel = null;
    if (this.onlyRow) { this.renderOnly(this.onlyRow); return; }
    if (!p) { this.renderOverview(); return; }
    const button = (kind, name, text, key) => h("button", {
      type: "button", class: "btn btn-icon", title: `${text} (${key})`, "aria-label": text, "data-form": kind, "aria-expanded": String(this.state.form === kind), onclick: (ev) => this.toggleForm(kind, ev.currentTarget),
    }, icon(name));
    const { status, text, note } = explain.summarizePrompt(p, this.run);
    FL.fill(box, this.promptNav(p), h("div", { class: "page" }, h("div", { class: "page-main" },
      h("div", { class: "detail-head" },
        h("h2", { class: "detail-title" }, explain.promptTitle(p, 160)), h("div", { class: "spacer" }),
        this.isLiveHost && button("pin", "pin", "Pin to a suite file, with a check", "x"), this.isLiveHost && button("annotate", "note", "Add a note", "a")),
      this.state.form && this.renderForm(),
      this.annotationList(p),
      h("p", { class: "outcome" }, h("b", { class: { bad: "is-bad", good: "is-good" }[status.tone], title: status.hint }, `${status.label}.`), this.needsSentence(p, status) && ` ${text}`),
      note && h("p", { class: "notice" }, icon("alert"), note),
      !p.isRow && [this.promptBlock(p), this.answers(p)]),
      h("div", { class: "page-side" }, this.scores(p), this.stats(p))));
    this.showStep();
    for (const el of box.querySelectorAll(".answer-body")) el.classList.toggle("is-long", el.scrollHeight > el.clientHeight + 1);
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

  /** The label says it all for one card with the same answer, and where only the measures say what is better. */
  needsSentence(p, { key }) {
    if (key === "same") return !this.isOneAnswer(p);
    return key !== "changed" || FL.explain.checkRows(p).length > 0 || !FL.measures.list(this.run).length;
  }

  /** The whole prompt, its tag, and what each model read, folded. Its line says when the chat formats differ, because that alone can change every answer. */
  promptBlock(p) {
    const { h, icon, plural } = FL;
    const format = FL.explain.formatNote(p, this.run);
    const [a, b] = [p.rendered_prompt_a, p.rendered_prompt_b];
    const isDifferent = p.rendered_prompt_match === false && a !== null && b !== null;
    const [countA, countB] = [p.prompt_token_count_a, p.prompt_token_count_b];
    const counts = !countA && !countB ? "" : countA === countB ? plural(countA, "token") : `${countA} tokens in A, ${countB} in B`;
    const { tag } = p;
    const messages = p.original_prompt?.messages || [];
    const asked = messages.length > 1 ? messages.map((m) => `${m.role}: ${m.content}`).join("\n\n") : p.prompt_text;
    return h("details", { class: "fold", open: this.isPromptOpen, ontoggle: (ev) => { this.isPromptOpen = ev.target.open; } },
      h("summary", null, icon("chevron", "twist"), "Prompt", h("span", { class: "muted", title: format }, [p.prompt_id, tag, p.category, format && "different chat templates"].filter(Boolean).join(" · "))),
      counts && h("p", { class: "hint" }, counts),
      h("pre", { class: "text-block prompt-text" }, asked),
      format && h("p", { class: "hint" }, [format, this.formatNote].filter(Boolean).join(" ")),
      isDifferent && [
        h("p", { class: "hint" }, "What each model read, with its chat tags. ", h("del", null, "Only A"), " ", h("ins", null, "Only B")),
        h("pre", { class: "text-block prompt-text" }, FL.diffText(a, b).map(([op, text]) => (op === "=" ? text : h(op === "-" ? "del" : "ins", null, text)))),
      ]);
  }

  // ---- answers

  /**
   * What the answers highlight: "tokens" (how far the odds are apart), "words" (the changed words) or "off". It starts with
   * the tokens when there are scores, and with the words when the answers are close. Marks on two answers that share few
   * words would cover almost all the text.
   */
  marksOf(p) {
    const { marks } = this.state;
    if (marks === "words" || marks === "off" || (marks === "tokens" && this.tokens.length)) return marks;
    return this.tokens.length ? "tokens" : FL.explain.overlap(p) >= RunView.MARK_OVERLAP ? "words" : "off";
  }

  /** How one answer ended, in a few words for its header. The full sentence is the tooltip. Null if nobody knows. */
  endOf(p, key) {
    const { kind, text } = FL.explain.ending(p, key);
    const count = p.lockstep_source !== "none" && p[`token_count_${key}`]; // results files only have estimated counts
    // The first part goes away in a narrow header, to leave room for the name.
    const short = { loop: ["repetition ", "loop"], cut: ["hit ", count ? `max_tokens (${count})` : "max_tokens"], stopped: ["stopped on ", count ? `EOS (${FL.plural(count, "token")})` : "EOS"] }[kind];
    return short && { kind, short, title: text.charAt(0).toUpperCase() + text.slice(1) };
  }

  endTag({ kind, title }, ...text) { return FL.h("span", { class: `answer-end ${kind === "loop" ? "is-bad" : ""}`, title }, text); }

  /** The words for both answers when they ended the same way, or null. */
  sharedEnd(a, b) {
    if (!a || !b || a.short.join("") !== b.short.join("")) return null;
    return `Both ${a.short.join("")}`;
  }

  /** Both models wrote the same text and ended the same way, so it shows once. */
  isOneAnswer(p) {
    const [a, b] = [this.endOf(p, "a"), this.endOf(p, "b")];
    return String(p.text_a ?? "") === String(p.text_b ?? "") && Boolean(this.sharedEnd(a, b) || (!a && !b));
  }

  answers(p) {
    const { h, explain } = FL;
    const [a, b] = [String(p.text_a ?? ""), String(p.text_b ?? "")];
    const marks = this.marksOf(p);
    const runs = marks === "words" && a !== b ? FL.diffText(a, b) : null;
    const names = explain.names(this.run);
    const ends = { a: this.endOf(p, "a"), b: this.endOf(p, "b") };
    const isOne = this.isOneAnswer(p);
    // The answer of the other model has its own scores, for its own text.
    const others = marks === "tokens" && !isOne && FL.explain.tokensOf(p, this.side === "a" ? "b" : "a");
    const body = (key, text) => (marks === "tokens" && key === this.side ? this.tokenStream(p) : others?.length ? this.otherStream(key, others, text)
      : h("div", { class: "answer-body" }, text ? this.answerText(key, text, p[`segments_${key}`], runs) : h("span", { class: "muted" }, "Empty answer")));
    const end = (key) => ends[key] && this.endTag(ends[key], h("span", null, ends[key].short[0]), ends[key].short[1]);
    const card = (key, text) => h("article", { class: "answer", "aria-label": `Answer of ${this.sideWord.toLowerCase()} ${key.toUpperCase()}` },
      h("div", { class: "answer-head" }, FL.charts.side(key), h("b", { class: "truncate", title: this.run[`model_${key}`].raw }, names[key]), end(key)), body(key, text));
    const both = () => h("article", { class: "answer", "aria-label": "Answer of both models" },
      h("div", { class: "answer-head" }, FL.charts.side("a"), FL.charts.side("b"), h("b", null, "Both models wrote this"), end("b")), body(this.side, b));
    const chart = FL.prefs.shows("chart") && marks === "tokens" && this.tokens.length > 1;
    return [this.marksBar(p, marks, a !== b), chart && this.klChart(), h("div", { class: `answers ${isOne ? "is-one" : ""}` }, isOne ? both() : [card("a", a), card("b", b)])];
  }

  /** One line over the answers: the steps through the disagreements, how often the models agree, and what to highlight. */
  marksBar(p, marks, isDifferent) {
    const { h, icon, explain, insights, kl } = FL;
    const options = [this.tokens.length && ["tokens", "KL", "KL(A‖B) at each token"], isDifferent && ["words", "Words", "The words that changed"], ["off", "Off"]].filter(Boolean);
    if (options.length < 2) return null;
    const choose = (next) => { this.state.marks = next; this.renderDetail(); this.els.detail.querySelector(".marks-bar [aria-checked='true']")?.focus({ preventScroll: true }); };
    const isTokens = marks === "tokens";
    const hasSteps = isTokens && this.tokens.some((t) => this.isDisagreement(t));
    this.stepButtons = [[-1, "Previous", "p", icon("chevron", "is-left")], [1, "Next", "n", icon("chevron")]].map(([dir, word, key, mark]) => h("button", {
      type: "button", class: "btn btn-icon", title: `${word} top-1 flip (${key})`, "aria-label": `${word} top-1 flip`, onclick: () => this.stepDisagreement(dir),
    }, mark));
    const reasoning = isTokens && insights.reasoningHeadline(p);
    const mean = insights.promptKl(p, this.state);
    return [
      h("div", { class: "marks-bar" },
        hasSteps && h("div", { class: "stepper" }, this.stepButtons[0], this.stepButtons[1], this.stepLabel = h("span", { "aria-live": "polite", title: "Tokens where the most likely token is another one in B" })),
        isTokens && h("span", { class: "muted" }, explain.agreement(p).text, mean !== null && `, KL ${kl(mean)}`), isTokens && FL.helpButton("lockstep"),
        h("div", { class: "spacer" }),
        reasoning && h("label", { class: "switch" }, h("input", { type: "checkbox", role: "switch", checked: this.state.skipThink, onchange: (ev) => { this.state.skipThink = ev.target.checked; this.renderDetail(); this.els.detail.querySelector(".marks-bar .switch input")?.focus({ preventScroll: true }); } }), "Exclude <think>"),
        h("span", { class: "muted" }, "Highlight"), FL.segmented("Highlight", options, marks, choose)),
      reasoning && FL.charts.headline(reasoning)];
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
        nodes.push(this.thinkButton(id, [FL.plural(segment.text.length, "character")], charts.sparkline(segment.kl_sparkline)), this.isBlockOpen(id) ? h("div", { class: "think-text" }, body) : "\n");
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
    const isOpen = this.isBlockOpen(id);
    return h("button", {
      type: "button", class: "think", "aria-expanded": String(isOpen),
      onclick: (ev) => { ev.stopPropagation(); this.turnBlock(id); this.renderDetail(); },
    }, icon("chevron", "twist"), "<think>", facts.filter(Boolean).map((text) => h("span", { class: "tag" }, text)), spark);
  }

  // ---- checks and measures

  /** One table: what passed or failed, then the value of each measure, for A and B. Null when there is none. */
  scores(p) {
    const { h, icon, explain, charts } = FL;
    const checks = explain.checkRows(p);
    const measures = FL.measures.rows(this, p);
    if (!checks.length && !measures.length) return null;
    const cell = (passed, length) => h("td", null, passed === null ? h("span", { class: "muted" }, "not run")
      : h("span", { class: `check ${passed ? "is-good" : "is-bad"}` }, icon(passed ? "check" : "close"), passed ? "Pass" : "Fail", length && h("span", { class: "muted" }, length)));
    const head = (key) => h("th", { scope: "col" }, charts.side(key), h("span", { class: "sr" }, `${this.sideWord} ${key.toUpperCase()}`));
    const title = checks.length && measures.length ? "Checks and metrics" : checks.length ? "Checks" : "Metrics";
    return h("table", { class: "scores" },
      h("thead", null, h("tr", null, h("th", { scope: "col" }, title), head("a"), head("b"))),
      h("tbody", null,
        checks.map((row) => h("tr", { title: [row.name, row.detail].filter(Boolean).join(": ") }, h("th", { scope: "row" }, row.asks), cell(row.a, row.length_a), cell(row.b, row.length_b))),
        measures));
  }

  /** The token scores of this prompt in numbers. Null without scores. */
  stats(p) {
    const { h, kl, num, signed, isNum } = FL;
    const scored = p.scored_tokens || p.lockstep_tokens?.length || 0;
    if (!scored) return null;
    const isOld = !(p.mean_kl_ba > 0) && p.mean_kl_ab > 0; // a run of an older version has zeros for KL(B‖A) and the entropy
    const rows = [
      ["KL(A‖B)", "Mean per token, in nats", kl(p.mean_kl_ab ?? FL.explain.promptKl(p))], ["KL(B‖A)", "Mean per token, in nats", !isOld && isNum(p.mean_kl_ba) && kl(p.mean_kl_ba)],
      ["Max KL(A‖B)", "The token with the largest KL, in nats", isNum(p.max_kl) && kl(p.max_kl)], ["JS divergence", "Mean per token, in nats", !isOld && isNum(p.mean_js) && kl(p.mean_js)],
      ["Entropy change", "Mean per token, B minus A, in nats", !isOld && isNum(p.mean_delta_h) && signed(p.mean_delta_h)],
      ["Top-1 flips", "Tokens where the most likely token is another one in B", isNum(p.top1_flips) && `${p.top1_flips} of ${scored}`],
      ["Confident flips", "Flips where the top-1 margin of A is not small", isNum(p.confident_flips) && `${p.confident_flips} of ${scored}`],
      ["Word overlap", "Share of the words that both answers have", isNum(p.word_overlap) && `${Math.round(100 * p.word_overlap)}%`],
      (p.think_tokens_a || p.think_tokens_b) > 0 && ["<think> tokens", "In A and in B", `${num(p.think_tokens_a, 0)} → ${num(p.think_tokens_b, 0)}`],
    ].filter((row) => row && row[2]);
    return h("table", { class: "scores stats" }, h("thead", null, h("tr", null, h("th", { scope: "col", colspan: 2 }, "Divergence"))),
      h("tbody", null, rows.map(([name, title, value]) => h("tr", { title }, h("th", { scope: "row" }, name), h("td", { class: "n" }, value)))));
  }

  // ---- tokens

  /** KL at each token as bars. A click opens the details of the token. */
  klChart() {
    return FL.charts.klBars(this.tokens, {
      levelOf: (t) => (this.state.skipThink && t.segment === "think" ? "" : this.levelOf(t).tintClass), selected: this.state.pos, label: `KL(A‖B) at each token of ${this.side.toUpperCase()}`,
      onHover: (t, rect) => RunView.showCard(this.tokenCard(t), rect), onLeave: FL.hideTip, onPick: (t) => { FL.hideTip(); this.openToken(this.refOf(t)); },
    });
  }

  /** The answer as its tokens. The color is the difference, a click opens the X-ray, and a line under a token is a disagreement. */
  tokenStream(p) {
    this.stream = FL.h("div", {
      class: `answer-body stream is-from-${this.side}`, tabindex: 0, role: "group",
      "aria-label": `Tokens that model ${this.side.toUpperCase()} wrote. Use the left and right arrow keys to move, and Enter to open the token details.`,
    }, this.streamNodes(p));
    this.wireStream(this.stream);
    return this.stream;
  }

  /** The answer of the other model with the colors of its tokens, and the probabilities under the pointer. */
  otherStream(side, tokens, text) {
    const at = new Map(tokens.map((t) => [t.pos, t]));
    const scored = tokens.map((t) => t.token_text).join("");
    const stream = FL.h("div", { class: `answer-body stream is-other is-from-${side}` }, tokens.map((t) => this.tokenNode(t, false)), text.length > scored.length && text.startsWith(scored) && text.slice(scored.length));
    stream.addEventListener("pointerover", (ev) => {
      const el = ev.target.closest?.(".tok");
      if (el) RunView.showCard(this.tokenCard(at.get(Number(el.dataset.pos)), side), el.getClientRects()[0]); else FL.hideTip();
    });
    stream.addEventListener("pointerleave", FL.hideTip);
    return stream;
  }

  /** Show the tokens, for a shortcut or a link that goes to one. */
  showTokens() {
    if (this.stream || !this.tokens.length) return;
    this.state.marks = "tokens";
    this.renderDetail();
  }

  streamNodes(p) {
    const { h, charts, insights, kl, plural } = FL;
    const nodes = [];
    for (const group of insights.segments(p)) {
      if (group.kind !== "think") { nodes.push(group.tokens.map((t) => this.tokenNode(t))); continue; }
      const id = `stream:${group.tokens[0].pos}`;
      nodes.push(this.thinkButton(id, [plural(group.tokens.length, "token"), group.meanKl !== null && `KL ${kl(group.meanKl)}`], charts.sparkline(group.tokens.map(insights.tokenKl))));
      if (this.isBlockOpen(id)) nodes.push(h("span", { class: "think-text" }, group.tokens.map((t) => this.tokenNode(t))));
      nodes.push("\n");
    }
    // Scores can stop before the end of a long answer. Never drop text.
    const text = String(p[`text_${this.side}`] ?? "");
    const scored = this.tokens.map((t) => t.token_text).join("");
    if (text.length > scored.length && text.startsWith(scored)) nodes.push(h("span", { class: "muted", title: "This part was not scored" }, text.slice(scored.length)));
    return nodes;
  }

  tokenNode(t, isOwn = true) {
    const { h } = FL;
    const tint = this.state.skipThink && t.segment === "think" ? "" : this.levelOf(t).tintClass;
    const isFlip = this.isDisagreement(t);
    // A line break shows a sign only where there is something to see on it. An empty token always needs one.
    const shown = t.token_text ? (tint || isFlip ? t.token_text.replace(/\n/g, "↵\n") : t.token_text) : "∅";
    const cut = shown.includes("\n") ? shown.indexOf("\n") : shown.length;
    const el = h("span", { class: ["tok", tint, isFlip && "is-flip", isOwn && t.pos === this.state.pos && "is-cursor"].filter(Boolean).join(" "), "data-pos": t.pos }, shown.slice(0, cut));
    if (isOwn) this.tokenEls.set(t.pos, el);
    const writer = isOwn ? this.side : this.side === "a" ? "b" : "a";
    const other = writer === "a" ? "b" : "a";
    const note = isFlip && FL.prefs.shows("flips") && h("span", { class: `tok-other is-${other}`, title: `Top-1 of ${other.toUpperCase()}` }, FL.tokenText(t[`top1_text_${other}`]));
    // The line break and what follows it stay outside the box, so its fill and ring sit on one line.
    return cut < shown.length ? [el, note, shown.slice(cut)] : note ? [el, note] : el;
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
      if (!t) { hoveredPos = null; FL.hideTip(); return; }
      if (pos === hoveredPos) return;
      hoveredPos = pos;
      RunView.showCard(this.tokenCard(t), el.getClientRects()[0] || el.getBoundingClientRect());
    });
    stream.addEventListener("pointerleave", () => { hoveredPos = null; FL.hideTip(); });
    stream.addEventListener("click", (ev) => {
      const [t] = tokenAt(ev);
      if (!t || String(getSelection())) return; // the user selected text to copy it
      hoveredPos = null;
      FL.hideTip();
      this.openToken(this.refOf(t));
    });
  }

  /** Hover card: what each model expected at one token. */
  tokenCard(t, side = this.side) {
    const { h, icon, charts, insights } = FL;
    const isOwn = side === this.side;
    const isSaved = isOwn && Boolean(this.internalsOf(this.refOf(t)));
    const view = insights.choices(t, null, this.run, { limit: 4, side });
    const level = this.levelOf(t);
    return h("div", { class: "token-card" }, charts.headline(view.headline), charts.choicesTable(view, { isCompact: true }),
      h("div", { class: "token-card-foot" }, isOwn && h("span", { class: "xray-pill" }, icon("layers"), "Token details"), isSaved && "Internals are saved", h("span", { class: "spacer" }), level.klText));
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
        choice("What to expect", "tag", p.tag, [["guard", "guard: must still pass"], ["target", "target: is meant to improve"], ["neutral", "neutral"]]),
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
    this.showTokens();
    this.tokenEls.get(this.state.pos)?.classList.remove("is-cursor");
    this.state.pos = pos;
    const t = this.token;
    if (!t) return;
    if (!this.tokenEls.has(pos)) { // inside a closed reasoning block
      const group = FL.insights.segments(this.prompt).find((g) => g.tokens.includes(t));
      this.turnBlock(`stream:${group.tokens[0].pos}`);
      this.renderDetail();
    }
    const el = this.tokenEls.get(pos);
    el.classList.add("is-cursor");
    this.els.detail.querySelector(".chart.is-kl")?.select(pos);
    this.showStep();
    if (reveal) {
      if (this.stream.scrollHeight > this.stream.clientHeight) this.reveal(el, this.stream);
      this.reveal(el, this.els.detail);
    }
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

  /** The label between the arrows, and the arrows themselves, off where there is no next or previous disagreement. */
  showStep() {
    if (!this.stepLabel) return;
    const list = this.disagreementsOf(this.prompt);
    const at = list.findIndex((t) => t.pos === this.state.pos);
    this.stepLabel.textContent = at < 0 ? FL.plural(list.length, "top-1 flip") : `Top-1 flip ${at + 1} of ${list.length}`;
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
      if (list[i].isRow) {
        if (list[i].top1_flips > 0) return { promptId: list[i].prompt_id, isRow: true };
        continue;
      }
      const found = next(list[i], dir > 0 ? -1 : Infinity);
      if (found) return { promptId: list[i].prompt_id, pos: found.pos };
    }
    return null;
  }

  stepToken(dir) {
    this.showTokens();
    const shown = this.tokens.filter((t) => this.tokenEls.has(t.pos));
    const at = shown.findIndex((t) => t.pos === this.state.pos);
    const next = shown[at < 0 ? 0 : Math.min(shown.length - 1, Math.max(0, at + dir))];
    if (next) this.setToken(next.pos, { reveal: true, card: !this.isXrayOpen });
  }

  /** Go to the next or previous disagreement, and on to other prompts past the ends. */
  async stepDisagreement(dir) {
    const found = this.nextDisagreement(dir);
    if (found?.isRow) { // its tokens are not here yet
      const p = this.promptById(found.promptId);
      this.selectPrompt(p.prompt_id);
      if (await this.fill(p) && this.prompt === p) { this.redrawDetail(); this.stepDisagreement(dir); }
      return;
    }
    if (!found) { this.notify(dir > 0 ? "No more top-1 flips" : "No earlier top-1 flips"); return; }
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
  }

  /**
   * Open the X-ray for a token, such as "g2.b.t0". Its odds show at once. Its layers load only when the user has that part
   * open. The token stays where it is while the panel opens. Closing the panel puts it back, unless the user scrolled in
   * between.
   */
  openToken(ref) {
    const [, promptId, side, pos] = String(ref).match(/^(.+)\.([ab])\.t(\d+)$/) || [];
    const prompt = this.promptById(promptId);
    if (prompt?.isRow) { this.fill(prompt).then((isHere) => { if (isHere && (this.prompt === prompt || this.onOverview)) this.openToken(ref); }); return; }
    if (!prompt?.lockstep_tokens?.some((t) => t.pos === Number(pos)) || (prompt.lockstep_source === "a" ? "a" : "b") !== side) return;
    const wasOpen = this.isXrayOpen;
    if (!wasOpen) {
      this.xrayReturn = RunView.focusTarget(document.activeElement, this.els.detail, ".stream");
    }
    if (promptId !== this.state.promptId) this.selectPrompt(promptId);
    this.showTokens();
    const place = this.tokenEls.get(Number(pos));
    if (!wasOpen) this.xrayPlace = place && { el: place, top: place.getBoundingClientRect().top };
    this.setXrayOpen(true, place);
    this.setToken(Number(pos), { reveal: true });
    if (this.xrayPlace && !wasOpen) this.xrayPlace.scrollTop = this.els.detail.scrollTop;
    this.host.onSelect?.(promptId, ref);
    this.xray.loadIfOpen();
  }

  /** While the X-ray is open, it follows to the first token of the next prompt. It opens by itself only if the user keeps it open and it has a place of its own. */
  followXray() {
    if (!this.isXrayOpen) {
      if (!FL.prefs.shows("pinned") || !this.tokens.length || this.root.clientWidth < RunView.WIDE_FROM) return;
      this.setXrayOpen(true);
    }
    const entry = this.tokens.length ? this.firstToken() : null;
    if (entry) this.setToken(entry.token.pos);
    else this.setXrayOpen(false);
  }

  /** The token to show first: where the models first disagree, else the one with saved layers, else the most different. */
  firstToken(ranked = this.tokens.length ? FL.explain.rankedTokens(this.prompt, this.run) : []) {
    if (!ranked.length) return null;
    return FL.insights.firstDisagreement(this.prompt, this.run, this.state) || ranked.find((entry) => entry.isReady) || ranked[0];
  }

  /** Close the panel for the user. Returns false if it was closed. */
  closeXray() {
    if (!this.isXrayOpen) return false;
    this.xray.cancelRequest();
    this.xray.rebranch = null;
    const isLost = this.els.xray.contains(document.activeElement) || document.activeElement === document.body;
    const place = this.xrayPlace;
    this.xrayPlace = null;
    if (place?.el.isConnected && place.scrollTop === this.els.detail.scrollTop) this.setXrayOpen(false, place.el, { anchorTop: place.top });
    else this.setXrayOpen(false);
    if (isLost) RunView.returnFocus(this.xrayReturn || RunView.focusTarget(null, this.els.detail, ".stream"));
    this.host.onSelect?.(this.state.promptId, null);
    FL.prefs.show("pinned", false); // closing it is a clear answer
    return true;
  }

  toggleXray() {
    if (this.closeXray()) return;
    const t = this.token || this.firstToken()?.token;
    if (t) this.openToken(this.refOf(t));
    else this.notify("This prompt has no token scores");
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
    if (this.tokens.length) add(this.isXrayOpen ? "Close token details" : "Open token details", () => this.toggleXray(), "", "i");
    if (this.isLiveHost && !this.isRunning && this.host.onRerunRegressions && prompts.some((p) => p.check_delta === "pass->fail")) add("Re-run regressions", () => this.host.onRerunRegressions(runId));
    if (this.isLiveHost && !this.isRunning && this.host.onEditRun && this.run.mode === "gpu_diff") add("Run again", () => this.host.onEditRun(runId));
    add("Overview", () => this.showOverview());
    // `search` has the whole prompt, because the shown text is cut.
    for (const p of prompts) {
      const messages = (p.original_prompt?.messages || []).map((m) => m.content);
      list.push({ group: "Prompts", text: explain.promptTitle(p), search: [p.prompt_id, p.prompt_text, ...messages].join("\n"), run: () => this.selectPrompt(p.prompt_id), note: `${p.prompt_id}, ${explain.promptStatus(p).label}`, key: "" });
    }
    return list;
  }

  /** The model pair that the server has in memory, as far as this page knows. See `isWarm`. */
  static warmPair = null;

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

  /**
   * The hover card of a token, under `rect` when it fits there, so it does not cover the
   * text before it. Above it when there is no room below.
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

  /** A list with more prompts than this has a filter. */
  static SEARCH_FROM = 7;

  /** How many prompts the table of the largest changes has. */
  static TOP_CHANGES = 8;

  /** From this width, the run view has a place for the list, the prompt and the token details. run.css has the same width. */
  static WIDE_FROM = 1060;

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
    no_loop: { label: "Stops on EOS" },
  };

  /** Below this share of common words, the changed words are not marked at first. */
  static MARK_OVERLAP = 0.25;

  static KEYS = [
    ["j / k", "Next or previous prompt"], ["/", "Filter the prompts"], ["n / p", "Next or previous top-1 flip"], ["← / →", "Move by one token, or by one layer in a chart"],
    ["i", "Open or close the token details"], ["Enter", "Open the details of the selected token"], ["e", "Rebranch (in the token details)"],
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
      // The last thing that opened closes first: the editor of a score, the Try token form, a form, then the X-ray.
      Escape: (this.editingScore || this.xray.rebranch || this.state.form || this.isXrayOpen) && (() => {
        if (this.editingScore) { FL.measures.editScore(this, null); return; }
        if (this.xray.closeRebranch()) return;
        if (this.state.form) this.toggleForm(this.state.form);
        else this.closeXray();
      }),
      j: () => this.stepPrompt(1), k: () => this.stepPrompt(-1),
      n: () => this.stepDisagreement(1), p: () => this.stepDisagreement(-1),
      ArrowLeft: this.tokens.length && (() => this.stepToken(-1)), ArrowRight: this.tokens.length && (() => this.stepToken(1)),
      Enter: !isControl && this.token && (() => this.openToken(this.refOf(this.token))),
      i: () => this.toggleXray(),
      "/": !this.searchInput?.hidden && (() => { this.searchInput.focus(); this.searchInput.select(); }),
      e: this.isXrayOpen && this.canCompute && (() => this.xray.startRebranch()),
      x: this.isLiveHost && this.prompt && (() => this.toggleForm("pin")), a: this.isLiveHost && this.prompt && (() => this.toggleForm("annotate")),
    }[ev.key];
    if (!act || (isForm && ev.key !== "Escape")) return;
    ev.preventDefault();
    FL.hideTip();
    act();
  }
};
