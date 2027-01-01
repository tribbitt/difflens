"use strict";

/*
 * X-ray panel: the odds of one token, then its layers, then re-branch and technical detail.
 *
 * `view` is the RunView. It owns the selected token, the requests, and whether the panel is open. insights.js writes
 * each headline from the same object that its chart draws. The odds card needs only the token, so it shows before
 * the layers load, and also for tokens that have no saved layers.
 */
FL.XrayPanel = class XrayPanel {
  constructor(el, view) {
    this.el = el;
    this.view = view;
    this.openParts = new Set(); // the <details> that the user opened, kept when the token changes
    this.layerAt = null; // { ref, index }: the layer under the pointer, kept when the panel draws again
    this.rebranch = null; // { ref, forcedId, isCustom, max, status, result, error }
    this.request = null; // AbortController of the layers request in flight
    this.loadError = null;
    this.snippet = null;
  }

  /** Follow the selected token. Shows saved layers, and does not start a computation. */
  follow() {
    this.cancelRequest();
    this.render();
  }

  cancelRequest() {
    this.request?.abort();
    this.request = null;
    this.loadError = null;
  }

  /** Close the re-branch form. Returns false if none was open. */
  closeRebranch() {
    if (!this.rebranch) return false;
    this.rebranch = null;
    this.render();
    FL.RunView.returnFocus(this.rebranchReturn);
    return true;
  }

  /** Compute the layers of the selected token. Loads both models if they are not in memory. */
  async load() {
    const { view } = this;
    if (!view.canCompute || !view.token) return;
    this.cancelRequest();
    const request = this.request = new AbortController();
    const ref = view.refOf(view.token);
    this.render();
    try {
      view.addInternals(ref, await view.callToken(ref, "internals", { signal: request.signal }));
      view.isWarm = true;
    } catch (err) {
      if (request !== this.request) return;
      this.loadError = err.message;
    }
    if (request !== this.request) return;
    this.request = null;
    this.render();
  }

  // ---------------------------------------------------------------- panel

  render() {
    const { h, icon, tokenChip } = FL;
    const { view } = this;
    const t = view.token;
    if (!t) return;
    const ref = view.refOf(t);
    const data = view.internalsOf(ref);
    if (this.rebranch && this.rebranch.ref !== ref) this.rebranch = null;
    const isSameToken = this.shownRef === ref;
    const scroll = isSameToken ? this.el.querySelector(".xray-body")?.scrollTop || 0 : 0;
    this.shownRef = ref;
    const odds = FL.insights.choices(t, data, view.run, { limit: 5, side: view.side });

    FL.fill(this.el,
      h("div", { class: "xray-head" },
        // Shows only when the panel takes the whole pane. It names the prompt under it, which j and k change.
        h("button", { type: "button", class: "btn btn-quiet xray-back", title: "Back to the prompt (Esc)", "aria-label": "Back to the prompt", onclick: () => view.closeXray() },
          icon("chevron", "is-left"), h("span", null, FL.explain.promptTitle(view.prompt, 60))),
        h("h2", null, "Token details"), FL.helpButton("xray"), tokenChip(t.token_text),
        h("span", { class: "tag" }, `token ${t.pos + 1} of ${view.tokens.length}`),
        h("div", { class: "spacer" }),
        h("button", { type: "button", class: "btn btn-icon xray-close", "aria-label": "Close token details", title: "Close (Esc)", onclick: () => view.closeXray() }, icon("close"))),
      h("div", { class: "xray-body" }, this.snippetBlock(ref), this.oddsSection(odds), this.rebranchSection(ref, odds),
        this.tokenFacts(t, ref, data), this.internalsSection(ref, data)),
      view.isLiveHost && h("div", { class: "xray-foot" },
        h("div", { class: "spacer" }),
        h("button", { type: "button", class: "btn btn-quiet", title: "Copy Python code that repeats this measurement", onclick: () => this.copySnippet(ref) }, icon("copy"), "Copy Python")));
    if (scroll) this.el.querySelector(".xray-body").scrollTop = scroll; // a new panel starts at the top, and a write would lay out the page
    // Only a change of token in an open panel fades. A panel that opens has its own fade.
    if (!isSameToken && !this.skipFade) FL.RunView.fadeIn(this.el.querySelector(".xray-body"), view);
    this.skipFade = false;
  }

  section(title, { technical, help, control }, ...body) {
    const { h } = FL;
    return h("section", { class: "xray-section" },
      h("div", { class: "section-head" }, h("h3", { title: technical }, title), help && FL.helpButton(help), h("div", { class: "spacer" }), control), body);
  }

  /** A closed part of the panel. It stays open for the next token once the user opens it. `build` makes its content when it opens. */
  fold(key, cls, summary, build) {
    const { h, icon } = FL;
    const isOpen = this.openParts.has(key);
    const part = h("details", { class: cls, open: isOpen }, h("summary", null, icon("chevron", "twist"), summary), isOpen && build());
    part.addEventListener("toggle", () => {
      if (part.open === this.openParts.has(key)) return;
      if (!part.open) { this.openParts.delete(key); return; }
      this.openParts.add(key);
      if (part.childElementCount === 1) part.append(...[build()].flat(Infinity).filter(Boolean));
    });
    return part;
  }

  /**
   * The layers of both models at this token, closed at first. Opening it loads them, because that can take a minute and
   * needs both models in memory. What it shows is where a difference can be seen, which is often later than its cause.
   */
  internalsSection(ref, data) {
    const { h } = FL;
    const part = this.fold("internals", "xray-section fold-section", h("h3", null, "Internals"), () => [
      h("p", { class: "hint" }, FL.insights.CAVEAT), data ? this.layerSections(data) : this.missingLayers(ref)]);
    part.querySelector("summary").addEventListener("click", (ev) => {
      if (part.open || data || this.request || !this.view.canCompute) return;
      ev.preventDefault(); // `load` draws the panel again, with this part open
      this.openParts.add("internals");
      this.load();
      this.el.querySelector(".internals > summary")?.focus({ preventScroll: true });
    });
    part.classList.add("internals");
    return part;
  }

  /** Load the layers of the selected token if the user has that part open and they are not there yet. */
  loadIfOpen() {
    const { view } = this;
    if (this.openParts.has("internals") && !this.request && view.token && !view.internalsOf(view.refOf(view.token))) this.load();
  }

  oddsSection(odds) {
    const { h, charts, icon } = FL;
    const { view } = this;
    const isRunning = this.rebranch?.status === "running";
    const action = view.canCompute && ((row) => h("button", {
      type: "button", class: "btn btn-icon", title: "Rebranch: force this token, and let both models go on from it", "aria-label": `Rebranch from ${FL.explain.tokenName(row.text)}`,
      disabled: isRunning, "data-try": row.id, onclick: (ev) => this.tryToken(row.id, ev.currentTarget),
    }, icon("branch")));
    const other = view.canCompute && h("button", {
      type: "button", class: "btn btn-icon", title: "Rebranch from another token, by its ID (E)", "aria-label": "Other token",
      disabled: isRunning, "data-try": "other", onclick: (ev) => this.startRebranch(null, { isCustom: true, opener: ev.currentTarget }),
    }, icon("branch"));
    return this.section("Top-k", {},
      view.formatNote && h("p", { class: "hint format-hint" }, FL.explain.lockstepFormatNote(view.prompt, view.run, { isShort: true })),
      charts.headline(odds.headline), charts.choicesTable(odds, { action, restAction: other }));
  }

  /** Only when the models still have to load: once they are in memory, a request takes seconds. */
  slowHint() {
    return !this.view.isWarm && FL.h("p", { class: "hint" }, "The first time can take a minute.");
  }

  missingLayers(ref) {
    const { h, icon } = FL;
    const { canCompute } = this.view;
    if (this.request) {
      return h("div", { class: "xray-state", role: "status" }, h("div", { class: "meter is-waiting" }, h("i")),
        h("p", null, "Loading layers"), this.slowHint());
    }
    const error = this.loadError || this.view.prompt.internals_errors?.[ref];
    return h("div", { class: "xray-state" },
      error && h("p", { class: "notice is-bad" }, icon("alert"), error),
      !canCompute ? h("p", null, "Layers were not saved for this token.") : [
        h("button", { type: "button", class: "btn btn-primary", onclick: () => this.load() }, icon("layers"), error ? "Try again" : "Load layers"),
        this.slowHint(),
      ],
      this.savedTokens(ref));
  }

  /** The other tokens of this prompt that open at once. */
  savedTokens(ref) {
    const { h, icon } = FL;
    const saved = FL.explain.rankedTokens(this.view.prompt, this.view.run).filter((entry) => entry.isReady && entry.ref !== ref).slice(0, 4);
    return saved.length > 0 && h("div", { class: "saved-tokens" }, h("span", { class: "hint" }, "Saved layers"),
      saved.map(({ token, ref: other }) => h("button", { type: "button", class: "btn", onclick: () => this.view.openToken(other) }, icon("layers"), FL.tokenChip(token.token_text), String(token.pos + 1))));
  }

  // ---------------------------------------------------------------- layers

  layerSections(d) {
    const { charts, insights } = FL;
    const { run } = this.view;
    const lens = insights.leans(d, run);
    const last = this.layerAt?.ref === d.token_ref ? this.layerAt.index : null;
    const scope = this.scope = charts.layerScope(last ?? (lens.split >= 0 ? lens.split : lens.widest));
    scope.subscribe((index) => { this.layerAt = { ref: d.token_ref, index }; });
    const push = insights.pushes(d, run);
    if (lens.kind === "not_aligned") return this.unalignedSection(d, lens, push, scope);
    return [
      this.lensSection(lens, scope),
      this.pushSection(d, push, scope),
      this.fold("numbers", "fold", "More charts and the table", () => this.layerDetail(d, scope)),
    ];
  }

  /** The models have different depths or sizes, so say it once and not in each of the three sections. */
  unalignedSection(d, lens, push, scope) {
    const { h, icon, charts } = FL;
    return this.section("Logit lens", { help: "layers" },
      h("p", { class: "notice is-info" }, icon("info"), h("span", null, charts.parts(lens.headline))),
      this.fold("unaligned", "fold", "Show anyway", () => [
        h("p", { class: "hint" }, `Shows layers 0 to ${lens.points[lens.points.length - 1].layer} of both models.`),
        this.lensChart(lens, scope), push.layers.length > 0 && this.pushChart(d, push, scope), this.layerDetail(d, scope)]));
  }

  readout(scope, points, cells) {
    const { h } = FL;
    const out = h("div", { class: "readout", "aria-live": "polite" });
    scope.subscribe((i) => {
      const p = points[Math.min(i, points.length - 1)];
      FL.fill(out, h("b", { class: "readout-layer" }, `L${p.layer}`), cells(p));
    });
    return out;
  }

  /**
   * The chart of a view, or the reason why there is none. A chart of layers that do not line up can mislead, so it
   * stays closed until the user asks for it.
   */
  chartOrReason(key, view, count, draw) {
    const { h, icon } = FL;
    if (view.comparable) return draw();
    const reason = view.reason && this.fold(`${key}-reason`, "fold", "Why", () => h("p", { class: "hint mono" }, view.reason));
    const anyway = !view.reason && count > 0 && this.fold(`${key}-chart`, "fold", "Show anyway", draw);
    return [h("p", { class: "notice is-info" }, icon("info"), h("span", null, FL.charts.parts(view.headline))), reason, anyway];
  }

  /** Each model's share between the two compared tokens, by layer. */
  lensChart(view, scope) {
    const { h, charts, tokenChip } = FL;
    const { percent } = FL.explain;
    const leaning = (key, value) => h("span", { class: "readout-side" }, charts.side(key), tokenChip(value >= 0.5 ? view.tokenB : view.tokenA), h("b", null, percent(Math.max(value, 1 - value))));
    return [
      charts.leanChart(view, { scope }),
      this.readout(scope, view.points, (p) => [leaning("a", p.leanA), leaning("b", p.leanB)]),
      h("p", { class: "hint" }, "A share between these two tokens only, not their probabilities among all tokens. Early layers are a rough guide."),
    ];
  }

  /** Without a split, the sentence says what there is to know, so the chart waits behind it. */
  lensSection(view, scope) {
    const { charts } = FL;
    const chart = () => this.lensChart(view, scope);
    return this.section("Logit lens", { help: "layers" },
      view.comparable && charts.headline(view.headline),
      view.comparable && view.kind !== "split" ? this.fold("lens-chart", "fold", "Show by layer", chart) : this.chartOrReason("lens", view, view.points.length, chart));
  }

  /** Delta logit lens: the gap between the two lines of the layer chart, in logits. In Details. */
  gapChart(view, scope) {
    const { h, charts, signed } = FL;
    return [
      h("h4", null, "Delta logit lens"),
      charts.deltaChart(view, { scope }),
      this.readout(scope, view.points, (p) => [h("span", null, "Gap ", h("b", null, `${signed(p.delta)} logits`))]),
      h("p", { class: "hint" }, "B's logit gap between the two tokens minus A's. A gap of 1 makes a token about 2.7 times as likely."),
    ];
  }

  pushChart(d, view, scope) {
    const { h, charts, signed } = FL;
    const legend = [...view.kinds.map((kind) => [kind.key, kind.label]), view.hasMlp && ["mlp", "MLP"]].filter(Boolean);
    return [
      charts.pushChart(view, { scope, tokenA: d.token_a_text, tokenB: d.token_b_text }),
      h("div", { class: "legend" }, legend.map(([key, text]) => h("span", { class: "legend-item" }, h("i", { class: `swatch is-${key}` }), text))),
      this.readout(scope, view.layers, (l) => [
        h("span", null, `${l.kind.label} `, h("b", null, signed(l.mixer))), view.hasMlp && h("span", null, "MLP ", h("b", null, signed(l.mlp))),
        view.hasMlp && h("span", null, "Total ", h("b", null, signed(l.total)))]),
      // Its numbers and those of the logit lens differ for one layer, and an expert will ask why.
      h("p", { class: "hint" }, "Each part's own push, on the scale of the last layer, so the parts add up to about the final gap. The logit lens uses each layer's own scale, so its numbers differ."),
    ];
  }

  pushSection(d, view, scope) {
    const { charts } = FL;
    return this.section("Block DLA", { technical: "Direct logit attribution, B minus A, in logits", help: "blocks" },
      view.comparable && charts.headline(view.headline), this.chartOrReason("push", view, view.layers.length, () => this.pushChart(d, view, scope)));
  }

  /** Distance between the hidden states by layer. In Details. */
  driftChart(view, scope) {
    const { h, charts, num, pct } = FL;
    return [
      h("h4", null, "Residual drift"), charts.headline(view.headline),
      view.comparable && [
        charts.driftChart(view, { scope }),
        this.readout(scope, view.points, (p) => [
          h("span", null, "Distance ", h("b", null, p.distance === null ? "–" : pct(p.distance))),
          h("span", null, "L2 ", h("b", null, num(p.source.l2_delta))), h("span", null, "Cosine ", h("b", null, num(p.cosine, 4)))]),
        h("p", { class: "hint" }, "Distance is the L2 distance between the hidden states as a share of the size of A's. Cosine is 1 when both point the same way."),
      ],
    ];
  }

  // ---------------------------------------------------------------- numbers

  /** What is known about the token itself. */
  tokenFacts(t, ref, d) {
    const { h, kl, pct, insights } = FL;
    const { run } = this.view;
    const shape = d && insights.leans(d, run).shape;
    const pair = (a, b) => `A ${a ?? "unknown"}, B ${b ?? "unknown"}`;
    const rows = [
      ["Token", `${ref}, ID ${t.token_id}`],
      ["KL(A‖B)", `${kl(insights.tokenKl(t))} nats. Noise floor ${kl(run.noise_floor_kl)}.`],
      FL.isNum(t.kl_ba) && ["KL(B‖A)", `${kl(t.kl_ba)} nats`],
      FL.isNum(t.entropy_a) && ["Entropy", `A ${FL.num(t.entropy_a)}, B ${FL.num(t.entropy_b)} nats`],
      FL.isNum(t.logp_a) && ["log p of this token", `A ${FL.num(t.logp_a)}, B ${FL.num(t.logp_b)}`],
      ["Top-1 margin of A", pct(t.margin_a)],
      t.is_rank1_flip && ["Rank", `A's top-1 is rank ${t.rank_of_a_top1_in_b ?? "–"} in B. B's top-1 is rank ${t.rank_of_b_top1_in_a ?? "–"} in A.`],
      shape && ["Layers", pair(shape.layersA, shape.layersB)],
      shape && ["Hidden size", pair(shape.hiddenA, shape.hiddenB)],
    ].filter(Boolean);
    return this.fold("facts", "xray-section fold-section", h("h3", null, "Details"), () => h("dl", { class: "facts" }, rows.map(([name, value]) => [h("dt", null, name), h("dd", null, value)])));
  }

  /** The gap and the drift by layer, and the numbers of all charts. */
  layerDetail(d, scope) {
    const { h, pct, insights } = FL;
    const { run } = this.view;
    const lens = insights.leans(d, run);
    return h("div", { class: "detail-charts" },
      lens.comparable && h("div", { class: "detail-chart" }, this.gapChart(lens, scope)),
      h("div", { class: "detail-chart" }, this.driftChart(insights.drift(d, run), scope)),
      // Only when it matters. The engine compares the two parts of each layer with what that layer adds.
      d.dla_available !== false && d.dla_residual_rel_error >= 0.05 && h("p", { class: "hint" }, `In the worst layer, attention and MLP miss ${pct(d.dla_residual_rel_error)} of what the layer adds, so read its bars as rough.`),
      this.rawTable(d));
  }

  /** The numbers behind the three charts, one row per layer. */
  rawTable(d) {
    const { h, num, signed, insights } = FL;
    const { run } = this.view;
    const byLayer = new Map();
    const add = (points, key) => points.forEach((p) => byLayer.set(p.layer, { ...byLayer.get(p.layer), layer: p.layer, [key]: p }));
    const [lens, push, drift] = [insights.leans(d, run), insights.pushes(d, run), insights.drift(d, run)];
    add(lens.points, "lens");
    add(push.layers, "push");
    add(drift.points, "drift");
    if (!byLayer.size) return null;
    const head = ["Layer", "Δ logit", push.hasMlp ? push.kinds.map((k) => k.label).join(" / ") : "Block", push.hasMlp && "MLP", "L2", "Cosine"].filter(Boolean);
    const cells = ({ layer, lens: a, push: b, drift: c }) => [`L${layer}`, signed(a?.delta), signed(b?.mixer), push.hasMlp && signed(b?.mlp), drift.shape.hiddenDiffers ? "–" : num(c?.source.l2_delta), num(c?.cosine, 4)].filter(Boolean);
    const row = (tag, list) => h("tr", null, list.map((text, i) => h(tag, { class: i ? "n" : null }, text)));
    return h("div", { class: "raw-table", tabindex: 0, role: "group", "aria-label": "Numbers by layer" },
      h("table", null, h("thead", null, row("th", head)), h("tbody", null, [...byLayer.values()].sort((a, b) => a.layer - b.layer).map((p) => row("td", cells(p))))));
  }

  // ---------------------------------------------------------------- snippet

  async copySnippet(ref) {
    const { view } = this;
    try {
      const { snippet } = await view.callToken(ref, "snippet");
      if (await FL.copyText(snippet)) view.notify("Copied the Python code", "good");
      else { this.snippet = { ref, text: snippet }; this.render(); }
    } catch (err) {
      view.notify(err.message, "bad");
    }
  }

  /** Only when the browser blocks the clipboard, such as on a plain HTTP address. */
  snippetBlock(ref) {
    const { h } = FL;
    return this.snippet?.ref === ref && h("section", { class: "xray-section" },
      h("p", { class: "hint" }, "Copy the code from here."), h("pre", { class: "text-block", tabindex: 0 }, this.snippet.text));
  }

  // ---------------------------------------------------------------- edit and re-branch

  /** Open the form for one token, for the most likely token that was not written, or for a token ID to type. */
  startRebranch(tokenId, { isCustom = false, opener = null } = {}) {
    const { view } = this;
    if (!view.canCompute || !view.token) return;
    // The panel draws again, so find a button of its rows by its `data-try`.
    if (!this.rebranch) this.rebranchReturn = FL.RunView.focusTarget(opener || document.activeElement, this.el, opener?.dataset.try ? `[data-try="${opener.dataset.try}"]` : null);
    const ref = view.refOf(view.token);
    const { rows } = FL.insights.choices(view.token, view.internalsOf(ref), view.run);
    const forcedId = tokenId ?? (rows.find((r) => !r.isWritten) || rows[0])?.id ?? view.token.token_id;
    this.rebranch = { ref, forcedId, isCustom: isCustom || !rows.some((r) => r.id === forcedId), max: this.rebranch?.max || 64, status: "edit" };
    this.render();
    const form = this.el.querySelector(".branch-form");
    if (form) view.reveal(form, this.el.querySelector(".xray-body"));
    form?.querySelector("[type=submit]").focus({ preventScroll: true });
  }

  /** Run one of the listed tokens at once. The form stays open, to change the token or the length. */
  tryToken(tokenId, opener) {
    this.startRebranch(tokenId, { opener });
    if (this.rebranch) this.runRebranch();
  }

  submitRebranch(ev) {
    ev.preventDefault();
    const job = this.rebranch;
    const data = new FormData(ev.currentTarget);
    job.max = Number(data.get("max"));
    if (job.isCustom) job.forcedId = Number(data.get("token"));
    this.runRebranch();
  }

  async runRebranch() {
    const job = this.rebranch;
    job.status = "running";
    job.error = job.result = null;
    this.render();
    try {
      job.result = await this.view.callToken(job.ref, "rebranch", { method: "POST", body: { forced_token_id: job.forcedId, max_new_tokens: job.max } });
      this.view.isWarm = true;
    } catch (err) {
      job.error = err.message;
    }
    job.status = "edit";
    if (this.rebranch === job) this.render();
  }

  rebranchSection(ref, odds) {
    const { h, icon, plural, controls } = FL;
    const job = this.rebranch;
    if (!job || job.ref !== ref) return null;
    const isRunning = job.status === "running";
    const options = [...odds.rows.map((r) => [String(r.id), FL.explain.tokenName(r.text), r.isWritten ? "written" : undefined]), ["custom", "Another token ID"]];
    const pick = controls.select({
      label: "Token", options, value: job.isCustom ? "custom" : String(job.forcedId),
      onChange: (value) => {
        job.max = Number(this.el.querySelector(".branch-form [name=max]").value) || job.max;
        job.isCustom = value === "custom";
        if (!job.isCustom) job.forcedId = Number(value);
        this.render();
      },
    });
    pick.disabled = isRunning;
    const ends = { eos: "stopped on EOS", max_tokens: "hit max_tokens", loop: "got into a repetition loop" };
    const branch = (key) => h("div", { class: "branch-out" },
      h("div", { class: "branch-head" }, FL.charts.side(key), h("b", null, `Model ${key.toUpperCase()}`), h("span", { class: "tag" }, [plural(job.result[`tokens_generated_${key}`], "token"), ends[job.result[`stop_reason_${key}`]]].filter(Boolean).join(", "))),
      h("pre", { class: "text-block" }, h("mark", null, job.result.forced_token_text), job.result[`continuation_${key}`]));
    return h("section", { class: "xray-section branch" },
      h("div", { class: "section-head" }, h("h3", null, "Rebranch"), h("div", { class: "spacer" }),
        h("button", { type: "button", class: "btn btn-icon", "aria-label": "Close this form", title: "Close (Esc)", onclick: () => this.closeRebranch() }, icon("close"))),
      h("form", { class: "branch-form", onsubmit: (ev) => this.submitRebranch(ev) },
        h("div", { class: "field" }, h("span", { class: "field-label" }, "Token"), pick),
        job.isCustom && h("label", { class: "field" }, h("span", { class: "field-label" }, "Token ID"), h("input", { class: "input", name: "token", type: "number", min: 0, required: true, value: job.forcedId, disabled: isRunning })),
        h("label", { class: "field" }, h("span", { class: "field-label" }, "max_new_tokens"), h("input", { class: "input", name: "max", type: "number", min: 1, max: 4096, required: true, value: job.max, disabled: isRunning })),
        h("button", { type: "submit", class: "btn btn-primary", disabled: isRunning }, isRunning ? "Running" : "Run")),
      isRunning && [h("div", { class: "meter is-waiting" }, h("i")), this.slowHint()],
      job.error && h("p", { class: "notice is-bad" }, icon("alert"), job.error),
      job.result && [branch("a"), branch("b")]);
  }
};
