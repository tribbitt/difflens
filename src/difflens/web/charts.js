"use strict";

/*
 * DiffLens charts. Drawing only: insights.js decides what a chart shows and writes its headline, and explainer.js
 * owns the KL scale. Colors are classes in run.css. Load after insights.js.
 *
 * Each chart draws at the pixel width of its container, so its text keeps its size.
 */
FL.charts = (() => {
  const { h, s, isNum, num, pct } = FL;
  const { plainText, tokenName } = FL.explain;
  const I = FL.insights;

  /** Redraw `render(width)` when the container width changes. `height` holds the place before the first draw. */
  function responsive(render, cls, height = 20) {
    const host = h("div", { class: `chart ${cls || ""}`, style: { "min-height": `${height}px` } });
    let width = 0;
    const draw = (next) => {
      const w = Math.floor(next);
      if (w <= 0 || w === width) return;
      width = w;
      host.replaceChildren(render(width));
    };
    new ResizeObserver(([entry]) => draw(entry.contentRect.width)).observe(host);
    // Draw on the next frame if ResizeObserver hasn't fired yet, avoiding blank pop-in.
    requestAnimationFrame(() => { if (!width && host.isConnected) draw(host.clientWidth); });
    host.redraw = () => { if (width) host.replaceChildren(render(width)); };
    return host;
  }

  function niceTicks(min, max, count) {
    const raw = (max - min || 1) / Math.max(1, count);
    const mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 5, 10].map((k) => k * mag).find((v) => v >= raw);
    const ticks = [];
    for (let i = Math.ceil(min / step - 1e-9); i * step <= max + step * 1e-9; i++) ticks.push(i * step);
    const digits = Math.max(0, -Math.floor(Math.log10(step)));
    return ticks.map((value) => ({ value, label: num(value === 0 ? 0 : value, digits) }));
  }

  // ---------------------------------------------------------------- text

  /** Headline parts as DOM: strings stay text, and tokens become chips. */
  const parts = (list) => list.map((part) => (typeof part === "string" ? part : FL.tokenChip(part.token)));
  const headline = (list, cls = "") => h("p", { class: `headline ${cls}` }, parts(list));

  const side = (key) => h("span", { class: `side is-${key}` }, key.toUpperCase());

  /** Names of the two compared tokens for an axis. Shows hidden spaces when only they differ. */
  function tokenLabels(tokenA, tokenB, max = 22) {
    const same = tokenName(tokenA) === tokenName(tokenB);
    const label = (token) => {
      const text = same ? `"${FL.tokenText(token)}"` : tokenName(token).replace(/^the stop token .*/, "the stop token");
      return text.length > max ? `${text.slice(0, max - 2)}…${text.endsWith("\"") ? "\"" : ""}` : text;
    };
    return [label(tokenA), label(tokenB)];
  }

  // ---------------------------------------------------------------- difference

  /** Bar for one KL value on the fixed scale, with its level in words. `level` is from `explainDivergenceLevel`. */
  function klMeter(level) {
    const title = level.kl === null ? level.detail : `${level.label}, ${level.klText}. The bar is full at KL ${I.KL_FULL}.`;
    const fill = level.step ? I.klFraction(level.kl) : 0; // a sliver would look like a stray mark next to "Near zero"
    // An empty bar could be equal, near zero or not measured, so those have a word and no bar.
    if (!fill) return h("span", { class: "kl-meter is-word", title }, level.shortLabel);
    return h("span", { class: "kl-meter", title },
      h("span", { class: "sr" }, level.shortLabel),
      h("i", { class: "kl-track" }, h("i", { style: { width: `${fill * 100}%` } })));
  }

  /** Bar from `from` to `to` with a rounded end away from the base line. */
  function barPath(x, w, from, to, isRound = true) {
    const r = isRound ? Math.min(3, w / 2, Math.abs(to - from)) : 0;
    const dir = to < from ? 1 : -1;
    return `M${x} ${from}V${to + r * dir}Q${x} ${to} ${x + r} ${to}H${x + w - r}Q${x + w} ${to} ${x + w} ${to + r * dir}V${from}Z`;
  }

  /** Class of a bar or a token fill for each step of the KL scale. The first two steps have none. */
  const LEVEL_CLASS = ["is-small", "is-small", "is-moderate", "is-large"];

  /**
   * Difference at each token of a prompt, on the fixed KL scale. A long text is put in bins, and each bin shows its
   * largest value. A band under the bars marks the reasoning if there is any. `levelOf(token)` gives the step that
   * colors a bar, the same as the token's fill in the text. The element has `select(pos)` and `light(pos)`.
   */
  function klTrace(prompt, { selectedPos = null, skipThink = false, levelOf, onHover, onLeave, onPick }) {
    const tokens = prompt.lockstep_tokens || [];
    const groups = I.segments(prompt);
    const hasBand = groups.length > 1;
    const plotH = 40;
    const TOP = 6; // room for the mark over the selected bar
    const SCALE_W = 52; // room at the right for the values of the two dashed lines
    const marks = { selected: selectedPos, lit: null };
    let binOf = new Map(); // position of a token to the index of its bin
    let bars = [];
    let placeCursor = () => {};
    const value = (t) => I.tokenKl(t) ?? -1;
    /** Put `cls` on the bar of the token at `pos` only. */
    const mark = (key, cls, pos) => {
      bars[binOf.get(marks[key])]?.classList.remove(cls);
      marks[key] = pos;
      bars[binOf.get(pos)]?.classList.add(cls);
    };

    const host = responsive((fullWidth) => {
      // The right end holds the label of the line at KL 1, so a bar never runs under it.
      const width = Math.max(1, fullWidth - SCALE_W);
      // Bars of at least 3px, on whole pixels so they stay sharp. Few tokens get up to 24px each.
      const perBin = Math.ceil(tokens.length / Math.max(1, Math.floor(width / 3)));
      const count = Math.ceil(tokens.length / perBin);
      const step = Math.max(1, Math.min(24, Math.floor(width / count)));
      const w = Math.max(1, step - (step >= 6 ? 2 : 1));
      const bins = [];
      binOf = new Map();
      for (let i = 0; i < tokens.length; i += perBin) {
        const group = tokens.slice(i, i + perBin);
        for (const t of group) binOf.set(t.pos, bins.length);
        bins.push({ group, peak: group.reduce((a, b) => (value(b) > value(a) ? b : a)), flip: group.find((t) => t.is_rank1_flip && I.tokenKl(t) !== null) });
      }
      bars = bins.map(({ peak }, i) => {
        const kl = I.tokenKl(peak);
        const barH = kl === null ? plotH : Math.max(2, I.klFraction(kl) * plotH);
        const level = kl === null ? null : (levelOf ? levelOf(peak) : I.level(kl)).step;
        const cls = [level === null ? "is-unknown" : LEVEL_CLASS[level], skipThink && peak.segment === "think" && "is-muted"];
        return s("path", { class: `trace-bar ${cls.filter(Boolean).join(" ")}`, d: barPath(i * step, w, plotH, plotH - barH) });
      });
      for (const key of ["selected", "lit"]) bars[binOf.get(marks[key])]?.classList.add(key === "lit" ? "is-lit" : "is-selected");
      // A mark over the selected bar, because a dark bar alone can look like a large difference.
      const cursor = s("path", { class: "trace-cursor", d: "M-3.5 0H3.5L0 4Z" });
      placeCursor = () => {
        const i = binOf.get(marks.selected);
        cursor.setAttribute("visibility", i === undefined ? "hidden" : "visible");
        if (i !== undefined) cursor.setAttribute("transform", `translate(${i * step + w / 2} 0)`);
      };
      placeCursor();

      const x = (index) => Math.floor(index / perBin) * step;
      let from = 0;
      const bands = hasBand && groups.map((group) => {
        const x0 = x(from);
        from += group.tokens.length;
        const x1 = Math.max(x0 + 2, (from >= tokens.length ? bins.length * step : x(from)) - 2);
        const full = `${group.label}, ${FL.plural(group.tokens.length, "token")}`;
        const text = [full, group.label].find((t) => t.length * 6.5 < x1 - x0);
        return [s("rect", { class: `trace-band is-${group.kind}`, x: x0, y: plotH + 8, width: x1 - x0, height: 3, rx: 1.5 }), text && s("text", { class: "axis-text", x: x0, y: plotH + 25 }, text)];
      });

      // The scale is a square root, so two dashed lines say what a height means: one at KL 1, where "Strong" starts,
      // and one at the tallest bar, each with its value at the right. A line too close to the other is left out.
      const end = bins.length * step - 2;
      const yOf = (kl) => Math.round(plotH - I.klFraction(kl) * plotH) + 0.5;
      const topKl = Math.max(...tokens.map((t) => I.tokenKl(t) ?? 0));
      const refs = [[1, "KL 1"], [topKl, `KL ${FL.kl(topKl)}`]].filter(([kl], i) => kl > 0 && (i === 0 || Math.abs(yOf(kl) - yOf(1)) >= 12));
      const lines = refs.map(([kl, text]) => [
        s("line", { class: "trace-ref", x1: 0, x2: end + 4, y1: yOf(kl), y2: yOf(kl) }),
        s("text", { class: "trace-value", x: end + 8, y: Math.max(9, yOf(kl) + 4) }, text),
      ]);
      const svg = s("svg", { width: fullWidth, height: TOP + plotH + (hasBand ? 30 : 7), role: "img", "aria-label": "Difference at each token. The text below has the same data." },
        cursor, s("g", { transform: `translate(0 ${TOP})` },
          lines, s("line", { class: "axis", x1: 0, x2: end, y1: plotH + 0.5, y2: plotH + 0.5 }), bars,
          bins.map((bin, i) => bin.flip && s("rect", { class: "flip-tick", x: i * step, y: plotH + 3, width: w, height: 2, rx: 1 })), bands));
      const at = (ev) => {
        const box = svg.getBoundingClientRect();
        const i = Math.min(bins.length - 1, Math.max(0, Math.floor((ev.clientX - box.left) / step)));
        return { i, token: bins[i].peak, rect: { left: box.left + i * step, top: box.top, bottom: box.bottom } };
      };
      let hovered = -1;
      svg.addEventListener("pointermove", (ev) => {
        const hit = at(ev);
        if (hit.i === hovered) return;
        hovered = hit.i;
        onHover?.(hit.token, hit.rect);
      });
      svg.addEventListener("pointerleave", () => { hovered = -1; onLeave?.(); });
      svg.addEventListener("click", (ev) => onPick?.(at(ev).token));
      return svg;
    }, "is-clickable", TOP + plotH + (hasBand ? 30 : 7));
    host.select = (pos) => { mark("selected", "is-selected", pos); placeCursor(); };
    host.light = (pos) => mark("lit", "is-lit", pos);
    return host;
  }

  function sparkline(values, width = 64, height = 14) {
    const data = (values || []).filter(isNum);
    if (data.length < 2) return null;
    const points = data.map((v, i) => `${((i / (data.length - 1)) * (width - 2) + 1).toFixed(1)},${(height - 1.5 - I.klFraction(v) * (height - 3)).toFixed(1)}`);
    return s("svg", { class: "sparkline", width, height, "aria-hidden": "true" }, s("polyline", { points: points.join(" ") }));
  }

  // ---------------------------------------------------------------- odds of one token

  /**
   * What each model would write next, on one 0 to 100% scale. `view` is from `insights.choices`.
   * `action(row)` returns a button for the row, and `restAction` is the element for the row of all others.
   * `isCompact` is for the hover card.
   */
  function choicesTable(view, { isCompact = false, action, restAction } = {}) {
    if (!view.isValid) return null;
    // The engine rounds to six digits, so 0 means "very small".
    const small = (p) => (p < 1e-4 ? "<0.01%" : pct(p));
    const odds = (key, p, limit, isTop) => h("span", { class: `odds is-${key} ${isTop ? "is-top" : ""}`, role: "cell" },
      h("i", { class: "odds-track" }, h("i", { style: { width: `${(p ?? 0) * 100}%` } })),
      h("span", null, p !== null ? small(p) : limit < 1e-4 ? "<0.01%" : `<${pct(limit)}`));
    const head = (key) => h("span", { class: "odds-head", role: "columnheader" }, side(key), `Model ${key.toUpperCase()}`);
    return h("div", { class: `choices ${isCompact ? "is-compact" : ""} ${action ? "has-action" : ""}`, role: "table", "aria-label": `Odds of the next token in each model. ${plainText(view.headline)}` },
      h("div", { class: "choice-row is-head", role: "row" }, h("span", { role: "columnheader" }, "Next token"), head("a"), head("b"), action && h("span", { role: "columnheader" }, "Try")),
      view.rows.map((r) => h("div", { class: `choice-row ${r.isTopA || r.isTopB ? "is-pick" : ""}`, role: "row" },
        h("span", { class: "choice-token", role: "cell" }, FL.tokenChip(r.text), r.isWritten && !r.isTopA && !r.isTopB && h("span", { class: "tag" }, "written")),
        odds("a", r.probA, view.limitA, r.isTopA), odds("b", r.probB, view.limitB, r.isTopB), action && action(r))),
      h("div", { class: "choice-row is-rest", role: "row" }, h("span", { role: "cell" }, "All others"), odds("a", view.restA), odds("b", view.restB), action && (restAction || h("span"))));
  }

  // ---------------------------------------------------------------- layer charts

  /** The layer under the pointer. All layer charts of one token share it, so their lines move together. */
  function layerScope(initial) {
    const listeners = new Set();
    return {
      index: initial,
      /** `signal` drops the listener when a chart draws again, so a resize does not pile up old charts. */
      subscribe(fn, signal) {
        listeners.add(fn);
        signal?.addEventListener("abort", () => listeners.delete(fn));
        fn(this.index);
      },
      set(index) {
        if (index === this.index) return;
        this.index = index;
        listeners.forEach((fn) => fn(index));
      },
    };
  }

  /** The same for every layer chart, so one layer has the same x in each. The panel can be 384px wide. */
  const PAD = { l: 42, r: 28 };

  /**
   * Plot with a layer axis. `ticks` are `{ value, label, isBase }`. `above` and `below` name the two directions,
   * so the sign needs no legend.
   */
  function layerPlot({ layers, height, domain, ticks, above, below, scope, label, draw }) {
    let live = null;
    return responsive((width) => {
      live?.abort();
      live = new AbortController();
      const { signal } = live;
      // The bottom has the numbers of the layers, with free space under them, and the name of the lower direction above them.
      const pad = { ...PAD, t: above ? 24 : 10, b: below ? 48 : 28 };
      const band = (width - pad.l - pad.r) / layers.length;
      const [lo, hi] = domain;
      const x = (i) => pad.l + (i + 0.5) * band;
      const y = (v) => pad.t + (1 - (Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo || 1)) * (height - pad.t - pad.b);
      const labelEvery = [1, 2, 5, 10, 20, 50].find((k) => k * band >= 32) || 100;
      const crosshair = s("line", { class: "crosshair", y1: pad.t, y2: height - pad.b });
      const crisp = (v) => Math.round(v) + 0.5; // a 1px line on whole pixels stays sharp
      const clamp = (i) => Math.min(layers.length - 1, Math.max(0, i));
      const svg = s("svg", { width, height, tabindex: 0, role: "img", "aria-label": `${label} Use the left and right arrow keys to read each layer.` },
        (ticks || niceTicks(lo, hi, 4)).map((t) => [
          s("line", { class: t.isBase ?? t.value === 0 ? "axis" : "grid", x1: pad.l, x2: width - pad.r, y1: crisp(y(t.value)), y2: crisp(y(t.value)) }),
          s("text", { class: "axis-text", x: pad.l - 8, y: y(t.value) + 4, "text-anchor": "end" }, t.label),
        ]),
        above && s("text", { class: "axis-name", x: pad.l, y: 12 }, above),
        below && s("text", { class: "axis-name", x: pad.l, y: height - 32 }, below),
        crosshair,
        draw({ x, y, band, width, height, pad, signal }),
        layers.map((layer, i) => (i === layers.length - 1 || (i % labelEvery === 0 && (layers.length - 1 - i) * band >= 28)) && s("text", { class: "axis-text", x: x(i), y: height - 12, "text-anchor": "middle" }, `L${layer}`)));
      scope.subscribe((i) => { for (const end of ["x1", "x2"]) crosshair.setAttribute(end, crisp(x(clamp(i)))); }, signal);
      const point = (ev) => scope.set(clamp(Math.floor((ev.clientX - svg.getBoundingClientRect().left - pad.l) / band)));
      svg.addEventListener("pointermove", point);
      svg.addEventListener("pointerdown", point);
      svg.addEventListener("keydown", (ev) => {
        const to = { ArrowLeft: scope.index - 1, ArrowRight: scope.index + 1, Home: 0, End: layers.length - 1 }[ev.key];
        if (to === undefined) return;
        ev.preventDefault();
        ev.stopPropagation(); // the run view also uses the arrow keys
        scope.set(clamp(to));
      });
      return svg;
    }, "is-layers", height);
  }

  /**
   * Smooth curve through the points, from left to right or back. Between two points it never leaves their range, so
   * it does not show a peak that is not in the data.
   */
  function linePath(points) {
    const slopes = points.slice(1).map(([x, y], i) => (y - points[i][1]) / (x - points[i][0]));
    const tangent = (i) => {
      const [left, right] = [slopes[i - 1] ?? slopes[i], slopes[i] ?? slopes[i - 1]];
      return left * right > 0 ? (2 * left * right) / (left + right) : 0;
    };
    return points.map(([x, y], i) => {
      const end = `${x.toFixed(1)} ${y.toFixed(1)}`;
      if (!i) return `M${end}`;
      const [x0, y0] = points[i - 1];
      const third = (x - x0) / 3;
      return `C${(x0 + third).toFixed(1)} ${(y0 + tangent(i - 1) * third).toFixed(1)} ${(x - third).toFixed(1)} ${(y - tangent(i) * third).toFixed(1)} ${end}`;
    }).join("");
  }

  /** Rough width of 12px text. SVG has no layout before the chart is on the page. */
  const textWidth = (text) => text.length * 6.6;

  const tracker = (cls, points, scope, signal, r = 4) => {
    const dot = s("circle", { class: `track-dot ${cls}`, r });
    scope.subscribe((i) => {
      const [cx, cy] = points[Math.min(i, points.length - 1)];
      dot.setAttribute("cx", cx);
      dot.setAttribute("cy", cy);
    }, signal);
    return dot;
  };

  /** The A and B marks at the right end of the two lines, moved apart when they would touch. */
  function endMarks(x, yA, yB) {
    const gap = 17;
    const mid = (yA + yB) / 2;
    const [a, b] = Math.abs(yA - yB) >= gap ? [yA, yB] : yA >= yB ? [mid + gap / 2, mid - gap / 2] : [mid - gap / 2, mid + gap / 2];
    return [["a", a], ["b", b]].map(([key, y]) => s("g", { class: `end-mark is-${key}` },
      s("rect", { x, y: y - 7.5, width: 15, height: 15, rx: 4 }), s("text", { x: x + 7.5, y: y + 4, "text-anchor": "middle" }, key.toUpperCase())));
  }

  /**
   * Line at the layer where the models part. Its label is above the plot, where no curve can cross it. If the name
   * of the axis (`above`) is in the way, the label moves right, but not away from its line. If it still does not fit, it
   * goes inside, next to the line.
   */
  function splitMark(view, above, { x, pad, height, width }) {
    if (view.split < 0) return null;
    const at = x(view.split);
    const text = `Split at L${view.splitLayer}`;
    const half = textWidth(text) / 2;
    const center = Math.min(width - half, Math.max(at, pad.l + textWidth(above) + 8 + half));
    const isAbove = center - half <= at && center - half >= pad.l + textWidth(above) + 8;
    const isLeft = at + 8 + 2 * half > width - pad.r;
    return [
      s("line", { class: "split-line", x1: Math.round(at) + 0.5, x2: Math.round(at) + 0.5, y1: pad.t - (isAbove ? 5 : 0), y2: height - pad.b }),
      isAbove ? s("text", { class: "callout", x: center, y: 12, "text-anchor": "middle" }, text)
        : s("text", { class: "callout", x: at + (isLeft ? -8 : 8), y: pad.t + (height - pad.t - pad.b) / 2 - 8, "text-anchor": isLeft ? "end" : "start" }, text),
    ];
  }

  /** How each model leans between the two compared tokens, layer by layer. `view` is from `insights.leans`. */
  function leanChart(view, { scope }) {
    const { points } = view;
    const [nameA, nameB] = tokenLabels(view.tokenA, view.tokenB, 14);
    // A share between these two tokens only, not the odds of the token among all others. The ends are named at the
    // top and the bottom; the gutter has the middle. The range has 6px to spare at each end, so a line at 100% does
    // not lie on the edge of the plot.
    const above = `↑ 100% ${nameB}`;
    const inset = 6 / (208 - 24 - 48);
    return layerPlot({
      layers: points.map((p) => p.layer), height: 208, domain: [-inset, 1 + inset], scope, above,
      below: `↓ 100% ${nameA}`,
      ticks: [{ value: 0.5, label: "50/50", isBase: true }],
      label: `Share of each model between two tokens, by layer. ${plainText(view.headline)}`,
      draw: (plot) => {
        const { x, y, width, pad, signal } = plot;
        const isUnder = view.kind === "same"; // B covers A, so A shows as an edge around it
        const a = points.map((p, i) => [x(i), y(p.leanA)]);
        const b = points.map((p, i) => [x(i), y(p.leanB)]);
        return [
          s("path", { class: "lean-gap", d: `${linePath(b)}${linePath([...a].reverse()).replace("M", "L")}Z` }),
          splitMark(view, above, plot),
          s("path", { class: `lean-line is-a ${isUnder ? "is-under" : ""}`, d: linePath(a) }), s("path", { class: "lean-line is-b", d: linePath(b) }),
          tracker("is-a", a, scope, signal, isUnder ? 6.5 : 4), tracker("is-b", b, scope, signal),
          endMarks(width - pad.r + 5, a[a.length - 1][1], b[b.length - 1][1]),
        ];
      },
    });
  }

  /** Range around zero with room at each used end. */
  const extent = (values, floor) => {
    const [lo, hi] = [Math.min(0, ...values), Math.max(0, ...values)];
    const room = Math.max(floor, (hi - lo) * 0.08);
    return [lo < 0 ? lo - room : 0, hi > 0 || lo === 0 ? hi + room : 0];
  };

  /** Delta Logit Lens: the gap between the two curves of `leanChart`, in logits. */
  function deltaChart(view, { scope }) {
    const { points } = view;
    const values = points.map((p) => p.delta);
    const domain = extent([...values, 1, -1], 0.05); // at least ±1 logit, so a small gap does not fill the chart
    const [nameA, nameB] = tokenLabels(view.tokenA, view.tokenB, 16);
    // Do not name a direction that no layer takes.
    const above = domain[1] > 0 ? `↑ B leans more to ${nameB}` : "";
    return layerPlot({
      layers: points.map((p) => p.layer), height: 208, domain, scope, above,
      below: domain[0] < 0 && `↓ B leans more to ${nameA}`,
      label: "Delta Logit Lens: the gap between the two models by layer, in logits.",
      draw: (plot) => {
        const { x, y, signal } = plot;
        const line = values.map((v, i) => [x(i), y(v)]);
        const base = y(0).toFixed(1);
        return [
          s("path", { class: "lean-gap", d: `${linePath(line)}L${x(values.length - 1).toFixed(1)} ${base}L${x(0).toFixed(1)} ${base}Z` }),
          splitMark(view, above, plot),
          s("path", { class: "lean-line is-delta", d: linePath(line) }), tracker("is-delta", line, scope, signal),
        ];
      },
    });
  }

  /**
   * What each part of each layer adds toward B's token (up) or A's token (down), in logits. `view` is from
   * `insights.pushes`. The largest parts have a label and the full color.
   */
  function pushChart(view, { scope, tokenA, tokenB }) {
    const { layers, top } = view;
    const [nameA, nameB] = tokenLabels(tokenA, tokenB);
    const sum = (l, sign) => [l.mixer, l.mlp].reduce((total, v) => total + (v * sign > 0 ? v : 0), 0);
    const domain = extent([...layers.flatMap((l) => [sum(l, 1), sum(l, -1)]), 1, -1], 0.02); // at least ±1 logit, so a small push does not fill the chart
    // Room for the labels past the longest bars.
    const [lo, hi] = domain;
    const room = top.length ? (hi - lo) * 0.16 : 0;
    return layerPlot({
      layers: layers.map((l) => l.layer), height: 224, domain: [lo - room, hi + room], scope,
      ticks: niceTicks(lo - room, hi + room, 6),
      above: `↑ B more toward ${nameB}`, below: `↓ B more toward ${nameA}`,
      label: `How much more each part of each layer pushes B than A, in logits. ${plainText(view.headline)}`,
      draw: ({ x, y, band, width, pad }) => {
        const w = Math.max(2, Math.min(18, band - 2));
        const isTop = (i, slot) => top.some((p) => p.index === i && p.slot === slot);
        const bars = layers.map((l, i) => [1, -1].map((sign) => {
          const stack = [["mixer", l.mixer], ["mlp", l.mlp]].filter(([, v]) => v * sign > 0);
          let base = 0;
          return stack.map(([slot, v], k) => {
            const gap = k > 0 && Math.abs(y(v) - y(0)) > 4 ? sign : 0; // a thin line between two stacked parts
            const node = s("path", {
              class: `push-bar is-${slot === "mlp" ? "mlp" : l.kind.key} ${top.length && !isTop(i, slot) ? "is-quiet" : ""}`,
              d: barPath(x(i) - w / 2, w, y(base) - gap, y(base + v), k === stack.length - 1),
            });
            base += v;
            return node;
          });
        }));

        // Inside the plot. Two labels on one side that would touch become one label over both bars.
        const place = (group) => {
          const names = group.map((p) => (p.slot === "mlp" ? "MLP" : p.name));
          const isOneKind = new Set(names).size === 1;
          const text = group.map((p, i) => `L${p.layer}${isOneKind ? "" : ` ${names[i]}`}`).join(", ") + (isOneKind ? ` ${names[0]}` : "");
          const half = textWidth(text) / 2;
          const middle = group.reduce((total, p) => total + x(p.index), 0) / group.length;
          return { text, half, at: Math.min(width - pad.r - half, Math.max(pad.l + half, middle)) };
        };
        const labels = [1, -1].flatMap((sign) => {
          const group = top.filter((p) => p.value * sign > 0).sort((p, q) => p.index - q.index);
          const [first, second] = group.map((p) => place([p]));
          const isTouching = second && Math.abs(first.at - second.at) < first.half + second.half + 8;
          return (isTouching ? [place(group)] : [first, second].filter(Boolean)).map(({ text, half, at }) => {
            // Past every bar under the label, because a neighbor can be longer than the bar that has the label.
            const under = layers.filter((_, i) => Math.abs(x(i) - at) < half + w / 2).map((l) => y(sum(l, sign)));
            const row = sign > 0 ? Math.min(...under) - 7 : Math.max(...under) + 15;
            // The back hides the line of the pointer, which can be under the label.
            return [s("rect", { class: "callout-back", x: at - half, y: row - 11, width: 2 * half, height: 14 }), s("text", { class: "callout", x: at, y: row, "text-anchor": "middle" }, text)];
          });
        });
        return [bars, labels];
      },
    });
  }

  /** Distance between the hidden states of A and B by layer. `view` is from `insights.drift`. */
  function driftChart(view, { scope }) {
    const { points } = view;
    const values = points.map((p) => p.distance ?? 0);
    const max = Math.max(0.01, ...values) * 1.08;
    return layerPlot({
      layers: points.map((p) => p.layer), height: 144, domain: [0, max], scope,
      ticks: niceTicks(0, max, 2).map((t) => ({ ...t, label: `${Number((t.value * 100).toPrecision(2))}%` })),
      label: `Distance between the hidden states by layer. ${plainText(view.headline)}`,
      draw: ({ x, y, signal }) => {
        const line = values.map((v, i) => [x(i), y(v)]);
        return [s("path", { class: "lean-line is-drift", d: linePath(line) }), tracker("is-drift", line, scope, signal)];
      },
    });
  }

  return { parts, headline, side, klMeter, klTrace, sparkline, choicesTable, layerScope, leanChart, deltaChart, pushChart, driftChart };
})();
