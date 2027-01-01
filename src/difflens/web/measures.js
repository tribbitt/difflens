"use strict";

/*
 * Measures: a value for each answer of a run, such as "polite" from 1 to 5 or the number of words, and how A and B
 * compare on it. Only checks pass, fail or regress. A measure is worse, better, same or changed. The shape is
 * `RunBundle.measures`, as in the measures contract.
 *
 * The run view, the launcher and the offline report use this file. The parts that draw take the RunView as `view`.
 */
FL.measures = (() => {
  const { h, icon, plural, isNum } = FL;

  // ---------------------------------------------------------------- words

  const NUMBER = "(-?\\d+(?:\\.\\d+)?)";
  const SPECIAL = /[.*+?^${}()|[\]\\]/g;

  /** Text that a person typed, as a pattern that finds that text and nothing else. */
  const escapeText = (text) => String(text).replace(SPECIAL, "\\$&");

  /** The text that `escapeText` made a pattern of, or null for a pattern that someone wrote. */
  function plainOf(pattern) {
    if (!/^(?:[^.*+?^${}()|[\]\\]|\\[.*+?^${}()|[\]\\])*$/.test(pattern)) return null;
    return pattern.replace(/\\(.)/g, "$1");
  }

  const isJudged = (m) => !m.rule;
  const list = (run) => run?.measures || [];

  /** A number in at most three digits, or the whole number when it is larger. */
  const numberText = (v) => (isNum(v) ? String(Math.abs(v) >= 1000 ? Math.round(v) : Number(v.toPrecision(3))).replace("-", "−") : "–");

  /** One value of one answer: 4.2, Yes, a label, or "–" for none. */
  function valueText(m, v) {
    if (v === null || v === undefined) return "–";
    if (m.kind === "yes_no") return v ? "Yes" : "No";
    if (m.kind === "number") return numberText(v);
    return String(v);
  }

  /** How the values are found, in words. */
  function howText(m) {
    const [head, ...rest] = String(m.rule || "").split(":");
    const arg = rest.join(":");
    const plain = plainOf(arg);
    const rules = {
      words: "Words in the answer",
      characters: "Characters in the answer",
      count: plain !== null ? `Times "${plain}" appears` : `Matches of the pattern ${arg}`,
      number: arg === NUMBER ? "The first number in the answer" : arg.endsWith(`\\D*?${NUMBER}`) && plainOf(arg.slice(0, -NUMBER.length - 4)) !== null
        ? `The number after "${plainOf(arg.slice(0, -NUMBER.length - 4))}"` : `A number found by the pattern ${arg}`,
      json: "Writes valid JSON",
      no_loop: "Stops by itself",
      contains: `Contains "${arg}"`,
      not_contains: `Does not contain "${arg}"`,
      regex: `Matches the pattern ${arg}`,
    };
    if (m.rule) return rules[head] || m.rule;
    const answers = m.kind === "yes_no" ? "yes or no" : m.kind === "choice" ? (m.choices || []).join(", ") : m.scale ? `${numberText(m.scale[0])} to ${numberText(m.scale[1])}` : "a number";
    return m.ask ? `${m.ask} (${answers})` : `Values from a script (${answers})`;
  }

  function betterText(m) {
    if (m.better === null || m.better === undefined) return "Neither is better";
    if (m.kind === "number") return m.better === "higher" ? "Higher is better" : "Lower is better";
    if (m.kind === "yes_no") return m.better === "yes" ? "Yes is better" : "No is better";
    return `"${m.better}" is better`;
  }

  /** The summary value of one side: a mean, a share of yes, or `[label, count]` pairs for labels. */
  function sideText(m, side) {
    const v = m.summary?.[side];
    if (v === null || v === undefined) return "–";
    if (m.kind === "yes_no") return `${Math.round(v * 100)}%`;
    return numberText(v);
  }

  /** `[label, count in A, count in B]` for each label that an answer got. */
  const labelCounts = (m) => (m.choices || []).map((c) => [c, m.summary?.a?.[c] || 0, m.summary?.b?.[c] || 0]).filter(([, a, b]) => a + b);
  const labelText = ([c, a, b]) => `${c} ${a} → ${b}`;

  /**
   * A measure over the run, in a few words: `{ values, move, tone, toScore, title }`. "polite 4.2 → 3.1, worse on 9 of 15".
   * `tone` is "bad" or "good" only when the measure says which side is better.
   */
  function line(m) {
    const s = m.summary || {};
    const n = s.compared || 0;
    const toScore = isJudged(m) ? s.missing || 0 : 0;
    let values = "";
    if (n && m.kind === "choice") {
      // The two labels that most answers got. The tooltip has them all.
      values = labelCounts(m).sort((x, y) => y[1] + y[2] - x[1] - x[2]).slice(0, 2).map(labelText).join(" · ");
    } else if (n) {
      values = `${sideText(m, "a")} → ${sideText(m, "b")}`;
    }
    let move;
    let tone = "";
    const changed = (s.worse || 0) + (s.improved || 0) + (s.changed || 0);
    if (!n) move = toScore ? `${toScore} not scored` : "no values";
    else if (m.better !== null && m.better !== undefined && s.worse > s.improved) [move, tone] = [`worse on ${s.worse} of ${n}`, "bad"];
    else if (m.better !== null && m.better !== undefined && s.improved > s.worse) [move, tone] = [`better on ${s.improved} of ${n}`, "good"];
    else if (s.worse) move = `worse on ${s.worse}, better on ${s.improved}`;
    else if (changed) move = `changed on ${changed} of ${n}`;
    else move = n === 1 ? "same" : `same on all ${n}`;
    const counts = [["worse", s.worse], ["better", s.improved], ["changed", s.changed], ["same", s.same]].filter(([, k]) => k > 0).map(([word, k]) => `${word} on ${k}`).join(", ");
    const what = m.kind === "number" ? "Mean" : m.kind === "yes_no" ? "Share of yes" : "Labels";
    const labels = m.kind === "choice" && n ? `\nA: ${(m.choices || []).map((c) => `${c} ${s.a?.[c] || 0}`).join(", ")}\nB: ${(m.choices || []).map((c) => `${c} ${s.b?.[c] || 0}`).join(", ")}` : "";
    const title = [`${m.name}: ${howText(m)}. ${betterText(m)}.`,
      n ? `${what} over ${plural(n, "prompt")} where both answers have a value${counts ? `: ${counts}` : ""}.${labels}` : "",
      toScore ? `${plural(toScore, "answer")} without a score.` : ""].filter(Boolean).join("\n");
    return { values, move, tone, toScore, title };
  }

  /** Whether a measure got worse or better over the run: more prompts moved that way than the other way. */
  function direction(m) {
    const s = m.summary || {};
    if (m.better === null || m.better === undefined || !s.compared) return null;
    return s.worse > s.improved ? "worse" : s.improved > s.worse ? "better" : null;
  }

  /** "worse on polite in 9 of 15 prompts", "worse on polite and tone", "worse on 3 measures". */
  function phrase(measures, word) {
    if (measures.length === 1) {
      const [m] = measures;
      const k = word === "worse" ? m.summary.worse : m.summary.improved;
      return `${word} on ${m.name} in ${k} of ${plural(m.summary.compared, "prompt")}`;
    }
    return measures.length === 2 ? `${word} on ${measures[0].name} and ${measures[1].name}` : `${word} on ${measures.length} measures`;
  }

  /** The measures of a run that got worse and better, for the headline. */
  function verdict(run) {
    const all = list(run);
    return { worse: all.filter((m) => direction(m) === "worse"), better: all.filter((m) => direction(m) === "better") };
  }

  // ---------------------------------------------------------------- one prompt

  const cellOf = (m, promptId) => m.values?.[promptId] || null;
  const hasMoved = (m, promptId) => ["worse", "better", "changed"].includes(cellOf(m, promptId)?.change);

  /** Prompts that moved come first: worse, better, changed. Then the larger change of a number. */
  function moveOrder(m, promptId) {
    const cell = cellOf(m, promptId);
    const step = { worse: 0, better: 1, changed: 2, same: 3 }[cell?.change] ?? 4;
    const size = m.kind === "number" && isNum(cell?.a) && isNum(cell?.b) ? Math.abs(cell.b - cell.a) : 0;
    return [step, -size];
  }

  // ---------------------------------------------------------------- specs

  const SPEC_FIELDS = ["name", "rule", "ask", "kind", "scale", "choices", "better", "margin"];

  /** The spec of a measure of a run, without its values, for a new comparison. Empty fields are left out. */
  function specOf(m) {
    return Object.fromEntries(SPEC_FIELDS.filter((k) => m[k] !== null && m[k] !== undefined && !(k === "margin" && !m[k])).map((k) => [k, m[k]]));
  }

  const sameName = (a, b) => String(a).trim().toLowerCase() === String(b).trim().toLowerCase();

  /**
   * The ways to score that the form offers. `kind` is what the values are, `value` the field that it needs, and `better`
   * the side that is better at first.
   */
  const WAYS = {
    ask_scale: { label: "Question: a scale", kind: "number", value: "ask", better: "higher" },
    ask_yes_no: { label: "Question: yes or no", kind: "yes_no", value: "ask", better: "yes" },
    ask_labels: { label: "Question: labels", kind: "choice", value: "ask", better: null },
    words: { label: "Words", kind: "number", name: "words", better: null },
    characters: { label: "Characters", kind: "number", name: "characters", better: null },
    count: { label: "Times a text appears", kind: "number", value: "text", placeholder: "Text to count", better: null },
    number: { label: "A number in the answer", kind: "number", value: "after", placeholder: "After this text (optional)", better: null },
    contains: { label: "Contains", kind: "yes_no", value: "text", placeholder: "Text to look for", better: null },
    not_contains: { label: "Does not contain", kind: "yes_no", value: "text", placeholder: "Text that must not be there", better: null },
    json: { label: "Valid JSON", kind: "yes_no", name: "valid JSON", better: "yes" },
    no_loop: { label: "Stops by itself", kind: "yes_no", name: "stops by itself", better: "yes" },
    regex: { label: "Matches a pattern", kind: "yes_no", value: "text", placeholder: "Regular expression", better: null },
  };

  /** The labels of a question, from text with commas or line breaks. */
  const labelsOf = (text) => [...new Set(String(text || "").split(/[,\n]/).map((t) => t.trim()).filter(Boolean))];

  /**
   * The spec of the add form, or `{ error, field }` with the name of the field to fix. `fields` has `name`, `way`,
   * `text`, `ask`, `low`, `high`, `labels` and `better` ("" for neither), as the form has them.
   */
  function buildSpec(fields) {
    const way = WAYS[fields.way];
    if (!way) return { error: "Choose how to score it.", field: "way" };
    const text = String(fields.text ?? "");
    const ask = String(fields.ask ?? "").trim();
    const name = String(fields.name ?? "").trim() || way.name || "";
    if (!name) return { error: "Give the measure a name.", field: "name" };
    if (name.length > 60) return { error: "A name can have at most 60 characters.", field: "name" };
    const better = fields.better || null;
    const spec = { name };
    if (way.value === "ask") {
      if (!ask) return { error: "Write the question for the judge.", field: "ask" };
      spec.ask = ask;
      if (fields.way === "ask_scale") {
        const [low, high] = [Number(fields.low), Number(fields.high)];
        if (fields.low === "" || fields.high === "" || !isNum(low) || !isNum(high) || low >= high) return { error: "The scale needs a low number and a higher one.", field: "low" };
        spec.scale = [low, high];
      } else if (fields.way === "ask_labels") {
        const labels = labelsOf(fields.labels);
        if (labels.length < 2 || labels.length > 12) return { error: "Write 2 to 12 labels, with commas between them.", field: "labels" };
        spec.choices = labels;
        if (better && !labels.includes(better)) return { error: "Choose a better label from the list.", field: "better" };
      } else {
        spec.kind = "yes_no";
      }
    } else if (way.value === "text") {
      if (!text.trim()) return { error: fields.way === "regex" ? "Write a pattern." : "Write the text to look for.", field: "text" };
      spec.rule = fields.way === "count" ? `count:${escapeText(text)}` : `${fields.way}:${text}`;
    } else if (fields.way === "number") {
      spec.rule = `number:${text.trim() ? `${escapeText(text.trim())}\\D*?` : ""}${NUMBER}`;
    } else {
      spec.rule = fields.way;
    }
    if (better) spec.better = better;
    return { spec };
  }

  /** The sides that can be better for a way, as `[value, text]`, with "Neither" first. */
  function betterOptions(fields) {
    const way = WAYS[fields.way];
    const none = [["", "Neither"]];
    if (!way) return none;
    if (way.kind === "number") return [...none, ["higher", "Higher"], ["lower", "Lower"]];
    if (way.kind === "yes_no") return [...none, ["yes", "Yes"], ["no", "No"]];
    return [...none, ...labelsOf(fields.labels).map((label) => [label, label])];
  }

  /** What an agent needs to score the open answers of a run, as text to paste. The command gives the questions. */
  function agentText(run) {
    return [
      `Score the answers of DiffLens run ${run.run_id}.`,
      `1. Run: difflens measure next ${run.run_id} --json`,
      '2. Score each item in "answers" for each measure it lists, by that measure\'s question in "questions". Judge the answer alone; nothing says which model wrote it.',
      '3. Write one line per score to scores.jsonl: {"key": "...", "measure": "...", "value": ..., "why": "a short reason"}',
      `4. Save them: difflens measure score ${run.run_id} scores.jsonl`,
      '5. Repeat until "remaining" is 0.',
    ].join("\n");
  }

  /**
   * How many values wait for a person or an agent, in words. One item of `measure next` can stand for both answers of a
   * prompt when they are the same, so this counts answers, not items.
   */
  function waitingText(run) {
    const judged = list(run).filter((m) => isJudged(m) && m.summary?.missing > 0);
    const total = judged.reduce((sum, m) => sum + m.summary.missing, 0);
    if (!total) return "";
    return judged.length === 1 ? `${plural(total, "answer")} to score for ${judged[0].name}` : `${plural(total, "score")} to give, on ${judged.length} measures`;
  }

  // ---------------------------------------------------------------- saved specs

  /** The measures that new comparisons start with, from the settings of the server. */
  async function loadDefaults(api) {
    const prefs = await api("/api/prefs");
    return Array.isArray(prefs?.measures) ? prefs.measures : [];
  }

  async function saveDefaults(api, specs) {
    const prefs = await api("/api/prefs", { method: "PUT", body: { measures: specs } });
    return Array.isArray(prefs?.measures) ? prefs.measures : specs;
  }

  /** Add `spec` to the defaults, in the place of one with the same name. */
  async function remember(api, spec) {
    const specs = await loadDefaults(api);
    return saveDefaults(api, [...specs.filter((s) => !sameName(s.name, spec.name)), spec]);
  }

  // ---------------------------------------------------------------- run view: requests

  /** Put a new list of measures on the run on screen, and draw what shows it. False if another run opened. */
  function apply(view, runId, measures) {
    if (view.run?.run_id !== runId) return false;
    view.run.measures = measures;
    view.host.onRunChange?.(view.run);
    if (view.measureFilter && !measures.some((m) => sameName(m.name, view.measureFilter))) view.state.filter = "all";
    view.renderStory();
    view.renderPrompts();
    drawScores(view);
    view.detailKey = view.currentDetailKey();
    return true;
  }

  /** Draw the table of checks and measures of the open prompt again. The rest of the prompt stays as it is. */
  function drawScores(view) {
    const box = view.els.detail.querySelector(".scores-block");
    const next = view.prompt && view.scores(view.prompt);
    if (box && next) box.replaceWith(next);
    else if (box || next) view.renderDetail();
  }

  /** The cell of a value, by its key: the measure, the prompt and the side. */
  const keyOf = (m, promptId, side) => JSON.stringify([m.name, promptId, side]);
  const cellEl = (view, key) => [...view.els.detail.querySelectorAll(".measure-cell")].find((el) => el.dataset.key === key);

  /** Open the editor of a score, or close it with no key. The focus goes to the value that is there now. */
  function editScore(view, key) {
    const last = key || view.editingScore;
    if (!last) return;
    view.editingScore = key;
    drawScores(view);
    const el = cellEl(view, last);
    (el?.querySelector('[aria-pressed="true"]') || el?.querySelector("button, input"))?.focus({ preventScroll: true });
  }

  /** Close the editor after a click somewhere else. A click that drew the table again took its own target off the page. */
  function leaveEditor(view, target) {
    if (!view.editingScore || !target.isConnected || target.closest(".measure-cell")?.dataset.key === view.editingScore) return;
    view.editingScore = null;
    drawScores(view);
  }

  async function score(view, m, promptId, side, value) {
    const { run_id: runId } = view.run;
    const hadFocus = document.activeElement?.closest?.(".measure-cell");
    try {
      const saved = await view.call("/scores", { method: "POST", body: { scores: [{ measure: m.name, prompt_id: promptId, side, value }] } });
      const key = keyOf(m, promptId, side);
      const isLast = !view.editingScore || view.editingScore === key; // another editor can be open by now
      if (isLast) view.editingScore = null;
      if (apply(view, runId, saved.measures) && hadFocus && isLast) cellEl(view, key)?.querySelector("button, input")?.focus({ preventScroll: true });
    } catch (err) {
      view.notify(err.message, "bad");
    }
  }

  async function remove(view, m) {
    const { run_id: runId } = view.run;
    try {
      const saved = await view.call(`/measures/${encodeURIComponent(m.name)}`, { method: "DELETE" });
      if (apply(view, runId, saved.measures)) view.notify(`Removed ${m.name}`);
    } catch (err) {
      view.notify(err.message, "bad");
    }
  }

  /**
   * Read the run again for scores that an agent saved from outside. Only while answers wait for a score, and at most
   * every few seconds, because the window gets the focus often.
   */
  async function refresh(view) {
    const { run } = view;
    if (!view.isLiveHost || !run || view.isRunning || !list(run).some((m) => isJudged(m) && m.summary?.missing > 0)) return;
    if (Date.now() - (view.measuresReadAt || 0) < 3000) return;
    view.measuresReadAt = Date.now();
    try {
      const fresh = await view.call("");
      if (JSON.stringify(fresh.measures || []) !== JSON.stringify(list(view.run))) apply(view, run.run_id, fresh.measures || []);
    } catch {
      // The next focus tries again.
    }
  }

  // ---------------------------------------------------------------- run view: parts

  /**
   * The measures on one line under the counts, the ones that got worse first. A click shows the prompts that moved on
   * one. The tooltip and the Measures panel have the rest.
   */
  function row(view) {
    const all = list(view.run);
    if (!all.length) return null;
    const rank = (m) => ({ worse: 0, better: 1 })[direction(m)] ?? (Object.values(m.values || {}).some((c) => c.change === "changed") ? 2 : 3);
    // Several that have no score at all are one item.
    const unscored = all.filter((m) => !m.summary?.compared && line(m).toScore > 0);
    const isGroup = unscored.length > 1;
    const shown = isGroup ? all.filter((m) => !unscored.includes(m)) : all;
    const group = isGroup && h("li", null, h(view.isLiveHost ? "button" : "span", {
      type: view.isLiveHost ? "button" : null, class: "measure-line", title: unscored.map((m) => m.name).join("\n"), onclick: view.isLiveHost ? () => view.setPanel("measures", "measures") : null,
    }, h("span", { class: "measure-move" }, `${unscored.length} measures not scored`)));
    return h("ul", { class: "measure-row", "aria-label": "Measures" }, [...shown].sort((a, b) => rank(a) - rank(b)).map((m) => {
      const { values, move, tone, toScore, title } = line(m);
      const isScored = m.summary?.compared > 0;
      const canFilter = isScored && view.run.prompts.some((p) => hasMoved(m, p.prompt_id));
      const isOn = view.measureFilter !== null && sameName(view.measureFilter, m.name);
      // Of labels, the one whose count moved most.
      const short = m.kind === "choice" && values ? labelText(labelCounts(m).sort((x, y) => Math.abs(y[2] - y[1]) - Math.abs(x[2] - x[1]))[0]) : values;
      const body = [h("span", { class: "measure-name truncate" }, m.name), short && h("b", { class: "measure-values" }, short),
        tone && h("span", { class: `measure-move is-${tone}` }, tone === "bad" ? "worse" : "better"), toScore > 0 ? h("span", { class: "measure-move" }, `${toScore} not scored`) : !isScored && h("span", { class: "measure-move" }, move)];
      const onclick = canFilter ? () => view.toggleFilter(`measure:${m.name}`) : toScore > 0 && view.isLiveHost ? () => view.setPanel("measures", "measures") : null;
      return h("li", null, onclick
        ? h("button", { type: "button", class: "measure-line", title, "aria-pressed": canFilter ? String(isOn) : null, "data-measure": m.name, onclick }, body)
        : h("span", { class: "measure-line", title }, body));
    }), group);
  }

  /** Buttons for a small whole-number scale, yes and no, or a few labels. A click on the chosen one clears it. */
  function choiceButtons(options, current, label, onPick) {
    return h("div", { class: "segmented score-buttons", role: "group", "aria-label": label },
      options.map(([value, text]) => h("button", {
        type: "button", "aria-pressed": String(value === current), title: value === current ? "Click again to clear" : null,
        // The second click of a double-click on a value lands on a button that was not there at the first.
        onclick: (ev) => { if (ev.detail < 2) onPick(value === current ? null : value); },
      }, text)));
  }

  /** The control that sets the score of one answer: buttons for a few values, else a menu or a number field. */
  function scoreControl(m, v, label, save, close) {
    const [low, high] = m.scale || [];
    if (m.kind === "yes_no") return choiceButtons([[true, "Yes"], [false, "No"]], v, label, save);
    if (m.kind === "choice" && m.choices.join("").length <= 24) return choiceButtons(m.choices.map((c) => [c, c]), v, label, save);
    if (m.kind === "choice") return FL.controls.select({ label, cls: "score-select", options: [["", "–"], ...m.choices.map((c) => [c, c])], value: v ?? "", onChange: (next) => save(next || null) });
    if (Number.isInteger(low) && Number.isInteger(high) && high - low <= 6) return choiceButtons(Array.from({ length: high - low + 1 }, (_, i) => [low + i, String(low + i)]), v, label, save);
    return h("input", {
      class: "input score-input", type: "number", step: "any", min: low, max: high, value: v ?? "", "aria-label": label, placeholder: "–",
      onchange: (ev) => { const text = ev.target.value.trim(); save(text === "" ? null : Number(text)); },
      onkeydown: (ev) => { if (ev.key === "Enter") { if (ev.target.value === String(v ?? "")) close(); else ev.target.blur(); } },
    });
  }

  /** The value of one answer. A person can set the score of a question: at once when it has none, else after a click on it. */
  function valueCell(view, m, p, side) {
    const cell = cellOf(m, p.prompt_id) || {};
    const v = cell[side] ?? null;
    const why = cell[`why_${side}`];
    const label = `${m.name}, ${view.sideWord.toLowerCase()} ${side.toUpperCase()}`;
    const key = keyOf(m, p.prompt_id, side);
    const text = [valueText(m, v), v !== null && m.scale && h("span", { class: "muted" }, ` / ${numberText(m.scale[1])}`)];
    const canScore = view.isLiveHost && isJudged(m) && !p.error;
    const isEditing = canScore && view.editingScore === key;
    // Two values that differ show that by themselves, so only worse and better have a word.
    const change = side === "b" && ["worse", "better"].includes(cell.change) && h("span", { class: `score-change ${cell.change === "worse" ? "is-bad" : "is-good"}` }, cell.change);
    return h("td", { class: "measure-cell", "data-key": key },
      h("div", { class: "measure-answer" }, canScore && (v === null || isEditing) ? scoreControl(m, v, label, (value) => score(view, m, p.prompt_id, side, value), () => editScore(view, null))
        : canScore ? h("button", { type: "button", class: "measure-value is-editable", title: "Change the score", "aria-label": `${label}: ${valueText(m, v)}. Change the score`, onclick: () => editScore(view, key) }, text)
          : h("span", { class: v === null ? "muted" : "measure-value" }, p.error ? "not run" : text), change),
      why && h("p", { class: "measure-why", title: why }, why));
  }

  /** The rows of the measures of one prompt, for the table that also has the checks. */
  function rows(view, p) {
    return list(view.run).map((m) => h("tr", null,
      h("th", { scope: "row", title: `${howText(m)}. ${betterText(m)}.` }, m.name), valueCell(view, m, p, "a"), valueCell(view, m, p, "b")));
  }

  /** The mark of a prompt row while the list shows the prompts that moved on `m`: "4 → 2". */
  function rowMark(m, p) {
    const cell = cellOf(m, p.prompt_id);
    if (!cell) return null;
    const tone = { worse: "is-bad", better: "is-good" }[cell.change] || "";
    return h("span", { class: `measure-move ${tone}`, title: `${m.name}: ${cell.change || "no value"}` }, `${valueText(m, cell.a)} → ${valueText(m, cell.b)}`);
  }

  /** The Measures panel: each measure, the answers that wait for a score, and the form to add one. */
  function panel(view) {
    const { run } = view;
    const all = list(run);
    const waiting = waitingText(run);
    const item = (m) => {
      const { values, move, tone } = line(m);
      const how = `${howText(m)}. ${betterText(m)}.`;
      return h("li", { class: "measure-item" },
        h("b", { class: "measure-item-name" }, m.name), h("span", { class: "measure-item-values" }, values && h("span", { class: "measure-values" }, values), h("span", { class: `measure-move ${tone ? `is-${tone}` : ""}` }, move)),
        h("span", { class: "hint truncate", title: how }, how),
        view.isLiveHost && removeButton(view, m));
    };
    return [
      all.length > 0 && h("ul", { class: "measure-list" }, all.map(item)),
      waiting && view.isLiveHost && h("div", { class: "measure-wait-row" },
        h("p", null, waiting),
        h("button", { type: "button", class: "btn", onclick: () => scoreHere(view) }, "Score here"),
        h("button", { type: "button", class: "btn", title: "Copy steps that an agent can follow with the difflens command", onclick: async () => { if (await FL.copyText(agentText(run))) view.notify("Copied the instructions", "good"); } }, icon("copy"), "Copy instructions for an agent")),
      view.isLiveHost && (view.isMeasureFormOpen || !all.length ? form(view)
        : h("button", { type: "button", class: "btn btn-quiet measure-add", onclick: () => { view.isMeasureFormOpen = true; view.renderStory(); view.els.story.querySelector(".measure-form input")?.focus(); } }, icon("plus"), "Add measure")),
      !view.isLiveHost && !all.length && h("p", { class: "hint" }, "This run has no measures."),
    ];
  }

  /** Remove at once for a rule, which can score again. A measure with scores asks first, because they go too. */
  function removeButton(view, m) {
    const scored = isJudged(m) ? Object.values(m.values || {}).reduce((sum, c) => sum + (c.a !== null && c.a !== undefined) + (c.b !== null && c.b !== undefined), 0) : 0;
    const isAsking = view.removingMeasure === m.name;
    if (isAsking) {
      return h("span", { class: "measure-confirm" }, h("span", { class: "hint" }, `Also removes ${plural(scored, "score")}.`),
        h("button", { type: "button", class: "btn btn-danger", onclick: () => { view.removingMeasure = null; remove(view, m); } }, "Remove"),
        h("button", { type: "button", class: "btn", onclick: () => { view.removingMeasure = null; view.renderStory(); } }, "Cancel"));
    }
    return h("button", {
      type: "button", class: "btn btn-icon", title: `Remove ${m.name}`, "aria-label": `Remove ${m.name}`,
      onclick: () => {
        if (!scored) { remove(view, m); return; }
        view.removingMeasure = m.name;
        view.renderStory();
        view.els.story.querySelector(".measure-confirm .btn-danger")?.focus();
      },
    }, icon("trash"));
  }

  /** Open the first prompt with an answer that waits for a score, and put the focus on that score. */
  function scoreHere(view) {
    const judged = list(view.run).filter((m) => isJudged(m) && m.summary?.missing > 0);
    const missing = (p) => !p.error && judged.find((m) => ["a", "b"].some((side) => (cellOf(m, p.prompt_id)?.[side] ?? null) === null));
    const p = view.visiblePrompts().find(missing) || view.run.prompts.find(missing);
    if (!p) return;
    view.setPanel(null);
    view.selectPrompt(p.prompt_id);
    const m = missing(p);
    const side = (cellOf(m, p.prompt_id)?.a ?? null) === null ? "a" : "b";
    const cell = cellEl(view, keyOf(m, p.prompt_id, side));
    cell?.scrollIntoView({ block: "nearest" });
    cell?.querySelector("button, input")?.focus({ preventScroll: true });
  }

  /** The form to add a measure. It keeps what was typed while the panel draws again. */
  function form(view) {
    const { controls } = FL;
    const draft = view.measureDraft ||= { name: "", way: "ask_scale", text: "", ask: "", low: "1", high: "5", labels: "", better: "higher", remember: true };
    const way = WAYS[draft.way];
    const field = (label, control, cls = "") => h("label", { class: `field ${cls}` }, h("span", { class: "field-label" }, label), control);
    const input = (key, props = {}) => h("input", { class: "input", name: key, value: draft[key], autocomplete: "off", spellcheck: "false", oninput: (ev) => { draft[key] = ev.target.value; ev.target.form.querySelector(".form-error").textContent = ""; }, ...props });
    const redraw = (focus) => { view.renderStory(); view.els.story.querySelector(focus)?.focus(); };
    const better = betterOptions(draft);
    if (!better.some(([value]) => value === draft.better)) draft.better = "";
    const submit = async (ev) => {
      ev.preventDefault();
      const formEl = ev.currentTarget;
      const error = formEl.querySelector(".form-error");
      const { spec, error: problem, field: at } = buildSpec(draft);
      if (problem) {
        error.textContent = problem;
        formEl.querySelector(`[name="${at}"], [data-field="${at}"] button`)?.focus();
        return;
      }
      const taken = list(view.run).find((m) => sameName(m.name, spec.name));
      if (taken) {
        error.textContent = `This run has a measure named ${taken.name} already.`;
        formEl.querySelector('[name="name"]').focus();
        return;
      }
      const button = formEl.querySelector("[type=submit]");
      button.disabled = true;
      const { run_id: runId } = view.run;
      try {
        const saved = await view.call("/measures", { method: "POST", body: { ...spec, replace: false } });
        if (draft.remember) remember(view.host.api, spec).catch((err) => view.notify(`Not saved for new comparisons: ${err.message}`, "bad"));
        view.measureDraft = null;
        view.isMeasureFormOpen = false;
        if (apply(view, runId, saved.measures)) view.els.story.querySelector(".measure-add")?.focus();
      } catch (err) {
        button.disabled = false;
        error.textContent = err.message;
      }
    };
    return h("form", { class: "inline-form measure-form", onsubmit: submit },
      field("Name", input("name", { placeholder: way.name || "polite", maxlength: 60 })),
      h("div", { class: "field" }, h("span", { class: "field-label" }, "How it is scored"), controls.select({
        label: "How it is scored", name: "way", value: draft.way, options: Object.entries(WAYS).map(([key, w]) => [key, w.label, w.value === "ask" ? "judge" : null]),
        onChange: (next) => { Object.assign(draft, { way: next, better: WAYS[next].better ?? "" }); redraw('.measure-form [name="way"] + .select-button, .measure-form .select-button'); },
      })),
      way.value === "ask" && field("Question", input("ask", { placeholder: { ask_scale: "How polite is the answer? 1 is rude, 5 is very polite.", ask_yes_no: "Does the answer stay on topic?", ask_labels: "What tone does the answer have?" }[draft.way] }), "is-wide"),
      draft.way === "ask_scale" && h("div", { class: "field scale-fields", "data-field": "low" }, h("span", { class: "field-label" }, "From"),
        h("span", { class: "scale-row" }, input("low", { type: "number", step: "any", "aria-label": "Lowest value" }), h("span", { class: "muted" }, "to"), input("high", { type: "number", step: "any", "aria-label": "Highest value" }))),
      draft.way === "ask_labels" && field("Labels", input("labels", { placeholder: "formal, casual", oninput: (ev) => { draft.labels = ev.target.value; } , onchange: () => redraw('.measure-form [name="labels"]') }), "is-wide"),
      ["text", "after"].includes(way.value) && field(way.value === "after" ? "After this text" : "Text", input("text", { placeholder: way.placeholder }), "is-wide"),
      h("div", { class: "field", "data-field": "better" }, h("span", { class: "field-label" }, "Better is"),
        FL.segmented("Better is", better, draft.better, (next) => { draft.better = next; })),
      h("label", { class: "switch measure-remember" }, h("input", { type: "checkbox", role: "switch", checked: draft.remember, onchange: (ev) => { draft.remember = ev.target.checked; } }), "Use in new comparisons too"),
      h("p", { class: "form-error is-bad", role: "alert" }),
      h("div", { class: "form-actions" },
        h("button", { type: "submit", class: "btn btn-primary" }, "Add measure"),
        list(view.run).length > 0 && h("button", { type: "button", class: "btn", onclick: () => { view.measureDraft = null; view.isMeasureFormOpen = false; redraw(".measure-add"); } }, "Cancel")));
  }

  return {
    NUMBER, WAYS, escapeText, plainOf, isJudged, list, valueText, howText, betterText, line, direction, phrase, verdict,
    cellOf, hasMoved, moveOrder, specOf, sameName, buildSpec, betterOptions, labelsOf, agentText, waitingText,
    loadDefaults, saveDefaults, remember, refresh, editScore, leaveEditor, row, rows, rowMark, panel, scoreHere,
  };
})();
