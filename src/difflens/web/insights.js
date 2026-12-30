"use strict";

/*
 * What the charts say: the layers of one token, its odds, and the tokens to open first.
 * Pure functions: no DOM, no state. A chart draws what these return, so a headline and its chart always use
 * the same numbers.
 *
 * Load after explainer.js, which owns names, the KL scale, and the sentences about runs, prompts and tokens.
 * A headline is a list of parts: a string, or `{ token }` for a token that the view draws as a chip.
 * Use `plainText(headline)` for `aria-label`.
 */
FL.insights = (() => {
  const { isNum } = FL;
  const { change, explainDivergenceLevel, mixerKind, percent, plainText, promptKl, rankedTokens, summarizeTokenFlip, tokenKl } = FL.explain;

  /** KL that fills a meter or a bar. */
  const KL_FULL = 6;
  /** Tokens below this KL are never a moment. */
  const MOMENT_KL = 0.05;
  /** A push below this many logits is not worth a name. */
  const SMALL_PUSH = 0.1;
  /** Lean curves that stay closer than this count as the same. */
  const SAME_LEAN = 0.05;
  /** Hidden states closer than this (L2 distance / size of A) count as matching. */
  const STATE_MATCH = 0.005;
  const CAVEAT = "Shows where the models differ, not why.";

  // ---------------------------------------------------------------- difference

  /** Level of a KL value. The scale is in explainer.js. This only gives charts one place to call. */
  const level = (kl, opts) => explainDivergenceLevel(kl, opts);

  /** 0 to 1 on one fixed scale, so a short bar means the same thing in every prompt and run. */
  const klFraction = (kl) => (isNum(kl) && kl > 0 ? Math.min(1, Math.sqrt(kl / KL_FULL)) : 0);

  const mean = (values) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : null);

  // ---------------------------------------------------------------- tokens of one prompt

  /** The model that wrote a token, from the prompt that holds it. */
  const writerOf = (tok, run) => ((run?.prompts || []).find((p) => p.lockstep_tokens?.includes(tok))?.lockstep_source === "a" ? "a" : "b");

  /** One token as a headline. `side` is the model that wrote the text, and is looked up if it is left out. */
  function tokenLine(tok, run, { side = writerOf(tok, run) } = {}) {
    const { kind, parts } = summarizeTokenFlip(tok, "A", "B", { side });
    const unsure = kind === "flip" && tok.margin_a < (run?.thresholds?.confident_flip_margin ?? 0.15);
    return unsure ? [...parts, " A had no clear favorite."] : parts;
  }

  /** The first token where the models put different tokens first, as an entry of `rankedTokens`, or null. */
  function firstDisagreement(prompt, run, { skipThink = false } = {}) {
    return rankedTokens(prompt, run).filter((e) => e.isFlip && !(skipThink && e.token.segment === "think"))
      .reduce((first, e) => (!first || e.token.pos < first.token.pos ? e : first), null);
  }

  /**
   * The tokens to open first, at most `limit`: the first disagreement, marked `isFirst`, then the largest
   * differences by KL, the same as the tallest bars of the chart. Without a disagreement, empty when the models
   * are close everywhere.
   */
  function moments(prompt, run, limit = 5, { skipThink = false } = {}) {
    const floor = Math.max(MOMENT_KL, 10 * (run?.noise_floor_kl || 0));
    const make = (entry, isFirst = false) => ({ ...entry, isFirst, change: change(entry.token), headline: tokenLine(entry.token, run, { side: entry.side }) });
    const first = firstDisagreement(prompt, run, { skipThink });
    const picked = first ? [make(first, true)] : [];
    const byKl = rankedTokens(prompt, run).sort((x, y) => y.token.kl - x.token.kl || x.token.pos - y.token.pos);
    for (const entry of byKl) {
      if (picked.length >= limit) break;
      const { token } = entry;
      if (token.kl < floor || (skipThink && token.segment === "think") || token === first?.token) continue;
      picked.push(make(entry));
    }
    return picked;
  }

  const SEGMENTS = { think: "Reasoning", tool: "Tool call", answer: "Answer" };

  /** Neighboring tokens of the same kind, in order. `meanKl` is null if no token in the group was measured. */
  function segments(prompt) {
    const groups = [];
    for (const token of prompt.lockstep_tokens || []) {
      const kind = token.segment || "answer";
      const last = groups[groups.length - 1];
      if (last?.kind === kind) last.tokens.push(token);
      else groups.push({ kind, label: SEGMENTS[kind] || SEGMENTS.answer, tokens: [token] });
    }
    return groups.map((group) => ({ ...group, meanKl: mean(group.tokens.map(tokenKl).filter(isNum)) }));
  }

  /** Whether the reasoning or the answer changed more. Null when the reply has no measured reasoning. */
  function reasoningHeadline(prompt) {
    const tokens = prompt.lockstep_tokens || [];
    const part = (think) => tokens.filter((t) => (t.segment === "think") === think);
    const [think, answer] = [part(true), part(false)].map((list) => mean(list.map(tokenKl).filter(isNum)));
    if (think === null) return null;
    if (!part(false).length) return ["The reply ended before an answer."];
    if (answer === null) return ["The answer could not be measured."];
    const facts = `KL ${FL.kl(think)} and ${FL.kl(answer)}`;
    const [low, high] = [Math.min(think, answer), Math.max(think, answer)];
    if (level(high).step === 0) return [`Reasoning and answer both differ by near zero (${facts}).`];
    if (high < 1.5 * low) return [`Reasoning and answer changed equally (${facts}).`];
    return [`${think > answer ? "Reasoning changed more than the answer" : "The answer changed more than the reasoning"} (${facts}).`];
  }

  // ---------------------------------------------------------------- odds of one token

  /**
   * Rows for the odds card. The first choices of A and B come first, then the highest odds.
   * `probA` or `probB` is null when the token is outside the saved list of that model. Its odds are then at
   * most `limitA` or `limitB`. `restA` and `restB` are the odds of all other tokens.
   * `internals` can be null: every token has an odds card, also before its layers are loaded.
   */
  function choices(tok, internals, run, { limit = 6, side } = {}) {
    const headline = side ? tokenLine(tok, run, { side }) : tokenLine(tok, run);
    if (tokenKl(tok) === null) return { headline, isValid: false, rows: [], limitA: null, limitB: null, restA: null, restB: null };
    const rows = new Map();
    const row = (id, text) => rows.get(id) || rows.set(id, { id, text, probA: null, probB: null, source: null }).get(id);
    const saved = (side) => (tok[`top_k_${side}`]?.length ? tok[`top_k_${side}`]
      : [{ token_id: tok[`top1_id_${side}`], token_text: tok[`top1_text_${side}`], prob: tok[`top1_prob_${side}`] }]);
    const [listA, listB] = [saved("a"), saved("b")];
    for (const c of listA) row(c.token_id, c.token_text).probA = c.prob;
    for (const c of listB) row(c.token_id, c.token_text).probB = c.prob;
    for (const c of internals?.top_k_delta || []) Object.assign(row(c.token_id, c.token_text), { probA: c.prob_a, probB: c.prob_b, source: c });
    const written = row(tok.token_id, tok.token_text);
    written.probA ??= tok.prob_a;
    written.probB ??= tok.prob_b;
    const rank = (r) => (r.id === tok.top1_id_a ? 3 : r.id === tok.top1_id_b ? 2 : Math.max(r.probA || 0, r.probB || 0));
    const shown = [...rows.values()].sort((x, y) => rank(y) - rank(x)).slice(0, limit)
      .map((r) => ({ ...r, isTopA: r.id === tok.top1_id_a, isTopB: r.id === tok.top1_id_b, isWritten: r.id === tok.token_id }));
    const rest = (key) => Math.max(0, 1 - shown.reduce((sum, r) => sum + (r[key] || 0), 0));
    return {
      headline, isValid: true, rows: shown,
      limitA: Math.min(...listA.map((c) => c.prob)), limitB: Math.min(...listB.map((c) => c.prob)),
      restA: rest("probA"), restB: rest("probB"),
    };
  }

  // ---------------------------------------------------------------- layers of one token

  /** Layer counts and hidden sizes. Older runs only have them in preflight. */
  function shapes(internals, run) {
    const info = (side) => run?.preflight?.[`model_${side}`] || {};
    const shape = {
      layersA: internals.num_layers_a ?? info("a").num_hidden_layers ?? null,
      layersB: internals.num_layers_b ?? info("b").num_hidden_layers ?? null,
      hiddenA: info("a").hidden_size ?? null,
      hiddenB: info("b").hidden_size ?? null,
    };
    const differ = (a, b) => a !== null && b !== null && a !== b;
    // The engine has no cosine for vectors of different sizes. It stores null, and older runs stored 0.
    const shift = internals.residual_shift || [];
    const noCosine = shift.length > 0 && shift.every((r) => r.cosine_sim === null || r.cosine_sim === 0);
    const layersDiffer = Boolean(internals.layer_count_mismatch) || differ(shape.layersA, shape.layersB);
    const hiddenDiffers = differ(shape.hiddenA, shape.hiddenB) || noCosine;
    return { ...shape, layersDiffer, hiddenDiffers, aligned: !layersDiffer && !hiddenDiffers };
  }

  /** Why the hidden states of the two models cannot be compared, as a sentence without its period. */
  const hiddenMismatch = ({ hiddenA, hiddenB }) => (hiddenA !== null && hiddenB !== null && hiddenA !== hiddenB
    ? `A has hidden size ${hiddenA} and B has ${hiddenB}` : "The models have different hidden sizes");

  /** Why the layers of the two models do not line up, as a sentence without its period. */
  function mismatch(shape) {
    const { layersA, layersB } = shape;
    if (!shape.layersDiffer) return hiddenMismatch(shape);
    return layersA !== null && layersB !== null && layersA !== layersB
      ? `A has ${layersA} layers and B has ${layersB}` : "The models have different layer counts";
  }

  /** What every layer view needs: the token and the prompt of these internals, the shapes, and the names. */
  function context(internals, run) {
    const prompt = (run?.prompts || []).find((p) => p.prompt_id === internals.prompt_id) || null;
    const side = prompt?.lockstep_source === "a" ? "a" : "b";
    const token = (side === (internals.side || "b") && prompt?.lockstep_tokens?.find((t) => t.pos === internals.token_pos)) || null;
    // When both models chose the same token, `token_b` is B's second choice and not what B chose.
    const rowB = (internals.top_k_delta || []).find((r) => r.token_id === internals.token_b_id);
    const sameChoice = token ? !token.is_rank1_flip : Boolean(rowB) && rowB.rank_b !== null && rowB.rank_b !== 1;
    return { token, side, sameChoice, unreliable: Boolean(prompt?.has_non_finite_logits), shape: shapes(internals, run) };
  }

  const UNRELIABLE = ["Invalid numbers (NaN or Inf) on this prompt."];

  /** Share of the two compared tokens that goes to B's token. 0.5 is no preference. */
  const lean = (gap) => 1 / (1 + Math.exp(-Math.max(-500, Math.min(500, gap))));

  /**
   * How each model leans between the two compared tokens, layer by layer.
   *
   * `kind` is "split", "same", "unclear", "not_aligned", "unreliable", "unavailable" or "empty". Draw the chart
   * by default only if `comparable`. `split` is the index into `points` of the engine's split layer
   * (`inflection_layer`), or -1. `splitLayer` is the number of that layer, or null: this is the layer to mark.
   * `mover` is the model that moved most at the engine's largest step (`largest_step_layer`), or null. `widest` is
   * the index where the curves are furthest apart. `reason` is the engine's own text if the layers could not be read.
   * Only the layer counts must match: the lens compares token logits, which do not depend on the hidden size.
   */
  function leans(internals, run) {
    const { shape, sameChoice, unreliable } = context(internals, run);
    const [A, B] = [{ token: internals.token_a_text }, { token: internals.token_b_text }];
    const points = (internals.lens_available === false ? [] : internals.delta_logit_lens || [])
      .map((p) => {
        const gapA = p.logit_a_token_b - p.logit_a_token_a;
        const gapB = p.logit_b_token_b - p.logit_b_token_a;
        return { layer: p.layer, gapA, gapB, leanA: lean(gapA), leanB: lean(gapB), delta: p.delta_logit_diff, source: p };
      })
      .filter((p) => isNum(p.gapA) && isNum(p.gapB));
    const gapAt = (p) => Math.abs(p.leanB - p.leanA);
    const widest = points.reduce((best, p, i) => (gapAt(p) > gapAt(points[best]) ? i : best), 0);
    const view = (kind, headline, extra = {}) => ({
      kind, headline, comparable: ["split", "same", "unclear"].includes(kind), points, tokenA: A.token, tokenB: B.token,
      split: -1, splitLayer: null, mover: null, widest, sameChoice, shape, reason: null, ...extra,
    });

    if (internals.lens_available === false) {
      return view("unavailable", ["The layers of this model type cannot be read."], { reason: internals.lens_unavailable_reason || null });
    }
    if (!points.length) return view("empty", ["No layers were saved for this token."]);
    if (unreliable) return view("unreliable", UNRELIABLE);
    if (shape.layersDiffer) return view("not_aligned", [`${mismatch(shape)}, so their layers do not line up.`]);
    if (sameChoice) {
      return view("same", gapAt(points[widest]) < SAME_LEAN ? ["No split. The two lines stay close at every layer."]
        : [`No split. The models are furthest apart at layer ${points[widest].layer}.`]);
    }

    // The split layer is the engine's, the same as in the CLI. Saved runs get it when they load.
    const last = points[points.length - 1];
    const toward = (gap) => (gap < 0 ? A : B);
    const indexOf = (layer) => (isNum(layer) ? points.findIndex((p) => p.layer === layer) : -1);
    const [splitAt, stepAt] = [indexOf(internals.inflection_layer), indexOf(internals.largest_step_layer)];
    // What each model did at the layer of the largest step, from the layer before it. It can differ from the split.
    let step = [];
    let mover = null;
    if (stepAt > 0) {
      const [before, here] = [points[stepAt - 1], points[stepAt]];
      const [dA, dB] = [here.gapA - before.gapA, here.gapB - before.gapB];
      const where = stepAt === splitAt ? `At layer ${here.layer} itself` : `The largest change is at layer ${here.layer}`;
      // The chart shows shares, and a share near 100% hardly moves when the logits do.
      const isFlat = [before.leanA, before.leanB, here.leanA, here.leanB].every((v) => Math.max(v, 1 - v) >= 0.97);
      step = [` ${where}: A moves ${FL.num(Math.abs(dA), 1)} logits toward `, toward(dA), ` and B ${FL.num(Math.abs(dB), 1)} toward `, toward(dB), ".",
        isFlat ? " Both shares are near 100% there, so the lines look flat." : ""];
      mover = Math.abs(dA) >= Math.abs(dB) ? "a" : "b";
    }
    if (splitAt >= 0) {
      // "Favors" only for a clear share at the last layer. Under 60% of the two tokens, the side only leans.
      const verb = (gap) => (Math.max(lean(gap), 1 - lean(gap)) < 0.6 ? "leans slightly to " : "favors ");
      return view("split", [`Split at layer ${points[splitAt].layer}: from there on, A ${verb(last.gapA)}`, toward(last.gapA), ` and B ${verb(last.gapB)}`, toward(last.gapB), ".", ...step],
        { split: splitAt, splitLayer: points[splitAt].layer, mover });
    }
    if (last.gapA * last.gapB >= 0) return view("unclear", ["No split. At the last layer both favor ", toward(last.gapA), "."]);
    return view("unclear", ["No clear split. At the last layer the gap between the models is too small to count."]);
  }

  /**
   * How much more each part of each layer pushes B toward B's token than the same part pushes A, in logits.
   * It is B's push minus A's push, so it shows where the models differ, not what one model does. Above zero is
   * toward B's token.
   *
   * `kind` is "pushes", "small", "not_aligned", "unreliable", "unavailable" or "empty". Draw the chart by default
   * only if `comparable`. `top` has at most two parts to label: `{ index, layer, slot, name, value }`, where `slot`
   * is "mixer" or "mlp". `kinds` and `hasMlp` are for the legend. Pure state-space models store 0 for every MLP.
   */
  function pushes(internals, run) {
    const { shape, unreliable } = context(internals, run);
    const available = internals.dla_available !== false && internals.lens_available !== false;
    const layers = (available ? internals.block_dla || [] : []).map((p) => {
      const { key, name } = mixerKind(p, run);
      return { layer: p.layer, mixer: p.attn_delta_logit ?? 0, mlp: p.mlp_delta_logit ?? 0, total: p.total_delta_logit ?? 0, kind: { key, name, label: name.charAt(0).toUpperCase() + name.slice(1) } };
    });
    const view = (kind, headline, extra = {}) => ({
      kind, headline, comparable: ["pushes", "small"].includes(kind), layers,
      kinds: [...new Map(layers.map((l) => [l.kind.key, l.kind])).values()], hasMlp: layers.some((l) => l.mlp !== 0),
      top: [], net: layers.reduce((sum, l) => sum + l.total, 0), shape, reason: null, ...extra,
    });

    // Before the check on `available`: runs from an older engine have a false error for models of different depth.
    // The parts push token logits, so only the layer counts must match, as for the lens.
    if (shape.layersDiffer) return view("not_aligned", [`${mismatch(shape)}, so their layers do not line up.`]);
    if (!available) return view("unavailable", ["The parts of each layer cannot be read for this token."], { reason: internals.dla_unavailable_reason || internals.lens_unavailable_reason || null });
    if (!layers.length) return view("empty", ["No layer parts were saved for this token."]);
    if (unreliable) return view("unreliable", UNRELIABLE);

    const parts = layers.flatMap((l, index) => [
      { index, layer: l.layer, slot: "mixer", name: l.kind.name, value: l.mixer },
      { index, layer: l.layer, slot: "mlp", name: "MLP", value: l.mlp },
    ]).filter((p) => p.value !== 0).sort((x, y) => Math.abs(y.value) - Math.abs(x.value));
    const top = parts.slice(0, 2).filter((p) => Math.abs(p.value) >= SMALL_PUSH);
    if (!top.length) return view("small", ["No layer stands out."]);
    const toB = (p) => p.value > 0;
    const chip = (p) => ({ token: toB(p) ? internals.token_b_text : internals.token_a_text });
    const [first, second] = top;
    const part = (p) => `layer ${p.layer} ${p.name}`;
    const size = (p) => `${FL.num(Math.abs(p.value), 1)} logits`;
    const lead = `Largest difference: ${part(first)} pushes B ${size(first)} more toward `;
    const headline = !second ? [lead, chip(first), " than it pushes A."]
      : toB(first) === toB(second) ? [`Largest differences: ${part(first)} and ${part(second)} push B more toward `, chip(first), " than they push A."]
        : [lead, chip(first), ` than it pushes A. ${part(second).replace(/^l/, "L")} pushes B more toward `, chip(second), "."];
    return view("pushes", headline, { top });
  }

  const apart = (v) => (v < 0.001 ? "less than 0.1%" : `${(v * 100).toFixed(1)}%`);

  const lateDrift = (layer, peak) => `Within ${STATE_MATCH * 100}% through layer ${layer}, then up to ${apart(peak)} apart`;

  /**
   * Distance between the hidden states of A and B after each layer, as a share of the size of A's.
   *
   * `kind` is "matched", "late", "apart", "not_aligned", "unreliable" or "empty". Draw the chart only if
   * `comparable`. `matchedThrough` is the last layer up to which the states match, or null. `peak` is the
   * largest distance over all layers, or null.
   */
  function drift(internals, run) {
    const { shape, unreliable } = context(internals, run);
    const shift = internals.residual_shift || [];
    const comparable = shift.length > 0 && shape.aligned && !unreliable;
    const points = shift.map((r) => ({ layer: r.layer, distance: comparable && r.norm_a > 0 ? r.l2_delta / r.norm_a : null, cosine: comparable ? r.cosine_sim ?? null : null, source: r }));
    const view = (kind, headline, matchedThrough = null, peak = null) => ({ kind, headline, comparable, points, matchedThrough, peak, shape });

    if (!shift.length) return view("empty", ["No internal state was saved for this token."]);
    if (unreliable) return view("unreliable", UNRELIABLE);
    if (!shape.aligned) return view("not_aligned", [`${shape.hiddenDiffers ? hiddenMismatch(shape) : mismatch(shape)}, so their internal states cannot be compared.`]);
    const known = points.filter((p) => p.distance !== null);
    if (!known.length) return { ...view("empty", ["The internal state of this token cannot be compared."]), comparable: false };
    const firstApart = points.findIndex((p) => p.distance === null || p.distance > STATE_MATCH);
    const peak = Math.max(...known.map((p) => p.distance));
    if (firstApart < 0) return view("matched", [`Within ${STATE_MATCH * 100}% at every layer.`], points[points.length - 1].layer, peak);
    if (firstApart > 0) {
      const last = points[firstApart - 1].layer;
      return view("late", [`${lateDrift(last, peak)}.`], last, peak);
    }
    const [first, last] = [known[0], known[known.length - 1]];
    const ends = known.length > 1 ? `, ${apart(last.distance)} at layer ${last.layer}` : "";
    return view("apart", [`${apart(first.distance)} apart at layer ${first.layer}${ends}.`], null, peak);
  }

  /**
   * The short summary of one token's internals, made from the same views as the charts.
   *
   * `kind` is "located", "unclear", "no_change", "not_aligned", "not_available" or "unreliable". `text` is `where`
   * and `how` as one string, and `parts` is the same text with token chips. Always show `caveat` with it.
   * If `sameChoice`, never draw an arrow from token A to token B: `token_b` is only B's second choice.
   */
  function summarizeInternals(internals, run) {
    const { token, sameChoice } = context(internals, run);
    const [A, B] = [{ token: internals.token_a_text }, { token: internals.token_b_text }];
    const seen = leans(internals, run);
    const result = (kind, where, how) => {
      const parts = how.length ? [...where, " ", ...how] : where;
      return { kind, where: plainText(where), how: plainText(how), text: plainText(parts), parts, caveat: CAVEAT, sameChoice, splitLayer: seen.splitLayer, mover: seen.mover };
    };
    if (seen.kind === "unreliable") return result("unreliable", UNRELIABLE, []);

    const saved = (internals.top_k_delta || []).find((r) => r.token_id === internals.token_a_id);
    const [pa, pb] = [token?.top1_prob_a ?? saved?.prob_a, token?.top1_prob_b ?? saved?.prob_b];
    const odds = isNum(pa) && isNum(pb) ? ` (${percent(pa)} and ${percent(pb)})` : "";
    const outcome = sameChoice ? ["Both chose ", A, `${odds}.`] : ["A favored ", A, " and B favored ", B, "."];
    if (seen.kind === "not_aligned") return result("not_aligned", outcome, seen.headline);
    if (!seen.comparable) return result("not_available", outcome, seen.headline);

    const states = drift(internals, run);
    if (sameChoice) {
      const how = states.kind === "matched" ? states.headline
        : states.kind === "late" ? [`Internal state: ${lateDrift(states.matchedThrough, states.peak).toLowerCase()}.`]
          : states.kind === "apart" ? ["Their internal states differ, but the choice does not."] : [];
      return result("no_change", outcome, how);
    }
    const lead = states.matchedThrough === null ? [] : [`Internal state is within ${STATE_MATCH * 100}% through layer ${states.matchedThrough}. `];
    const push = pushes(internals, run);
    const how = push.kind === "unavailable" ? [] : push.comparable ? push.headline : [];
    return result(seen.kind === "unclear" ? "unclear" : "located", [...lead, ...seen.headline], how);
  }

  return {
    KL_FULL, level, klFraction,
    moments, firstDisagreement, segments, reasoningHeadline, tokenLine, choices,
    leans, pushes, drift, summarizeInternals,
    // The same functions as in explainer.js, so chart code needs only this namespace.
    change, plainText, promptKl, tokenKl,
  };
})();
