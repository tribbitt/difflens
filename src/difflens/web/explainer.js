"use strict";

/*
 * Plain-English text about runs, prompts, checks, tokens and setup, and the one scale for KL.
 * Pure functions: no DOM, no network, no clock. The live app and the offline report both load this file.
 *
 * Load after core.js. insights.js builds on this file and owns the sentences about layers.
 * Every function returns plain strings or parts, so callers can only add them as text nodes. Parts are a list
 * of strings and `{ token }` items, which a view draws as token chips.
 * Each sentence states what the data shows. Do not add a claim here that a field does not support.
 */
FL.explain = (() => {
  const { diffText, isNum, kl: klNumber, modelName, plural, tokenText } = FL;

  // ---------------------------------------------------------------- limits

  /** KL at or below this is treated as no difference. The engine uses the same lower limit. */
  const KL_FLOOR = 0.001;
  const KL_TINY = 0.1;
  const KL_STRONG = 1;
  /** The engine stores this exact KL for a token where a model gave NaN or Inf (`_NON_FINITE_KL_SENTINEL`). */
  const INVALID_KL = 100;
  /** Two probabilities closer than this count as the same confidence. */
  const SAME_ODDS = 0.1;
  /** Word overlap at or above this counts as a small edit. */
  const SMALL_EDIT = 0.8;
  const FEW_PROMPTS = 10;
  const MAX_TAKEAWAYS = 4;

  // ---------------------------------------------------------------- words

  const count = (list, test) => list.reduce((n, item) => n + (test(item) ? 1 : 0), 0);
  const every = (n) => (n === 1 ? "the only prompt" : n === 2 ? "both prompts" : `all ${n} prompts`);
  const share = (k, total) => (k === total ? every(total) : `${k} of ${total} prompts`);
  const clean = (text) => String(text ?? "").replace(/\s+/g, " ").trim();
  const upper = (text) => text.charAt(0).toUpperCase() + text.slice(1);
  const joined = (list) => (list.length < 2 ? list.join("") : `${list.slice(0, -1).join(", ")} and ${list[list.length - 1]}`);

  function clip(text, max) {
    const line = clean(text);
    if (line.length <= max) return line;
    const cut = line.slice(0, max - 1);
    const space = cut.lastIndexOf(" ");
    return `${cut.slice(0, space > max * 0.6 ? space : cut.length)}…`;
  }

  /** Whole percent. Never shows 0% or 100%, because the engine rounds and the true value is in between. */
  function percent(p) {
    if (!isNum(p)) return "–";
    if (p < 0.01) return "<1%";
    if (p > 0.99) return ">99%";
    return `${Math.round(p * 100)}%`;
  }

  const STOP_TOKEN = /^(<\|(im_end|endoftext|eot_id|end_of_text|end|eom_id|return)\|>|<\/s>|<eos>|<end_of_turn>|<｜end▁of▁sentence｜>)$/;

  /** A token as words. A line break or a stop token does not read well inside quotes. */
  function tokenName(text) {
    const raw = String(text ?? "");
    if (raw === "") return "an empty token";
    if (STOP_TOKEN.test(raw)) return `the stop token ${raw}`;
    if (/^\s+$/.test(raw)) {
      const breaks = (raw.match(/\n/g) || []).length;
      if (breaks) return breaks === 1 ? "a line break" : `${breaks} line breaks`;
      return raw.includes("\t") ? "a tab" : plural(raw.length, "space");
    }
    return `"${raw.trim()}"`;
  }

  /** Parts as one string. Shows hidden spaces when they are the only difference between two tokens. */
  function plainText(parts) {
    const tokens = [...new Set(parts.filter((part) => typeof part !== "string").map((part) => part.token))];
    const isShared = (token) => tokens.some((other) => other !== token && tokenName(other) === tokenName(token));
    return parts.map((part) => (typeof part === "string" ? part : isShared(part.token) ? `"${tokenText(part.token)}"` : tokenName(part.token))).join("");
  }

  /** Short names for the two models. Falls back to the full name, then to the role. */
  function names(run) {
    const refs = [run?.model_a, run?.model_b];
    const full = refs.map((ref) => modelName(ref?.raw));
    // Rows of the run list have no `kind`, so read a Hugging Face name from its shape.
    const isHub = (ref) => (ref?.kind ? ref.kind === "hf_hub" : /^[\w.-]+\/[\w.-]+$/.test(ref?.raw || "") && !/^[.~]/.test(ref.raw)) || /\/snapshots\//.test(ref?.raw || "");
    const short = refs.map((ref, i) => (isHub(ref) ? full[i].split("/").pop() : full[i]));
    const usable = (pair) => pair[0] && pair[1] && pair[0] !== pair[1];
    const [a, b] = usable(short) ? short : usable(full) ? full : ["Model A", "Model B"];
    return { a, b };
  }

  /** First words of the prompt, for lists. The ID is not a title. */
  function promptTitle(p, max = 64) {
    const messages = p.original_prompt?.messages || [];
    const last = [...messages].reverse().find((m) => m.role === "user");
    return clip(last?.content || p.prompt_text, max) || p.prompt_id;
  }

  // ---------------------------------------------------------------- answers

  const sameText = (p) => clean(p.text_a) === clean(p.text_b);

  const overlaps = new WeakMap(); // the word diff is slow for long answers, and lists ask for it often

  /** Share of words that both answers have in the same order, from 0 to 1. */
  function overlap(p) {
    const [a, b] = [p.text_a ?? "", p.text_b ?? ""];
    const known = overlaps.get(p);
    if (known && known.a === a && known.b === b) return known.value;
    const words = (text) => (text.match(/[\p{L}\p{N}_]+/gu) || []).length;
    const total = words(a) + words(b);
    const shared = total && diffText(a, b).reduce((n, [op, text]) => n + (op === "=" ? words(text) : 0), 0);
    const value = total ? (2 * shared) / total : Number(sameText(p));
    overlaps.set(p, { a, b, value });
    return value;
  }

  /**
   * The phrase that an answer repeats until its end, or null. The engine only reports a loop after about
   * 100 characters, so short runs need this.
   */
  function repeatedPhrase(text) {
    const words = String(text ?? "").match(/\S+/g) || [];
    for (let size = 1; size <= 12; size++) {
      let run = 0;
      while (run + size < words.length && words[words.length - 1 - run] === words[words.length - 1 - run - size]) run++;
      const covered = run + size;
      if (run === 0 || covered < Math.max(9, 3 * size) || covered < words.length * 0.4) continue;
      const unit = words.slice(words.length - covered, words.length - covered + size).join(" ");
      if (/[\p{L}\p{N}]/u.test(unit)) return unit;
    }
    return null;
  }

  /** How one answer ended. `kind` is "stopped", "cut", "loop" or "unknown". `text` follows a model name. */
  function ending(p, side) {
    const reason = p[`stop_reason_${side}`];
    const tokens = p[`token_count_${side}`];
    const phrase = repeatedPhrase(p[`text_${side}`]);
    if (phrase) return { kind: "loop", text: `got stuck repeating "${clip(phrase, 48)}"`, phrase };
    if (reason === "loop") return { kind: "loop", text: "got stuck in a loop" };
    const exact = p.lockstep_source !== "none" && tokens > 0; // results files only have estimated token counts
    if (reason === "eos") return { kind: "stopped", text: exact ? `stopped by itself after ${plural(tokens, "token")}` : "stopped by itself" };
    if (reason === "max_tokens") return { kind: "cut", text: exact ? `kept writing until the ${tokens}-token limit` : "kept writing until its token limit" };
    return { kind: "unknown", text: "ended for an unknown reason" };
  }

  // ---------------------------------------------------------------- checks

  /**
   * One check in words. `asks` is the rule, `failed` follows a model name, and `bothFailed` stands alone.
   * `spec` is null for results files, which only carry pass or fail.
   */
  function explainCheck(spec, outcome) {
    const name = outcome?.name || spec?.name || spec?.type || "unnamed";
    const value = (spec?.type === "regex" ? spec.pattern || spec.value : spec?.value || spec?.pattern) ?? "";
    const length = outcome?.detail?.match(/len=(\d+)/)?.[1];
    const make = (asks, failed, bothFailed) => ({ name, asks, failed, bothFailed });
    switch (spec?.type) {
      case "json": return make("Writes valid JSON", "did not write valid JSON", "neither model wrote valid JSON");
      case "contains": return make(`Mentions "${value}"`, `never mentions "${value}"`, `neither model mentions "${value}"`);
      case "not_contains": return make(`Does not say "${value}"`, `says "${value}", which this check forbids`, `both models say "${value}", which this check forbids`);
      case "regex": return make(`Matches the pattern ${value}`, `does not match the pattern ${value}`, `neither model matches the pattern ${value}`);
      case "exact_match": return make(`Is exactly "${clip(value, 40)}"`, `is not exactly "${clip(value, 40)}"`, `neither model wrote exactly "${clip(value, 40)}"`);
      case "stop_reason": {
        const why = outcome?.detail === "stop_reason=loop" ? "got stuck in a loop" : "did not stop before the token limit";
        return make("Stops by itself", why, "neither model stopped by itself");
      }
      case "max_length": return make(`Stays within ${value || 500} characters`, `wrote ${length ?? "too many"} characters, over the limit of ${value || 500}`, `both models wrote more than ${value || 500} characters`);
      case "min_length": return make(`Has at least ${value || 1} characters`, `wrote only ${length ?? "a few"} characters, under the minimum of ${value || 1}`, `both models wrote fewer than ${value || 1} characters`);
      default: return make(`Passes the check "${name}"`, `failed the check "${name}"`, `both models failed the check "${name}"`);
    }
  }

  /** Every check of a prompt with its result for both models. `a` and `b` are null where a check did not run. */
  function checkRows(p) {
    const specs = p.original_prompt?.checks || [];
    const listed = [...new Set([...(p.checks_a || []), ...(p.checks_b || [])].map((c) => c.name))];
    return listed.map((name) => {
      const a = (p.checks_a || []).find((c) => c.name === name) || null;
      const b = (p.checks_b || []).find((c) => c.name === name) || null;
      const spec = specs.find((c) => (c.name || c.type) === name) || null;
      const failing = [b, a].find((c) => c && !c.passed);
      return { ...explainCheck(spec, failing || b || a), a: a ? a.passed : null, b: b ? b.passed : null, detail: failing?.detail || "" };
    });
  }

  // ---------------------------------------------------------------- KL

  /** KL of a token, or null if a model gave NaN or Inf there. Read `kl` of a token only through this. */
  const tokenKl = (t) => (isNum(t?.kl) && t.kl !== INVALID_KL ? t.kl : null);

  /** Mean KL of a prompt, or null if it was not measured or is not reliable. */
  function promptKl(p, { skipThink = false } = {}) {
    if (p.lockstep_source === "none" || !p.lockstep_tokens?.length || p.has_non_finite_logits) return null;
    const mean = skipThink && isNum(p.think_mean_kl) ? p.answer_mean_kl : p.mean_kl;
    return isNum(mean) ? mean : null;
  }

  // The first two steps have no tint. If "Tiny nudge" had one, a normal run would color almost every token.
  const LEVELS = [
    { key: "identical", step: 0, label: "Practically identical", shortLabel: "Identical", tintClass: "", detail: "The predictions match so closely that the difference does not matter." },
    { key: "tiny", step: 1, label: "Tiny nudge", shortLabel: "Tiny", tintClass: "", detail: "The odds moved a little. The top choice almost never changes at this size." },
    { key: "noticeable", step: 2, label: "Noticeable shift", shortLabel: "Noticeable", tintClass: "is-moderate", detail: "The odds clearly moved. The top choice sometimes changes." },
    { key: "strong", step: 3, label: "Strong disagreement", shortLabel: "Strong", tintClass: "is-large", detail: "The models give very different odds for the next token." },
    { key: "different", step: 4, label: "Completely different choice", shortLabel: "Different", tintClass: "is-extreme", detail: "Model A had a clear favorite, and Model B put another token first." },
  ];
  const UNMEASURED = { key: "unmeasured", step: null, label: "Not measured", shortLabel: "Not measured", tintClass: "is-unknown", detail: "This comparison has no per-token scores.", kl: null, klText: "–" };
  const INVALID = { key: "invalid", step: null, label: "Invalid numbers", shortLabel: "Invalid", tintClass: "is-unknown", detail: "A model gave NaN or Inf here, so its odds are not real.", kl: null, klText: "–" };

  /**
   * A KL value in words. This is the only KL scale in the app. `step` is 0 to 4 (use it for `data-level`), or
   * null when there is no usable number. Pass `token` to describe one token: a high KL alone does not mean
   * that the choice changed, so the top step needs a confident flip. Do not pass it for a mean.
   */
  function explainDivergenceLevel(value, { token = null, noiseFloor = 0 } = {}) {
    if ((value === null || value === undefined) && !token) return { ...UNMEASURED };
    if (!isNum(value) || value === INVALID_KL) return { ...INVALID };
    let level = LEVELS[3];
    if (value <= Math.max(noiseFloor || 0, KL_FLOOR)) level = LEVELS[0];
    else if (value < KL_TINY) level = LEVELS[1];
    else if (value < KL_STRONG) level = LEVELS[2];
    else if (token?.is_confident_flip) level = LEVELS[4];
    const sameTop = token && !token.is_rank1_flip && level.step === 3;
    return { ...level, ...(sameTop && { detail: "Both models put the same token first, but with very different confidence." }), kl: value, klText: `KL ${klNumber(value)}` };
  }

  /** The level of a whole prompt, from its mean KL. */
  function promptLevel(p, run, options) {
    if (p.has_non_finite_logits) return { ...INVALID };
    return explainDivergenceLevel(promptKl(p, options), { noiseFloor: run?.noise_floor_kl });
  }

  // ---------------------------------------------------------------- tokens

  /** What changed at a token: "flip" (other first choice), "same_choice" (same one, other odds), "same" or "unknown". */
  function change(t) {
    if (tokenKl(t) === null) return "unknown";
    if (t.is_rank1_flip) return "flip";
    return Math.abs(t.top1_prob_a - t.top1_prob_b) < SAME_ODDS ? "same" : "same_choice";
  }

  /** One token as parts. `side` is the model that wrote the text (`lockstep_source`). */
  function tokenParts(tok, nameA, nameB, side) {
    const at = `At token ${tok.pos + 1}, `;
    const [a, b] = [{ token: tok.top1_text_a }, { token: tok.top1_text_b }];
    const [pa, pb] = [percent(tok.top1_prob_a), percent(tok.top1_prob_b)];
    const kind = change(tok);
    if (kind === "unknown") return { kind, parts: [`${at}a model gave invalid numbers (NaN or Inf), so its odds are not real.`] };
    if (kind === "same") return { kind, parts: [`${at}both models expected `, a, ` (${pa} and ${pb}).`] };
    if (kind === "same_choice") {
      const unsure = tok.top1_prob_a < tok.top1_prob_b ? nameA : nameB;
      return { kind, parts: [`${at}both models expected `, a, `, but ${unsure} was less sure (${nameA} ${pa}, ${nameB} ${pb}).`] };
    }
    // "chose" is only true for the model that wrote the text, and only if it took its top choice.
    const act = (own, id, part, p) => {
      if (side !== own || tok.token_id !== id) return ["expected ", part, ` (${p})`];
      return STOP_TOKEN.test(part.token) ? [`chose to stop (${p})`] : ["chose ", part, ` (${p})`];
    };
    return { kind, parts: [`${at}${nameA} `, ...act("a", tok.top1_id_a, a, pa), `, but ${nameB} `, ...act("b", tok.top1_id_b, b, pb), "."] };
  }

  /** One token in words, as `{ kind, text, parts }`. `kind` is the result of `change`. */
  function summarizeTokenFlip(tok, nameA = "Model A", nameB = "Model B", { side = "b" } = {}) {
    const { kind, parts } = tokenParts(tok, nameA, nameB, side);
    return { kind, text: plainText(parts), parts };
  }

  /**
   * The measured tokens of a prompt, most important first. Same order as `_select_top_n_candidates` in the
   * engine, so tokens with saved internals (`isReady`) come first.
   */
  function rankedTokens(p, run) {
    const side = p.lockstep_source === "a" ? "a" : "b";
    const score = (t) => (t.is_confident_flip ? 1000 : t.is_rank1_flip ? 200 : 0) + 10 * t.kl;
    return (p.lockstep_tokens || [])
      .filter((t) => tokenKl(t) !== null)
      .sort((x, y) => score(y) - score(x) || x.pos - y.pos)
      .map((token) => {
        const ref = `${p.prompt_id}.${side}.t${token.pos}`;
        return { token, ref, side, isFlip: Boolean(token.is_rank1_flip), isReady: Boolean(p.internals?.[ref]), level: explainDivergenceLevel(token.kl, { token, noiseFloor: run?.noise_floor_kl }) };
      });
  }

  /** How often both models put the same token first. Easier to read than a flip count. Null without scores. */
  function agreement(p) {
    const tokens = p.lockstep_tokens || [];
    if (!tokens.length) return null;
    const measured = tokens.filter((t) => tokenKl(t) !== null);
    const [total, lost] = [measured.length, tokens.length - measured.length];
    const same = count(measured, (t) => !t.is_rank1_flip);
    if (!total) return { same, total, lost, text: "The numbers for this answer are invalid, so no token could be compared." };
    const tail = lost ? ` ${plural(lost, "more token")} could not be compared.` : "";
    return { same, total, lost, text: `The models agreed on the next token ${same} of ${total} times.${tail}` };
  }

  /** What both models read while they were scored. Needed when the chat formats differ. */
  function lockstepContext(p, run) {
    if (p.lockstep_source === "none" || !p.lockstep_tokens?.length) return null;
    const n = names(run);
    const [writer, reader] = p.lockstep_source === "a" ? [n.a, n.b] : [n.b, n.a];
    const base = `${writer} wrote this text. DiffLens then asked both models, at each token, what they expected next.`;
    if (p.rendered_prompt_match !== false) return base;
    return `${base} Here both read the prompt in ${writer}'s format, so the token that ${reader} expected can differ from what it wrote on its own.`;
  }

  /** How the chat format differs between the models, or null if both read the same text. */
  function formatNote(p, run) {
    if (p.rendered_prompt_match !== false) return null;
    const n = names(run);
    // Tags that the user wrote are part of the prompt and not of the format.
    const written = [p.prompt_text, ...(p.original_prompt?.messages || []).map((m) => m.content)].join("\n");
    const tags = (text) => [...new Set(String(text ?? "").match(/<\|[^|>\n]*\|>|<\/?[a-z_]+>|\[\/?INST\]/g) || [])].filter((tag) => !written.includes(tag));
    const [a, b] = [tags(p.rendered_prompt_a), tags(p.rendered_prompt_b)];
    const size = `${plural(p.prompt_token_count_a, "token")} for ${n.a}, ${p.prompt_token_count_b} for ${n.b}`;
    const oneSided = (tagged, plain, tag) => `${tagged} read this prompt inside chat tags such as ${tag}. ${plain} read the plain text (${size}).`;
    if (b.length && !a.length) return oneSided(n.b, n.a, b[0]);
    if (a.length && !b.length) return oneSided(n.a, n.b, a[0]);
    return `The two models read this prompt in different formats (${size}).`;
  }

  const PURE_SSM = /^(mamba2?|falcon_mamba)$/;
  const HYBRID = /jamba|zamba|bamba|nemotron_h|hybrid|recurrent_gemma|lfm2|falcon_h1|granitemoehybrid/;
  const MIXERS = { attn: "attention", ssm: "state-space block", recurrent: "recurrent block" };

  /**
   * The block that moves information between tokens in one layer. Hybrid models change it per layer.
   * `key` is "attn", "ssm", "recurrent" or "mixed". "mixed" means that the models differ or the kind is unknown.
   */
  function mixerKind(point, run) {
    const known = [...new Set([point?.component_kind_a, point?.component_kind_b].filter(Boolean))];
    let key = known.length === 1 ? known[0] : "mixed";
    if (!known.length) {
      // Runs saved before component kinds were recorded only have the model type.
      const types = [run?.preflight?.model_a?.model_type, run?.preflight?.model_b?.model_type].filter(Boolean);
      if (types.length && types.every((t) => PURE_SSM.test(t))) key = "ssm";
      else if (!types.some((t) => PURE_SSM.test(t) || HYBRID.test(t))) key = "attn";
    }
    return MIXERS[key] ? { key, name: MIXERS[key] } : { key: "mixed", name: "sequence block" };
  }

  /** Name of the block that moves information between tokens in one layer, for use inside a sentence. */
  const mixerName = (point, run) => mixerKind(point, run).name;

  // ---------------------------------------------------------------- prompts

  const STATUS = {
    unreliable: { label: "Invalid numbers", tone: "bad" },
    broke: { label: "Broke", tone: "bad" },
    fixed: { label: "Fixed", tone: "good" },
    both_failed: { label: "Both failed", tone: "warn" },
    changed: { label: "Changed", tone: "change" },
    same: { label: "Same", tone: "neutral" },
  };

  /** Outcome of one prompt. `_prompt_outcome` in storage.py uses the same rules for the run list. */
  function promptStatus(p) {
    const key = p.has_non_finite_logits ? "unreliable"
      : { "pass->fail": "broke", "fail->pass": "fixed", "fail->fail": "both_failed" }[p.check_delta]
        || (sameText(p) ? "same" : "changed");
    return { key, ...STATUS[key] };
  }

  /** A check that A passed and B failed inside a prompt that both failed. `check_delta` does not show it. */
  const lostCheck = (p, rows = checkRows(p)) => (p.check_delta === "fail->fail" && !(p.k_samples > 1) && rows.find((r) => r.a === true && r.b === false)) || null;

  /** One sentence on where inside the models a token was decided. Null if insights.js is not loaded. */
  function insideText(internals, run) {
    const inside = internals && FL.insights?.summarizeInternals(internals, run);
    if (!inside) return null;
    return ["located", "unclear"].includes(inside.kind) ? inside.where : inside.how;
  }

  /** What changed on one prompt. `text` is one sentence. `details` has up to three more. */
  function summarizePrompt(p, run) {
    const n = names(run);
    const status = promptStatus(p);
    const rows = checkRows(p);
    const [endA, endB] = [ending(p, "a"), ending(p, "b")];
    const sampled = p.k_samples > 1 && isNum(p.pass_count_a) && isNum(p.pass_count_b);
    const rates = sampled ? ` (${n.a} passed ${p.pass_count_a} of ${p.k_samples} tries, ${n.b} ${p.pass_count_b})` : "";
    const failedOnly = (side, other) => rows.find((r) => r[side] === false && r[other] !== false) || rows.find((r) => r[side] === false);
    const loopNote = status.key === "broke" && endB.kind === "loop" && endA.kind !== "loop" ? ` It ${endB.text}.` : "";
    const endsDiffer = endA.kind !== endB.kind && endA.kind !== "unknown" && endB.kind !== "unknown";
    let text;
    if (status.key === "unreliable") {
      const who = { a: n.a, b: n.b, both: "Both models" }[p.non_finite_side] || "A model";
      text = `${who} gave invalid numbers (NaN or Inf) here, so do not trust the scores for this prompt.`;
    } else if (status.key === "broke") {
      const why = failedOnly("b", "a");
      text = `${n.a} passed this prompt, but ${n.b} ${sampled || !why ? "failed it" : why.failed}${rates}.${loopNote}`;
    } else if (status.key === "fixed") {
      const why = failedOnly("a", "b");
      text = `${n.b} passed this prompt, but ${n.a} ${sampled || !why ? "failed it" : why.failed}${rates}.`;
    } else if (status.key === "both_failed") {
      const shared = rows.find((r) => r.a === false && r.b === false);
      const lost = lostCheck(p, rows);
      text = lost ? `Both models failed this prompt, but ${n.b} also lost a check that ${n.a} passed: it ${lost.failed}.`
        : `${upper(!sampled && shared ? shared.bothFailed : "both models failed")}${rates}, so this prompt does not show which is better.`;
    } else if (status.key === "same") {
      text = `Both models wrote the same answer${p.lockstep_source !== "none" ? ` (${plural(p.token_count_b, "token")})` : ""}.`;
    } else {
      const passed = p.check_delta === "pass->pass" ? "Both passed, but" : "The answers differ:";
      text = endsDiffer ? `${passed} ${n.a} ${endA.text}, and ${n.b} ${endB.text}.`
        : p.check_delta === "pass->pass" ? "Both passed the checks, but with different answers."
          : overlap(p) >= SMALL_EDIT ? "The answers differ by only a few words."
            : "The models wrote different answers. This prompt has no checks to say which is better.";
    }

    const details = [];
    const top = rankedTokens(p, run)[0] || null;
    if (status.key !== "unreliable") {
      if (endsDiffer && status.key !== "changed" && !loopNote) details.push(`${n.a} ${endA.text}, and ${n.b} ${endB.text}.`);
      if (top?.isFlip) {
        details.push(`Biggest disagreement: ${summarizeTokenFlip(top.token, n.a, n.b, { side: top.side }).text.replace(/^At/, "at")}`);
        const inside = insideText(p.internals?.[top.ref], run);
        if (inside) details.push(inside);
      } else if (top) {
        const mean = promptLevel(p, run);
        details.push(`The models never disagreed on the next token. Average difference: ${mean.label.toLowerCase()} (${mean.klText}).`);
      }
    }
    return { status, title: promptTitle(p), text, details, top, note: p.sample_caution || null };
  }

  // ---------------------------------------------------------------- setup

  /**
   * Preflight findings in words. `scope` says why it matters: "blocks" stops the run, "comparison" can change
   * the outputs with no change in the weights, "training" matters outside this run, and "speed" is about loading.
   */
  const FINDINGS = {
    CHECKPOINT_NOT_FOUND: ["blocks", (m) => `${m} was not found`, "There is no model at this path. Check for a typo, or choose the folder again."],
    CHECKPOINT_INVALID_FORMAT: ["blocks", (m) => `${m} is not a model DiffLens can load`, "The folder needs a config.json with weights, or a LoRA adapter."],
    AMBIGUOUS_LOCAL_PATH_AS_HUB: ["blocks", (m) => `${m} could be a folder or a Hugging Face name`, "Use the full folder path, or check the Hugging Face name."],
    HF_HUB_UNVERIFIED_OFFLINE: ["speed", (m) => `${m} was not checked on Hugging Face`, "DiffLens could not reach the Hub, so it checks this model when the run starts."],
    FSDP_UNMERGED: ["blocks", (m) => `${m} is still split into training shards`, "Merge the FSDP shards into one checkpoint first."],
    DEEPSPEED_UNMERGED: ["blocks", (m) => `${m} is still split into training shards`, "Merge the DeepSpeed shards into one checkpoint first."],
    SAFETENSORS_CORRUPT: ["blocks", (m) => `${m} has a damaged weight file`, "The file did not save or download fully. Copy or download it again."],
    MISSING_SHARD_FILES: ["blocks", (m) => `${m} is missing weight files`, "The index lists files that are not in the folder. Copy the missing files."],
    LORA_NOOP_ADAPTER: ["blocks", (m) => `The adapter in ${m} does nothing`, "Its weights or its scale are zero, so both models would give the same output. Check that training updated the adapter."],
    LORA_BASE_MISMATCH: ["comparison", () => "The adapter was trained on a different base model", "Changes can come from the base model and not from the adapter. Compare the adapter with the base it was trained on."],
    CHAT_TEMPLATE_MISMATCH: ["comparison", (m, r) => (r?.model_a?.has_chat_template === false ? "Only Model B uses a chat format" : r?.model_b?.has_chat_template === false ? "Only Model A uses a chat format" : "The models use different chat formats"),
      "One model reads your prompt inside chat tags that the other does not get. This alone can cause large differences, even with the same weights."],
    EOS_TOKEN_DRIFT: ["comparison", () => "The models stop on different tokens", "One model can stop early or keep writing because of this setting, not because of what it learned."],
    VOCAB_SIZE_MISMATCH: ["comparison", () => "The models have different vocabularies", "DiffLens compares the tokens that both models have. Tokens that only one model has are counted apart."],
    DOUBLE_BOS_HAZARD: ["training", (m) => `${m} can get two start tokens`, "DiffLens handles this. Your own serving code can still add the start token twice, which lowers quality."],
    PAD_EQUALS_EOS_WARNING: ["training", (m) => `${m} uses one token for padding and for stopping`, "This does not affect the comparison. If you fine-tuned this model, it may not have learned when to stop."],
    LORA_HOT_SWAP_ELIGIBLE: ["speed", () => "Both models can share one copy of the base", "DiffLens loads the base once and switches the adapter, which uses about half the memory."],
    LORA_HOT_SWAP_DISABLED: ["speed", () => "The models load as two full copies", "The adapters cannot share one base, so the run needs more memory. The results are the same."],
    VRAM_ESTIMATE_UNKNOWN: ["speed", (m) => `The memory needed for ${m} is unknown`, "The run can fail if the GPU is nearly full. Load one model at a time if you are not sure."],
    VRAM_INSUFFICIENT: ["blocks", () => "There is not enough GPU memory", "Free some memory, or use one of the options below."],
    GPU_NOT_FOUND: ["blocks", () => "That GPU does not exist", "Choose another GPU in Advanced options."],
    SSH_UNREACHABLE: ["blocks", () => "DiffLens cannot reach the remote machine", "Check that you can connect to it with ssh from this computer."],
    CROSS_HOST_REFUSED: ["blocks", () => "The models are on different machines", "Both models must be on the same machine. Copy one of them."],
  };

  /** One preflight finding in words. An unknown code falls back to the message from the engine. */
  function explainFinding(finding, report) {
    const who = { a: "Model A", b: "Model B" }[finding.side] || "a model";
    const entry = FINDINGS[finding.code];
    const scope = finding.severity === "fatal" ? "blocks" : entry?.[0] === "blocks" ? "comparison" : entry?.[0] || "comparison";
    return { code: finding.code, scope, title: entry ? upper(entry[1](who, report)) : finding.message, meaning: entry ? entry[2] : finding.fix_hint || "", raw: finding.message, fix: finding.fix_hint || "" };
  }

  const SCOPES = [["blocks", "Fix before you run"], ["comparison", "Can change your results"], ["training", "For your training"], ["speed", "How it will run"]];

  /** The setup check in one headline, with its findings in groups. Empty groups are left out. */
  function summarizePreflight(report) {
    if (!report) return { tone: "neutral", headline: "Choose two models. DiffLens checks the files, the chat format, and memory. Nothing loads yet.", groups: [], counts: { blocks: 0, comparison: 0, training: 0, speed: 0 } };
    const memory = report.vram_error && { code: report.vram_error.error_code, severity: "fatal", side: "both", message: report.vram_error.message };
    const findings = [...(report.findings || []), memory].filter(Boolean).map((f) => explainFinding(f, report));
    const groups = SCOPES.map(([scope, title]) => ({ scope, title, findings: findings.filter((f) => f.scope === scope) }));
    const counts = Object.fromEntries(groups.map((g) => [g.scope, g.findings.length]));
    const [tone, headline] = counts.blocks ? ["bad", `${plural(counts.blocks, "thing")} to fix first`]
      : report.ok === false ? ["bad", "The setup check failed"]
        : counts.comparison ? ["warn", `Ready, with ${plural(counts.comparison, "thing")} to know`]
          : ["neutral", "Ready"];
    return { tone, headline, groups: groups.filter((g) => g.findings.length), counts };
  }

  /** Setup differences that can change the outputs with no change in the weights. */
  function setupDifferences(run) {
    const codes = new Set((run.preflight?.findings || []).map((f) => f.code));
    const formatted = (run.prompts || []).some((p) => p.rendered_prompt_match === false);
    return [
      codes.has("CHAT_TEMPLATE_MISMATCH") && formatted && "chat format",
      codes.has("EOS_TOKEN_DRIFT") && "stop token",
      codes.has("VOCAB_SIZE_MISMATCH") && "vocabulary",
      codes.has("LORA_BASE_MISMATCH") && "base model",
    ].filter(Boolean);
  }

  // ---------------------------------------------------------------- runs

  /** Headline of a run that did not complete, for the run view and the run list. */
  function unfinishedHeadline(status, done, planned, broke) {
    const total = Math.max(planned || 0, done);
    const soFar = broke ? ` ${broke} broke so far.` : "";
    if (status === "failed") return "The run failed";
    if (status === "cancelled") return `Cancelled after ${done} of ${plural(total, "prompt")}.${soFar}`;
    if (status === "completed") return "This run has no prompt results";
    if (done) return `${done} of ${plural(total, "prompt")} done.${soFar}`;
    return status === "queued" ? "Waiting to start" : "Waiting for the first prompt";
  }

  /**
   * Level, tone, one-line headline, and two to four takeaways for a run. A takeaway with a `promptId` opens
   * that prompt. The first rule that fits sets the level. "good" is only for a check that was fixed.
   */
  function summarizeRun(run) {
    const prompts = run.prompts || [];
    const n = names(run);
    const total = prompts.length;
    const by = Object.fromEntries(Object.keys(STATUS).map((key) => [key, []]));
    for (const p of prompts) by[promptStatus(p).key].push(p);
    const counts = Object.fromEntries(Object.entries(by).map(([key, list]) => [key, list.length]));
    const done = (level, tone, headline, takeaways) => ({ level, tone, headline, takeaways, counts, names: n });
    const takeaway = (kind, text, p = null) => ({ kind, text, promptId: p?.prompt_id ?? null });

    if (run.status !== "completed" || !total) {
      const headline = unfinishedHeadline(run.status, total, run.coverage?.total_prompts || run.progress?.total_prompts, counts.broke);
      const failed = run.status === "failed";
      return done("unfinished", failed ? "bad" : "neutral", (failed && run.error?.message) || headline, []);
    }

    // An invalid prompt can also have a broken check, so count those from the checks and not from the status.
    const broke = prompts.filter((p) => p.check_delta === "pass->fail");
    const checked = prompts.filter((p) => p.check_delta && p.check_delta !== "none");
    const passedA = count(checked, (p) => p.check_delta.startsWith("pass"));
    const different = prompts.filter((p) => !sameText(p));
    const quiet = prompts.every((p) => (promptKl(p) || 0) <= Math.max(run.noise_floor_kl || 0, KL_FLOOR));

    let level;
    let tone;
    let headline;
    if (counts.unreliable) {
      [level, tone, headline] = ["unreliable", "bad", `The scores for ${share(counts.unreliable, total)} are invalid (NaN or Inf)`];
    } else if (broke.length) {
      [level, tone, headline] = ["regression", "bad", `${n.b} broke ${broke.length === passedA ? every(passedA) : `${broke.length} of the ${passedA} prompts`} that ${n.a} passed`];
    } else if (checked.length && counts.both_failed === checked.length) {
      [level, tone, headline] = ["all_failing", "warn", `Both models failed ${checked.length === total ? every(total) : checked.length === 1 ? "the only checked prompt" : `all ${checked.length} checked prompts`}, so this run cannot say which is better`];
    } else if (counts.fixed) {
      [level, tone, headline] = ["behavior_changed", "good", `${n.b} fixed ${plural(counts.fixed, "prompt")} and broke none`];
    } else if (different.some((p) => overlap(p) < SMALL_EDIT)) {
      [level, tone, headline] = ["behavior_changed", "change", `${n.b} answered ${share(different.length, total)} differently`];
    } else if (different.length) {
      [level, tone, headline] = ["minor_shift", "neutral", `${n.b} changed only a few words, on ${share(different.length, total)}`];
    } else if (!quiet) {
      [level, tone, headline] = ["minor_shift", "neutral", `${n.b} gave the same answers, with small shifts in confidence`];
    } else {
      [level, tone, headline] = ["identical", "neutral", `${n.b} gave the same answers as ${n.a} on ${share(total, total)}`];
    }

    const list = [];
    if (counts.unreliable) {
      list.push(takeaway("unreliable", `${summarizePrompt(by.unreliable[0], run).text} Look for a broken merge or a number format that overflows.`, by.unreliable[0]));
      if (broke.length) list.push(takeaway("broke", `${n.b} also failed ${broke.length} of the ${plural(passedA, "prompt")} that ${n.a} passed.`, broke[0]));
    } else {
      for (const p of broke.slice(0, 2)) list.push(takeaway("broke", `On "${promptTitle(p, 44)}": ${summarizePrompt(p, run).text}`, p));
    }
    if (!checked.length) {
      list.push(takeaway("checks", "No checks ran, so this run shows what changed but not which model is better."));
    } else if (!broke.length) {
      const failing = by.both_failed[0];
      const reason = failing && checkRows(failing).find((r) => r.a === false && r.b === false);
      const none = counts.fixed ? "" : "No prompt went from pass to fail. ";
      list.push(takeaway("checks", failing
        ? `${none}Both models failed ${counts.both_failed} of ${plural(checked.length, "checked prompt")}${reason ? `: on "${promptTitle(failing, 44)}", ${reason.bothFailed}` : ""}.`
        : passedA ? `${n.b} passed every prompt that ${n.a} passed.` : `${n.a} passed none of the checked prompts.`, failing));
      const lost = prompts.find((p) => lostCheck(p));
      if (lost) list.push(takeaway("lost_check", `On "${promptTitle(lost, 44)}", ${n.b} lost a check that ${n.a} passed: it ${lostCheck(lost).failed}.`, lost));
    }
    const others = prompts.filter((p) => !broke.includes(p)).map((p) => ({ p, a: ending(p, "a"), b: ending(p, "b") }));
    const ends = others.find((o) => o.b.kind === "loop" && o.a.kind !== "loop") || others.find((o) => [o.a.kind, o.b.kind].sort().join() === "cut,stopped");
    if (ends) list.push(takeaway("ending", `On "${promptTitle(ends.p, 44)}", ${n.a} ${ends.a.text}, and ${n.b} ${ends.b.text}.`, ends.p));
    const setup = setupDifferences(run);
    if (setup.length) list.push(takeaway("setup", `The models also differ in ${joined(setup)}. That alone can change the answers, so do not credit every change to training.`));
    if (level === "identical" && run.model_b?.is_lora && run.preflight?.model_b?.lora_b_max_abs > 0) {
      list.push(takeaway("adapter", "The adapter's weights are not zero, but its effect on these prompts is too small to measure. If you expected a change, check the training."));
    }
    const cut = count(prompts, (p) => ending(p, "a").kind === "cut" && ending(p, "b").kind === "cut");
    if (cut) {
      const limit = run.mode === "results_diff" || !run.sampling?.max_new_tokens ? "their token limit" : `the ${run.sampling.max_new_tokens}-token limit`;
      list.push(takeaway("cut", `Both models were cut off at ${limit} on ${share(cut, total)}, so any later difference is not shown.`));
    }
    if (total < FEW_PROMPTS) list.push(takeaway("coverage", `This is based on ${plural(total, "prompt")}. Run a larger prompt set before you decide.`));
    if (list.length < 2) list.push(takeaway("coverage", "Long conversations and topics outside this prompt set were not tested."));
    return done(level, tone, headline, list.slice(0, MAX_TAKEAWAYS));
  }

  /**
   * Level, tone and headline for a row of the run list, which has counts and no prompts. The levels are those
   * of `summarizeRun`, plus "unknown" for a row without `outcomes`. `difference` is the level of the prompt
   * with the largest mean KL. A row cannot see how small an edit is, so small edits count as changed. Its headline
   * has one count, because "changed" here leaves out the prompts that both models failed, and the run view counts them.
   */
  function summarizeRunRow(row) {
    const n = names({ model_a: { raw: row.model_a }, model_b: { raw: row.model_b } });
    const c = row.outcomes || null;
    const measured = row.status === "completed" && row.mode !== "results_diff"; // results files store 0, which is not a score
    const difference = explainDivergenceLevel(measured ? row.top_kl : null, { noiseFloor: row.noise_floor_kl });
    const done = (level, tone, headline) => ({ level, tone, headline, names: n, difference });
    const finished = c ? Object.values(c).reduce((sum, k) => sum + k, 0) : 0;
    const finishedSoFar = Math.max(finished, row.progress?.completed_prompts || 0);
    // Runs saved before `regressions_total` existed load with 0 there, and `outcomes` counts an invalid prompt only
    // as unreliable. The largest count is the one that knows.
    const broke = Math.max(c?.broke || 0, row.regressions_total || 0, row.guard_regressions || 0);
    const total = finished || row.total_prompts || 0;
    const invalid = c?.unreliable || row.non_finite_prompts || 0;

    if (row.status !== "completed" || !total) {
      return done("unfinished", row.status === "failed" ? "bad" : "neutral", unfinishedHeadline(row.status, finishedSoFar, row.total_prompts || row.progress?.total_prompts, broke));
    }
    if (invalid) return done("unreliable", "bad", `Invalid numbers on ${share(invalid, total)}${broke ? `, and ${broke} broke` : ""}`);
    if (broke) return done("regression", "bad", `Broke ${share(broke, total)}`);
    if (!c) return done("unknown", "neutral", "Open the run to see what changed");
    if (c.both_failed === total) return done("all_failing", "warn", `Both models failed ${every(total)}`);
    if (c.fixed) return done("behavior_changed", "good", `Fixed ${share(c.fixed, total)}, broke none`);
    if (c.same === total) {
      return difference.step > 0 ? done("minor_shift", "neutral", "Same answers, with small shifts in confidence")
        : done("identical", "neutral", `Same answers on ${every(total)}`);
    }
    const count = c.both_failed ? `, ${c.both_failed} failed in both` : c.changed ? `, ${c.changed} changed` : `: ${c.same} the same`;
    const moved = c.changed || difference.step > 0;
    return done(moved ? "behavior_changed" : "identical", moved ? "change" : "neutral", `Nothing broke${count}`);
  }

  // ---------------------------------------------------------------- help text

  /** Text of the "?" cards. `technical` is the name that experts and the CLI use. */
  const GLOSSARY = {
    token: { title: "Token", text: "The unit a model reads and writes: a word, a piece of a word, or a symbol.", technical: "Token" },
    lockstep: { title: "Token by token", text: "One model's text is fixed. At each token, DiffLens asks both models what they expected next. Both see the same words, so the comparison is fair.", technical: "Lockstep, teacher forcing" },
    answers: { title: "Answers", text: "What each model wrote on its own. One early difference can lead to a very different answer, so small changes can look large here.", technical: "Free-run generation" },
    kl: { title: "Difference level", text: "How different the two models' odds for the next token are. 0 is the same. It can be high when both still choose the same token, if one is much less sure.", technical: "KL divergence, KL(A‖B)" },
    floor: { title: "Practically identical", text: "DiffLens treats a KL of 0.001 or less as no difference.", technical: "Noise floor" },
    disagreement: { title: "Disagreement", text: "The models put different tokens first. It counts as strong when model A had a clear favorite.", technical: "Rank-1 flip, confident flip" },
    xray: { title: "X-ray", text: "What happens inside both models at one token. It shows where a difference is visible. It does not prove what caused it.", technical: "Internals, observational evidence" },
    layers: { title: "Layer chart", text: "What the model would choose if it stopped after each layer. Early layers are a rough guide, because the model is not finished there.", technical: "Logit lens, delta logit lens" },
    split: { title: "Split", text: "The first layer from which the two models lean toward different tokens, and stay that way until the last layer.", technical: "Sign change in the logit lens gap" },
    blocks: { title: "Blocks", text: "Each layer has a part that moves information between tokens (attention or a state-space block), and usually an MLP that works on one token. This shows how much each one pushed.", technical: "Direct logit attribution (DLA)" },
    state: { title: "Internal state", text: "The running notes that each layer reads and adds to. Far apart means that the models work differently at that point.", technical: "Residual stream" },
    logit: { title: "Logit", text: "The raw score behind a probability. +1 makes a token about 2.7 times as likely compared with the other token.", technical: "Logit" },
    keep: { title: "Must keep working", text: "Things that your change should not break. A new failure here is the most serious result.", technical: "tag: guard" },
    improve: { title: "Should improve", text: "Things that your change is meant to make better.", technical: "tag: target" },
    setup: { title: "Setup check", text: "DiffLens reads the model files before it loads them, to find problems that would make the comparison fail or mislead.", technical: "Preflight" },
    chat_format: { title: "Chat format", text: "Tags that a chat model wraps around your prompt. A model that was not trained on them can answer very differently.", technical: "Chat template" },
    stop_token: { title: "Stop token", text: "The special token a model writes when it is done.", technical: "EOS token" },
    adapter: { title: "Adapter", text: "A small set of changes on top of a base model.", technical: "LoRA" },
  };

  /** One line under a section title while Guide Mode is on. Warnings do not go here, because they always show. */
  const GUIDE_NOTES = {
    story: "DiffLens gave both models the same prompts, then compared what they wrote.",
    prompts: "Most important first: broken prompts, then unexpected changes.",
    answers: "What each model wrote on its own.",
    checks: "Rules that each answer must pass. They come from your prompt set.",
    tokens: "Both models read the same text. The stronger the color, the more their odds for the next token differ.",
    moments: "These are the tokens where the models differ most. Pick one to look inside.",
    inside: "Models build each choice in layers. This shows where the two models part.",
    odds: "The tokens that each model thought most likely here, and how much it wanted each one.",
    layers: "Each line is one model. A higher line leans more toward the token at the top.",
    blocks: "Each bar is one part of a layer. It points up or down to the token that it pushes toward.",
    state: "0% means the models have the same internal state at that layer.",
    setup: "DiffLens checks both models before anything loads, so problems show up now and not in the results.",
  };

  return {
    GLOSSARY, GUIDE_NOTES,
    names, promptTitle, percent, tokenName, plainText,
    overlap, repeatedPhrase, ending, checkRows,
    tokenKl, promptKl, explainDivergenceLevel, promptLevel,
    change, summarizeTokenFlip, rankedTokens, agreement, lockstepContext, formatNote, mixerKind, mixerName,
    promptStatus, summarizePrompt,
    explainFinding, summarizePreflight,
    summarizeRun, summarizeRunRow,
  };
})();
