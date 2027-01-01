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

  /** KL at or below this counts as near zero. The engine uses the same lower limit. */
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
  const answersDiffer = (k, total) => (total === 1 ? "The answers differ" : k < total ? `${k} of ${total} answers ${k === 1 ? "differs" : "differ"}` : total === 2 ? "Both answers differ" : `All ${total} answers differ`);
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

  /**
   * Names for the two models, by the one rule of FL.modelName, so the picker, the sidebar and the run view agree.
   * Falls back to the role when a model has no name.
   */
  function names(run) {
    // Each name with the other at hand, so two models with the same short name each get the part that differs.
    const [rawA, rawB] = [run?.model_a?.raw, run?.model_b?.raw];
    const [a, b] = [modelName(rawA, rawB), modelName(rawB, rawA)];
    return a && b ? { a, b } : roles(run);
  }

  /** "Model A" and "Model B", or "File A" and "File B" for a run of two eval files. */
  const roles = (run) => (run?.mode === "results_diff" ? { a: "File A", b: "File B" } : { a: "Model A", b: "Model B" });

  /** Names for sentences: those of `names`, or "Model A" and "Model B" when both sides have the same name. */
  function speakers(run) {
    const n = names(run);
    return n.a === n.b ? roles(run) : n;
  }

  /** First words of the prompt, for lists. The ID is not a title. */
  function promptTitle(p, max = 64) {
    const messages = p.original_prompt?.messages || [];
    const last = [...messages].reverse().find((m) => m.role === "user");
    return clip(last?.content || p.prompt_text, max) || p.prompt_id;
  }

  // ---------------------------------------------------------------- answers

  /**
   * Results about the answers of one prompt, kept per prompt object. Lists ask for them often, and they read every
   * character of long answers. A refreshed run has new objects, and `inputs` catches text that changed in place.
   */
  const memos = new WeakMap();
  function memo(p, key, inputs, compute) {
    let box = memos.get(p);
    if (!box) memos.set(p, (box = {}));
    const known = box[key];
    if (known && known.inputs.every((v, i) => v === inputs[i])) return known.value;
    const value = compute();
    box[key] = { inputs, value };
    return value;
  }

  /** Let `to`, a newer copy of the prompt `from`, use the results kept for `from`. `memo` checks them against its text. */
  function adoptMemos(from, to) {
    if (from !== to && memos.has(from) && !memos.has(to)) memos.set(to, memos.get(from));
  }

  const SPACE = /\s/;

  /**
   * Whether two texts are equal when each run of spaces counts as one space and the ends are trimmed, the same as
   * `clean(a) === clean(b)`. It stops at the first difference and copies nothing, because answers can be long.
   */
  function sameWords(a, b) {
    const [x, y] = [String(a ?? ""), String(b ?? "")];
    const skip = (text, k) => { while (k < text.length && SPACE.test(text[k])) k++; return k; };
    let [i, j] = [skip(x, 0), skip(y, 0)];
    while (i < x.length && j < y.length) {
      const [sx, sy] = [SPACE.test(x[i]), SPACE.test(y[j])];
      if (sx !== sy) return skip(x, i) === x.length && skip(y, j) === y.length;
      if (sx) [i, j] = [skip(x, i), skip(y, j)];
      else if (x[i++] !== y[j++]) return false;
    }
    return skip(x, i) === x.length && skip(y, j) === y.length;
  }

  const sameText = (p) => memo(p, "same", [p.text_a, p.text_b], () => p.text_a === p.text_b || sameWords(p.text_a, p.text_b));

  /** Share of words that both answers have in the same order, from 0 to 1. */
  function overlap(p) {
    const [a, b] = [p.text_a ?? "", p.text_b ?? ""];
    return memo(p, "overlap", [a, b], () => {
      const words = (text) => (text.match(/[\p{L}\p{N}_]+/gu) || []).length;
      const total = words(a) + words(b);
      const shared = total && diffText(a, b).reduce((n, [op, text]) => n + (op === "=" ? words(text) : 0), 0);
      return total ? (2 * shared) / total : Number(sameText(p));
    });
  }

  /**
   * The phrase that an answer repeats until its end, or null. It names the loop, and it finds a short one that the
   * engine did not report. Only for an answer that did not stop on its own: a list or a table can repeat on purpose.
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
    const isOpenEnded = reason === "loop" || reason === "max_tokens";
    const phrase = isOpenEnded && memo(p, `loop_${side}`, [p[`text_${side}`]], () => repeatedPhrase(p[`text_${side}`]));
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
    const length = lengthOf(outcome);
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
      default:
        // Eval files carry their own pass or fail, which DiffLens reads as this one check.
        if (name === "jsonl_passed") return make("Marked as passed in the file", "is marked as failed in the file", "both are marked as failed in their files");
        return make(`Passes the check "${name}"`, `failed the check "${name}"`, `both models failed the check "${name}"`);
    }
  }

  /** The number of characters that a check on the length found, or null. */
  const lengthOf = (outcome) => outcome?.detail?.match(/len=(\d+)/)?.[1] ?? null;

  /** Every check of a prompt with its result for both models. `a` and `b` are null where a check did not run. */
  function checkRows(p) {
    const specs = p.original_prompt?.checks || [];
    const listed = [...new Set([...(p.checks_a || []), ...(p.checks_b || [])].map((c) => c.name))];
    return listed.map((name) => {
      const a = (p.checks_a || []).find((c) => c.name === name) || null;
      const b = (p.checks_b || []).find((c) => c.name === name) || null;
      const spec = specs.find((c) => (c.name || c.type) === name) || null;
      const failing = [b, a].find((c) => c && !c.passed);
      return { ...explainCheck(spec, failing || b || a), a: a ? a.passed : null, b: b ? b.passed : null, detail: failing?.detail || "", length_a: lengthOf(a), length_b: lengthOf(b) };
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
  // Each text says what the number is, and no more: "Identical" is only for a KL of exactly 0.
  const LEVELS = [
    { key: "near_zero", step: 0, label: "Near zero", shortLabel: "Near zero", tintClass: "", detail: "The odds differ, but by less than the noise floor." },
    { key: "tiny", step: 1, label: "Tiny nudge", shortLabel: "Tiny", tintClass: "", detail: "The odds moved a little." },
    { key: "noticeable", step: 2, label: "Noticeable shift", shortLabel: "Noticeable", tintClass: "is-moderate", detail: "The odds clearly moved." },
    { key: "strong", step: 3, label: "Strong difference", shortLabel: "Strong", tintClass: "is-large", detail: "The models give very different odds for the next token." },
  ];
  const IDENTICAL = { ...LEVELS[0], key: "identical", label: "Identical", shortLabel: "Identical", detail: "The odds are the same." };
  const UNMEASURED = { key: "unmeasured", step: null, label: "Not measured", shortLabel: "Not measured", tintClass: "is-unknown", detail: "This comparison has no per-token scores.", kl: null, klText: "–" };
  const INVALID = { key: "invalid", step: null, label: "Invalid numbers", shortLabel: "Invalid", tintClass: "is-unknown", detail: "A model gave NaN or Inf here, so its odds are not real.", kl: null, klText: "–" };

  /**
   * A KL value in words. This is the only KL scale in the app. `step` is 0 to 3, or null when there is no usable
   * number. The level is only about the odds. Whether the models put different tokens first is a separate fact
   * (a disagreement, `is_rank1_flip`). Pass `token` to describe one token, so the detail can say both.
   */
  function explainDivergenceLevel(value, { token = null, noiseFloor = 0 } = {}) {
    if ((value === null || value === undefined) && !token) return { ...UNMEASURED };
    if (!isNum(value) || value === INVALID_KL) return { ...INVALID };
    let level = LEVELS[3];
    if (value <= 0) level = IDENTICAL;
    else if (value <= Math.max(noiseFloor || 0, KL_FLOOR)) level = LEVELS[0];
    else if (value < KL_TINY) level = LEVELS[1];
    else if (value < KL_STRONG) level = LEVELS[2];
    const detail = token && level.step === 3 && (token.is_rank1_flip
      ? "The models give very different odds, and put different tokens first."
      : "Both models put the same token first, but with very different confidence.");
    return { ...level, ...(detail && { detail }), kl: value, klText: `KL ${klNumber(value)}` };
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
    const [a, b] = [{ token: tok.top1_text_a }, { token: tok.top1_text_b }];
    const kind = change(tok);
    if (kind === "unknown") return { kind, parts: ["Invalid numbers (NaN or Inf) at this token."] };
    if (kind === "same") return { kind, parts: ["Both expected ", a, "."] };
    if (kind === "same_choice") {
      const unsure = tok.top1_prob_a < tok.top1_prob_b ? nameA : nameB;
      return { kind, parts: ["Both expected ", a, `. ${unsure} was less sure.`] };
    }
    // "chose" is only true for the model that wrote the text, and only if it took its top choice.
    const act = (own, id, part) => {
      if (side !== own || tok.token_id !== id) return ["expected ", part];
      return STOP_TOKEN.test(part.token) ? ["chose to stop"] : ["chose ", part];
    };
    return { kind, parts: [`${nameA} `, ...act("a", tok.top1_id_a, a), `. ${nameB} `, ...act("b", tok.top1_id_b, b), "."] };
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
    if (!total) return { same, total, lost, text: "Not measured" };
    return { same, total, lost, text: `${same} of ${total} agree${lost ? ` · ${lost} not measured` : ""}` };
  }

  /**
   * What both models read while their tokens were scored, when the chat formats differ, or null. Both read the
   * writer's format then, so the other model's odds are for a format that it did not answer in. `isShort` gives
   * a few words for the X-ray, which sits next to the full sentence.
   */
  function lockstepFormatNote(p, run, { isShort = false } = {}) {
    if (p.lockstep_source === "none" || !p.lockstep_tokens?.length || p.rendered_prompt_match !== false) return null;
    if (isShort) return `Both models read ${p.lockstep_source === "a" ? "A" : "B"}'s chat format here.`;
    const n = speakers(run);
    const [writer, reader] = p.lockstep_source === "a" ? [n.a, n.b] : [n.b, n.a];
    return `Both models read ${writer}'s chat format here. ${reader} wrote its own answer in its own format.`;
  }

  /** How the chat format differs between the models, or null if both read the same text. */
  function formatNote(p, run) {
    if (p.rendered_prompt_match !== false) return null;
    const n = speakers(run);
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
    unreliable: { label: "Invalid numbers", tone: "bad", hint: "A model gave NaN or Inf" },
    broke: { label: "Regressed", tone: "bad", hint: "Passed in A, failed in B" },
    fixed: { label: "Fixed", tone: "good", hint: "Failed in A, passed in B" },
    both_failed: { label: "Both failed", tone: "warn", hint: "Failed in A and in B" },
    changed: { label: "Changed", tone: "change", hint: "The answers differ" },
    same: { label: "Same", tone: "neutral", hint: "The same text, not counting spaces and line breaks" },
  };

  /** Outcome of one prompt. The key "broke" is also in saved runs and shows as "Regressed". `_prompt_outcome` in storage.py uses the same rules for the run list. */
  function promptStatus(p) {
    const key = p.has_non_finite_logits ? "unreliable"
      : { "pass->fail": "broke", "fail->pass": "fixed", "fail->fail": "both_failed" }[p.check_delta]
        || (sameText(p) ? "same" : "changed");
    return { key, ...STATUS[key] };
  }

  /** A check that A passed and B failed inside a prompt that both failed. `check_delta` does not show it. */
  const lostCheck = (p, rows = checkRows(p)) => (p.check_delta === "fail->fail" && !(p.k_samples > 1) && rows.find((r) => r.a === true && r.b === false)) || null;

  /** What changed on one prompt, in one sentence. The token section and the X-ray say where. */
  function summarizePrompt(p, run) {
    const n = speakers(run);
    const status = promptStatus(p);
    const rows = checkRows(p);
    const sampled = p.k_samples > 1 && isNum(p.pass_count_a) && isNum(p.pass_count_b);
    const rates = `${n.b} passed ${p.pass_count_b} of ${p.k_samples} tries. ${n.a} passed ${p.pass_count_a}.`;
    const failedOnly = (side, other) => rows.find((r) => r[side] === false && r[other] !== false) || rows.find((r) => r[side] === false);
    let text;
    if (status.key === "unreliable") {
      const who = { a: n.a, b: n.b, both: "Both models" }[p.non_finite_side] || "A model";
      text = `${who} gave invalid numbers (NaN or Inf). Do not trust these scores.`;
    } else if (sampled && status.key !== "same" && status.key !== "changed") {
      text = rates;
    } else if (status.key === "broke") {
      text = `${n.b} ${failedOnly("b", "a")?.failed ?? "failed"}. ${n.a} passed.`;
    } else if (status.key === "fixed") {
      text = `${n.a} ${failedOnly("a", "b")?.failed ?? "failed"}. ${n.b} passed.`;
    } else if (status.key === "both_failed") {
      const shared = rows.find((r) => r.a === false && r.b === false);
      const lost = lostCheck(p, rows);
      text = lost ? `Both failed. Only ${n.b} ${lost.failed}.` : `${upper(shared ? shared.bothFailed : "both models failed")}.`;
    } else if (status.key === "same") {
      text = p.text_a === p.text_b ? "Both wrote the same answer." : "Both wrote the same answer, apart from spaces and line breaks.";
    } else {
      text = overlap(p) >= SMALL_EDIT ? "Most of the words are the same."
        : p.check_delta === "pass->pass" ? "Both passed, with different answers." : "Different answers. No check says which is better.";
    }

    return { status, title: promptTitle(p), text, note: p.sample_caution || null };
  }

  // ---------------------------------------------------------------- setup

  /**
   * Preflight findings in words. `scope` says why it matters: "blocks" stops the run, "comparison" can change
   * the outputs with no change in the weights, "training" matters outside this run, and "speed" is about loading.
   */
  const FINDINGS = {
    CHECKPOINT_NOT_FOUND: ["blocks", (m) => `${m} was not found`, "There is no model at this path. Check for a typo, or choose the folder again."],
    // One code for several causes. The engine's message names the cause, and its fix says what to do.
    CHECKPOINT_INVALID_FORMAT: ["blocks", (m, r, f) => invalidFormat(m, f), (f) => f.fix_hint || "The folder needs a config.json with weights, or a LoRA adapter."],
    CHECKPOINT_CONFIG_WARNING: ["training", (m, r, f) => `${m} has an extra ${f.details?.file || "config.json"} that cannot be read`, "The adapter does not use this file, so the comparison is not affected."],
    AMBIGUOUS_LOCAL_PATH_AS_HUB: ["blocks", (m) => `${m} could be a folder or a Hugging Face name`, "Use the full folder path, or check the Hugging Face name."],
    HF_HUB_UNVERIFIED_OFFLINE: ["speed", (m) => `${m} was not checked on Hugging Face`, "DiffLens could not reach the Hub, so it checks this model when the run starts."],
    FSDP_UNMERGED: ["blocks", (m) => `${m} is still split into training shards`, "Merge the FSDP shards into one checkpoint first."],
    DEEPSPEED_UNMERGED: ["blocks", (m) => `${m} is still split into training shards`, "Merge the DeepSpeed shards into one checkpoint first."],
    SAFETENSORS_CORRUPT: ["blocks", (m) => `${m} has a damaged weight file`, "The file did not save or download fully. Copy or download it again."],
    MISSING_SHARD_FILES: ["blocks", (m) => `${m} is missing weight files`, "The index lists files that are not in the folder. Copy the missing files."],
    LORA_NOOP_ADAPTER: ["blocks", (m) => `The adapter in ${m} does nothing`, "Its weights or its scale are zero, so both models would give the same output. Check that training updated the adapter."],
    LORA_BASE_MISMATCH: ["comparison", () => "The adapter was trained on a different base model", "Changes can come from the base model and not from the adapter. Compare the adapter with the base it was trained on."],
    LORA_BASE_REVISION_MISMATCH: ["comparison", () => "The adapter was trained on another revision of the base", "The base here is another version of the same Hub model. Changes can come from that version and not from the adapter. Use the revision that the adapter was trained on."],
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

  /** Why a folder is not a model DiffLens can load, from the engine's message. */
  function invalidFormat(who, finding) {
    const message = finding.message || "";
    const file = finding.details?.file;
    if (file && /cannot be read/.test(message)) return `The ${file} of ${who} cannot be read`;
    if (/is a file, not a checkpoint directory/.test(message)) return `${who} is a file, not a model folder`;
    if (/valid config\.json but no model weight files/.test(message)) return `${who} has a config.json but no weight files`;
    if (/does not contain a recognized checkpoint format/.test(message)) return `${who} has no model files in its folder`;
    return `${who} is not a model DiffLens can load`;
  }

  /** One preflight finding in words. An unknown code falls back to the message from the engine. */
  function explainFinding(finding, report) {
    const who = { a: "Model A", b: "Model B" }[finding.side] || "a model";
    const entry = FINDINGS[finding.code];
    const scope = finding.severity === "fatal" ? "blocks" : entry?.[0] === "blocks" ? "comparison" : entry?.[0] || "comparison";
    const meaning = !entry ? finding.fix_hint || "" : typeof entry[2] === "function" ? entry[2](finding) : entry[2];
    return { code: finding.code, scope, title: entry ? upper(entry[1](who, report, finding)) : finding.message, meaning, raw: finding.message, fix: finding.fix_hint || "" };
  }

  const SCOPES = [["blocks", "Fix first"], ["comparison", "Can change answers"], ["training", "For your training"], ["speed", "Loading"]];

  /** The setup check in one headline, with its findings in groups. Empty groups are left out. */
  function summarizePreflight(report) {
    if (!report) return { tone: "neutral", headline: "Choose two models.", groups: [], counts: { blocks: 0, comparison: 0, training: 0, speed: 0 } };
    const memory = report.vram_error && { code: report.vram_error.error_code, severity: "fatal", side: "both", message: report.vram_error.message };
    const findings = [...(report.findings || []), memory].filter(Boolean).map((f) => explainFinding(f, report));
    const groups = SCOPES.map(([scope, title]) => ({ scope, title, findings: findings.filter((f) => f.scope === scope) }));
    const counts = Object.fromEntries(groups.map((g) => [g.scope, g.findings.length]));
    const [tone, headline] = counts.blocks ? ["bad", `${plural(counts.blocks, "thing")} to fix first`]
      : report.ok === false ? ["bad", "The check failed"]
        : counts.comparison ? ["warn", `Ready · ${plural(counts.comparison, "note")}`]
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

  const FAILURES = {
    OUT_OF_MEMORY: "Out of GPU memory",
    VRAM_INSUFFICIENT: "Not enough GPU memory",
    GPU_LEASE_CONFLICT: "Another run is using the GPU",
    PREFLIGHT_FAILED: "The setup check found a problem",
    PREFLIGHT_ERROR: "The setup check could not run",
    CROSS_HOST_REFUSED: "The models are on different machines",
    SSH_UNREACHABLE: "DiffLens could not reach the remote machine",
    REMOTE_SSH_FAILED: "DiffLens could not reach the remote machine",
    WORKER_START_FAILED: "The background worker did not start",
    WORKER_EXITED_UNEXPECTEDLY: "The background worker stopped",
    CHECKPOINT_CHANGED: "A model changed on disk during the run",
    RESULTS_FILE_NOT_FOUND: "An eval file was not found",
    RESULTS_DIFF_ERROR: "The eval files could not be compared",
  };
  /** Headlines of the engine's model codes, for one model by its letter, or for "a model" when the error does not say which. */
  const MODEL_FAILURES = {
    MODEL_NOT_FOUND: (who) => `${who} was not found`,
    MODEL_ACCESS_DENIED: (who) => `No access to ${who}`,
    MODEL_NETWORK_UNAVAILABLE: (who) => `${who} could not be downloaded`,
  };

  /**
   * The model that an error names, "a" or "b", or null. It looks for each model's name and path in the text. When
   * one name holds the other, such as org/model in org/model-instruct, the longer one wins.
   */
  function failedSide(run, text) {
    const marks = ["a", "b"].map((key) => [run[`model_${key}`]?.raw, run[`model_${key}`]?.path].filter((x) => x && text.includes(x)));
    const longest = marks.map((list) => Math.max(0, ...list.map((x) => x.length)));
    if (longest[0] === longest[1]) return null;
    return longest[0] > longest[1] ? "a" : "b";
  }
  const LOAD_ERROR = /from_pretrained|not a valid model|does not appear to have|unrecognized model|config\.json|safetensors|state_dict|trust_remote_code|no such file|can't load|could not load|error loading/i;

  /**
   * Why a run failed, in a few words for a headline. The engine's own text goes under it. A model is only named
   * when the error is about loading and names that model's path.
   */
  function failureReason(run) {
    const { error_code: code, message = "", details = {} } = run.error || {};
    const text = `${details.raw_error || ""}\n${message}`;
    // The engine says which model failed when it knows. Finding the name in the text is for older runs.
    const side = ["a", "b"].includes(details.side) ? details.side : failedSide(run, text);
    const who = side ? `Model ${side.toUpperCase()}` : "a model";
    if (MODEL_FAILURES[code]) return upper(MODEL_FAILURES[code](who));
    if (FAILURES[code]) return FAILURES[code];
    if (LOAD_ERROR.test(text)) return `${upper(who)} could not be loaded`;
    return "The run stopped with an error";
  }

  const MEMORY_FAILURES = new Set(["OUT_OF_MEMORY", "VRAM_INSUFFICIENT"]);
  const SETUP_FAILURES = new Set(["PREFLIGHT_FAILED", "CROSS_HOST_REFUSED", "CHECKPOINT_CHANGED", "RESULTS_FILE_NOT_FOUND"]);

  /**
   * What kind of fix a failed run needs: "memory" (load less at once), "models" (choose other models or files), or
   * "again" (nothing points at the setup, so run it again).
   */
  function failureKind(run) {
    const { error_code: code, message = "", details = {} } = run.error || {};
    if (MEMORY_FAILURES.has(code)) return "memory";
    if (MODEL_FAILURES[code] || SETUP_FAILURES.has(code) || LOAD_ERROR.test(`${details.raw_error || ""}\n${message}`)) return "models";
    return "again";
  }

  /**
   * What a remedy from the engine changes in the setup, as `{ text, settings }` for a button, or null when it is
   * not a setting. `settings` has the keys of the launcher's request.
   */
  function remedyAction(remedy) {
    const flag = String(remedy?.flag || "");
    const gpu = flag.match(/--gpu (\d+)/)?.[1];
    const dtype = flag.match(/--dtype (\w+)/)?.[1];
    const sequential = /--sequential/.test(flag);
    if (gpu !== undefined) return { text: `Use GPU ${gpu}${sequential ? ", one model at a time" : ""}`, settings: { gpu_index: Number(gpu), ...(sequential && { sequential: true }) } };
    if (dtype) return { text: `Load in ${dtype}`, settings: { dtype } };
    if (sequential) return { text: "Load one model at a time", settings: { sequential: true } };
    return null;
  }

  const STAGES = { queued: "Waiting to start", preflight: "Checking the setup", loading: "Loading the models", running: "Comparing", internals: "Reading the layers", completed: "Finishing" };

  /** Whether `progress` says which pass of one model at a time it is in. Older and remote workers leave this out. */
  const isPass = (p) => p.pass_count > 1 && p.pass_index >= 1 && p.pass_index <= p.pass_count && isNum(p.pass_completed) && p.total_prompts > 0;

  /**
   * How far a run is, from 0 to 1. With one model at a time, `completed_prompts` stays 0 in the first pass, so the
   * passes count instead.
   */
  function progressShare(progress) {
    const p = progress || {};
    if (!(p.total_prompts > 0)) return 0;
    const share = isPass(p) ? ((p.pass_index - 1) * p.total_prompts + p.pass_completed) / (p.pass_count * p.total_prompts) : (p.completed_prompts || 0) / p.total_prompts;
    return Math.min(1, Math.max(0, share));
  }

  /** "126 of 269 MB", or only what is done if the total is not known. */
  function amount(done, total) {
    const [unit, name] = Math.max(done, total || 0) >= 1e9 ? [1e9, "GB"] : [1e6, "MB"];
    const text = (bytes) => (bytes / unit).toFixed(unit === 1e9 ? 1 : 0);
    return `${text(done)} ${total ? `of ${text(total)} ` : ""}${name}`;
  }

  /**
   * What a live run does, as `{ stage, message }`: the stage in a few words, and the step in plain words or empty.
   * `run` names a prompt by its first words and not by its ID.
   */
  function progressLine(progress, run = null) {
    const p = progress || {};
    const model = p.side === "a" || p.side === "b" ? `Model ${p.side.toUpperCase()}` : null;
    const message = p.stage === "completed" ? "" : progressMessage(p.message, run);
    if (model && p.stage === "loading") {
      return p.downloaded_bytes > 0 ? { stage: `Downloading ${model}`, message: amount(p.downloaded_bytes, p.download_bytes) } : { stage: `Loading ${model}`, message: "" };
    }
    if (model && p.stage === "internals") {
      const count = String(p.message ?? "").match(/ for (?:top )?(\d+) /)?.[1];
      return { stage: `Saving ${model}'s layers`, message: count ? plural(Number(count), "token") : "" };
    }
    if (model && p.stage === "running" && isPass(p)) {
      // B writes its answers in step 1. In a later step it only reads the answers of A that it could not follow.
      const work = /^Could not run/.test(message) ? message : `${model} ${p.side === "b" && p.pass_index > 1 ? "reads A's answers" : "writes its answers"}, ${p.pass_completed} of ${p.total_prompts}`;
      return { stage: `Step ${p.pass_index} of ${p.pass_count}`, message: work };
    }
    return { stage: STAGES[p.stage] || "Working", message };
  }

  /** A progress message from the engine in plain words. Unknown text comes back as it is, and steps that the stage or the count already say come back empty. */
  function progressMessage(text, run = null) {
    const raw = String(text ?? "").trim();
    const title = (id) => {
      const p = (run?.prompts || []).find((q) => q.prompt_id === id);
      return p ? `"${promptTitle(p, 40)}"` : "a prompt";
    };
    const rules = [
      [/^Completed prompt /, () => ""], // the count above says it
      [/^Could not run prompt (?:\d+\/\d+ )?\(?([^()]+?)\)?$/, (m) => `Could not run ${title(m[1])}`],
      [/check regressions? across|->/, () => ""], // the engine's verdict at the end. The headline says it once the run is done.
      [/^Precomputing X-ray internals for top (\d+) diverged token\(s\)/, (m) => `Saving layers for ${plural(Number(m[1]), "token")}`],
      [/^Capturing X-ray internals \(Model ([AB])\) for (\d+) token\(s\)/, (m) => `Saving Model ${m[1]}'s layers for ${plural(Number(m[2]), "token")}`],
      [/^Model [AB]: \d+\/\d+/, () => ""], // a pass of one model at a time, which `progressLine` says from the fields
      [/^Loading (Model [AB])\b/, (m) => `Loading ${m[1]}`],
      [/^Launching remote worker on '([^']+)'/, (m) => `Starting on ${m[1]}`],
      [/^(Loading models|Running preflight checks|Queued detached diff job|Diff completed)/, () => ""],
    ];
    for (const [rule, say] of rules) {
      const m = raw.match(rule);
      if (m) return say(m);
    }
    return raw;
  }

  /** Why a run of the list failed, and how far it came. The list has the text of the error, and its code only in newer rows. */
  function failedRow(row, done) {
    const { message = "", total_prompts: planned = 0 } = row.progress || {};
    const code = row.error_code || (/out of memory/i.test(message) ? "OUT_OF_MEMORY" : /^model not found/i.test(message) ? "MODEL_NOT_FOUND" : null);
    const reason = FAILURES[code] || (MODEL_FAILURES[code] && upper(MODEL_FAILURES[code]("a model"))) || (LOAD_ERROR.test(message) ? "A model could not be loaded" : "Run failed");
    return done ? `${reason} · ${done} of ${Math.max(planned, done)} done` : reason;
  }

  /** Headline of a run that did not complete, for the run view and the run list. */
  function unfinishedHeadline(status, done, planned, broke) {
    const total = Math.max(planned || 0, done);
    const soFar = `${done} of ${total} done${broke ? ` · ${broke} regressed` : ""}`;
    if (status === "failed") return "Run failed";
    if (status === "cancelled") return `Cancelled · ${soFar}`;
    if (status === "completed") return "No results";
    if (done) return soFar;
    return status === "queued" ? "Waiting to start" : "Running";
  }

  /**
   * Level, tone, one-line headline, and two to four takeaways for a run. A takeaway with a `promptId` opens
   * that prompt. The first rule that fits sets the level. "good" is only for a check that was fixed, or for measures
   * that only got better. Only checks regress or fail: a measure is worse or better, and a run with no regression but
   * a worse measure says so in its headline.
   * `takeaways` reads the whole text of every answer, so it is made when it is first read.
   */
  function summarizeRun(run) {
    const prompts = run.prompts || [];
    const n = speakers(run);
    const total = prompts.length;
    const by = Object.fromEntries(Object.keys(STATUS).map((key) => [key, []]));
    for (const p of prompts) by[promptStatus(p).key].push(p);
    const counts = Object.fromEntries(Object.entries(by).map(([key, list]) => [key, list.length]));
    const done = (level, tone, headline, makeTakeaways = null) => {
      let list = null;
      return { level, tone, headline, counts, names: n, get takeaways() { return makeTakeaways ? (list ??= makeTakeaways()) : []; } };
    };
    const takeaway = (kind, text, p = null) => ({ kind, text, promptId: p?.prompt_id ?? null });

    if (run.status !== "completed" || !total) {
      // The run view shows the counts next to the headline, so it leaves them out here.
      const headline = unfinishedHeadline(run.status, total, run.progress?.total_prompts || run.coverage?.total_prompts, 0);
      const failed = run.status === "failed";
      return done("unfinished", failed ? "bad" : "neutral", failed ? failureReason(run) : headline);
    }

    // An invalid prompt can also have a regression, so count those from the checks and not from the status.
    const broke = prompts.filter((p) => p.check_delta === "pass->fail");
    const checked = prompts.filter((p) => p.check_delta && p.check_delta !== "none");
    const passedA = count(checked, (p) => p.check_delta.startsWith("pass"));
    const different = prompts.filter((p) => !sameText(p));
    const quiet = prompts.every((p) => (promptKl(p) || 0) <= Math.max(run.noise_floor_kl || 0, KL_FLOOR));

    // A headline about changed answers first says if any check got worse, because that is what people look for.
    const passed = (text) => (checked.length ? `No regressions · ${text.charAt(0).toLowerCase()}${text.slice(1)}` : text);
    const moved = FL.measures.verdict(run);
    const worse = moved.worse.length ? FL.measures.phrase(moved.worse, "worse") : "";
    let level;
    let tone;
    let headline;
    if (counts.unreliable) {
      [level, tone, headline] = ["unreliable", "bad", `Invalid numbers on ${share(counts.unreliable, total)}`];
    } else if (broke.length) {
      [level, tone, headline] = ["regression", "bad", `${n.b} failed ${broke.length === passedA ? every(passedA) : `${broke.length} of the ${passedA} prompts`} that ${n.a} passed`];
    } else if (checked.length && counts.both_failed === checked.length) {
      [level, tone, headline] = ["all_failing", "warn", `Both models failed ${checked.length === total ? every(total) : checked.length === 1 ? "the only checked prompt" : `all ${checked.length} checked prompts`}`];
    } else if (counts.fixed) {
      [level, tone, headline] = worse ? ["measure_worse", "warn", `${n.b} fixed ${plural(counts.fixed, "prompt")}, but is ${worse}`]
        : ["behavior_changed", "good", `${n.b} fixed ${plural(counts.fixed, "prompt")}, with no regressions`];
    } else if (checked.length && worse) {
      [level, tone, headline] = ["measure_worse", "warn", `No regressions, but ${worse}`];
    } else if (!checked.length && (moved.worse.length || moved.better.length)) {
      // No check says which model is better, so the measures that do lead.
      const parts = moved.worse.length && moved.better.length
        ? [`worse on ${moved.worse.map((m) => m.name).join(" and ")}`, `better on ${moved.better.map((m) => m.name).join(" and ")}`]
        : [worse || FL.measures.phrase(moved.better, "better")];
      [level, tone, headline] = [moved.worse.length ? "measure_worse" : "measure_better", moved.worse.length ? "warn" : "good", `${n.b} is ${parts.join(", ")}`];
    } else if (different.some((p) => overlap(p) < SMALL_EDIT)) {
      [level, tone, headline] = ["behavior_changed", "change", passed(answersDiffer(different.length, total))];
    } else if (different.length) {
      [level, tone, headline] = ["minor_shift", "neutral", passed(`Most words match, on ${share(different.length, total)}`)];
    } else if (!quiet) {
      [level, tone, headline] = ["minor_shift", "neutral", "Same answers, odds shifted"];
    } else {
      [level, tone, headline] = ["identical", "neutral", `Same answers on ${every(total)}`];
    }

    return done(level, tone, headline, () => {
      const list = [];
      if (counts.unreliable) {
        list.push(takeaway("unreliable", `${summarizePrompt(by.unreliable[0], run).text} Check for a faulty merge or a number overflow.`, by.unreliable[0]));
        if (broke.length) list.push(takeaway("broke", `${n.b} also failed ${share(broke.length, passedA)} that ${n.a} passed.`, broke[0]));
      } else {
        for (const p of broke.slice(0, 2)) list.push(takeaway("broke", `"${promptTitle(p, 44)}": ${summarizePrompt(p, run).text}`, p));
      }
      for (const m of [...moved.worse, ...moved.better].slice(0, 2)) {
        const { values, move } = FL.measures.line(m);
        const first = prompts.filter((p) => FL.measures.cellOf(m, p.prompt_id)?.change === FL.measures.direction(m))
          .sort((x, y) => FL.measures.moveOrder(m, x.prompt_id)[1] - FL.measures.moveOrder(m, y.prompt_id)[1])[0];
        list.push(takeaway("measure", `${m.name}: ${values}, ${move} prompts.`, first));
      }
      const hasMeasures = FL.measures.list(run).some((m) => m.summary?.compared > 0);
      if (!checked.length) {
        if (!hasMeasures) list.push(takeaway("checks", "No checks ran, so this run cannot show which model is better."));
      } else if (!broke.length) {
        const failing = by.both_failed[0];
        const reason = failing && checkRows(failing).find((r) => r.a === false && r.b === false);
        const none = counts.fixed ? "" : "No regressions. ";
        list.push(takeaway("checks", failing
          ? `${none}Both failed ${counts.both_failed} of ${plural(checked.length, "checked prompt")}.${reason ? ` "${promptTitle(failing, 44)}": ${reason.bothFailed}.` : ""}`
          : passedA ? `${none}${n.b} passed every prompt that ${n.a} passed.` : `${n.a} passed none of the checked prompts.`, failing));
        const lost = prompts.find((p) => lostCheck(p));
        if (lost) list.push(takeaway("lost_check", `"${promptTitle(lost, 44)}": only ${n.b} ${lostCheck(lost).failed}.`, lost));
      }
      const others = prompts.filter((p) => !broke.includes(p)).map((p) => ({ p, a: ending(p, "a"), b: ending(p, "b") }));
      const ends = others.find((o) => o.b.kind === "loop" && o.a.kind !== "loop") || others.find((o) => [o.a.kind, o.b.kind].sort().join() === "cut,stopped");
      if (ends) list.push(takeaway("ending", `"${promptTitle(ends.p, 44)}": ${n.a} ${ends.a.text}, and ${n.b} ${ends.b.text}.`, ends.p));
      const setup = setupDifferences(run);
      if (setup.length) list.push(takeaway("setup", `The models also differ in ${joined(setup)}. That alone can change answers.`));
      if (level === "identical" && run.model_b?.is_lora && run.preflight?.model_b?.lora_b_max_abs > 0) {
        const flips = prompts.some((p) => (p.lockstep_tokens || []).some((t) => t.is_rank1_flip));
        list.push(takeaway("adapter", flips ? "The adapter is not empty. On these prompts its effect stays below the noise floor."
          : "The adapter is not empty, but on these prompts it is too small to change any top choice."));
      }
      // From the stop reasons, so an answer that loops until the limit counts too.
      const cut = count(prompts, (p) => p.stop_reason_a === "max_tokens" && p.stop_reason_b === "max_tokens");
      if (cut) {
        const limit = run.mode === "results_diff" || !run.sampling?.max_new_tokens ? "their token limit" : `the ${run.sampling.max_new_tokens}-token limit`;
        list.push(takeaway("cut", `${cut === total ? `On ${total === 1 ? "the only prompt" : "every prompt"}, both models hit` : `On ${cut} of ${total} prompts, both models hit`} ${limit}. Later differences are not shown.`));
      }
      // A small run always says so, so it never gets cut by the limit.
      const few = total < FEW_PROMPTS && takeaway("coverage", `Based on ${plural(total, "prompt")}. Run more before you decide.`);
      if (list.length + (few ? 1 : 0) < 2) list.push(takeaway("coverage", "Long conversations were not tested."));
      return few ? [...list.slice(0, MAX_TAKEAWAYS - 1), few] : list.slice(0, MAX_TAKEAWAYS);
    });
  }

  /**
   * Level, tone and headline for a row of the run list, which has counts and no prompts. The levels are those
   * of `summarizeRun`, plus "unknown" for a row without `outcomes`. `difference` is the level of the prompt
   * with the largest mean KL. A row cannot see how small an edit is, so small edits count as changed. Its counts are
   * those of the prompt badges, and the counts and the filter of the run view use the same ones.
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
      if (row.status === "failed") return done("unfinished", "bad", failedRow(row, finishedSoFar));
      return done("unfinished", "neutral", unfinishedHeadline(row.status, finishedSoFar, row.progress?.total_prompts || row.total_prompts, broke));
    }
    const counts = [[invalid, "invalid"], [broke, "regressed"], [c?.fixed, "fixed"], [c?.both_failed, "both failed"], [c?.changed, "changed"]]
      .filter(([k]) => k > 0).slice(0, 2).map(([k, text]) => `${k} ${text}`).join(" · ");
    if (invalid) return done("unreliable", "bad", counts);
    if (broke) return done("regression", "bad", counts);
    if (!c) return done("unknown", "neutral", "Open to see results");
    if (c.both_failed === total) return done("all_failing", "warn", `Both failed ${every(total)}`);
    if (c.fixed) return done("behavior_changed", "good", counts);
    if (c.same === total) {
      return difference.step > 0 ? done("minor_shift", "neutral", "Same answers, odds shifted")
        : done("identical", "neutral", `Same answers on ${every(total)}`);
    }
    const moved = c.changed || difference.step > 0;
    return done(moved ? "behavior_changed" : "identical", moved ? "change" : "neutral", counts);
  }

  // ---------------------------------------------------------------- help text

  /** Text of the "?" cards. `technical` is the name that experts and the CLI use. */
  const GLOSSARY = {
    lockstep: { title: "Token agreement", text: "Both models read B's answer (A's when B wrote none), one token at a time. The count is how often they put the same token first. Where they did not, that is a disagreement, and the token has a line under it. Point at a token to see what each model expected, and click it for the X-ray. The color shows how far apart their odds are.", technical: "Teacher forcing, mean KL(A‖B)" },
    answers: { title: "Answers", text: "What each model wrote on its own. One early difference can lead to a very different answer, so small changes can look large here.", technical: "Free-run generation" },
    xray: { title: "X-ray", text: "What happens inside both models at one token. It shows where a difference is visible. It does not prove what caused it.", technical: "Internals, observational evidence" },
    layers: { title: "Layer by layer", text: "What each model would choose between the two tokens if it stopped after each layer. Early layers are a rough guide, because the model is not finished there. The split is the first layer from which A favors its own token and B favors its own, up to the last layer. A combined gap of less than 0.25 logit between the models counts as a tie. One model can be close to a tie if the other is clear. There is no split when the models have different numbers of layers, agree at the last layer, or end close to a tie.", technical: "Logit lens, delta logit lens, split layer (inflection_layer)" },
    blocks: { title: "Layer differences", text: "Each layer has a part that moves information between tokens (attention or a state-space block), and usually an MLP that works on one token. Each bar is how much more that part pushes B toward a token than the same part pushes A, in logits. It shows where the models differ, not what one model does.", technical: "Direct logit attribution (DLA), B minus A" },
    keep: { title: "Must keep working", text: "Things that must still pass after your change. A regression here is the most serious result.", technical: "tag: guard" },
    improve: { title: "Should improve", text: "Things that your change is meant to make better.", technical: "tag: target" },
    setup: { title: "Setup", text: "DiffLens reads the model files before it loads them, to find problems that would make the comparison fail or mislead.", technical: "Preflight" },
    adapter: { title: "Adapter", text: "A small set of changes on top of a base model.", technical: "LoRA" },
  };



  return {
    GLOSSARY,
    names, promptTitle, percent, tokenName, plainText, adoptMemos,
    overlap, repeatedPhrase, ending, explainCheck, checkRows,
    tokenKl, promptKl, explainDivergenceLevel, promptLevel,
    change, summarizeTokenFlip, rankedTokens, agreement, lockstepFormatNote, formatNote, mixerKind, mixerName,
    promptStatus, summarizePrompt, failureReason, failureKind, remedyAction, progressLine, progressShare,
    explainFinding, summarizePreflight,
    summarizeRun, summarizeRunRow,
  };
})();
