// Logic of the page that needs no page. tests/test_web_logic.py runs this file with node, and gives it what the server
// says about the same inputs in DIFFLENS_FACTS, so the two sides cannot drift apart.
import assert from "node:assert/strict";
import fs from "node:fs";
import { test } from "node:test";
import vm from "node:vm";

const WEB = new URL("../../src/difflens/web/", import.meta.url);
const facts = JSON.parse(process.env.DIFFLENS_FACTS);

// The files only need a parser to read the SVG namespace, and a page for nothing else that is tested here.
const DOMParser = class { parseFromString() { return { querySelector: () => ({ namespaceURI: "svg" }) }; } };
const context = vm.createContext({ DOMParser, console, URLSearchParams });
const source = ["core.js", "explainer.js", "insights.js", "measures.js", "model_picker.js", "run_view.js", "run_cache.js"].map((name) => fs.readFileSync(new URL(name, WEB), "utf8"));
const FL = vm.runInContext(`${source.join("\n")}\nFL;`, context);
const plain = (value) => JSON.parse(JSON.stringify(value)); // objects of the other context have other prototypes

const SHA = "0123456789abcdef0123456789abcdef01234567";
const cached = (org, name, sha = SHA) => `/Users/me/.cache/huggingface/hub/models--${org}--${name}/snapshots/${sha}`;

const NAMES = [
  ["HuggingFaceTB/SmolLM2-135M", "SmolLM2-135M"],
  [`HuggingFaceTB/SmolLM2-135M@${SHA}`, "SmolLM2-135M@0123456"],
  ["org/model@main", "model@main"],
  [cached("HuggingFaceTB", "SmolLM2-135M"), "SmolLM2-135M"],
  ["/data/models/llama", "llama"],
  ["/data/models/llama/", "llama"],
  ["~/runs/run7/checkpoint-500", "run7/checkpoint-500"],
  ["./out/final", "out/final"],
  ["gpu1:/data/run7/checkpoint-500", "run7/checkpoint-500"],
  ["ssh://me@gpu1/data/llama", "llama"],
];

test("a model has one name in the picker, the run list and the top bar", () => {
  for (const [raw, name] of NAMES) {
    assert.equal(FL.modelName(raw), name, raw);
    assert.equal(FL.explain.names({ model_a: { raw: "x/other" }, model_b: { raw } }).b, name, `run: ${raw}`);
  }
});

test("two models with the same name get the part that differs", () => {
  const pairs = [
    ["org-a/m", "org-b/m", "org-a/m", "org-b/m"],
    ["/x/exp1/model", "/x/exp2/model", "exp1/model", "exp2/model"],
    ["gpu1:/x/m", "gpu2:/x/m", "gpu1:/x/m", "gpu2:/x/m"],
    [cached("o", "m"), cached("o", "m", "f".repeat(40)), "m@0123456", "m@fffffff"],
    ["o/m", "o/m", "m", "m"],
    ["o/m", "o/n", "m", "n"],
  ];
  for (const [a, b, nameA, nameB] of pairs) {
    assert.deepEqual([FL.modelName(a, b), FL.modelName(b, a)], [nameA, nameB], `${a} and ${b}`);
    assert.deepEqual(plain(FL.explain.names({ model_a: { raw: a }, model_b: { raw: b } })), { a: nameA, b: nameB }, `run of ${a} and ${b}`);
  }
});

test("only a cached model has a Hugging Face name", () => {
  assert.equal(FL.hubName(cached("org", "m")), "org/m");
  assert.equal(FL.hubName("org/m"), null);
  assert.equal(FL.hubName("/data/m"), null);
});

test("a typed model is read like `parse_model_ref`", () => {
  for (const { raw, kind, host, path } of facts.refs) {
    const read = FL.models.parsePath(raw);
    assert.equal(read === null ? "hf_hub" : read.host === "local" ? "local" : "ssh", kind, raw);
    if (kind === "ssh") assert.deepEqual([read.host, read.path], [host, path], raw);
  }
});

test("a shortcut has the name and the key of the system", () => {
  const on = (platform) => vm.runInContext(`${source[0]}\nFL;`, vm.createContext({ DOMParser, URLSearchParams, navigator: { platform } }));
  const [meta, ctrl] = [{ metaKey: true }, { ctrlKey: true }].map((held) => ({ metaKey: false, ctrlKey: false, altKey: false, shiftKey: false, ...held }));
  for (const [platform, name, own, other] of [["MacIntel", "⌘K", meta, ctrl], ["Linux x86_64", "Ctrl+K", ctrl, meta]]) {
    const { shortcut, isCommand } = on(platform);
    assert.equal(shortcut("K"), name, platform);
    assert.equal(isCommand(own), true, platform);
    // The other keys belong to the text field, the browser or the desktop. AltGr is Ctrl with Alt on some systems.
    for (const ev of [other, { ...own, altKey: true }, { ...own, shiftKey: true }, { ...meta, ctrlKey: true }]) assert.equal(isCommand(ev), false, platform);
  }
});

test("an unfinished run counts against its plan", () => {
  const row = (status, done, plan, progress = {}, code = undefined) => FL.explain.summarizeRunRow({
    status, model_a: "o/a", model_b: "o/b", total_prompts: done, outcomes: null, error_code: code, progress: { completed_prompts: done, total_prompts: plan, ...progress },
  }).headline;
  assert.equal(row("running", 6, 15), "6 of 15 done");
  assert.equal(row("cancelled", 1, 15), "Cancelled · 1 of 15 done");
  assert.equal(row("queued", 0, 15), "Waiting to start");
  assert.equal(row("failed", 2, 15), "Run failed · 2 of 15 done");
  assert.equal(row("failed", 0, 15, { message: "CUDA out of memory. Tried to allocate 2 GiB" }), "Out of GPU memory");
  assert.equal(row("failed", 0, 15, {}, "MODEL_NOT_FOUND"), "A model was not found");
  assert.equal(row("failed", 0, 15, {}, "MODEL_ACCESS_DENIED"), "No access to a model");
});

test("diffText keeps the whole text of both sides", () => {
  const join = (parts, side) => parts.filter(([op]) => op === "=" || op === side).map(([, text]) => text).join("");
  for (const [a, b] of [["", ""], ["same", "same"], ["", "new"], ["the cat sat", "the dog sat"], ["a\n\nb", "a\nb  c"], ["東京 is", "東京 was"]]) {
    const parts = FL.diffText(a, b);
    assert.deepEqual([join(parts, "-"), join(parts, "+")], [a, b]);
  }
  assert.deepEqual(plain(FL.diffText("the cat sat", "the dog sat")), [["=", "the "], ["-", "cat"], ["+", "dog"], ["=", " sat"]]);
});

test("numbers", () => {
  assert.deepEqual([0, 0.00001, 0.01234, 0.5, 12.34, null].map(FL.kl), ["0", "<0.0001", "0.012", "0.50", "12.3", "–"]);
  assert.deepEqual([0, 0.00001, 0.005, 0.5, 1, undefined].map(FL.pct), ["0%", "<0.01%", "0.50%", "50.0%", "100.0%", "–"]);
});

test("each check of the pin form is the check that the server saves", () => {
  const values = { contains: "Tokyo", not_contains: "Tokyo", regex: "^a" };
  const types = { json: "json", no_loop: "stop_reason", contains: "contains", not_contains: "not_contains", regex: "regex" };
  for (const kind of Object.keys(FL.RunView.CHECKS).filter(Boolean)) {
    const { check, error } = FL.RunView.readCheck(kind, values[kind] ?? "");
    assert.equal(error, undefined, kind);
    const saved = facts.checks[check];
    assert.ok(saved, `${kind}: the server test has no case for ${check}`);
    assert.equal(saved.type, types[kind], kind);
    if (values[kind]) assert.equal(saved.value ?? saved.pattern, values[kind], kind);
  }
  assert.equal(FL.RunView.readCheck("", "").check, null);
  for (const kind of ["contains", "not_contains", "regex"]) assert.ok(FL.RunView.readCheck(kind, "  ").error, `${kind} refuses an empty value`);
});

test("a row of one eval file is read with the fields that the server writes", () => {
  const view = { run: { coverage: { unmatched: facts.unmatched } } };
  for (const side of ["a", "b"]) {
    const [row] = FL.RunView.prototype.onlyRows.call(view, side);
    assert.equal(row?.side, side);
    assert.equal(row.prompt_id, `q${side}`);
    assert.equal(row.answer, "Blue");
  }
  assert.deepEqual(plain(FL.RunView.prototype.onlyRows.call({ run: { coverage: {} } }, "a")), [], "an old run has no rows");
});

test("a failed load names the side that the engine gives, and reads the text only without it", () => {
  const run = (details) => ({ model_a: { raw: "org/model" }, model_b: { raw: "org/model-instruct" }, error: { error_code: "MODEL_NOT_FOUND", details } });
  assert.equal(FL.explain.failureReason(run({ side: "a", raw_error: "org/model-instruct is missing" })), "Model A was not found");
  assert.equal(FL.explain.failureReason(run({ raw_error: "org/model-instruct is missing" })), "Model B was not found");
  assert.equal(FL.explain.failureReason(run({ raw_error: "no name here" })), "A model was not found");
});

test("live progress of one model at a time is said from its fields, and the bar counts both passes", () => {
  const line = (p) => plain(FL.explain.progressLine(p));
  const share = FL.explain.progressShare;
  const pass1 = { stage: "running", message: "Model B: 6/15 (pass 1/2, p6)", completed_prompts: 0, total_prompts: 15, side: "b", pass_index: 1, pass_count: 2, pass_completed: 6 };
  assert.deepEqual(line(pass1), { stage: "Step 1 of 2", message: "Model B writes its answers, 6 of 15" });
  assert.equal(share(pass1), 0.2, "6 of the 30 answers of both passes");
  const pass2 = { ...pass1, message: "Completed prompt 3/15 (p3)", completed_prompts: 3, side: "a", pass_index: 2, pass_completed: 3 };
  assert.deepEqual(line(pass2), { stage: "Step 2 of 2", message: "Model A writes its answers, 3 of 15" });
  assert.equal(share(pass2), 0.6);
  assert.deepEqual(line({ ...pass2, side: "b", pass_completed: 14 }), { stage: "Step 2 of 2", message: "Model B reads A's answers, 14 of 15" });
  assert.deepEqual(line({ ...pass2, message: "Could not run prompt 3/15 (p3)" }), { stage: "Step 2 of 2", message: "Could not run a prompt" });
  assert.deepEqual(line({ stage: "loading", message: "Loading Model B...", total_prompts: 15, side: "b" }), { stage: "Loading Model B", message: "" });
  assert.deepEqual(line({ stage: "internals", message: "Capturing X-ray internals (Model B) for 4 token(s)...", completed_prompts: 15, total_prompts: 15, side: "b" }), { stage: "Saving Model B's layers", message: "4 tokens" });
  const download = { stage: "loading", message: "Downloading Model A...", total_prompts: 15, side: "a", downloaded_bytes: 126e6, download_bytes: 269e6 };
  assert.deepEqual(line(download), { stage: "Downloading Model A", message: "126 of 269 MB" });
  assert.equal(line({ ...download, download_bytes: 14.2e9 }).message, "0.1 of 14.2 GB");
  assert.equal(line({ ...download, download_bytes: null }).message, "126 MB");

  // Older and remote workers send none of the fields: as before, and never the raw text of a pass.
  assert.deepEqual(line({ stage: "loading", message: "Loading models and tokenizers..." }), { stage: "Loading the models", message: "" });
  assert.deepEqual(line({ stage: "running", message: "Model B: 3/15 (pass 1/2, p3)", total_prompts: 15 }), { stage: "Comparing", message: "" });
  assert.deepEqual(line({ stage: "running", message: "Something new from the engine" }), { stage: "Comparing", message: "Something new from the engine" });
  assert.equal(share({ completed_prompts: 5, total_prompts: 20 }), 0.25);
  assert.equal(share({ completed_prompts: 0, total_prompts: 0 }), 0);
  assert.equal(share({ ...pass1, pass_completed: null }), 0, "a pass without its count falls back to the prompts done");
});

test("the run cache keeps the last large run beside the small ones, and never two large ones", () => {
  const cache = new FL.RunCache({ maxRuns: 3, maxBytes: 100 });
  const run = (run_id) => ({ run_id });
  const held = () => ["A", "B", "a", "b", "c", "d"].filter((id) => cache.has(id)).join("");
  cache.set(run("A"), 5000);
  for (const id of ["a", "b", "c"]) cache.set(run(id), 10);
  assert.equal(held(), "Aabc", "a large run stays while small ones come");
  cache.set(run("d"), 10);
  assert.equal(held(), "Abcd", "the oldest small run goes");
  cache.set(run("a"), 95);
  assert.equal(held(), "Aa", "small runs share their space");
  cache.set(run("B"), 200);
  assert.equal(held(), "Ba", "a second large run takes the place of the first");
  const edited = { ...run("B"), notes: 1 };
  cache.set(edited);
  assert.deepEqual([held(), cache.get("B") === edited], ["Ba", true], "a changed run keeps its size");
  cache.delete("B");
  assert.equal(held(), "a");
});

test("a measure says how A and B compare, with a tone only when one side is better", () => {
  const run = facts.measured_run;
  const [words, polite] = run.measures;
  const { title, ...rest } = plain(FL.measures.line(words));
  assert.deepEqual(rest, { values: "3.25 → 2.25", move: "worse on 2, better on 1 of 4", tone: "", toScore: 0 });
  assert.match(title, /^words: Words in the answer\. Higher is better\.\nMean over 4 prompts where both answers have a value: worse on 2, better on 1, same on 1\.\n/);
  assert.match(title, /p = [\d.]+, FDR-adjusted [\d.]+ \(Wilcoxon signed-rank\)\./, "the numbers of the test are in the tooltip");
  const many = { ...words, summary: { ...words.summary, compared: 15, worse: 9, improved: 1, same: 5, verdict: "worse" } };
  assert.deepEqual([FL.measures.line(many).move, FL.measures.line(many).tone], ["worse on 9, better on 1 of 15", "bad"]);
  const judged = FL.measures.line(polite);
  assert.deepEqual([judged.values, judged.move, judged.tone, judged.toScore], ["3 → 3.33", "worse on 1, better on 1 of 3", "", 2], "a tie has no tone");
  assert.equal(FL.measures.line({ ...words, better: null, summary: { ...words.summary, worse: 0, improved: 0, changed: 3 } }).tone, "", "no side is better");
  assert.equal(FL.measures.line({ ...polite, summary: { compared: 0, missing: 8 } }).move, "8 not scored");
  assert.equal(FL.measures.waitingText(run), "2 answers to score for polite", "p4 has no entry in `values`, and its two answers count");
  // A prompt without any value has no entry at all.
  assert.equal(FL.measures.cellOf(polite, "p4"), null);
  assert.equal(FL.measures.hasMoved(polite, "p4"), false);
  assert.equal(FL.measures.moveOrder(polite, "p4")[0], 4, "no value comes last");
  assert.deepEqual(plain(FL.measures.moveOrder(polite, "p3")), [1, -3]);
});

test("a worse measure is never hidden behind a headline about checks, and it leads a run without checks", () => {
  const run = structuredClone(facts.measured_run);
  const say = (r) => FL.explain.summarizeRun(r);
  assert.equal(say(run).headline, "3 of 4 answers differ", "two against one of four prompts is not worse");
  Object.assign(run.measures[0].summary, { compared: 15, worse: 9, improved: 1, verdict: "worse" });
  const lead = say(run);
  assert.equal(lead.headline, "b is worse on words in 9 of 15 prompts");
  assert.equal(lead.tone, "warn");
  assert.ok(lead.takeaways.some((t) => t.text === "words: 3.25 → 2.25, worse on 9, better on 1 of 15 prompts." && t.promptId === "p1"), "the takeaway opens the prompt that got worse most");
  assert.ok(!lead.takeaways.some((t) => /No checks ran/.test(t.text)), "measures say which model is better");

  for (const p of run.prompts) Object.assign(p, { check_delta: "pass->pass", checks_a: [{ name: "c", passed: true }], checks_b: [{ name: "c", passed: true }] });
  const checked = say(run);
  assert.equal(checked.headline, "No regressions, but worse on words in 9 of 15 prompts");
  assert.equal(checked.tone, "warn");
  assert.doesNotMatch(checked.headline, /regressed|failed/, "only checks regress or fail");

  run.measures[0].better = "lower";
  run.measures[0].summary = { ...run.measures[0].summary, worse: 1, improved: 9, verdict: "better" };
  const better = structuredClone(facts.measured_run);
  better.measures = run.measures;
  assert.equal(say(better).headline, "b is better on words in 9 of 15 prompts");
  assert.equal(say(better).tone, "good");
  assert.equal(say({ ...better, measures: [] }).headline, "3 of 4 answers differ", "no measures: the headline of before");
});

test("the add form escapes typed text, keeps the defaults short, and says what is missing", () => {
  const build = (fields) => plain(FL.measures.buildSpec({ name: "", text: "", ask: "", low: "1", high: "5", labels: "", better: "", ...fields }));
  assert.deepEqual(build({ way: "count", name: "dots", text: "a.b (c)*" }), { spec: { name: "dots", rule: "count:a\\.b \\(c\\)\\*" } });
  assert.equal(FL.measures.howText({ rule: "count:a\\.b \\(c\\)\\*" }), 'Times "a.b (c)*" appears', "the text as it was typed");
  assert.equal(FL.measures.howText({ rule: "count:\\d+" }), "Matches of the pattern \\d+");
  assert.equal(FL.measures.howText(build({ way: "number", name: "n", text: "Score:" }).spec), 'The number after "Score:"');
  assert.equal(FL.measures.howText(build({ way: "number", name: "n" }).spec), "The first number in the answer");
  assert.deepEqual(build({ way: "words" }), { spec: { name: "words", rule: "words" } }, "a rule without text names itself");
  assert.deepEqual(build({ way: "ask_scale", name: "polite", ask: "How polite?", better: "higher" }), { spec: { name: "polite", ask: "How polite?", scale: [1, 5], better: "higher" } });
  assert.deepEqual(build({ way: "ask_labels", name: "tone", ask: "Tone?", labels: "formal, casual, formal", better: "casual" }), { spec: { name: "tone", ask: "Tone?", choices: ["formal", "casual"], better: "casual" } });
  assert.deepEqual(build({ way: "ask_yes_no", name: "on topic", ask: "On topic?" }), { spec: { name: "on topic", ask: "On topic?", kind: "yes_no" } });
  assert.equal(build({ way: "ask_scale", ask: "Q?" }).field, "name");
  assert.equal(build({ way: "ask_scale", name: "q" }).field, "ask");
  assert.equal(build({ way: "ask_scale", name: "q", ask: "Q?", low: "5", high: "1" }).field, "low");
  assert.equal(build({ way: "ask_labels", name: "q", ask: "Q?", labels: "one" }).field, "labels");
  assert.equal(build({ way: "contains", name: "q" }).field, "text");
  assert.deepEqual(plain(FL.measures.betterOptions({ way: "ask_labels", labels: "a, b" })), [["", "Neither"], ["a", "a"], ["b", "b"]]);
  assert.deepEqual(plain(FL.measures.specOf({ ...facts.measured_run.measures[1] })), { name: "polite", ask: "How polite?", kind: "number", scale: [1, 5], better: "higher" }, "a spec for a new comparison has no values");
});

test("the instructions for an agent name the run and the two commands, and loop until nothing remains", () => {
  const text = FL.measures.agentText({ run_id: "run_x1", measures: [] });
  assert.match(text, /difflens metric next run_x1 --json/);
  assert.match(text, /difflens metric score run_x1 scores\.jsonl/);
  assert.match(text, /\{"key": "\.\.\.", "measure": "\.\.\.", "value": \.\.\., "why": "a short reason"\}/);
  assert.match(text, /"remaining" is 0/);
});

test("a prompt says its outcome in a sentence, unless its label or the one card says it all", () => {
  const view = (p, run = {}) => Object.assign(Object.create(FL.RunView.prototype), { run: { mode: "results_diff", prompts: [p], measures: [], ...run } });
  const needs = (p, run) => view(p, run).needsSentence(p, FL.explain.promptStatus(p));
  const same = { prompt_id: "p1", text_a: "4", text_b: "4", stop_reason_a: "eos", stop_reason_b: "eos", lockstep_source: "none" };
  assert.equal(needs(same), false, "one card says that both wrote this");
  assert.equal(needs({ ...same, stop_reason_b: "max_tokens" }), true, "two cards with the same text");
  assert.equal(needs({ ...same, text_b: "five" }), true, "no check and no measure");
  assert.equal(needs({ ...same, text_b: "five" }, { measures: [{ name: "words" }] }), false, "the measures say which is better");
  const check = (passed) => [{ name: "max_length", passed, detail: `len=${passed ? 12 : 812}` }];
  const long = { ...same, text_b: "five", check_delta: "pass->fail", checks_a: check(true), checks_b: check(false), original_prompt: { checks: [{ type: "max_length", value: 500 }] } };
  assert.equal(needs(long), true);
  const [row] = plain(FL.explain.checkRows(long));
  assert.deepEqual([row.length_a, row.length_b], ["12", "812"], "the table shows by how much");
});

test("the list groups the prompts by outcome with the worst first, or by one measure", () => {
  const prompt = (id, check_delta, triage_score, text_b = "b") => ({ prompt_id: id, prompt_text: id, text_a: "a", text_b, check_delta, triage_score });
  const prompts = [prompt("p1", "fail->fail", 9), prompt("p2", "pass->pass", 1, "a"), prompt("p10", "pass->fail", 2), prompt("p3", "pass->fail", 2), prompt("p4", "pass->fail", 5), prompt("p5", "fail->pass", 7)];
  const words = { name: "words", kind: "number", values: { p1: { a: 3, b: 1, change: "worse" }, p2: { a: 1, b: 1, change: "same" }, p5: { a: 1, b: 9, change: "better" }, p4: { a: 9, b: 1, change: "worse" } } };
  const view = Object.assign(Object.create(FL.RunView.prototype), { run: { prompts, measures: [words] }, state: { measure: null, subset: null, search: "", sort: "impact" } });
  const ids = () => plain(view.promptGroups().map(([title, list]) => [title, list.map((p) => p.prompt_id)]));
  assert.deepEqual(ids(), [["Regressed", ["p4", "p3", "p10"]], ["Fixed", ["p5"]], ["Both failed", ["p1"]], ["Same", ["p2"]]]);
  view.state.measure = "words";
  assert.deepEqual(ids(), [["words", ["p4", "p1", "p5"]]], "the larger change first, and no prompt that stayed the same");
});

test("only an answer that did not stop on its own is a loop", () => {
  const end = (text, reason) => FL.explain.ending({ text_b: text, stop_reason_b: reason, token_count_b: 20, lockstep_source: "b" }, "b").kind;
  const laugh = "ha ".repeat(12).trim();
  const table = "| a | b |\n| 0 | 0 |\n| 0 | 0 |\n| 0 | 0 |\n| 0 | 0 |";
  for (const text of [laugh, table]) assert.deepEqual(["eos", "unknown", "max_tokens", "loop"].map((reason) => end(text, reason)), ["stopped", "unknown", "loop", "loop"]);
  assert.equal(end("A short answer.", "max_tokens"), "cut");
});

test("a long text shows the words that changed, and not one block", () => {
  const join = (parts, side) => parts.filter(([op]) => op === "=" || op === side).map(([, text]) => text).join("");
  const marked = (parts) => parts.filter(([op]) => op !== "=").reduce((n, [, text]) => n + text.length, 0);
  const words = (n, seed = 7919) => Array.from({ length: n }, (_, i) => `w${(i * seed) % 1499}`);
  // The same words come back again and again, as in real text, and one word in the middle is another one.
  for (const n of [1500, 12000]) {
    const a = words(n);
    const b = a.map((word, i) => (i === Math.floor(n / 2) ? "changed" : word));
    const [left, right] = [`Start. ${a.join(" ")}`, `Begin. ${b.join(" ")} end`];
    const parts = FL.diffText(left, right);
    assert.deepEqual([join(parts, "-"), join(parts, "+")], [left, right], "no text gets lost");
    assert.ok(marked(parts) < 100, `${n} words: ${marked(parts)} characters are marked`);
  }
  const [a, b] = [words(3000).join(" "), words(3000).map((w) => w.toUpperCase()).join("-")];
  const parts = FL.diffText(a, b);
  assert.deepEqual([join(parts, "-"), join(parts, "+")], [a, b], "two texts with nothing in common");
});

test("worse and better come from the test of the engine, and the form has the margin", () => {
  const direction = (verdict) => FL.measures.direction({ better: "higher", summary: { compared: 50, worse: 20, improved: 1, verdict } });
  assert.deepEqual(["worse", "better", "leaning_worse", "leaning_better", "changed", "unchanged", undefined].map(direction), ["worse", "better", null, null, null, null, null]);
  const { spec, error } = FL.measures.buildSpec({ way: "words", margin: "5" });
  assert.deepEqual([spec.margin, error], [5, undefined]);
  assert.equal(FL.measures.buildSpec({ way: "words", margin: "-1" }).field, "margin");
});

test("a row of a manifest stands in for its prompt until the rest is there", () => {
  const spec = { type: "max_length", value: 16, name: "short" };
  const row = { prompt_id: "p1", prompt_text: "Yes or no?", text_equal: false, text_identical: false, word_overlap: 0.25, check_delta: "pass->fail", lockstep_source: "b", mean_kl: 2.5, top1_flips: 3,
    checks_a: [{ name: "short", passed: true, detail: "len=3 <= 16" }], checks_b: [{ name: "short", passed: false, detail: "len=99 <= 16" }], check_specs: [spec] };
  const run = FL.runOf({ run_id: "r", status: "completed", model_a: { raw: "o/a" }, model_b: { raw: "o/b" }, prompts: [], prompt_index: [row], metrics: [{ name: "words" }], measures: [] });
  const [p] = run.prompts;
  assert.deepEqual([p.isRow, FL.explain.promptStatus(p).label, FL.explain.overlap(p), FL.explain.promptKl(p), run.measures.length], [true, "Regressed", 0.25, 2.5, 1]);
  assert.equal(FL.explain.summarizePrompt(p, run).text, "b wrote 99 characters, over the limit of 16. a passed.");
  assert.equal(FL.explain.summarizeRun(run).headline, "b failed the only prompt that a passed");
  const filled = FL.fillPrompt(p, { prompt_id: "p1", text_a: "no", text_b: "x".repeat(99), lockstep_tokens: [{ pos: 0 }], lockstep_a: [{ pos: 0 }, { pos: 1 }], lockstep_b: [] });
  assert.equal(filled, p, "views and caches hold the same object");
  assert.deepEqual([p.isRow, FL.explain.tokensOf(p, "b").length, FL.explain.tokensOf(p, "a").length], [false, 1, 2]);
  const whole = { run_id: "r", prompts: [p], prompt_index: [row] };
  assert.equal(FL.runOf(whole).prompts[0], p, "a report has the whole prompts");
});

test("the list can be cut by text, and sorted by what changed", () => {
  const prompts = [["p1", "Write a poem", 10, 90], ["p2", "Write code", 50, 40], ["p3", "Add two numbers", 5, 5]].map(([prompt_id, prompt_text, a, b], i) => ({ prompt_id, prompt_text, category: i ? "code" : "text", text_equal: false, token_count_a: a, token_count_b: b, triage_score: i, mean_delta_h: -i }));
  const view = Object.assign(Object.create(FL.RunView.prototype), { run: { prompts, measures: [] }, state: { measure: null, subset: null, search: "", sort: "impact" } });
  const ids = (state) => { Object.assign(view.state, state); return plain(view.visiblePrompts().map((p) => p.prompt_id)); };
  assert.deepEqual([ids({}), ids({ sort: "length" }), ids({ sort: "entropy" }), ids({ sort: "id" })], [["p3", "p2", "p1"], ["p1", "p2", "p3"], ["p3", "p2", "p1"], ["p1", "p2", "p3"]]);
  assert.deepEqual([ids({ search: "write" }), ids({ search: "CODE write" }), ids({ search: "p3" }), ids({ search: "zebra" })], [["p1", "p2"], ["p2"], ["p3"], []]);
  assert.deepEqual(ids({ search: "", subset: { title: "x", ids: ["p2"] } }), ["p2"]);
});

test("a probability is exact, and never 0% or 100%", () => {
  assert.deepEqual([0, 3.2e-5, 0.0002, 0.0456, 0.5, 0.9994, 0.99998, 1, null].map(FL.explain.percent), ["<1e-6", "3.2e-5", "0.02%", "4.6%", "50.0%", "99.94%", ">99.99%", ">99.99%", "–"]);
});

test("each view option turns on and off by itself", () => {
  const { prefs } = FL;
  assert.deepEqual(["list", "side", "chart"].map(prefs.shows), [true, true, false]);
  const seen = [];
  const stop = prefs.subscribe((key, value) => seen.push(`${key}: ${value}`));
  prefs.show("chart", true);
  prefs.show("chart", true);
  prefs.show("list", false);
  prefs.show("side", false);
  prefs.show("chart", false);
  stop();
  assert.deepEqual(seen, ["view: list side chart", "view: side chart", "view: chart", "view: "]);
  assert.throws(() => prefs.set("view", "unknown"), /Unknown setting/);
  prefs.set("view", "list side");
});
