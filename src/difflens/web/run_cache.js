"use strict";

/*
 * Finished runs that were open before, so going back to one needs no request.
 *
 * Runs up to `maxBytes` share that much space, and the ones used last stay. A run that is larger than all of it has a place
 * of its own, for one: the last large run. So the way back to a large run is fast after any number of small runs or a new
 * comparison, and two large runs are never here together. Opening a second one drops the first.
 */

/**
 * The run of a manifest, which has a row for each prompt and not its texts and tokens. A row stands in for its prompt, with
 * `isRow`, until `FL.fillPrompt` adds the rest. An offline report has the whole prompts, and stays as it is.
 */
FL.runOf = (manifest) => ({ ...manifest, measures: manifest.metrics || manifest.measures || [], prompts: manifest.prompts?.length ? manifest.prompts : (manifest.prompt_index || []).map(FL.promptOfRow) });
FL.promptOfRow = (row) => ({ ...row, isRow: true, original_prompt: { checks: row.check_specs || [] } });
/** Add a whole prompt to its row. The object stays, because views and caches hold it. */
FL.fillPrompt = (row, prompt) => Object.assign(row, prompt, { isRow: false });

FL.RunCache = class RunCache {
  constructor({ maxRuns = 24, maxBytes = 32 * 2 ** 20 } = {}) {
    this.maxRuns = maxRuns;
    this.maxBytes = maxBytes;
    this.small = new Map(); // run_id to `{ run, bytes }`, the last used at the end
    this.large = null; // `{ run, bytes }`
  }

  entry(runId) { return this.large?.run.run_id === runId ? this.large : this.small.get(runId); }
  has(runId) { return this.entry(runId) !== undefined; }
  get(runId) { return this.entry(runId)?.run; }

  /** `bytes` is the size of the answer of the server. Leave it out for a run that came from here and was changed. */
  set(run, bytes = this.entry(run.run_id)?.bytes ?? 0) {
    this.delete(run.run_id);
    if (bytes > this.maxBytes) { this.large = { run, bytes }; return; }
    this.small.set(run.run_id, { run, bytes });
    let total = [...this.small.values()].reduce((sum, entry) => sum + entry.bytes, 0);
    for (const [id, entry] of this.small) {
      if (total <= this.maxBytes && this.small.size <= this.maxRuns) break;
      this.small.delete(id);
      total -= entry.bytes;
    }
  }

  delete(runId) {
    if (this.large?.run.run_id === runId) this.large = null;
    this.small.delete(runId);
  }
};
