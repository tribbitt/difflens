# DiffLens

DiffLens compares two language models: the one you had, and the one you just trained. It gives both the same prompts, shows
which answers got worse, and lets you open any token to see the layers where the models part.

![A finished run: the prompts on the left, both answers in the middle, and the layers of one token on the right](docs/run.png)

You can use it as a desktop app, in a browser, or from the command line. Runs stay on your machine, in `~/.cache/difflens`.

## Install

On a Mac with Apple silicon and macOS 14 or later, or on Linux, paste this in a terminal:

```bash
curl -LsSf https://raw.githubusercontent.com/tribbitt/difflens/main/install.sh | sh
```

It gets everything DiffLens needs: [uv](https://docs.astral.sh/uv/) if you do not have it, and a Python and PyTorch that only
DiffLens uses. You need about 2 GB of disk space, and no admin password. Run the same line again to update.

Then open **DiffLens** from Spotlight, or from the application menu on Linux.

To remove it: `uv tool uninstall difflens`, and move DiffLens from the `Applications` folder in your home folder to the Trash. If
your shell does not find `uv`, it is in `~/.local/bin`. On Linux, also delete `~/.local/share/applications/difflens.desktop`.

Windows does not work yet. [docs/windows.md](docs/windows.md) lists what is missing.

## First comparison

![The model picker: Model A is set, and a search shows the models on this machine](docs/picker.png)

1. Pick Model A, the baseline, and Model B, the one you want to test. The list has the models of your last runs, your Hugging Face
   cache, and other checkpoints next to them. You can also type a folder or a Hugging Face name.
2. Read Preflight. It checks the files before any weights load, and surfaces blocking errors, confounders (such as two different chat templates), and training warnings.
3. Press Compare. The overview summarizes what changed, and the prompt list ranks regressions and high-divergence prompts first. In an answer, the highlight shows token-level KL divergence in nats. Click any token to inspect its top-k probabilities, rebranch, or open opt-in internals.

If you have no models yet, the page offers two small ones to try (540 MB together). Any other model from Hugging Face works, too: type
its name, such as `HuggingFaceTB/SmolLM2-135M`.

On a machine with no screen, `difflens` starts a server and prints an address to open in a browser.

## In the terminal

The app is enough for all of this page. For scripts, there is also a `difflens` command in `~/.local/bin`:

```bash
difflens check HuggingFaceTB/SmolLM2-135M HuggingFaceTB/SmolLM2-135M-Instruct
difflens diff HuggingFaceTB/SmolLM2-135M HuggingFaceTB/SmolLM2-135M-Instruct
```

`check` only reads small files. `diff` loads both models and prints a table with a run ID. Use that ID to look closer:

```bash
difflens list
difflens show RUN_ID                       # run summary & triage table
difflens show RUN_ID --ledger              # corpus shift ledger & Diff Mining NMF factors
difflens show RUN_ID g6                    # both answers for one prompt
difflens show RUN_ID g6.b.t84 --lens       # observational logit lens & block DLA for one token
difflens amplify MODEL_A MODEL_B -p "..." --alpha 0,0.5,1.0,1.5  # Model Diff Amplification (LDA)
difflens weights CKPT_A CKPT_B             # Tier-0 zero-GPU streaming safetensors / LoRA QR-SVD
difflens import eval_a.eval eval_b.eval    # import Inspect AI, lm-eval, Lighteval, verl/TRL, EQ-Bench
difflens probe RUN_ID g6 --op think-curve  # forced-</think> answer-flip curve & causal probes
difflens open RUN_ID                       # open the run in the app
difflens export RUN_ID --html report.html  # self-contained offline HTML report
```

`g6.b.t84` means prompt `g6`, the answer of Model B, token 84. `difflens show RUN_ID g6 --json` lists the tokens that have layer data.

If both models do not fit in memory, add `--sequential`. For a script or CI, `--fail-on-regression` ends with exit code 10 if a
prompt got worse.

### Your own prompts

Without a suite, DiffLens uses 15 built-in prompts. Your own prompts say much more about your model. Put one JSON object on each line:

```json
{"id": "refund-1", "prompt": "Return the order number in this text as JSON: order 4471 arrived broken.", "tag": "guard", "checks": ["json", {"type": "contains", "value": "4471"}]}
{"id": "tone-1", "prompt": "Write one polite sentence that says the package is late.", "tag": "target", "checks": ["no_loop"]}
```

```bash
difflens diff MODEL_A MODEL_B --suite prompts.jsonl
```

`guard` is for what must keep working, and `target` for what your change should improve. The check types are `json`, `contains`,
`not_contains`, `regex`, `exact_match`, `min_length`, `max_length`, and `stop_reason`. `no_loop` is short for a `stop_reason` check
that fails an answer that repeats itself or hits the token limit. To keep a prompt from a run for later, use
`difflens pin RUN_ID g6 --suite prompts.jsonl`.

## Custom evaluation metrics

A check is binary pass/fail. A **metric** assigns each answer a number, a yes/no value, or a category label, and compares Model A and Model B with paired BCa bootstrap 95% confidence intervals, exact Wilcoxon / McNemar $p$-values, and Benjamini-Hochberg FDR $q$-values. Press **Add metric** in a run, or use `difflens metric` (`difflens measure` remains supported as an alias). Models do not re-run.

Rule-based metrics score immediately:

```bash
difflens metric add RUN_ID length --rule words
difflens metric add RUN_ID apologies --rule "count:sorry|apolog" --better lower
```

Rubric metrics (`--ask`) support blind scoring:

```bash
difflens metric add RUN_ID polite --ask "How polite is it? 1 is rude, 5 is very polite." --scale 1-5 --better higher
difflens metric add RUN_ID tone --ask "What tone does it have?" --choices formal,casual
```

You can score them in the app, or let a coding agent score blind answers with `difflens metric next RUN_ID --json` (which omits model identities) and save results with `difflens metric score RUN_ID scores.jsonl`.

To run the same metrics automatically in every run, define `metrics:` (legacy `measures:` is also accepted) in `difflens.yaml`:

```yaml
suite: prompts.jsonl
metrics:
  length: words
  polite: {ask: "How polite is it? 1 is rude, 5 is very polite.", scale: [1, 5], better: higher}
```

## LoRA adapters

Give the base as Model A and the adapter folder as Model B:

```bash
difflens diff HuggingFaceTB/SmolLM2-135M ./my-adapter
```

DiffLens reads the name of the base from the adapter. If it is not there, or is wrong, add `--base MODEL`. If A is that
base, it usually loads only once and serves both sides.

## Models on another machine

Any host that `ssh` can reach without a password prompt works. Write the host, a colon, and the path:

```bash
difflens doctor gpu-box
difflens diff gpu-box:runs/base gpu-box:runs/new
```

The run happens on that machine, and the results come back to yours. Install DiffLens there too, with the same line as above. A
copy in `~/.venv`, in `~/venv`, or for the `python3` on its PATH works, too. `doctor` shows which Python it found. Both models must
be on the same machine: DiffLens does not copy weights.

## Outputs you already have

If an eval already saved the answers of both models, compare the files. No model loads:

```bash
difflens diff --results old.jsonl new.jsonl
```

Each line needs an `id` and an `output`. `prompt`, `tag`, and `passed` are optional:

```json
{"id": "q1", "prompt": "What is 17 * 24?", "output": "408", "passed": true}
```

There is no token or layer data for such a run. To get it, run the prompts that got worse with the real models:

```bash
difflens diff MODEL_A MODEL_B --from-run RUN_ID --only-regressions
```

## Use it with a coding agent

```bash
difflens skill
difflens skill install --dir PATH/TO/SKILL_FOLDER
```

The first command prints a guide for agents: which commands to run, what the fields mean, and what a run does and does not show.
The second one saves it as `SKILL.md`. Most commands take `--json`, and their output names the next useful command.

## What the numbers mean

- **Regressed**: Model A passed all checks for a prompt, and Model B failed at least one (`pass->fail`).
- **Metric verdicts (`worse`, `better`, `leaning_worse`, `leaning_better`, `changed`, `unchanged`)**: statistical comparison of Model B vs Model A using paired BCa bootstrap 95% CIs, exact Wilcoxon signed-rank / exact McNemar $p$-values, and BH-FDR $q$-values. `leaning_*` means: *Moved in that direction on average, but the sample is too small or noisy to clear p < 0.05 (FDR-adjusted).*
- **Top-1 flip / top-1 match**: given the same prefix, whether Model A and Model B disagree on the argmax next token. A **confident flip** requires a top-1 flip where at least one side has top-1 margin ($p_1 - p_2$) $\ge 0.15$ and probability shift $\ge 0.10$.
- **KL(A‖B), KL(B‖A), JS, ΔH (all in `nats`)**: forward KL ($D_{\text{KL}}(P_A\|P_B)$, mode collapse / forgetting), reverse KL ($D_{\text{KL}}(P_B\|P_A)$, mode birth / policy drift), bounded symmetric Jensen-Shannon divergence ($D_{\text{JS}} \in [0, \ln 2]$), and entropy shift ($\Delta H = H(P_B) - H(P_A)$). On Top-$k$ endpoints (SGLang/vLLM/OpenAI), exact Schur-concave and KKT bounds are reported alongside tail mass.
- **Forking Concentration Index (FCI)**: ratio of mean $D_{\text{JS}}$ on top-20% highest-entropy tokens to bottom-80% tokens. High FCI indicates targeted decision-fork learning; FCI $\approx 1$ indicates uniform distribution shift (e.g. quantization or template drift).
- **Inflection / Logit lens / Block DLA**: observational (non-causal) layer readouts. `inflection_layer` is the earliest layer from which Model A and Model B continuously favor opposite tokens through the final layer. For causal attribution, use `difflens probe --op causal-lora` or `--op causal-patch`.
- **Triage score**: unsaturated lexicographic ranking `(triage_tier, triage_magnitude)` that puts NaN/Inf logits, execution errors, guard regressions, stop-reason regressions (`max_tokens` / repetition loop), and high-divergence shifts first.

## Limits

- A run says something about its own prompts and nothing else. "No regressions" on 15 prompts is a small test, not proof.
- By default each model answers once and always takes its most likely token. Use `--k 5` to sample several answers per prompt and
  compare how often each model passes. The token and layer views still show only the first answer.
- A check is a simple rule. An answer can pass and still be wrong, so read the answers.
- The scores of a judged measure are as good as the judge. A measure looks only at the first answer of each model.
- The layer views show where two models differ. They do not prove what caused it. Early layers are a rough guide.
- If the models have a different number of layers, their layers do not line up, and DiffLens names no split layer.
- For a run on another machine, only the tokens saved during the run have layer data. Set how many, for the whole
  run, with `--top-n-internals`. The same is true for an exported report.
- `--trust-remote-code` runs Python code that comes with a model. Use it only for models you trust.
- Remote endpoint API keys: set `DIFFLENS_API_KEY` (or per-side `DIFFLENS_API_KEY_A` / `DIFFLENS_API_KEY_B`). `OPENAI_API_KEY` is sent only to `https://api.openai.com`. Embedded credentials in URLs (`user:pass@host`) and cross-origin HTTP redirects are refused.

## Development

```bash
git clone https://github.com/tribbitt/difflens.git
cd difflens
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[ml,dev]"
python -m pytest
ruff check . && ruff format .
difflens
```

`./install.sh` in this folder installs your copy as the app.

The tests make their own tiny models and need no GPU. The web page in `src/difflens/web` is plain JavaScript and CSS, with no build
step.

| Path in `src/difflens` | What it does |
| --- | --- |
| `cli/`, `api/`, `desktop.py` | The command line, the local server, and the window |
| `app_install.py`, and `install.sh` at the top | What makes it an app of the system |
| `web/` | The page, and the parts that the HTML report shares with it |
| `preflight/` | Checks of the model files before weights load |
| `engine/` | Runs the models and reads their layers |
| `checks.py`, `results_diff.py` | Checks, the order of prompts, and saved outputs |
| `measures.py` | Values for each answer, by rule or by judgment |
| `prompts.py`, `specs.py`, `schemas.py` | How suites, models, and runs are written and read |
| `model_catalog.py`, `input_files.py` | The models, suites, and eval files on this machine, for the pickers |
| `remote/`, `jobs.py`, `storage.py` | SSH, background runs, and saved runs |

## License

[MIT](LICENSE)
