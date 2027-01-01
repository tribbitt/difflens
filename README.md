# DiffLens

DiffLens compares two language models: the one you had, and the one you just trained. It gives both the same prompts, shows
which answers got worse, and lets you open any token to see what each model expected there.

![A finished run: the prompts on the left, both answers in the middle, and the probabilities of one token on the right](docs/run.png)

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
2. Read Preflight. It checks the files before any weights load, and says what can make the comparison misleading, such as
   two different chat templates.
3. Press Compare. The overview says what changed, and the list has the prompts that got worse first. In an answer, the color is the
   KL at each token. Click a token for its top-k probabilities, and to rebranch from it.
4. View options, in the top bar, show more or less: the list of your runs, more statistics, a KL chart, or what the other model
   puts first at each top-1 flip. DiffLens keeps your choice.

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
difflens show RUN_ID                       # the summary and the prompts
difflens show RUN_ID g6                    # both answers of one prompt
difflens show RUN_ID --ledger              # the tokens that Model B uses more or less
difflens show RUN_ID g6.b.t84 --lens       # the layers of one token
difflens open RUN_ID                       # the run in the app
difflens export RUN_ID --html report.html  # the run as one file that needs no DiffLens
```

`g6.b.t84` means prompt `g6`, the answer of Model B, token 84. `difflens show RUN_ID g6 --json` lists the tokens that have layer data.

More tools, each with `--help`:

```bash
difflens probe RUN_ID g6.b.t84 --op causal-patch         # which layers cause the difference
difflens probe RUN_ID g6 --op think-curve                # how the answer changes when <think> ends early
difflens amplify MODEL_A MODEL_B -p "..." --alpha 0,1,2  # text with the difference between the models made larger
difflens weights FOLDER_A FOLDER_B                       # which weights changed, without a GPU
difflens import a.eval b.eval                            # results from Inspect AI, lm-eval, Lighteval, verl, TRL or EQ-Bench
```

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

## Judge what matters to you

A check is only pass or fail. A **metric** gives each answer a number, a yes or no, or a label, and shows how the two models compare
on it. You choose what it looks for, and which direction is better, if any. DiffLens says "better" or "worse" only when a paired test
over the prompts is significant. Press **Add metric** in a run, or use the terminal. The models do not run again.

Some metrics follow a rule, and get their values at once:

```bash
difflens metric add RUN_ID length --rule words
difflens metric add RUN_ID apologies --rule "count:sorry|apolog" --better lower
```

Others are a question, for things that no rule can see:

```bash
difflens metric add RUN_ID polite --ask "How polite is it? 1 is rude, 5 is very polite." --scale 1-5 --better higher
difflens metric add RUN_ID tone --ask "What tone does it have?" --choices formal,casual
```

You can answer it yourself in the app, or let a coding agent do it. DiffLens does not call a judge model, and needs no API key: the
agent gets the answers with `difflens metric next RUN_ID --json`, without the name of the model that wrote them, and saves its scores
with `difflens metric score RUN_ID scores.jsonl`. Your own script can save scores in the same way.

To get the same metrics in each run, put them in your `difflens.yaml`. The old key `measures:` works, too:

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

- **Regressed**: Model A passed all checks of a prompt, and Model B failed at least one.
- **Worse, better, leaning, changed**: how Model B compares with Model A on a metric, from a paired test over the prompts: Wilcoxon
  signed-rank for numbers, McNemar for yes/no and labels, FDR-adjusted over the metrics of the run. "Leaning" means that it moved in
  that direction on average, but the sample is too small or noisy to clear p < 0.05. "Changed" is for a metric with no better side.
- **Top-1 flip**: both models read the same tokens, and their most likely next token is not the same. The rest is the **top-1 match**.
  A **confident flip** also has a clear top-1 margin (0.15 or more) and a clear change in probability (0.10 or more).
- **KL, JS, ΔH**: how far apart the next-token probabilities are, in nats. KL(A‖B) is high where Model B gave up what Model A
  expected, and KL(B‖A) where Model B does something new. JS is the symmetric one, at most 0.69. ΔH is the change in entropy: below 0,
  Model B is more certain. An endpoint only gives its top-k tokens, so there the values have bounds.
- **FCI**: the mean JS at the 20% of tokens with the highest entropy, divided by that of the other tokens. High means that the change is
  at the decisions. About 1 means that it is everywhere, as with quantization or another template.
- **Promoted and suppressed tokens**: tokens that Model B makes more or less probable over many prompts, sorted by a paired t value.
- **Logit lens, block DLA, inflection layer**: where a difference can be seen in the layers. The cause can be in an earlier layer. To
  find the cause, use `difflens probe --op causal-patch`, or `causal-lora` for an adapter.
- **Triage score**: only sets the order of the prompts. It has no meaning of its own.

## Limits

- A run says something about its own prompts and nothing else. "No regressions" on 15 prompts is a small test, not proof.
- By default each model answers once and always takes its most likely token. Use `--k 5` to sample several answers per prompt and
  compare how often each model passes. The token and layer views still show only the first answer.
- A check is a simple rule. An answer can pass and still be wrong, so read the answers.
- The scores of a judged metric are as good as the judge. A metric looks only at the first answer of each model.
- The layer views show where two models differ. They do not prove what caused it. Early layers are a rough guide.
- If the models have a different number of layers, their layers do not line up, and DiffLens names no inflection layer.
- For a run on another machine, only the tokens saved during the run have layer data. Set how many, for the whole
  run, with `--top-n-internals`. The same is true for an exported report.
- `--trust-remote-code` runs Python code that comes with a model. Use it only for models you trust.
- An endpoint gets your prompts. Put its key in `DIFFLENS_API_KEY`, or in `DIFFLENS_API_KEY_A` and `DIFFLENS_API_KEY_B`. DiffLens sends
  `OPENAI_API_KEY` only to `https://api.openai.com`. It refuses a key inside a URL and a redirect to another host.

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
