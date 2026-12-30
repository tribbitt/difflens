# DiffLens

`git diff` for LLM checkpoints — catch setup bugs in 2 seconds, pinpoint which prompts regressed, and click any flipped token to X-ray the exact layers behind the shift, locally or over SSH.

## Quick Start

```bash
# Install with ML runtime
uv pip install -e ".[ml]"

# Static preflight (<2s, 0 VRAM)
difflens check ./base-ckpt ./sft-ckpt

# Zero-GPU eval/rollout diff
difflens diff --results eval_a.jsonl eval_b.jsonl

# Full GPU checkpoint diff (local or over SSH)
difflens diff meta-llama/Llama-3.1-8B-Instruct h100:runs/lora-v2

# Launch native desktop app (falls back to browser on headless/SSH machines)
difflens

# Or open in your web browser explicitly
difflens --browser

# Install clickable DiffLens.app into ~/Applications (macOS)
difflens install-app
```

## Architecture
- `difflens.desktop`: Native desktop window wrapper (`pywebview` / macOS WKWebView) with native folder/file dialogs, theme sync, window bounds persistence, VRAM cleanup on close, and `DiffLens.app` bundle generator.
- `difflens.preflight`: Zero-VRAM static checkpoint, tokenizer/template, FSDP/safetensors, LoRA no-op, and VRAM safety checks.
- `difflens.results_diff`: Zero-GPU rollout/eval diffing and regression ranking.
- `difflens.engine`: PyTorch/HF/PEFT inference (dual, sequential, single-base LoRA hot-swap), raw-token-ID lockstep diff, Delta Logit Lens, Layer Residual Shift, Block-Level Attention/SSM vs. MLP DLA, Edit & Re-branch, and code snippet export.
- `difflens.remote`: SSH host discovery, remote doctor, checkpoint probing, GPU leases, and streaming remote worker.
- `difflens.model_catalog`: Models on this machine for the model picker (recent runs, Hugging Face cache, nearby checkpoints), from folder listings and small JSON files only.
- `difflens.cli` & `difflens.api`: Co-equal CLI (`--json` agent contract + strict exit codes), token-authenticated FastAPI REST/SSE backend, plain-English desktop UI, and zero-CDN offline HTML report export.
