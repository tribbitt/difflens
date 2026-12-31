"""Unit tests for standalone hooks, projection, inflection, DLA, segment mapping, and ETA helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import (
    PreTrainedTokenizerFast,
)

from difflens.checks import summarize_inflection
from difflens.engine import (
    ModelAccessor,
    capture_position_trace,
    project_to_vocab,
)
from difflens.engine.generation import _build_generation_config
from difflens.engine.internals import _summarize_block_dla
from difflens.schemas import (
    LayerDLAPoint,
    LayerLensPoint,
    SamplingConfig,
)


def test_ssm_hybrid_and_modern_transformer_hooks_and_conservation() -> None:
    """Verify exact final-layer lens projection and residual-conservation DLA across SSMs, hybrids, and transformers."""
    from transformers import (
        BambaConfig,
        BambaForCausalLM,
        Gemma2Config,
        Gemma2ForCausalLM,
        JambaConfig,
        JambaForCausalLM,
        Mamba2Config,
        Mamba2ForCausalLM,
        MambaConfig,
        MambaForCausalLM,
        OPTConfig,
        OPTForCausalLM,
        Qwen3Config,
        Qwen3ForCausalLM,
        RecurrentGemmaConfig,
        RecurrentGemmaForCausalLM,
        RwkvConfig,
        RwkvForCausalLM,
    )

    passing_models = [
        (
            "Mamba",
            MambaForCausalLM(
                MambaConfig(vocab_size=64, hidden_size=32, state_size=8, num_hidden_layers=2, expand=2, conv_kernel=4)
            ),
        ),
        (
            "Mamba2",
            Mamba2ForCausalLM(
                Mamba2Config(
                    vocab_size=64,
                    hidden_size=32,
                    num_heads=4,
                    head_dim=16,
                    state_size=8,
                    num_hidden_layers=2,
                    expand=2,
                    conv_kernel=4,
                    n_groups=1,
                    chunk_size=8,
                )
            ),
        ),
        (
            "RecurrentGemma",
            RecurrentGemmaForCausalLM(
                RecurrentGemmaConfig(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    lru_width=32,
                    attention_window_size=8,
                    block_types=["recurrent", "attention"],
                )
            ),
        ),
        (
            "Jamba",
            JambaForCausalLM(
                JambaConfig(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    attn_layer_offset=1,
                    attn_layer_period=2,
                    expert_layer_period=2,
                    expert_layer_offset=1,
                    num_experts=2,
                    num_experts_per_tok=1,
                    mamba_d_state=8,
                    mamba_d_conv=4,
                    mamba_expand=2,
                )
            ),
        ),
        (
            "Bamba",
            BambaForCausalLM(
                BambaConfig(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    attn_layer_indices=[1],
                    mamba_n_heads=4,
                    mamba_d_head=16,
                    mamba_n_groups=1,
                    mamba_d_state=8,
                    mamba_d_conv=4,
                    mamba_expand=2,
                    mamba_chunk_size=8,
                )
            ),
        ),
        (
            "RWKV",
            RwkvForCausalLM(
                RwkvConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, attention_hidden_size=32, intermediate_size=64)
            ),
        ),
        (
            "Qwen3",
            Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                )
            ),
        ),
        (
            "Gemma2",
            Gemma2ForCausalLM(
                Gemma2Config(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                )
            ),
        ),
    ]

    inp = torch.tensor([[1, 5, 9, 12]])
    for name, model in passing_models:
        model.eval()
        acc = ModelAccessor(model)
        with torch.no_grad():
            tr = capture_position_trace(model, inp, target_pos=3, accessor=acc)
            lens_last = project_to_vocab(acc, tr.layer_residuals[-1])
        lens_err = float((lens_last - tr.final_logits).abs().max().item())
        assert lens_err < 1e-4, f"{name} lens error too high: {lens_err}"
        assert tr.dla_residual_rel_error is not None
        assert tr.dla_residual_rel_error <= 0.15, f"{name} DLA conservation error too high: {tr.dla_residual_rel_error}"

    # OPT (ungrouped fc1/fc2 MLP) must still fail conservation check so bogus DLA is never emitted
    opt = OPTForCausalLM(
        OPTConfig(vocab_size=64, hidden_size=32, ffn_dim=64, num_hidden_layers=2, num_attention_heads=4, word_embed_proj_dim=32)
    ).eval()
    opt_acc = ModelAccessor(opt)
    with torch.no_grad():
        opt_tr = capture_position_trace(opt, inp, target_pos=3, accessor=opt_acc)
        opt_lens_last = project_to_vocab(opt_acc, opt_tr.layer_residuals[-1])
    assert float((opt_lens_last - opt_tr.final_logits).abs().max().item()) < 1e-4
    assert opt_tr.dla_residual_rel_error is not None and opt_tr.dla_residual_rel_error > 0.15


def test_greedy_settings_clear_every_sampling_filter() -> None:
    cfg = _build_generation_config(SamplingConfig(mode="greedy"), pad_token_id=0, eos_token_id=1)
    assert cfg.do_sample is False
    assert [cfg.temperature, cfg.top_p, cfg.top_k, cfg.typical_p, cfg.min_p] == [None] * 5


def _lens_points(pairs: list[tuple[float, float]]) -> list[LayerLensPoint]:
    return [
        LayerLensPoint(
            layer=i,
            logit_a_token_a=0.0,
            logit_a_token_b=ga,
            logit_b_token_a=0.0,
            logit_b_token_b=gb,
            delta_logit_diff=round(gb - ga, 4),
        )
        for i, (ga, gb) in enumerate(pairs)
    ]


def test_inflection_summary_is_true_for_the_layers_it_names() -> None:
    # Real shape (t1.b.t0): both lean to B through L19, A crosses to its token at L20, biggest jump at L26
    pairs = [(3.0, 8.0)] * 19 + [(0.17, 9.65), (-2.80, 9.29), (-1.25, 11.60), (-4.91, 10.62), (-8.12, 12.70), (-5.64, 10.25)]
    layer, step_layer, summary = summarize_inflection(_lens_points(pairs))
    assert (layer, step_layer) == (20, 23)
    assert summary == "Splits at L20 (gap +12.09 logit, +15.89 at L24, largest step +5.29 at L23)"

    # Multiple crossings: brief split at L1 re-converges at L2, permanent split starts at L3
    crossing = _lens_points([(2.0, 5.0), (-0.7, 9.8), (0.6, 11.3), (-8.0, 12.1), (-5.5, 6.5)])
    layer, step_layer, summary = summarize_inflection(crossing)
    assert (layer, step_layer) == (3, 3)
    assert summary == "Splits at L3 (gap +20.10 logit, +12.00 at L4)"

    # Tiny wobble near zero (+0.04) is ignored as noise; split starts once both sides clear 0.1 logit
    wobble = _lens_points([(-12.8, -0.16), (-12.6, 0.04), (-14.5, 0.83), (-8.0, 1.66)])
    layer, _, summary = summarize_inflection(wobble)
    assert layer == 2 and summary.startswith("Splits at L2")

    # Genuine split from L0
    layer, _, summary = summarize_inflection(_lens_points([(-2.0, 2.0), (-2.1, 2.1)]))
    assert layer == 0 and summary.startswith("Splits from L0")

    # Uncalibrated early layers with huge same-side logits do not trigger a false L0 split
    early_giant = _lens_points([(-143.8, -5.6), (-120.0, -3.0), (-1.0, 1.6), (-1.6, 3.6)])
    layer, _, _ = summarize_inflection(early_giant)
    assert layer == 2


def test_inflection_summary_reports_no_split_when_there_is_none() -> None:
    # Both models favor the same token at the final layer (even with a large logit difference)
    layer, step_layer, summary = summarize_inflection(_lens_points([(-1.0, -1.0), (-3.5, -4.3)]))
    assert layer is None and step_layer == 1 and "No split" in summary

    # Transient mid-layer crossing that re-converges by the final layer -> no split
    layer, _, summary = summarize_inflection(_lens_points([(-1.0, -1.0), (-0.5, 0.6), (-0.2, -0.7)]))
    assert layer is None and "No split" in summary

    # Opposite signs at final layer, but within 0.25-logit tie noise -> no clear split
    layer, _, summary = summarize_inflection(_lens_points([(0.0, 0.0), (-0.05, 0.05)]))
    assert layer is None and "No clear split" in summary

    # Genuine small flip that clears 0.25-logit total gap (even if one side is narrow, e.g. +0.08)
    layer, _, _ = summarize_inflection(_lens_points([(-2.0, -1.0), (-2.0, 0.08)]))
    assert layer == 1

    # Different layer counts -> layers are unaligned, so no split layer is reported
    layer, step_layer, summary = summarize_inflection(
        _lens_points([(-2.0, 2.0), (-3.0, 3.0)]),
        num_layers_a=24,
        num_layers_b=32,
        layer_count_mismatch=True,
    )
    assert (layer, step_layer) == (None, None)
    assert "No aligned split" in summary and "24" in summary and "32" in summary

    # Identical logits across all layers
    assert summarize_inflection(_lens_points([(1.0, 1.0), (-2.0, -2.0)])) == (
        None,
        None,
        "Identical logits across all layers (Δ=0.00)",
    )


def test_dla_summary_tells_blocks_that_oppose_the_shift_from_blocks_that_cause_it() -> None:
    def _points(*blocks: tuple[float, float]) -> list[LayerDLAPoint]:
        return [
            LayerDLAPoint(layer=i, attn_delta_logit=a, mlp_delta_logit=m, total_delta_logit=a + m)
            for i, (a, m) in enumerate(blocks)
        ]

    # The largest block works against the shift, so it is not the peak
    band, summary = _summarize_block_dla(_points((0.0, 0.1), (0.2, 2.5), (0.1, 0.2), (0.0, -3.1)), shift=1.0)
    assert band == [1]
    assert summary.startswith("Peak: L1 MLP pushes toward Model B's choice (+2.70 logit")
    assert "opposed by L3 MLP, which pushes against Model B's choice (-3.10 logit)" in summary

    # The shift itself goes against Model B's choice
    band, summary = _summarize_block_dla(_points((-4.0, 0.0), (0.0, 0.5)), shift=-3.5)
    assert band == [0]
    assert summary.startswith("Peak: L0 Attn pushes against Model B's choice (-4.00 logit")
    assert "opposed by" not in summary

    assert _summarize_block_dla(_points((0.0, 0.0)), shift=0.0) == (
        [],
        "Identical logits across all blocks (0% shift)",
    )


def test_read_adapter_config_checks_hf_cache_without_importing_peft(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cached Hub models avoid importing peft just to check for adapter_config.json."""
    import sys

    import huggingface_hub

    from difflens.engine import loader as loader_mod
    from difflens.schemas import ModelRef

    cfg_file = tmp_path / "config.json"
    cfg_file.write_text('{"model_type": "llama"}', encoding="utf-8")
    adapter_file = tmp_path / "adapter_config.json"
    adapter_file.write_text('{"peft_type": "LORA", "r": 8}', encoding="utf-8")

    # Simulate peft being unavailable to prove cache hits never import it
    monkeypatch.setitem(sys.modules, "peft", None)

    def _fake_cache_full(*, repo_id: str, filename: str, revision: str | None = None):
        return str(cfg_file) if filename == "config.json" else None

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", _fake_cache_full)
    ref_full = ModelRef(raw="org/full-model", kind="hf_hub", path="org/full-model")
    assert loader_mod._read_adapter_config(ref_full) is None

    def _fake_cache_lora(*, repo_id: str, filename: str, revision: str | None = None):
        return str(adapter_file) if filename == "adapter_config.json" else None

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", _fake_cache_lora)
    ref_lora = ModelRef(raw="org/lora-model", kind="hf_hub", path="org/lora-model")
    assert loader_mod._read_adapter_config(ref_lora) == {"peft_type": "LORA", "r": 8}


def test_project_trace_keeps_fp32_layer_logits_for_large_vocab() -> None:
    """Layer logits stay float32 for vocab > 16,384 so large logits do not lose ~0.031 precision to fp16."""
    from difflens.engine.hooks import ModelAccessor, PositionTrace
    from difflens.engine.internals import _project_trace_data

    vocab_size, hidden = 20000, 4

    class _LargeVocabStub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])
            self.lm_head = torch.nn.Linear(hidden, vocab_size, bias=False)
            with torch.no_grad():
                self.lm_head.weight.zero_()
                # At magnitude ~40, fp16 ULP is 0.03125 so 40.0 and 40.01 would collapse to the same fp16 value
                self.lm_head.weight[0, 0] = 40.0
                self.lm_head.weight[1, 0] = 40.01

    model = _LargeVocabStub()
    acc = ModelAccessor(model)
    res = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    final_logits = model.lm_head(res).detach()
    trace = PositionTrace(
        target_pos=0,
        layer_residuals=[res],
        attn_deltas=[None],
        mlp_deltas=[None],
        final_hidden=res,
        pre_norm_final=res,
        norm_scale=1.0,
        final_logits=final_logits,
        last_layer_logits=final_logits,
    )
    data = _project_trace_data(acc, trace, 0, 1)
    assert data.layer_logits[0].dtype == torch.float32
    assert abs(float(data.layer_logits[0][1] - data.layer_logits[0][0]) - 0.01) < 1e-5


def test_segment_mapping_fuzz_exact_for_byte_level_and_byte_fallback_tokenizers() -> None:
    """Segment mapping matches exact prefix decoding across both ByteLevel (fast path) and ByteFallback (exact path)."""
    import copy
    import random

    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers import decoders, models, pre_tokenizers

    from difflens.checks import segment_completion
    from difflens.engine.lockstep import (
        _is_monotonic_byte_level_tokenizer,
        _map_tokens_to_segments,
        _map_tokens_to_segments_exact,
    )
    from difflens.schemas import TokenDiff

    def _run_fuzz(tok: PreTrainedTokenizerFast, id_gens: list[list[int]], n_cases: int, expect_fast: bool) -> None:
        assert _is_monotonic_byte_level_tokenizer(tok) is expect_fast
        rng = random.Random(13)
        for _ in range(n_cases):
            ids: list[int] = []
            for _ in range(rng.randint(1, 24)):
                ids.extend(rng.choice(id_gens))
            segs = segment_completion(tok.decode(ids, skip_special_tokens=True))
            tds = [
                TokenDiff(
                    pos=i,
                    token_id=tid,
                    token_text="",
                    kl=round(rng.random(), 6),
                    prob_a=0.5,
                    prob_b=0.5,
                    top1_id_a=0,
                    top1_text_a="",
                    top1_prob_a=0.5,
                    top1_id_b=0,
                    top1_text_b="",
                    top1_prob_b=0.5,
                )
                for i, tid in enumerate(ids)
            ]
            t_got, s_got = copy.deepcopy(tds), copy.deepcopy(segs)
            t_ref, s_ref = copy.deepcopy(tds), copy.deepcopy(segs)
            _map_tokens_to_segments(ids, t_got, s_got, tok)
            _map_tokens_to_segments_exact(ids, t_ref, s_ref, tok)
            assert [x.segment for x in t_got] == [x.segment for x in t_ref]
            assert [(s.kind, s.token_start, s.token_end, s.mean_kl, s.max_kl) for s in s_got] == [
                (s.kind, s.token_start, s.token_end, s.mean_kl, s.max_kl) for s in s_ref
            ]

    # 1. Pure ByteLevel BPE tokenizer (fast binary-search path, clean_up_tokenization_spaces=False)
    bl_alphabet = pre_tokenizers.ByteLevel.alphabet()
    bl_vocab = {ch: i for i, ch in enumerate(bl_alphabet)}
    for w in ("hello", "world", "<think>", "</think>", "<tool_call>", "</tool_call>", "</s>"):
        if w not in bl_vocab:
            bl_vocab[w] = len(bl_vocab)
    bl_tk = HFTokenizer(models.BPE(vocab=bl_vocab, merges=[]))
    bl_tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bl_tk.decoder = decoders.ByteLevel()
    bl_tok = PreTrainedTokenizerFast(tokenizer_object=bl_tk, eos_token="</s>", clean_up_tokenization_spaces=False)
    bl_chunks = [[bl_vocab[w]] for w in ("hello", "world", "<think>", "</think>", "<tool_call>", "</tool_call>", "</s>")] + [
        bl_tok.encode(ch, add_special_tokens=False) for ch in ("日", "😀", "é", "語", " ")
    ]
    _run_fuzz(bl_tok, bl_chunks, n_cases=400, expect_fast=True)

    # 2. Llama/Mistral-style ByteFallback tokenizer (must use exact fallback; prefixes shrink on UTF-8 collapse)
    bf_vocab = {f"<0x{i:02X}>": i for i in range(256)}
    bf_words = ["▁hello", "▁world", "<think>", "</think>", "<tool_call>", "</tool_call>", "▁x", "\n", "</s>"]
    for w in bf_words:
        bf_vocab[w] = len(bf_vocab)
    bf_tk = HFTokenizer(models.BPE(vocab=bf_vocab, merges=[], byte_fallback=True, unk_token=None))
    bf_tk.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(" ", 1, 0)]
    )
    bf_tok = PreTrainedTokenizerFast(tokenizer_object=bf_tk, eos_token="</s>", clean_up_tokenization_spaces=False)
    bf_chunks = (
        [[bf_vocab[w]] for w in bf_words]
        + [[bf_vocab[f"<0x{b:02X}>"] for b in ch.encode("utf-8")] for ch in ("日", "😀", "é", "語", "ẞ")]
        + [[bf_vocab[f"<0x{b:02X}>"] for b in "😀".encode()[:2]]]
    )
    _run_fuzz(bf_tok, bf_chunks, n_cases=400, expect_fast=False)


def test_estimate_eta_sec_omits_early_noise_and_ignores_warmup_outlier() -> None:
    """ETA gives None until enough prompts finish, drops a prompt-0 warmup spike, and tracks remaining work."""
    from difflens.engine.diff_engine import _estimate_eta_sec

    # 15-prompt suite: no basis yet at 1 or 2 prompts, and None once all prompts finish
    assert _estimate_eta_sec([3.6], 15) is None
    assert _estimate_eta_sec([3.6, 1.1], 15) is None
    assert _estimate_eta_sec([1.0] * 15, 15) is None

    # Small suite (< 5 prompts): basis starts at 2 prompts
    assert _estimate_eta_sec([1.0], 3) is None
    assert _estimate_eta_sec([1.0, 1.0], 3) == 1.0

    # Prompt-0 warmup outlier (5.0s vs ~0.9s steady) is dropped instead of inflating ETA 3x
    eta = _estimate_eta_sec([5.0, 0.9, 0.8], 15)
    assert eta is not None and 9.0 <= eta <= 11.5

    # Real SmolLM2 max_new_tokens=24 per-prompt durations (excluding load): stays close to actual remaining
    durs_24 = [1.10, 1.15, 0.68, 0.85, 0.98, 1.08, 0.76, 0.71, 1.02, 0.71, 1.02, 1.04, 0.83, 0.92, 0.81]
    etas = [_estimate_eta_sec(durs_24[:k], 15) for k in range(1, 16)]
    assert etas[0] is None and etas[1] is None and etas[-1] is None
    for k in range(3, 15):
        actual_rem = sum(durs_24[k:])
        assert etas[k - 1] is not None
        assert 0.6 * actual_rem <= etas[k - 1] <= 1.5 * actual_rem, f"k={k}: eta={etas[k - 1]} vs {actual_rem}"

    # Bimodal short/long durations (e.g. SmolLM2-Instruct Pass 1: mix of 0.1s EOS and 0.75s max_tokens)
    # must not sawtooth by 2x+ between adjacent prompts
    bimodal = [0.85, 0.74, 0.07, 0.20, 0.74, 0.75, 0.17, 0.15, 0.73, 0.19, 0.73, 0.74, 0.75, 0.63, 0.74]
    bimodal_etas = [_estimate_eta_sec(bimodal[:k], 30) for k in range(3, 16)]
    for prev, curr in zip(bimodal_etas, bimodal_etas[1:]):
        assert prev is not None and curr is not None
        assert curr <= prev * 1.25 and prev <= curr * 1.5, f"sawtooth jump: {prev} -> {curr}"
