"""Tests for DiffLens core PyTorch / HuggingFace / PEFT diff & interpretability engine."""

from __future__ import annotations

import ast
import gc
import shutil
import warnings
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)

from difflens.checks import summarize_inflection
from difflens.engine import (
    DiffEngine,
    ModelAccessor,
    capture_position_trace,
    generate_repro_snippet,
    load_tokenizer,
    project_to_vocab,
    render_prompt,
    resolve_device,
    resolve_dtype,
)
from difflens.engine.diff_engine import (
    _build_generation_config,
    _generate_one,
    _summarize_block_dla,
)
from difflens.engine.hooks import clamp_token_ids, input_vocab_size
from difflens.schemas import (
    CheckSpec,
    LayerDLAPoint,
    LayerLensPoint,
    PromptItem,
    RunProgress,
    SamplingConfig,
    ThresholdConfig,
)
from difflens.specs import parse_model_ref


def _build_tiny_tokenizer(save_dir: Path, vocab_size: int = 256) -> PreTrainedTokenizerFast:
    """Create a tiny local WordLevel HuggingFace tokenizer with zero network calls."""
    words = [
        "<bos>",
        "<eos>",
        "<pad>",
        "<unk>",
        "<think>",
        "</think>",
        "hello",
        "world",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "answer",
        "yes",
        "no",
        "json",
        "check",
        "prompt",
        "test",
        "guard",
    ]
    vocab: dict[str, int] = {w: i for i, w in enumerate(words)}
    for idx in range(len(words), vocab_size):
        vocab[f"tok{idx}"] = idx

    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    fast_tok.save_pretrained(str(save_dir))
    return fast_tok


@pytest.fixture(scope="module")
def tiny_checkpoints(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path | int]:
    """Build tiny Llama A, perturbed Llama B (layer 2 MLP shift), LoRA B, LoRA C, and tiny GPT2."""
    root = tmp_path_factory.mktemp("difflens_engine")
    dir_a = root / "model_a"
    dir_b = root / "model_b"
    dir_lora_b = root / "lora_b"
    dir_lora_c = root / "lora_c"
    dir_gpt2 = root / "gpt2"

    vocab_size = 256
    hidden_size = 32
    tok = _build_tiny_tokenizer(dir_a, vocab_size=vocab_size)
    _build_tiny_tokenizer(dir_b, vocab_size=vocab_size)
    _build_tiny_tokenizer(dir_gpt2, vocab_size=vocab_size)

    torch.manual_seed(1234)
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        tie_word_embeddings=False,
    )
    model_a = LlamaForCausalLM(cfg).eval()

    # Make Model A strongly prefer "alpha" (id=8) and Model B strongly flip to "beta" (id=9)
    # via a deliberate perturbation ONLY in layer 2 MLP!
    alpha_id = tok.convert_tokens_to_ids("alpha")
    beta_id = tok.convert_tokens_to_ids("beta")

    with torch.no_grad():
        # Give Model A a clean directional preference toward alpha via lm_head row scaling
        # and make layer 2 MLP active with positive activations
        u_alpha = torch.zeros(hidden_size)
        u_alpha[0] = 6.0
        u_beta = torch.zeros(hidden_size)
        u_beta[1] = 6.0
        model_a.lm_head.weight[alpha_id] = u_alpha
        model_a.lm_head.weight[beta_id] = u_beta
        # Nudge layer 1 MLP in Model A slightly toward dim 0 so Model A confidently predicts alpha
        model_a.model.layers[1].mlp.down_proj.weight[0, :] += 1.5
        # Keep layer 2 MLP small in Model A
        model_a.model.layers[2].mlp.down_proj.weight.mul_(0.1)

    model_a.save_pretrained(str(dir_a))

    # Model B: identical to Model A except layer 2 MLP pushes strongly along (u_beta - u_alpha)
    model_b = LlamaForCausalLM.from_pretrained(str(dir_a)).eval()
    with torch.no_grad():
        # Ensure gate_proj/up_proj have positive bias-free response; drive down_proj strongly on dim 1 & -dim 0
        model_b.model.layers[2].mlp.gate_proj.weight.abs_()
        model_b.model.layers[2].mlp.up_proj.weight.abs_()
        model_b.model.layers[2].mlp.down_proj.weight[1, :] += 4.5
        model_b.model.layers[2].mlp.down_proj.weight[0, :] -= 3.5
    model_b.save_pretrained(str(dir_b))

    # Real PEFT LoRA adapter B on top of Model A (deliberately WITHOUT tokenizer files in dir_lora_b)
    base_for_lora = LlamaForCausalLM.from_pretrained(str(dir_a))
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["down_proj", "q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_b = get_peft_model(base_for_lora, lora_cfg)
    with torch.no_grad():
        # Set non-zero lora_A and lora_B on layer 2 down_proj to promote beta
        l2_down = peft_b.base_model.model.model.layers[2].mlp.down_proj
        l2_down.lora_A["default"].weight.fill_(0.5)
        l2_down.lora_B["default"].weight.zero_()
        l2_down.lora_B["default"].weight[1, :] = 3.0
        l2_down.lora_B["default"].weight[0, :] = -2.5
    peft_b.peft_config["default"].base_model_name_or_path = str(dir_a)
    peft_b.save_pretrained(str(dir_lora_b))

    # Second PEFT LoRA adapter C for lora_vs_lora hot-swap testing
    base_for_lora_c = LlamaForCausalLM.from_pretrained(str(dir_a))
    peft_c = get_peft_model(base_for_lora_c, lora_cfg)
    with torch.no_grad():
        l2_down_c = peft_c.base_model.model.model.layers[2].mlp.down_proj
        l2_down_c.lora_A["default"].weight.fill_(0.5)
        l2_down_c.lora_B["default"].weight.zero_()
        l2_down_c.lora_B["default"].weight[2, :] = 2.5
    peft_c.peft_config["default"].base_model_name_or_path = str(dir_a)
    peft_c.save_pretrained(str(dir_lora_c))

    # Tiny GPT2 model for architecture-agnostic hook tests
    gpt2_cfg = GPT2Config(
        vocab_size=vocab_size,
        n_embd=32,
        n_layer=2,
        n_head=4,
        n_positions=64,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    gpt2_model = GPT2LMHeadModel(gpt2_cfg).eval()
    gpt2_model.save_pretrained(str(dir_gpt2))

    return {
        "model_a": dir_a,
        "model_b": dir_b,
        "lora_b": dir_lora_b,
        "lora_c": dir_lora_c,
        "gpt2": dir_gpt2,
        "alpha_id": alpha_id,
        "beta_id": beta_id,
    }


def _assert_no_leaked_hooks(model: torch.nn.Module) -> None:
    for name, mod in model.named_modules():
        assert len(mod._forward_hooks) == 0, f"Leaked forward hook on module {name}"


def test_device_dtype_and_prompt_no_double_bos(tiny_checkpoints: dict[str, Path | int]) -> None:
    dev = resolve_device("cpu")
    assert dev.type == "cpu"
    assert resolve_dtype("auto", dev) == torch.float32
    assert resolve_dtype("bf16", dev) == torch.bfloat16
    assert resolve_dtype("fp16", dev) == torch.float16
    assert resolve_dtype("fp32", dev) == torch.float32

    ref_lora = parse_model_ref(str(tiny_checkpoints["lora_b"]))
    assert ref_lora.is_lora is True
    # Tokenizer fallback to base_model when lora dir lacks tokenizer files
    tok = load_tokenizer(ref_lora)
    assert tok.pad_token is not None

    # Set a chat_template that explicitly emits <bos> and verify we NEVER double-BOS
    tok.chat_template = "{% for m in messages %}<bos>{{ m['role'] }} {{ m['content'] }}{% endfor %}"
    item = PromptItem(id="p_chat", prompt="hello world")
    rendered, ids = render_prompt(tok, item)
    assert rendered.startswith("<bos>")
    assert ids.count(tok.bos_token_id) == 1
    assert not (len(ids) >= 2 and ids[0] == tok.bos_token_id and ids[1] == tok.bos_token_id)


def test_hooks_llama_gpt2_and_cleanup(tiny_checkpoints: dict[str, Path | int]) -> None:
    # Llama (RMSNorm)
    llama = LlamaForCausalLM.from_pretrained(str(tiny_checkpoints["model_a"])).eval()
    acc_llama = ModelAccessor(llama)
    assert acc_llama.num_layers == 3
    assert acc_llama.final_norm is not None
    assert all(m is not None for m in acc_llama.attn_modules)
    assert all(m is not None for m in acc_llama.mlp_modules)

    inp = torch.tensor([[0, 6, 7, 17]], dtype=torch.long)
    trace = capture_position_trace(llama, inp, target_pos=3, accessor=acc_llama)
    _assert_no_leaked_hooks(llama)

    assert len(trace.layer_residuals) == 3
    assert trace.final_logits.shape == (256,)
    assert trace.final_logits.device.type == "cpu"
    assert trace.final_logits.dtype == torch.float32
    projected = project_to_vocab(acc_llama, trace.layer_residuals[-1])
    assert torch.allclose(projected, trace.final_logits, atol=1e-4)

    # GPT-2 (LayerNorm)
    gpt2 = GPT2LMHeadModel.from_pretrained(str(tiny_checkpoints["gpt2"])).eval()
    acc_gpt2 = ModelAccessor(gpt2)
    assert acc_gpt2.num_layers == 2
    assert acc_gpt2.final_norm is not None
    assert all(m is not None for m in acc_gpt2.attn_modules)
    assert all(m is not None for m in acc_gpt2.mlp_modules)

    trace_gpt2 = capture_position_trace(gpt2, inp, target_pos=-1, accessor=acc_gpt2)
    _assert_no_leaked_hooks(gpt2)
    assert len(trace_gpt2.layer_residuals) == 2
    assert trace_gpt2.norm_center_mean is True
    proj_gpt2 = project_to_vocab(acc_gpt2, trace_gpt2.layer_residuals[-1])
    assert torch.allclose(proj_gpt2, trace_gpt2.final_logits, atol=1e-4)

    # Verify hooks also clean up if target_pos is invalid or forward fails
    with pytest.raises(IndexError):
        capture_position_trace(llama, inp, target_pos=99, accessor=acc_llama)
    _assert_no_leaked_hooks(llama)


def test_dual_and_sequential_diff_match_and_identify_perturbed_layer(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_b = parse_model_ref(str(tiny_checkpoints["model_b"]))

    prompts = [
        PromptItem(
            id="p1",
            prompt="hello world test",
            tag="guard",
            category="format",
            checks=[CheckSpec(type="contains", value="alpha", name="expects_alpha")],
        ),
        PromptItem(
            id="p2",
            prompt="prompt guard check",
            tag="target",
            category="behavior",
        ),
    ]
    sampling = SamplingConfig(mode="greedy", k=1, max_new_tokens=6)
    thresholds = ThresholdConfig(confident_flip_margin=0.05, confident_flip_min_prob_delta=0.05)

    # 1. Dual mode
    progress_events: list[RunProgress] = []
    engine_dual = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=False)
    try:
        assert engine_dual.handle.strategy == "dual"
        bundle_dual = engine_dual.run_diff(
            prompts,
            sampling=sampling,
            thresholds=thresholds,
            top_n_internals=3,
            on_progress=lambda prog, _pr: progress_events.append(prog),
        )
        assert bundle_dual.status == "completed"
        assert len(bundle_dual.prompts) == 2
        assert any(ev.stage == "completed" for ev in progress_events)

        p1_dual = next(p for p in bundle_dual.prompts if p.prompt_id == "p1")
        assert p1_dual.mean_kl > 0.0
        assert p1_dual.rank1_flips > 0
        assert p1_dual.confident_flips > 0
        assert len(p1_dual.lockstep_tokens) == len(p1_dual.completion_token_ids_b)
        assert len(p1_dual.internals) >= 1

        # Verify internals detect layer 2 MLP perturbation!
        first_internals = next(iter(p1_dual.internals.values()))
        assert first_internals.evidence_type == "observational"
        assert len(first_internals.delta_logit_lens) == 3
        assert len(first_internals.residual_shift) == 3
        assert len(first_internals.block_dla) == 3
        assert first_internals.inflection_layer == 2
        assert 2 in first_internals.peak_layer_band
        assert abs(first_internals.block_dla[2].mlp_delta_logit) > abs(first_internals.block_dla[0].mlp_delta_logit)
        assert abs(first_internals.block_dla[2].mlp_delta_logit) > abs(first_internals.block_dla[1].mlp_delta_logit)
        assert "MLP" in first_internals.dla_summary

        # Test rebranch
        beta_id = int(tiny_checkpoints["beta_id"])
        reb = engine_dual.rebranch(p1_dual, token_pos=0, forced_token_id=beta_id, max_new_tokens=4)
        assert reb.forced_token_id == beta_id
        assert reb.tokens_generated_a > 0
        assert reb.tokens_generated_b > 0

        # Test snippet generation parses as valid Python
        snippet = generate_repro_snippet(bundle_dual, p1_dual, token_pos=0, side="b")
        ast.parse(snippet)
        assert "PREFIX_IDS" in snippet
        assert "nnsight" in snippet
    finally:
        engine_dual.unload()

    # 2. Sequential mode — must match dual mode lockstep KL & internals within float tolerance!
    engine_seq = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=True)
    try:
        assert engine_seq.handle.strategy == "sequential"
        bundle_seq = engine_seq.run_diff(
            prompts,
            sampling=sampling,
            thresholds=thresholds,
            top_n_internals=3,
        )
        p1_seq = next(p for p in bundle_seq.prompts if p.prompt_id == "p1")
        assert abs(p1_seq.mean_kl - p1_dual.mean_kl) < 1e-4
        assert abs(p1_seq.max_kl - p1_dual.max_kl) < 1e-4
        assert p1_seq.confident_flips == p1_dual.confident_flips
        assert p1_seq.rank1_flips == p1_dual.rank1_flips

        for tok_ref, int_dual in p1_dual.internals.items():
            assert tok_ref in p1_seq.internals
            int_seq = p1_seq.internals[tok_ref]
            assert int_seq.inflection_layer == int_dual.inflection_layer
            assert int_seq.peak_layer_band == int_dual.peak_layer_band
            for lp_d, lp_s in zip(int_dual.delta_logit_lens, int_seq.delta_logit_lens):
                assert abs(lp_d.delta_logit_diff - lp_s.delta_logit_diff) < 1e-3
            for dla_d, dla_s in zip(int_dual.block_dla, int_seq.block_dla):
                assert abs(dla_d.mlp_delta_logit - dla_s.mlp_delta_logit) < 1e-3
                assert abs(dla_d.attn_delta_logit - dla_s.attn_delta_logit) < 1e-3
    finally:
        engine_seq.unload()


def test_lora_hot_swap_base_vs_lora_and_lora_vs_lora(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    ref_base = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_lora_b = parse_model_ref(str(tiny_checkpoints["lora_b"]))
    ref_lora_c = parse_model_ref(str(tiny_checkpoints["lora_c"]))

    prompts = [PromptItem(id="p_lora", prompt="hello world test", tag="guard")]
    sampling = SamplingConfig(mode="greedy", k=1, max_new_tokens=5)

    # Base vs LoRA hot-swap
    engine = DiffEngine(ref_base, ref_lora_b, dtype="fp32", device="cpu", sequential=False)
    try:
        assert engine.handle.strategy == "lora_hot_swap"
        bundle = engine.run_diff(prompts, sampling=sampling, top_n_internals=2)
        pr = bundle.prompts[0]
        assert pr.mean_kl > 0.0
        assert len(pr.internals) >= 1
        internals = next(iter(pr.internals.values()))
        assert internals.evidence_type == "observational"
        assert 2 in internals.peak_layer_band
        assert abs(internals.block_dla[2].mlp_delta_logit) > 0.1

        # Verify hooks cleaned up on PEFT model
        assert engine.handle._peft_model is not None
        _assert_no_leaked_hooks(engine.handle._peft_model)

        # Verify LoRA snippet parses cleanly
        snippet = generate_repro_snippet(bundle, pr, token_pos=0, side="b")
        ast.parse(snippet)
        assert "PeftModel" in snippet
    finally:
        engine.unload()

    # LoRA A vs LoRA B hot-swap
    engine_ll = DiffEngine(ref_lora_b, ref_lora_c, dtype="fp32", device="cpu", sequential=False)
    try:
        assert engine_ll.handle.strategy == "lora_hot_swap"
        bundle_ll = engine_ll.run_diff(prompts, sampling=sampling, top_n_internals=1)
        assert bundle_ll.prompts[0].mean_kl > 0.0
        assert len(bundle_ll.prompts[0].internals) >= 1
    finally:
        engine_ll.unload()


def test_sampled_mode_k_stats_and_caution(tiny_checkpoints: dict[str, Path | int]) -> None:
    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_b = parse_model_ref(str(tiny_checkpoints["model_b"]))
    prompts = [
        PromptItem(
            id="p_samp",
            prompt="hello world",
            tag="guard",
            checks=[CheckSpec(type="contains", value="alpha", name="has_alpha")],
        )
    ]
    sampling = SamplingConfig(mode="sampled", k=3, temperature=0.8, top_p=0.95, seed=7, max_new_tokens=4)
    engine = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=False)
    try:
        bundle = engine.run_diff(prompts, sampling=sampling, top_n_internals=1)
        pr = bundle.prompts[0]
        assert pr.k_samples == 3
        assert pr.pass_count_a is not None
        assert pr.pass_count_b is not None
        assert pr.sample_caution is not None
        assert "k=3" in pr.sample_caution
    finally:
        engine.unload()


def test_vocab_mismatch_and_think_sparkline_mapping(tiny_checkpoints: dict[str, Path | int]) -> None:
    from difflens.checks import segment_completion
    from difflens.engine.diff_engine import _compute_lockstep_token_diffs_with_health, _map_tokens_to_segments

    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    tok = load_tokenizer(ref_a)

    # 1. Vocab size mismatch: V_a=256 vs V_b=260 with probability mass on new tokens [256..259]
    logits_a = torch.zeros((3, 256), dtype=torch.float32)
    logits_b = torch.zeros((3, 260), dtype=torch.float32)
    logits_a[:, 8] = 4.0  # alpha
    logits_b[:, 9] = 4.0  # beta
    logits_b[:, 257] = 7.0  # new vocab token outside shared_v

    ids = [9, 9, 9]
    diffs, _, _ = _compute_lockstep_token_diffs_with_health(
        lockstep_ids=ids,
        logits_a=logits_a,
        logits_b=logits_b,
        tokenizer_a=tok,
        tokenizer_b=tok,
        lockstep_source="b",
        thresholds=ThresholdConfig(),
    )
    assert len(diffs) == 3
    assert all(d.kl > 0.0 and d.js > 0.0 for d in diffs)
    assert all(d.new_vocab_mass_a == 0.0 for d in diffs)
    assert all(d.new_vocab_mass_b > 0.5 for d in diffs)

    # 2. <think> + answer segment mapping and sparkline downsampling (<= 24 bins)
    think_id = tok.convert_tokens_to_ids("<think>")
    end_think_id = tok.convert_tokens_to_ids("</think>")
    alpha_id = int(tiny_checkpoints["alpha_id"])
    beta_id = int(tiny_checkpoints["beta_id"])
    seq_ids = [think_id] + [alpha_id] * 30 + [end_think_id, beta_id, beta_id]

    la = torch.zeros((len(seq_ids), 256), dtype=torch.float32)
    lb = torch.zeros((len(seq_ids), 256), dtype=torch.float32)
    la[:, alpha_id] = 3.0
    lb[:, beta_id] = 3.0
    tok_diffs, _, _ = _compute_lockstep_token_diffs_with_health(
        lockstep_ids=seq_ids,
        logits_a=la,
        logits_b=lb,
        tokenizer_a=tok,
        tokenizer_b=tok,
        lockstep_source="b",
        thresholds=ThresholdConfig(),
    )
    decoded = tok.decode(seq_ids, skip_special_tokens=True)
    segments = segment_completion(decoded)
    _map_tokens_to_segments(seq_ids, tok_diffs, segments, tok)

    think_spans = [s for s in segments if s.kind == "think"]
    answer_spans = [s for s in segments if s.kind == "answer"]
    assert len(think_spans) == 1
    assert len(answer_spans) == 1
    assert think_spans[0].mean_kl is not None and think_spans[0].mean_kl > 0.0
    assert 1 <= len(think_spans[0].kl_sparkline) <= 24
    assert any(t.segment == "think" for t in tok_diffs)
    assert any(t.segment == "answer" for t in tok_diffs)


def test_sequential_weakref_unloads_model_a_before_model_b_loads(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    """P0-1: Prove with weakref that Model A is garbage-collected before Model B loads."""
    import weakref

    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_b = parse_model_ref(str(tiny_checkpoints["model_b"]))
    prompts = [PromptItem(id="p_seq_mem", prompt="hello world test", tag="guard")]
    sampling = SamplingConfig(mode="greedy", k=1, max_new_tokens=4)

    engine = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=True)
    handle = engine.handle
    orig_ensure = handle._ensure_sequential_side

    live_refs: dict[str, weakref.ref] = {}
    transitions: list[tuple[str, bool]] = []

    def _spied_ensure(side: str):
        other = "b" if side == "a" else "a"
        # Before loading `side`, `other` may still be held by `handle._sequential_model`,
        # which `orig_ensure` must drop and GC before loading `side`.
        loaded = orig_ensure(side)
        if other in live_refs:
            transitions.append((f"{other}->dead_when_{side}_loaded", live_refs[other]() is None))
        live_refs[side] = weakref.ref(loaded)
        return loaded

    handle._ensure_sequential_side = _spied_ensure  # type: ignore[method-assign]
    try:
        bundle = engine.run_diff(prompts, sampling=sampling, top_n_internals=1)
        assert bundle.status == "completed"
        assert len(transitions) >= 2
        assert all(is_dead for _, is_dead in transitions), f"Leaked model across sequential phases: {transitions}"
    finally:
        engine.unload()


def test_corrupted_lora_adapter_keys_raise_runtime_error(
    tiny_checkpoints: dict[str, Path | int],
    tmp_path: Path,
) -> None:
    """P0-2: Renamed/corrupted LoRA checkpoint keys must raise RuntimeError, never silent KL=0."""
    import shutil

    from safetensors.torch import load_file, save_file

    bad_lora_dir = tmp_path / "corrupted_lora"
    shutil.copytree(Path(tiny_checkpoints["lora_b"]), bad_lora_dir)

    st_path = bad_lora_dir / "adapter_model.safetensors"
    tensors = load_file(str(st_path))
    corrupted = {k.replace("layers.", "corrupted_layers."): v for k, v in tensors.items()}
    save_file(corrupted, str(st_path))

    ref_base = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_lora_good = parse_model_ref(str(tiny_checkpoints["lora_b"]))
    ref_bad = parse_model_ref(str(bad_lora_dir))

    # 1. Hot-swap base vs corrupted LoRA -> RuntimeError
    with pytest.raises(RuntimeError, match="LoRA adapter keys failed to load"):
        eng = DiffEngine(ref_base, ref_bad, dtype="fp32", device="cpu", sequential=False)
        _ = eng.handle

    # 2. Hot-swap good LoRA vs corrupted LoRA (load_adapter path) -> RuntimeError
    with pytest.raises(RuntimeError, match="LoRA adapter keys failed to load"):
        eng = DiffEngine(ref_lora_good, ref_bad, dtype="fp32", device="cpu", sequential=False)
        _ = eng.handle

    # 3. Sequential / _load_single_model path -> RuntimeError
    eng_seq = DiffEngine(ref_base, ref_bad, dtype="fp32", device="cpu", sequential=True)
    try:
        with pytest.raises(RuntimeError, match="LoRA adapter keys failed to load"):
            with eng_seq.handle.use_model("b"):
                pass
    finally:
        eng_seq.unload()


def test_lora_hot_swap_fallback_on_bias_modules_to_save_and_revision_mismatch(
    tiny_checkpoints: dict[str, Path | int],
    tmp_path: Path,
) -> None:
    """P0-3 & P2-6: Non-none bias, modules_to_save, or mismatched base revisions disable hot-swap."""
    import json
    import shutil

    from difflens.engine.loader import _detect_lora_hot_swap

    ref_base = parse_model_ref(str(tiny_checkpoints["model_a"]))

    # 1. bias="lora_only" -> must NOT hot-swap
    dir_bias = tmp_path / "lora_bias_only"
    shutil.copytree(Path(tiny_checkpoints["lora_b"]), dir_bias)
    cfg = json.loads((dir_bias / "adapter_config.json").read_text(encoding="utf-8"))
    cfg["bias"] = "lora_only"
    (dir_bias / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert _detect_lora_hot_swap(ref_base, parse_model_ref(str(dir_bias))) == (None, None, None)

    # 2. modules_to_save non-empty -> must NOT hot-swap
    dir_m2s = tmp_path / "lora_m2s"
    shutil.copytree(Path(tiny_checkpoints["lora_b"]), dir_m2s)
    cfg2 = json.loads((dir_m2s / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2["modules_to_save"] = ["lm_head"]
    (dir_m2s / "adapter_config.json").write_text(json.dumps(cfg2), encoding="utf-8")
    assert _detect_lora_hot_swap(ref_base, parse_model_ref(str(dir_m2s))) == (None, None, None)

    # 3. Mismatched base revision -> must NOT hot-swap
    ref_base_rev = ref_base.model_copy(update={"revision": "rev-v1"})
    assert _detect_lora_hot_swap(ref_base_rev, parse_model_ref(str(tiny_checkpoints["lora_b"]))) == (
        None,
        None,
        None,
    )

    # 4. Matching base revision -> qualifies and carries base revision
    dir_rev = tmp_path / "lora_rev_match"
    shutil.copytree(Path(tiny_checkpoints["lora_b"]), dir_rev)
    cfg3 = json.loads((dir_rev / "adapter_config.json").read_text(encoding="utf-8"))
    cfg3["revision"] = "rev-v1"
    (dir_rev / "adapter_config.json").write_text(json.dumps(cfg3), encoding="utf-8")
    mode, base_src, base_rev = _detect_lora_hot_swap(ref_base_rev, parse_model_ref(str(dir_rev)))
    assert mode == "base_vs_lora"
    assert base_src == ref_base_rev.path
    assert base_rev == "rev-v1"


def test_render_prompt_chat_template_never_adds_extra_special_tokens(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    """P2-3: Whenever apply_chat_template is used, always encode with add_special_tokens=False."""
    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    tok = load_tokenizer(ref_a)
    # ChatML-style template with NO <bos> token
    tok.chat_template = "{% for m in messages %}{{ m['role'] }} {{ m['content'] }}{% endfor %}"

    calls: list[bool] = []
    orig_encode = tok.encode

    def _spy_encode(text: str, add_special_tokens: bool = True, **kwargs):
        calls.append(bool(add_special_tokens))
        return orig_encode(text, add_special_tokens=add_special_tokens, **kwargs)

    tok.encode = _spy_encode  # type: ignore[method-assign]
    _, ids = render_prompt(tok, PromptItem(id="p_chatml", prompt="hello world"))
    assert calls == [False]
    assert len(ids) > 0


def test_nan_logit_injection_detected_and_not_scored_as_zero(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    """P0-8: NaN/Inf logits set has_non_finite_logits=True, non_finite_side, high sentinel KL, and triage boost."""
    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_b = parse_model_ref(str(tiny_checkpoints["model_b"]))
    prompts = [PromptItem(id="p_nan", prompt="hello world test", tag="guard")]
    sampling = SamplingConfig(mode="greedy", k=1, max_new_tokens=4)

    engine = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=False)
    try:
        # Inject a forward hook on Model B's lm_head ONLY during lockstep scoring by monkeypatching
        # _forward_completion_logits via a tiny wrapper on Model B's lm_head
        import difflens.engine.diff_engine as de

        orig_fwd = de._forward_completion_logits

        def _nan_fwd(model, prompt_ids, completion_ids, device):
            out = orig_fwd(model, prompt_ids, completion_ids, device)
            if model is engine.handle._model_b and out.numel() > 0:
                out[0, 0] = float("nan")
            return out

        de._forward_completion_logits = _nan_fwd  # type: ignore[assignment]
        try:
            bundle = engine.run_diff(prompts, sampling=sampling, top_n_internals=1)
        finally:
            de._forward_completion_logits = orig_fwd  # type: ignore[assignment]

        pr = bundle.prompts[0]
        assert pr.has_non_finite_logits is True
        assert pr.non_finite_side == "b"
        assert pr.max_kl >= 50.0
        assert pr.mean_kl > 0.0
        assert pr.triage_score >= 2000.0
        assert bundle.coverage.non_finite_prompts == 1
        # Must serialize cleanly to strict JSON (no NaN/Inf)
        import json

        json.loads(bundle.model_dump_json())
    finally:
        engine.unload()


def test_dla_residual_conservation_check_passes_and_detects_post_norm(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    """P0-9: Conservation check passes on Llama/GPT2 and disables DLA when post-norm breaks conservation."""
    # 1. Llama & GPT2 pass conservation check (dla_residual_rel_error ~ 0)
    inp = torch.tensor([[0, 6, 7, 17]], dtype=torch.long)
    llama = LlamaForCausalLM.from_pretrained(str(tiny_checkpoints["model_a"])).eval()
    trace_llama = capture_position_trace(llama, inp, target_pos=3)
    assert trace_llama.embed_residual is not None
    assert trace_llama.dla_residual_rel_error < 1e-3

    gpt2 = GPT2LMHeadModel.from_pretrained(str(tiny_checkpoints["gpt2"])).eval()
    trace_gpt2 = capture_position_trace(gpt2, inp, target_pos=3)
    assert trace_gpt2.embed_residual is not None
    assert trace_gpt2.dla_residual_rel_error < 1e-3

    # 2. Full DiffEngine run on Llama emits dla_available=True
    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_b = parse_model_ref(str(tiny_checkpoints["model_b"]))
    prompts = [PromptItem(id="p_cons", prompt="hello world test", tag="guard")]
    sampling = SamplingConfig(mode="greedy", k=1, max_new_tokens=4)

    engine = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=False)
    try:
        bundle = engine.run_diff(prompts, sampling=sampling, top_n_internals=1)
        pr = bundle.prompts[0]
        ti = next(iter(pr.internals.values()))
        assert ti.dla_available is True
        assert ti.dla_residual_rel_error is not None and ti.dla_residual_rel_error <= 0.15
        assert len(ti.block_dla) == 3

        # 3. Simulate a Post-LN layer on Model B that applies LayerNorm AFTER residual + sublayers
        # so raw attn + mlp does NOT conserve layer residual delta!
        layer0 = engine.handle._model_b.model.layers[0]
        post_ln = torch.nn.LayerNorm(32)
        orig_forward = layer0.forward

        def _post_ln_forward(*args, **kwargs):
            out = orig_forward(*args, **kwargs)
            if isinstance(out, tuple):
                return (post_ln(out[0]),) + out[1:]
            return post_ln(out)

        layer0.forward = _post_ln_forward  # type: ignore[method-assign]
        try:
            ti_broken = engine.compute_internals_for_prompt(pr, token_pos=0, side="b")
        finally:
            layer0.forward = orig_forward  # type: ignore[method-assign]

        assert ti_broken.dla_available is False
        assert ti_broken.dla_residual_rel_error is not None and ti_broken.dla_residual_rel_error > 0.15
        assert ti_broken.block_dla == []
        assert ti_broken.dla_unavailable_reason is not None
        assert "conserve" in ti_broken.dla_unavailable_reason
        assert "unavailable" in ti_broken.dla_summary.lower()
    finally:
        engine.unload()


def test_project_to_vocab_fp32_accuracy_and_logit_scaling_softcapping(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    """P2-2 & P0-9: Float32 projection avoids bf16 drift and applies logit_scale / softcapping."""
    llama_fp32 = LlamaForCausalLM.from_pretrained(str(tiny_checkpoints["model_a"])).eval()
    llama_bf16 = LlamaForCausalLM.from_pretrained(str(tiny_checkpoints["model_a"])).to(torch.bfloat16).eval()

    acc_fp32 = ModelAccessor(llama_fp32)
    acc_bf16 = ModelAccessor(llama_bf16)

    torch.manual_seed(0)
    h = torch.randn(32, dtype=torch.float32) * 3.0
    logits_ref = project_to_vocab(acc_fp32, h)
    logits_bf16_proj = project_to_vocab(acc_bf16, h)
    # Weight quantization alone is tiny (< 0.05), no extra bf16 norm/matmul accumulation error
    assert (logits_ref - logits_bf16_proj).abs().max().item() < 0.08

    # Verify final_logit_softcapping & logits_scaling are honored
    llama_fp32.config.logits_scaling = 2.0
    llama_fp32.config.final_logit_softcapping = 5.0
    scaled_capped = project_to_vocab(acc_fp32, h)
    expected = 5.0 * torch.tanh((logits_ref / 2.0) / 5.0)
    assert torch.allclose(scaled_capped, expected, atol=1e-5)


def test_rebranch_honors_side_and_validates_bounds(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    """P1-21: rebranch honors side='a' vs 'b' and raises ValueError on invalid token_id or token_pos."""
    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_b = parse_model_ref(str(tiny_checkpoints["model_b"]))
    prompts = [PromptItem(id="p_reb", prompt="hello world test", tag="guard")]
    sampling = SamplingConfig(mode="greedy", k=1, max_new_tokens=4)

    engine = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=False)
    try:
        bundle = engine.run_diff(prompts, sampling=sampling, top_n_internals=0)
        pr = bundle.prompts[0]
        alpha_id = int(tiny_checkpoints["alpha_id"])
        beta_id = int(tiny_checkpoints["beta_id"])

        reb_a = engine.rebranch(pr, token_pos=1, forced_token_id=alpha_id, max_new_tokens=3, side="a")
        assert reb_a.token_ref == "p_reb.a.t1"
        assert reb_a.forced_token_id == alpha_id

        reb_b = engine.rebranch(pr, token_pos=1, forced_token_id=beta_id, max_new_tokens=3, side="b")
        assert reb_b.token_ref == "p_reb.b.t1"
        assert reb_b.forced_token_id == beta_id

        # Out-of-range forced_token_id -> ValueError
        with pytest.raises(ValueError, match="forced_token_id"):
            engine.rebranch(pr, token_pos=0, forced_token_id=-1, side="b")
        with pytest.raises(ValueError, match="forced_token_id"):
            engine.rebranch(pr, token_pos=0, forced_token_id=99999, side="b")

        # Out-of-range token_pos -> ValueError
        with pytest.raises(ValueError, match="token_pos"):
            engine.rebranch(pr, token_pos=-1, forced_token_id=alpha_id, side="b")
        with pytest.raises(ValueError, match="token_pos"):
            engine.rebranch(pr, token_pos=999, forced_token_id=alpha_id, side="a")
    finally:
        engine.unload()


def test_snippet_resists_prompt_injection_and_includes_revision_dtype_top2(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    """P1-22 & P2-11: Snippets escape CR/LF injection, emit revision & dtype, and use top1 vs top2 on ties."""
    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"])).model_copy(update={"revision": "revA"})
    ref_b = parse_model_ref(str(tiny_checkpoints["model_a"])).model_copy(update={"revision": "revB"})

    malicious_item = PromptItem(
        id="p_evil\rimport os\n",
        prompt="hello\rimport os\nworld",
        tag="guard",
    )
    engine = DiffEngine(
        parse_model_ref(str(tiny_checkpoints["model_a"])),
        parse_model_ref(str(tiny_checkpoints["model_a"])),
        dtype="fp32",
        device="cpu",
        sequential=False,
    )
    try:
        bundle = engine.run_diff([malicious_item], sampling=SamplingConfig(max_new_tokens=3), top_n_internals=0)
        bundle.model_a = ref_a
        bundle.model_b = ref_b
        pr = bundle.prompts[0]
        # Non-flip position: top1_id_a == top1_id_b
        assert pr.lockstep_tokens[0].top1_id_a == pr.lockstep_tokens[0].top1_id_b

        snippet = generate_repro_snippet(bundle, pr, token_pos=0, side="b")
        tree = ast.parse(snippet)

        # Verify NO `import os` AST node exists anywhere in the parsed snippet!
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "os" for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "os"

        # Verify revision & dtype included
        assert "revision=" in snippet
        assert "revA" in snippet and "revB" in snippet
        assert "torch_dtype=torch.float32" in snippet

        # Verify non-flip position compares two DISTINCT tokens (top1 vs top2)
        tok_a_line = next(ln for ln in snippet.splitlines() if ln.startswith("TOK_A_ID, TOK_B_ID ="))
        ns: dict[str, int | None] = {}
        exec(tok_a_line, {}, ns)
        assert ns["TOK_A_ID"] is not None
        assert ns["TOK_B_ID"] is not None
        assert ns["TOK_A_ID"] != ns["TOK_B_ID"]
    finally:
        engine.unload()


def test_identical_models_summary_original_prompt_and_noise_floor_consistency(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    """P0-6, P2-1, P2-4: Identical models give KL==0, 'Identical logits', preserved original_prompt, consistent floor."""
    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    item = PromptItem(
        id="p_ident",
        prompt="hello world test",
        tag="target",
        category="identity",
        checks=[CheckSpec(type="contains", value="alpha", name="chk_alpha")],
        metadata={"owner": "qa"},
    )
    engine = DiffEngine(ref_a, ref_a, dtype="fp32", device="cpu", sequential=False)
    try:
        bundle = engine.run_diff([item], sampling=SamplingConfig(max_new_tokens=4), top_n_internals=1)
        pr = bundle.prompts[0]

        # P0-6: original_prompt preserved completely
        assert pr.original_prompt is not None
        assert pr.original_prompt.id == "p_ident"
        assert pr.original_prompt.tag == "target"
        assert pr.original_prompt.category == "identity"
        assert pr.original_prompt.metadata == {"owner": "qa"}
        assert len(pr.original_prompt.checks) == 1

        # P2-1: consistent noise floor >= 1e-3
        assert pr.noise_floor_kl >= 1e-3
        assert bundle.noise_floor_kl == pr.noise_floor_kl

        # P2-4: identical models -> KL == 0 & "Identical logits" summary
        assert pr.mean_kl == 0.0
        assert pr.max_kl == 0.0
        ti = next(iter(pr.internals.values()))
        assert ti.inflection_layer is None
        assert "Identical logits" in ti.inflection_summary
    finally:
        engine.unload()


def test_empty_prompt_produces_lockstep_tokens(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    """P2-5: Empty prompt falls back to BOS token and still produces lockstep tokens."""
    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_b = parse_model_ref(str(tiny_checkpoints["model_b"]))
    prompts = [PromptItem(id="p_empty", prompt="", tag="guard")]
    sampling = SamplingConfig(mode="greedy", k=1, max_new_tokens=4)

    engine = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=False)
    try:
        bundle = engine.run_diff(prompts, sampling=sampling, top_n_internals=1)
        pr = bundle.prompts[0]
        assert len(pr.prompt_token_ids) >= 1
        assert len(pr.lockstep_tokens) > 0
        assert pr.lockstep_source in {"a", "b"}
    finally:
        engine.unload()


def test_greedy_generation_ignores_repetition_penalty_in_generation_config(
    tiny_checkpoints: dict[str, Path | int],
    tmp_path: Path,
) -> None:
    """P1-23: Greedy mode constructs neutral GenerationConfig ignoring generation_config.json repetition_penalty."""
    import shutil

    # Model A always strongly predicts "alpha" repeatedly in greedy mode.
    # Copy Model A and set repetition_penalty=10.0 in generation_config.json!
    penalized_dir = tmp_path / "model_a_penalized"
    shutil.copytree(Path(tiny_checkpoints["model_a"]), penalized_dir)
    m = LlamaForCausalLM.from_pretrained(str(penalized_dir))
    m.generation_config.repetition_penalty = 10.0
    m.generation_config.save_pretrained(str(penalized_dir))

    ref_clean = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_pen = parse_model_ref(str(penalized_dir))

    engine = DiffEngine(ref_clean, ref_pen, dtype="fp32", device="cpu", sequential=False)
    try:
        bundle = engine.run_diff(
            [PromptItem(id="p_rep", prompt="hello world test", tag="guard")],
            sampling=SamplingConfig(mode="greedy", k=1, max_new_tokens=5),
            top_n_internals=0,
        )
        pr = bundle.prompts[0]
        # Identical weights + neutral GenerationConfig -> identical completions despite repetition_penalty=10.0!
        assert pr.completion_token_ids_a == pr.completion_token_ids_b
        assert pr.text_a == pr.text_b
    finally:
        engine.unload()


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


# ---------------------------------------------------------------------------
# Backbone audit regressions
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model_b_with_added_tokens(tiny_checkpoints: dict[str, Path | int], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Model B with two chat tokens (IDs 256 and 257) that Model A does not have, used in every prompt."""
    out = tmp_path_factory.mktemp("added_tokens") / "model_b_chat"
    model = LlamaForCausalLM.from_pretrained(str(tiny_checkpoints["model_b"])).eval()
    tok = PreTrainedTokenizerFast.from_pretrained(str(tiny_checkpoints["model_b"]))
    tok.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    assert tok.convert_tokens_to_ids("<|im_end|>") == 257
    tok.chat_template = "{% for m in messages %}<|im_start|> {{ m['content'] }} <|im_end|>{% endfor %}"
    model.resize_token_embeddings(258)
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    return out


@pytest.mark.parametrize("sequential", [False, True])
def test_tokens_that_only_model_b_has_do_not_crash_the_run(
    tiny_checkpoints: dict[str, Path | int], model_b_with_added_tokens: Path, sequential: bool
) -> None:
    """P0-1: B's prompt has token IDs outside of A's embedding. This raised IndexError."""
    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_b = parse_model_ref(str(model_b_with_added_tokens))
    engine = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=sequential)
    try:
        bundle = engine.run_diff(
            [PromptItem(id="p_oov", prompt="hello world")],
            sampling=SamplingConfig(max_new_tokens=4),
            top_n_internals=1,
        )
        pr = bundle.prompts[0]
        assert pr.error is None
        assert {256, 257} <= set(pr.prompt_token_ids_b)
        assert pr.lockstep_source == "b"
        assert len(pr.lockstep_tokens) == len(pr.completion_token_ids_b)
        assert pr.oov_input_tokens_a >= 2
        assert pr.oov_input_tokens_b == 0
        assert pr.lockstep_caution is not None and "Model A has no embedding" in pr.lockstep_caution
        assert not pr.internals_errors
        assert next(iter(pr.internals.values())).oov_input_tokens_a >= 2

        # A click on a token and a re-branch use the same prefix
        internals = engine.compute_internals_for_prompt(pr, token_pos=0, side="b")
        assert internals.oov_input_tokens_a >= 2
        reb = engine.rebranch(pr, 0, int(tiny_checkpoints["alpha_id"]), max_new_tokens=2, side="b")
        assert reb.oov_input_tokens_a >= 2 and reb.oov_input_tokens_b == 0
        with pytest.raises(ValueError, match="forced_token_id"):
            engine.rebranch(pr, 0, 257, max_new_tokens=2, side="b")
    finally:
        engine.unload()


def test_snippet_runs_when_the_prefix_has_tokens_that_model_a_lacks(
    tiny_checkpoints: dict[str, Path | int], model_b_with_added_tokens: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine = DiffEngine(
        parse_model_ref(str(tiny_checkpoints["model_a"])),
        parse_model_ref(str(model_b_with_added_tokens)),
        dtype="fp32",
        device="cpu",
    )
    try:
        bundle = engine.run_diff([PromptItem(id="p_oov", prompt="hello world")], sampling=SamplingConfig(max_new_tokens=2))
    finally:
        engine.unload()
    snippet = generate_repro_snippet(bundle, bundle.prompts[0], token_pos=0, side="b")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # `torch_dtype` is deprecated in new transformers versions
        exec(compile(snippet, "snippet.py", "exec"), {"__name__": "repro"})
    assert "L02: delta_logit=" in capsys.readouterr().out


def test_clamp_token_ids_prefers_unk_then_eos_then_zero(tiny_checkpoints: dict[str, Path | int]) -> None:
    model = LlamaForCausalLM.from_pretrained(str(tiny_checkpoints["model_a"])).eval()
    assert input_vocab_size(model) == 256

    class _Tok:
        def __init__(self, unk: int | None, eos: int | None) -> None:
            self.unk_token_id = unk
            self.eos_token_id = eos

    assert clamp_token_ids(model, _Tok(3, 1), [5, 255]) == ([5, 255], 0)
    assert clamp_token_ids(model, _Tok(3, 1), [5, 256, 900]) == ([5, 3, 3], 2)
    assert clamp_token_ids(model, _Tok(None, 1), [256]) == ([1], 1)
    # A substitute that is out of range itself is never used
    assert clamp_token_ids(model, _Tok(999, None), [256]) == ([0], 1)


def test_token_outside_a_vocabulary_is_marked(tiny_checkpoints: dict[str, Path | int]) -> None:
    from difflens.engine.diff_engine import _compute_lockstep_token_diffs_with_health

    tok = load_tokenizer(parse_model_ref(str(tiny_checkpoints["model_a"])))
    diffs, _, _ = _compute_lockstep_token_diffs_with_health(
        lockstep_ids=[9, 257],
        logits_a=torch.zeros((2, 256)),
        logits_b=torch.zeros((2, 260)),
        tokenizer_a=tok,
        tokenizer_b=tok,
        lockstep_source="b",
        thresholds=ThresholdConfig(),
    )
    assert [d.oov_side for d in diffs] == ["none", "a"]
    assert diffs[1].prob_a == 0.0 and diffs[1].prob_b > 0.0


def _spy_on_generate(model: torch.nn.Module, seen: list[tuple[object, object]]) -> None:
    original = model.generate

    def _spy(**kwargs):
        seen.append((kwargs["generation_config"], model.generation_config))
        return original(**kwargs)

    model.generate = _spy


@pytest.mark.parametrize("mode", ["greedy", "sampled"])
def test_model_generation_config_never_reaches_generate(tiny_checkpoints: dict[str, Path | int], mode: str) -> None:
    """P0-2 and P1-2: `generate()` takes values from the model's own config, even when the caller passes one.

    On transformers 4.50 to 4.57, this turned a greedy run into a random one.
    """
    tok = load_tokenizer(parse_model_ref(str(tiny_checkpoints["model_a"])))
    sampling = SamplingConfig(mode=mode, max_new_tokens=3)
    ids = tok.encode("hello world")
    settings: list[dict] = []
    for own_top_k in (20, 7):
        model = LlamaForCausalLM.from_pretrained(str(tiny_checkpoints["model_a"])).eval()
        own = model.generation_config
        own.do_sample, own.top_k, own.min_p, own.repetition_penalty = True, own_top_k, 0.2, 1.3
        seen: list[tuple[object, object]] = []
        _spy_on_generate(model, seen)
        _generate_one(model, tok, ids, sampling, torch.device("cpu"))
        passed, during_call = seen[0]
        assert during_call is passed  # The model's own values are not visible during the call
        assert model.generation_config is own and own.top_k == own_top_k
        settings.append(passed.to_dict())
    assert settings[0] == settings[1]
    assert settings[0]["do_sample"] is (mode == "sampled")
    if mode == "sampled":
        assert settings[0]["top_k"] == 0


def test_generation_config_override_restores_peft_models(tiny_checkpoints: dict[str, Path | int]) -> None:
    ref_base = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_lora = parse_model_ref(str(tiny_checkpoints["lora_b"]))
    engine = DiffEngine(ref_base, ref_lora, dtype="fp32", device="cpu")
    try:
        with engine.handle.use_model("b") as peft_model:
            base = peft_model.get_base_model()
            own = base.generation_config
            own.do_sample, own.top_k = True, 20
            had_own_attribute = "generation_config" in vars(peft_model)
            seen: list[tuple[object, object]] = []
            _spy_on_generate(base, seen)
            _generate_one(peft_model, engine.handle.tokenizer_b, [6, 7], SamplingConfig(max_new_tokens=2), torch.device("cpu"))
            passed, during_call = seen[0]
            assert during_call is passed and passed.do_sample is False
            assert base.generation_config is own
            assert ("generation_config" in vars(peft_model)) is had_own_attribute
    finally:
        engine.unload()


def test_greedy_settings_clear_every_sampling_filter() -> None:
    cfg = _build_generation_config(SamplingConfig(mode="greedy"), pad_token_id=0, eos_token_id=1)
    assert cfg.do_sample is False
    assert [cfg.temperature, cfg.top_p, cfg.top_k, cfg.typical_p, cfg.min_p] == [None] * 5


@pytest.mark.parametrize("sequential", [False, True])
def test_internals_and_rebranch_refuse_a_changed_checkpoint(
    tiny_checkpoints: dict[str, Path | int], tmp_path: Path, sequential: bool
) -> None:
    """P0-3: layers of an old run must not come from the weights of a later training run."""
    from safetensors.torch import load_file, save_file

    dir_b = tmp_path / "latest"
    shutil.copytree(Path(tiny_checkpoints["model_b"]), dir_b)
    ref_a, ref_b = parse_model_ref(str(tiny_checkpoints["model_a"])), parse_model_ref(str(dir_b))
    engine = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=sequential)
    try:
        bundle = engine.run_diff(
            [PromptItem(id="p", prompt="hello world")], sampling=SamplingConfig(max_new_tokens=3), top_n_internals=0
        )
        pr = bundle.prompts[0]
        engine.compute_internals_for_prompt(pr, 0)

        tensors = load_file(str(dir_b / "model.safetensors"))
        save_file({k: v + 0.25 for k, v in tensors.items()}, str(dir_b / "model.safetensors"), {"format": "pt"})

        if sequential:
            # This mode reads the weights again, so the engine that did the run is affected too
            with pytest.raises(ValueError, match="^CHECKPOINT_CHANGED: Model B"):
                engine.compute_internals_for_prompt(pr, 0)
        else:
            # The models of the run are still in memory, so the result is still correct
            engine.compute_internals_for_prompt(pr, 0)
    finally:
        engine.unload()

    later = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=sequential)
    try:
        with pytest.raises(ValueError, match="^CHECKPOINT_CHANGED: Model B"):
            later.compute_internals_for_prompt(pr, 0)
        with pytest.raises(ValueError, match="^CHECKPOINT_CHANGED: Model B"):
            later.rebranch(pr, 0, int(tiny_checkpoints["alpha_id"]))
    finally:
        later.unload()


def test_failed_load_of_model_b_frees_model_a(tiny_checkpoints: dict[str, Path | int], monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-4: when B does not fit, A must not stay in memory while the error is handled."""
    import difflens.engine.loader as loader

    real_load = loader._load_single_model
    loaded: list[weakref.ref] = []

    def _second_load_fails(ref, **kwargs):
        model = real_load(ref, **kwargs)
        loaded.append(weakref.ref(model))
        if len(loaded) == 2:
            raise RuntimeError("CUDA out of memory")
        return model

    monkeypatch.setattr(loader, "_load_single_model", _second_load_fails)
    engine = DiffEngine(
        parse_model_ref(str(tiny_checkpoints["model_a"])),
        parse_model_ref(str(tiny_checkpoints["model_b"])),
        dtype="fp32",
        device="cpu",
    )
    with pytest.raises(RuntimeError, match="out of memory"):
        try:
            _ = engine.handle
        except RuntimeError:
            gc.collect()
            assert [r() for r in loaded] == [None, None]
            raise
    assert engine._handle is None


@pytest.mark.parametrize("sequential", [False, True])
def test_out_of_memory_during_a_run_unloads_the_models(
    tiny_checkpoints: dict[str, Path | int], monkeypatch: pytest.MonkeyPatch, sequential: bool
) -> None:
    """P0-4: the traceback of the error must not keep the models in memory."""
    import difflens.engine.diff_engine as de

    used: list[weakref.ref] = []

    def _out_of_memory(model, *_args):
        used.append(weakref.ref(model))
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(de, "_generate_for_prompt", _out_of_memory)
    engine = DiffEngine(
        parse_model_ref(str(tiny_checkpoints["model_a"])),
        parse_model_ref(str(tiny_checkpoints["model_b"])),
        dtype="fp32",
        device="cpu",
        sequential=sequential,
    )
    with pytest.raises(RuntimeError, match="out of memory"):
        try:
            engine.run_diff([PromptItem(id="p1", prompt="hello"), PromptItem(id="p2", prompt="world")])
        except RuntimeError:
            gc.collect()
            assert len(used) == 1  # The run stops at once: later prompts would fail too
            assert used[0]() is None
            assert engine._handle is None
            raise


@pytest.mark.parametrize("sequential", [False, True])
def test_one_bad_prompt_does_not_stop_the_run(tiny_checkpoints: dict[str, Path | int], tmp_path: Path, sequential: bool) -> None:
    """P1-6: for example, a chat template that rejects the system role."""
    dirs = []
    for side in ("model_a", "model_b"):
        dst = tmp_path / side
        shutil.copytree(Path(tiny_checkpoints[side]), dst)
        tok = PreTrainedTokenizerFast.from_pretrained(str(dst))
        tok.chat_template = (
            "{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}"
            "{% for m in messages %}{{ m['content'] }}{% endfor %}"
        )
        tok.save_pretrained(str(dst))
        dirs.append(dst)

    bad = PromptItem(id="bad", messages=[{"role": "system", "content": "Be brief."}])
    good = PromptItem(id="good", prompt="hello world", checks=[CheckSpec(type="regex", pattern="[unclosed", name="bad_regex")])
    events: list[tuple[RunProgress, object]] = []
    engine = DiffEngine(
        parse_model_ref(str(dirs[0])), parse_model_ref(str(dirs[1])), dtype="fp32", device="cpu", sequential=sequential
    )
    try:
        bundle = engine.run_diff(
            [bad, good],
            sampling=SamplingConfig(max_new_tokens=3),
            top_n_internals=1,
            on_progress=lambda prog, pr: events.append((prog, pr)),
        )
        by_id = {p.prompt_id: p for p in bundle.prompts}
        assert "System role not supported" in (by_id["bad"].error or "")
        assert by_id["bad"].lockstep_tokens == []
        assert by_id["good"].error is None
        assert len(by_id["good"].lockstep_tokens) > 0
        assert by_id["good"].checks_a[0].error is True
        assert bundle.coverage.failed_prompts == 1
        assert "1 of 2 prompt(s) could not run (bad)" in bundle.verdict
        assert sum(1 for _, pr in events if pr is not None) == 2

        with pytest.raises(RuntimeError, match=r"All 1 prompt\(s\) failed.*System role not supported"):
            engine.run_diff([bad])
    finally:
        engine.unload()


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


def test_batched_projection_and_two_row_dla_match_per_row(tiny_checkpoints: dict[str, Path | int]) -> None:
    """Batched residual projection and 2-row DLA match per-row projection across edge cases."""
    from difflens.engine.diff_engine import _project_trace_data
    from difflens.engine.hooks import (
        ModelAccessor,
        capture_position_trace,
        project_linear_delta_to_vocab,
        project_linear_deltas_for_tokens,
        project_to_vocab,
    )
    from difflens.engine.loader import load_model_pair

    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_b = parse_model_ref(str(tiny_checkpoints["model_b"]))
    handle = load_model_pair(ref_a, ref_b, dtype="fp32", device="cpu")
    try:
        with handle.use_model("a") as model:
            acc = ModelAccessor(model)
            inp = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            trace = capture_position_trace(model, inp, target_pos=3, accessor=acc)
            assert trace.last_layer_logits is not None

            # 1-row 2D input must preserve 2D shape [1, V] (e.g. 1-layer models)
            one_row = project_to_vocab(acc, trace.layer_residuals[0].unsqueeze(0))
            assert one_row.ndim == 2 and one_row.shape[0] == 1
            assert torch.allclose(one_row[0], project_to_vocab(acc, trace.layer_residuals[0]), atol=1e-6)

            # Batched _project_trace_data matches per-row projection (including OOV token ID)
            tok_a, tok_b = 1, acc.vocab_size + 5
            data = _project_trace_data(acc, trace, tok_a, tok_b)
            for idx, r in enumerate(trace.layer_residuals):
                ref_logits = project_to_vocab(acc, r)
                assert torch.allclose(data.layer_logits[idx], ref_logits, atol=1e-5)
            for idx, d in enumerate(trace.attn_deltas):
                if d is not None:
                    full_p = project_linear_delta_to_vocab(acc, trace.apply_frozen_final_norm(d))
                    assert data.attn_dla_logits[idx] is not None
                    assert torch.allclose(data.attn_dla_logits[idx][0], full_p[tok_a], atol=1e-5)
                    assert float(data.attn_dla_logits[idx][1].item()) == 0.0  # OOV token -> 0.0

            # Fallback path when lm_head is wrapped (non-plain nn.Linear)
            orig_head = acc.lm_head

            class _WrappedHead(torch.nn.Module):
                def __init__(self, inner: torch.nn.Module) -> None:
                    super().__init__()
                    self.inner = inner

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return self.inner(x)

            acc.lm_head = _WrappedHead(orig_head)
            deltas = torch.stack([trace.apply_frozen_final_norm(d) for d in trace.attn_deltas if d is not None])
            wrapped_out = project_linear_deltas_for_tokens(acc, deltas, (1, 2, acc.vocab_size + 3))
            acc.lm_head = orig_head
            plain_out = project_linear_deltas_for_tokens(acc, deltas, (1, 2, acc.vocab_size + 3))
            assert torch.allclose(wrapped_out, plain_out, atol=1e-5)
    finally:
        handle.unload()


def test_project_trace_keeps_fp32_layer_logits_for_large_vocab() -> None:
    """Layer logits stay float32 for vocab > 16,384 so large logits do not lose ~0.031 precision to fp16."""
    from difflens.engine.diff_engine import _project_trace_data
    from difflens.engine.hooks import ModelAccessor, PositionTrace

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


def test_sequential_mode_minimizes_model_reloads_and_matches_dual(
    tiny_checkpoints: dict[str, Path | int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sequential run_diff uses 2/3 loads, and each X-ray click (either side) or rebranch uses <=1 load."""
    from difflens.engine import loader as loader_mod

    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_b = parse_model_ref(str(tiny_checkpoints["model_b"]))
    prompts = [PromptItem(id="p_seq_opt", prompt="hello world test", tag="guard")]
    sampling = SamplingConfig(mode="greedy", k=1, max_new_tokens=4)

    # Dual reference
    eng_dual = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=False)
    try:
        dual_bundle = eng_dual.run_diff(prompts, sampling=sampling, top_n_internals=1)
        dual_pr = dual_bundle.prompts[0]
        dual_int_b = eng_dual.compute_internals_for_prompt(dual_pr, 1, side="b")
        dual_int_a = eng_dual.compute_internals_for_prompt(dual_pr, 1, side="a")
        dual_reb = eng_dual.rebranch(dual_pr, 1, int(tiny_checkpoints["alpha_id"]), max_new_tokens=3, side="b")
    finally:
        eng_dual.unload()

    loads: list[str] = []
    orig_load = loader_mod._load_single_model

    def _spy_load(ref, **kwargs):
        loads.append(ref.path)
        return orig_load(ref, **kwargs)

    monkeypatch.setattr(loader_mod, "_load_single_model", _spy_load)

    eng_seq = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=True)
    try:
        # 1. top_n_internals=0: 2 loads (B, then A)
        loads.clear()
        eng_seq.run_diff(prompts, sampling=sampling, top_n_internals=0)
        assert len(loads) == 2

        # 2. top_n_internals=1: 3 loads (B, A, B) — or 2 if B already loaded (here A was loaded -> B, A, B = 3)
        loads.clear()
        seq_bundle = eng_seq.run_diff(prompts, sampling=sampling, top_n_internals=1)
        assert len(loads) == 3
        seq_pr = seq_bundle.prompts[0]
        assert seq_pr.text_a == dual_pr.text_a and seq_pr.text_b == dual_pr.text_b
        assert seq_pr.mean_kl == dual_pr.mean_kl

        # 3. Lockstep-side X-ray click: <=1 load, matches dual
        loads.clear()
        seq_int_b = eng_seq.compute_internals_for_prompt(seq_pr, 1, side="b")
        assert len(loads) == 1
        assert seq_int_b.delta_logit_lens == dual_int_b.delta_logit_lens
        assert seq_int_b.block_dla == dual_int_b.block_dla

        # 4. Non-lockstep-side X-ray click (unknown tokens): <=1 load, matches dual
        loads.clear()
        seq_int_a = eng_seq.compute_internals_for_prompt(seq_pr, 1, side="a")
        assert len(loads) == 1
        assert (seq_int_a.token_a_id, seq_int_a.token_b_id) == (dual_int_a.token_a_id, dual_int_a.token_b_id)
        assert seq_int_a.delta_logit_lens == dual_int_a.delta_logit_lens
        assert seq_int_a.block_dla == dual_int_a.block_dla

        # 5. Rebranch: <=1 load, matches dual
        loads.clear()
        seq_reb = eng_seq.rebranch(seq_pr, 1, int(tiny_checkpoints["alpha_id"]), max_new_tokens=3, side="b")
        assert len(loads) == 1
        assert seq_reb.continuation_a == dual_reb.continuation_a
        assert seq_reb.continuation_b == dual_reb.continuation_b
    finally:
        eng_seq.unload()


def test_forward_completion_logits_with_logits_to_keep_matches_full_forward_on_cpu(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    """Lockstep forward gates logits_to_keep to long prompts on verified backends and matches full forward bit-for-bit."""
    from difflens.engine.diff_engine import (
        _forward_completion_logits,
        _should_use_logits_to_keep,
        _supports_logits_to_keep,
    )
    from difflens.engine.loader import load_model_pair

    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    handle = load_model_pair(ref_a, ref_a, dtype="fp32", device="cpu", sequential=True)
    try:
        with handle.use_model("a") as model:
            assert _supports_logits_to_keep(model)
            # Backend / shape gating: disabled for short prompts, MPS T < 16, and unverified backends like CUDA
            assert not _should_use_logits_to_keep(model, 64, 32, torch.device("cpu"))
            assert _should_use_logits_to_keep(model, 256, 2, torch.device("cpu"))
            assert not _should_use_logits_to_keep(model, 256, 8, torch.device("mps"))
            assert _should_use_logits_to_keep(model, 256, 16, torch.device("mps"))
            assert not _should_use_logits_to_keep(model, 512, 64, torch.device("cuda"))

            # Short prompt (safe path) and long prompt (logits_to_keep active) on CPU
            for prompt_ids, comp_ids in (
                ([1, 2, 3, 4, 5, 6], [7, 8, 9, 10]),
                ([(i % 20) + 1 for i in range(256)], [7, 8, 9, 10]),
            ):
                got = _forward_completion_logits(model, prompt_ids, comp_ids, torch.device("cpu"))
                with torch.no_grad():
                    full = (
                        model(input_ids=torch.tensor([prompt_ids + comp_ids]), use_cache=False)
                        .logits[0, len(prompt_ids) - 1 : len(prompt_ids) - 1 + len(comp_ids), :]
                        .float()
                    )
                assert torch.equal(got, full)

            # On MPS (when available), short completions (<= 8) AND long completions (>= 16) are bit-identical
            if torch.backends.mps.is_available():
                mps_dev = torch.device("mps")
                model_mps = model.to(mps_dev)
                try:
                    for prompt_ids, comp_ids in (
                        ([1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11]),
                        ([(i % 20) + 1 for i in range(256)], [(i % 20) + 5 for i in range(8)]),
                        ([(i % 20) + 1 for i in range(256)], [(i % 20) + 5 for i in range(16)]),
                    ):
                        got_m = _forward_completion_logits(model_mps, prompt_ids, comp_ids, mps_dev)
                        with torch.no_grad():
                            full_m = (
                                model_mps(input_ids=torch.tensor([prompt_ids + comp_ids], device=mps_dev), use_cache=False)
                                .logits[0, len(prompt_ids) - 1 : len(prompt_ids) - 1 + len(comp_ids), :]
                                .float()
                                .cpu()
                            )
                        assert torch.equal(got_m, full_m)
                finally:
                    model.to("cpu")

            # Fallback for a custom model without logits_to_keep parameter
            class _NoKeepModel(torch.nn.Module):
                def __init__(self, inner: torch.nn.Module) -> None:
                    super().__init__()
                    self.inner = inner

                def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
                    return self.inner(input_ids=input_ids, use_cache=use_cache)

            wrapped = _NoKeepModel(model)
            assert not _supports_logits_to_keep(wrapped)
            assert not _should_use_logits_to_keep(wrapped, 256, 16, torch.device("cpu"))
            prompt_ids, comp_ids = [1, 2, 3, 4, 5, 6], [7, 8, 9, 10]
            fallback = _forward_completion_logits(wrapped, prompt_ids, comp_ids, torch.device("cpu"))
            with torch.no_grad():
                full_short = (
                    model(input_ids=torch.tensor([prompt_ids + comp_ids]), use_cache=False)
                    .logits[0, len(prompt_ids) - 1 : len(prompt_ids) - 1 + len(comp_ids), :]
                    .float()
                )
            assert torch.equal(fallback, full_short)
    finally:
        handle.unload()


def test_chunked_token_diffs_rounding_and_binary_search_segment_mapping(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    """Chunked token diffs handle >1 chunk, NaN/Inf, vocab mismatch, 6-decimal top-k probs, and exact segment boundaries."""
    from difflens.checks import segment_completion
    from difflens.engine.diff_engine import _compute_lockstep_token_diffs_with_health, _map_tokens_to_segments
    from difflens.schemas import ThresholdConfig, TokenDiff

    tok = PreTrainedTokenizerFast.from_pretrained(str(tiny_checkpoints["model_a"]))
    torch.manual_seed(7)
    n_tok = 40  # Spans multiple 16-row chunks
    v_a, v_b = 32, 40
    la = torch.randn(n_tok, v_a, dtype=torch.float32) * 2.0
    lb = torch.randn(n_tok, v_b, dtype=torch.float32) * 2.0
    la[5, 0] = float("nan")
    lb[19, 1] = float("inf")
    ids = [i % v_a for i in range(n_tok)]

    diffs, has_nf, nf_side = _compute_lockstep_token_diffs_with_health(ids, la, lb, tok, tok, "b", ThresholdConfig())
    assert len(diffs) == n_tok
    assert has_nf is True and nf_side == "both"
    assert diffs[5].kl == 100.0 and diffs[19].kl == 100.0
    # Top-k probs are rounded to 6 decimals matching top1_prob_a / top1_prob_b
    for td in diffs:
        assert td.top_k_a[0].prob == td.top1_prob_a
        assert td.top_k_b[0].prob == td.top1_prob_b
        for c in td.top_k_a + td.top_k_b:
            assert c.prob == round(c.prob, 6)

    # Verify binary-search _map_tokens_to_segments matches brute-force prefix decoding on think/tool/answer text
    sample_text = "<think>alpha beta gamma</think><tool_call>delta</tool_call>final answer here"
    sample_ids = tok.encode(sample_text, add_special_tokens=False)
    decoded = tok.decode(sample_ids, skip_special_tokens=True)
    segs_fast = segment_completion(decoded)
    segs_ref = segment_completion(decoded)
    tds_fast = [
        TokenDiff(
            pos=i,
            token_id=tid,
            token_text="",
            kl=round(0.1 * (i + 1), 3),
            prob_a=0.5,
            prob_b=0.5,
            top1_id_a=tid,
            top1_text_a="",
            top1_prob_a=0.5,
            top1_id_b=tid,
            top1_text_b="",
            top1_prob_b=0.5,
        )
        for i, tid in enumerate(sample_ids)
    ]
    tds_ref = [td.model_copy(deep=True) for td in tds_fast]
    _map_tokens_to_segments(sample_ids, tds_fast, segs_fast, tok)

    # Brute-force reference
    prev_len = 0
    mids = []
    for pos in range(len(sample_ids)):
        cur_len = len(str(tok.decode(sample_ids[: pos + 1], skip_special_tokens=True)))
        mids.append(prev_len + max(0, (cur_len - prev_len) // 2))
        prev_len = cur_len
    for pos, td in enumerate(tds_ref):
        assigned = segs_ref[-1].kind
        for sp in segs_ref:
            if sp.start_char <= mids[pos] < sp.end_char:
                assigned = sp.kind
                break
        td.segment = assigned
    for sp in segs_ref:
        idxs = [pos for pos, m in enumerate(mids) if sp.start_char <= m < sp.end_char]
        if idxs:
            sp.token_start, sp.token_end = idxs[0], idxs[-1] + 1
            kls = [tds_ref[i].kl for i in idxs]
            sp.mean_kl = round(sum(kls) / len(kls), 6)
            sp.max_kl = round(max(kls), 6)

    assert [t.segment for t in tds_fast] == [t.segment for t in tds_ref]
    for a, b in zip(segs_fast, segs_ref):
        assert (a.token_start, a.token_end, a.mean_kl, a.max_kl) == (b.token_start, b.token_end, b.mean_kl, b.max_kl)


def test_segment_mapping_fuzz_exact_for_byte_level_and_byte_fallback_tokenizers() -> None:
    """Segment mapping matches exact prefix decoding across both ByteLevel (fast path) and ByteFallback (exact path)."""
    import copy
    import random

    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers import decoders, models, pre_tokenizers

    from difflens.checks import segment_completion
    from difflens.engine.diff_engine import (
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


def test_sequential_deferred_empty_b_progress_counts_are_monotonic(
    tiny_checkpoints: dict[str, Path | int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When middle prompts produce empty Model B completions and defer to Phase 3, completed_prompts is 1..N."""
    from difflens.engine import diff_engine as de_mod
    from difflens.engine.diff_engine import _GenOutput, _PromptSideGen

    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_b = parse_model_ref(str(tiny_checkpoints["model_b"]))
    prompts = [PromptItem(id=f"p{i}", prompt=f"hello {i}") for i in range(5)]
    orig_gen = de_mod._generate_for_prompt
    b_call_idx = {"n": 0}

    def _fake_gen(model, tokenizer, prompt_ids, sampling, device):
        out = orig_gen(model, tokenizer, prompt_ids, sampling, device)
        # First 5 calls are Phase 1 (Model B); force prompts 1, 2, 3 to emit 0 tokens so they defer to Phase 3
        n = b_call_idx["n"]
        b_call_idx["n"] += 1
        if n in (1, 2, 3):
            empty = _GenOutput(text="", token_ids=[], stop_reason="eos")
            return _PromptSideGen(primary=empty, all_outputs=[empty])
        return out

    monkeypatch.setattr(de_mod, "_generate_for_prompt", _fake_gen)
    progress_counts: list[int] = []
    engine = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=True)
    try:
        bundle = engine.run_diff(
            prompts,
            sampling=SamplingConfig(max_new_tokens=3),
            top_n_internals=0,
            on_progress=lambda prog, pr: progress_counts.append(prog.completed_prompts) if pr is not None else None,
        )
    finally:
        engine.unload()

    assert len(bundle.prompts) == 5
    assert progress_counts == [1, 2, 3, 4, 5]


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


def test_sequential_emits_per_prompt_pass_progress_and_keeps_completed_prompts(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    """Sequential mode reports per-prompt side/pass_index/pass_count/pass_completed in both passes."""
    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_b = parse_model_ref(str(tiny_checkpoints["model_b"]))
    prompts = [PromptItem(id=f"p{i}", prompt=f"hello world {i}", tag="guard") for i in range(4)]

    events: list[RunProgress] = []
    engine = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=True)
    try:
        engine.run_diff(
            prompts,
            sampling=SamplingConfig(max_new_tokens=3),
            top_n_internals=0,
            on_progress=lambda prog, pr: events.append(prog),
        )
    finally:
        engine.unload()

    pass1 = [e for e in events if e.stage == "running" and e.pass_index == 1]
    pass2 = [e for e in events if e.stage == "running" and e.pass_index == 2]

    assert [(e.side, e.pass_count, e.pass_completed, e.completed_prompts) for e in pass1] == [
        ("b", 2, 0, 0),
        ("b", 2, 1, 0),
        ("b", 2, 2, 0),
        ("b", 2, 3, 0),
        ("b", 2, 4, 0),
    ]
    # Pass 1 gives an ETA once enough prompts have finished (3 for total*2=8 >= 5)
    assert pass1[1].eta_sec is None
    assert pass1[2].eta_sec is None
    assert pass1[3].eta_sec is not None and pass1[3].eta_sec >= 0.0
    assert pass1[4].eta_sec is not None and pass1[4].eta_sec >= 0.0

    assert [(e.side, e.pass_count, e.pass_completed, e.completed_prompts) for e in pass2] == [
        ("a", 2, 0, 0),
        ("a", 2, 1, 1),
        ("a", 2, 2, 2),
        ("a", 2, 3, 3),
        ("a", 2, 4, 4),
    ]


def test_loading_stage_reports_active_side_in_dual_and_sequential(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    """Loader notifies progress with stage='loading' and side='a'/'b' as each model loads."""
    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_b = parse_model_ref(str(tiny_checkpoints["model_b"]))
    prompts = [PromptItem(id="p0", prompt="hello world", tag="guard")]

    # Dual mode loads A then B
    dual_events: list[RunProgress] = []
    eng_dual = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=False)
    try:
        eng_dual.run_diff(
            prompts,
            sampling=SamplingConfig(max_new_tokens=2),
            top_n_internals=0,
            on_progress=lambda prog, pr: dual_events.append(prog),
        )
    finally:
        eng_dual.unload()

    dual_loading_sides = [e.side for e in dual_events if e.stage == "loading" and e.side is not None]
    assert dual_loading_sides == ["a", "b"]

    # Sequential mode loads B (pass 1) then A (pass 2)
    seq_events: list[RunProgress] = []
    eng_seq = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu", sequential=True)
    try:
        eng_seq.run_diff(
            prompts,
            sampling=SamplingConfig(max_new_tokens=2),
            top_n_internals=0,
            on_progress=lambda prog, pr: seq_events.append(prog),
        )
    finally:
        eng_seq.unload()

    seq_loading_sides = [e.side for e in seq_events if e.stage == "loading" and e.side is not None]
    assert seq_loading_sides == ["b", "a"]


def test_hub_download_file_selection_excludes_unused_formats_and_dirs() -> None:
    """select_repo_files picks only needed config/tokenizer/weights and skips GGUF, ONNX, original/, etc."""
    from difflens.engine.hub_download import RepoFileEntry, select_repo_files

    siblings = [
        RepoFileEntry("config.json", 500),
        RepoFileEntry("generation_config.json", 200),
        RepoFileEntry("tokenizer.json", 2_000_000),
        RepoFileEntry("tokenizer_config.json", 1_000),
        RepoFileEntry("chat_template.jinja", 800),
        RepoFileEntry("model.safetensors.index.json", 4_000),
        RepoFileEntry("model-00001-of-00002.safetensors", 100_000_000),
        RepoFileEntry("model-00002-of-00002.safetensors", 100_000_000),
        RepoFileEntry("consolidated.00.safetensors", 200_000_000),
        RepoFileEntry("pytorch_model.bin", 200_000_000),
        RepoFileEntry("model.Q4_K_M.gguf", 80_000_000),
        RepoFileEntry("flax_model.msgpack", 200_000_000),
        RepoFileEntry("tf_model.h5", 200_000_000),
        RepoFileEntry("onnx/model.onnx", 150_000_000),
        RepoFileEntry("original/consolidated.00.pth", 200_000_000),
        RepoFileEntry("README.md", 10_000),
        RepoFileEntry("modeling_custom.py", 5_000),
    ]
    selected, is_adapter = select_repo_files(
        siblings,
        trust_remote_code=False,
        weight_map_loader=lambda name: ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
    )
    assert is_adapter is False
    assert set(selected) == {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }

    # trust_remote_code=True includes root .py files
    selected_trc, _ = select_repo_files(siblings, trust_remote_code=True)
    assert "modeling_custom.py" in selected_trc
    assert "onnx/model.onnx" not in selected_trc
    assert "original/consolidated.00.pth" not in selected_trc
    assert "model.Q4_K_M.gguf" not in selected_trc

    # Without safetensors, falls back to pytorch_model.bin
    bin_only = [
        RepoFileEntry("config.json", 500),
        RepoFileEntry("tokenizer.json", 1_000),
        RepoFileEntry("pytorch_model.bin", 50_000_000),
        RepoFileEntry("model.gguf", 40_000_000),
    ]
    sel_bin, _ = select_repo_files(bin_only)
    assert set(sel_bin) == {"config.json", "tokenizer.json", "pytorch_model.bin"}

    # LoRA adapter prefers adapter_model.safetensors over adapter_model.bin
    lora_files = [
        RepoFileEntry("adapter_config.json", 400),
        RepoFileEntry("adapter_model.safetensors", 5_000_000),
        RepoFileEntry("adapter_model.bin", 5_000_000),
        RepoFileEntry("tokenizer_config.json", 800),
        RepoFileEntry("README.md", 1_000),
    ]
    sel_lora, is_lora = select_repo_files(lora_files)
    assert is_lora is True
    assert set(sel_lora) == {"adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json"}


def test_hub_download_progress_fake_client_xet_throttling_lora_offline_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fake hub client tests aggregate byte progress (HTTP & xet), unknown totals, LoRA+base, offline, and errors."""
    import json

    import difflens.engine.hub_download as hd_mod
    import difflens.engine.loader as loader_mod
    from difflens.engine.hub_download import RepoFileEntry, ensure_side_downloaded
    from difflens.schemas import ModelRef
    from difflens.specs import classify_model_load_error, exception_load_side

    class _FakeHubClient:
        def __init__(self, repos: dict[str, dict[str, Any]], *, offline: bool = False, xet_mode: bool = False) -> None:
            self.repos = repos
            self.offline = offline
            self.xet_mode = xet_mode
            self.cache: dict[tuple[str, str, str | None], Path] = {}
            self.repo_info_calls: list[tuple[str, str | None]] = []
            self.download_calls: list[tuple[str, str, str | None]] = []
            self.now = 0.0

        def clock(self) -> float:
            return self.now

        def is_offline(self) -> bool:
            return self.offline

        def try_to_load_from_cache(self, repo_id: str, filename: str, *, revision: str | None = None) -> str | None:
            p = self.cache.get((repo_id, filename, revision)) or self.cache.get((repo_id, filename, None))
            return str(p) if p is not None and p.is_file() else None

        def repo_info(self, repo_id: str, *, revision: str | None = None) -> tuple[str | None, list[RepoFileEntry]]:
            self.repo_info_calls.append((repo_id, revision))
            spec = self.repos[repo_id]
            if "error" in spec:
                raise spec["error"]
            return spec.get("sha", "a" * 40), spec["siblings"]

        def hf_hub_download(
            self,
            repo_id: str,
            filename: str,
            *,
            revision: str | None = None,
            tqdm_class: type[Any] | None = None,
        ) -> str:
            self.download_calls.append((repo_id, filename, revision))
            spec = self.repos[repo_id]
            size_map = {s.rfilename: s.size for s in spec["siblings"]}
            fsize = size_map.get(filename)
            chunks = spec.get("chunks", {}).get(filename, [fsize or 100])
            if tqdm_class is not None:
                with tqdm_class(total=fsize, initial=0) as bar:
                    for dt, nbytes in chunks:
                        self.now += dt
                        if self.xet_mode:
                            # hf_xet streams network bytes via update_transfer while disk update() lags at 0
                            bar.update_transfer(nbytes)
                        else:
                            bar.update(nbytes)
                            bar.update_transfer(nbytes)
                    if self.xet_mode and fsize:
                        bar.update(fsize)
            out_dir = tmp_path / "hub_cache" / repo_id.replace("/", "--")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / filename
            out_file.parent.mkdir(parents=True, exist_ok=True)
            content = spec.get("contents", {}).get(filename, "x")
            out_file.write_text(content, encoding="utf-8")
            sha = spec.get("sha", "a" * 40)
            self.cache[(repo_id, filename, revision)] = out_file
            self.cache[(repo_id, filename, sha)] = out_file
            self.cache[(repo_id, filename, None)] = out_file
            return str(out_file)

    # 1) Multi-file Xet download: aggregate bytes grow monotonically across files, throttled at 0.5s
    repos_xet = {
        "org/m1": {
            "sha": "1" * 40,
            "siblings": [
                RepoFileEntry("config.json", 1_000),
                RepoFileEntry("tokenizer.json", 2_000_000),
                RepoFileEntry("model.safetensors", 10_000_000),
                RepoFileEntry("model.gguf", 5_000_000),
            ],
            "chunks": {
                "config.json": [(0.05, 1_000)],
                "tokenizer.json": [(0.2, 1_000_000), (0.4, 1_000_000)],
                "model.safetensors": [(0.2, 2_000_000), (0.2, 2_000_000), (0.3, 3_000_000), (0.6, 3_000_000)],
            },
        }
    }
    client_xet = _FakeHubClient(repos_xet, xet_mode=True)
    updates: list[tuple[int, int | None]] = []
    did_dl = ensure_side_downloaded(
        ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
        on_progress=lambda dl, tot: updates.append((dl, tot)),
        hub_client=client_xet,
        min_interval_sec=0.5,
        clock=client_xet.clock,
    )
    assert did_dl is True
    assert all(fname != "model.gguf" for _, fname, _ in client_xet.download_calls)
    assert updates[0] == (0, 12_001_000)
    assert all(tot == 12_001_000 for _, tot in updates)
    # Monotonic across file boundaries (never resets to 0 between tokenizer.json and model.safetensors)
    dl_vals = [dl for dl, _ in updates]
    assert dl_vals == sorted(dl_vals)
    assert dl_vals[-1] == 12_001_000
    assert 3 <= len(updates) <= 6  # throttled (not every single chunk)

    # 2) Already cached -> zero repo_info / download calls, returns False
    prev_info_count = len(client_xet.repo_info_calls)
    prev_dl_count = len(client_xet.download_calls)
    updates_cached: list[tuple[int, int | None]] = []
    assert (
        ensure_side_downloaded(
            ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
            on_progress=lambda dl, tot: updates_cached.append((dl, tot)),
            hub_client=client_xet,
        )
        is False
    )
    assert len(client_xet.repo_info_calls) == prev_info_count
    assert len(client_xet.download_calls) == prev_dl_count
    assert updates_cached == []

    # 3) Offline mode -> zero network calls
    client_off = _FakeHubClient(repos_xet, offline=True)
    assert (
        ensure_side_downloaded(
            ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
            on_progress=lambda dl, tot: None,
            hub_client=client_off,
        )
        is False
    )
    assert client_off.repo_info_calls == []

    # 4) Unknown file size -> download_bytes is None while downloaded_bytes still grows
    repos_unk = {
        "org/unk": {
            "sha": "2" * 40,
            "siblings": [
                RepoFileEntry("config.json", 500),
                RepoFileEntry("model.safetensors", None),
            ],
            "chunks": {
                "config.json": [(0.0, 500)],
                "model.safetensors": [(0.6, 4_000_000), (0.6, 6_000_000)],
            },
        }
    }
    client_unk = _FakeHubClient(repos_unk, xet_mode=False)
    unk_updates: list[tuple[int, int | None]] = []
    assert (
        ensure_side_downloaded(
            ModelRef(raw="org/unk", kind="hf_hub", path="org/unk"),
            on_progress=lambda dl, tot: unk_updates.append((dl, tot)),
            hub_client=client_unk,
            min_interval_sec=0.5,
            clock=client_unk.clock,
        )
        is True
    )
    assert all(tot is None for _, tot in unk_updates)
    assert unk_updates[0][0] == 0 and unk_updates[-1][0] >= 10_000_500

    # 5) LoRA adapter + uncached Hub base downloads both under one combined total
    repos_lora = {
        "org/adapter": {
            "sha": "3" * 40,
            "siblings": [
                RepoFileEntry("adapter_config.json", 200),
                RepoFileEntry("adapter_model.safetensors", 3_000_000),
            ],
            "contents": {"adapter_config.json": json.dumps({"base_model_name_or_path": "org/base"})},
            "chunks": {"adapter_model.safetensors": [(0.6, 3_000_000)]},
        },
        "org/base": {
            "sha": "4" * 40,
            "siblings": [
                RepoFileEntry("config.json", 400),
                RepoFileEntry("tokenizer.json", 1_000_000),
                RepoFileEntry("model.safetensors", 20_000_000),
            ],
            "chunks": {
                "config.json": [(0.1, 400)],
                "tokenizer.json": [(0.6, 1_000_000)],
                "model.safetensors": [(0.6, 20_000_000)],
            },
        },
    }
    client_lora = _FakeHubClient(repos_lora)
    lora_updates: list[tuple[int, int | None]] = []
    assert (
        ensure_side_downloaded(
            ModelRef(raw="org/adapter", kind="hf_hub", path="org/adapter"),
            on_progress=lambda dl, tot: lora_updates.append((dl, tot)),
            hub_client=client_lora,
            min_interval_sec=0.5,
            clock=client_lora.clock,
        )
        is True
    )
    assert lora_updates[0] == (0, 24_000_400)
    assert lora_updates[-1] == (24_000_400, 24_000_400)

    # 6) load_model_pair emits Downloading -> Loading (null bytes)
    events: list[tuple[str, str, int | None, int | None]] = []
    monkeypatch.setattr(loader_mod, "load_tokenizer", lambda ref, **kw: object())
    monkeypatch.setattr(loader_mod, "_load_single_model", lambda ref, **kw: object())
    monkeypatch.setattr(
        hd_mod,
        "ensure_side_downloaded",
        lambda ref, on_progress, **kw: (on_progress(50, 100), on_progress(100, 100), True)[-1] if ref.path == "org/a" else False,
    )
    loader_mod.load_model_pair(
        ModelRef(raw="org/a", kind="hf_hub", path="org/a"),
        ModelRef(raw="org/b", kind="hf_hub", path="org/b"),
        device="cpu",
        dtype="fp32",
        eager=True,
        on_load_side=lambda s: events.append(("load", s, None, None)),
        on_download_progress=lambda s, dl, tot: events.append(("dl", s, dl, tot)),
    )
    assert events[0] == ("dl", "a", 50, 100)
    assert events[1] == ("dl", "a", 100, 100)
    assert events[2] == ("load", "a", None, None)

    # 7) Planning failure (offline unrecognized cache or mirror without repo_info) never fails load
    unrecognized_dir = tmp_path / "hub_cache" / "org--qwen_custom"
    unrecognized_dir.mkdir(parents=True, exist_ok=True)
    (unrecognized_dir / "config.json").write_text("{}", encoding="utf-8")
    (unrecognized_dir / "model.safetensors").write_text("x", encoding="utf-8")
    (unrecognized_dir / "qwen.tiktoken").write_text("x", encoding="utf-8")

    client_plan_fail = _FakeHubClient(
        {"org/qwen_custom": {"error": ConnectionError("no network")}},
        offline=False,
    )
    client_plan_fail.cache[("org/qwen_custom", "config.json", None)] = unrecognized_dir / "config.json"
    plan_updates: list[tuple[int, int | None]] = []
    assert (
        ensure_side_downloaded(
            ModelRef(raw="org/qwen_custom", kind="hf_hub", path="org/qwen_custom"),
            on_progress=lambda dl, tot: plan_updates.append((dl, tot)),
            hub_client=client_plan_fail,
        )
        is False
    )
    assert plan_updates == []

    # 8) Download failure falls back to from_pretrained and returns True so loader clears download bar
    class _FailingDownloadClient(_FakeHubClient):
        def __init__(self, repos: dict[str, dict[str, Any]], dl_error: BaseException) -> None:
            super().__init__(repos)
            self._dl_error = dl_error

        def hf_hub_download(
            self, repo_id: str, filename: str, *, revision: str | None = None, tqdm_class: type[Any] | None = None
        ) -> str:
            raise self._dl_error

    client_dl_fail = _FailingDownloadClient(repos_xet, RuntimeError("mirror file error"))
    dl_fail_updates: list[tuple[int, int | None]] = []
    assert (
        ensure_side_downloaded(
            ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
            on_progress=lambda dl, tot: dl_fail_updates.append((dl, tot)),
            hub_client=client_dl_fail,
        )
        is True
    )
    assert dl_fail_updates == [(0, 12_001_000)]

    # End-to-end through load_model_pair: download failure resets to Loading and still succeeds via from_pretrained
    fallback_events: list[tuple[str, str, int | None, int | None]] = []
    monkeypatch.setattr(hd_mod, "_DefaultHubClient", lambda: _FailingDownloadClient(repos_xet, RuntimeError("transient")))
    monkeypatch.setattr(hd_mod, "ensure_side_downloaded", ensure_side_downloaded)
    loader_mod.load_model_pair(
        ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
        ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
        device="cpu",
        dtype="fp32",
        eager=True,
        on_load_side=lambda s: fallback_events.append(("load", s, None, None)),
        on_download_progress=lambda s, dl, tot: fallback_events.append(("dl", s, dl, tot)),
    )
    assert ("dl", "a", 0, 12_001_000) in fallback_events
    assert ("load", "a", None, None) in fallback_events

    # 9) Cancel (SystemExit / KeyboardInterrupt) passes straight through planning and file download
    for cancel_exc in (SystemExit(143), KeyboardInterrupt()):
        client_cancel_plan = _FakeHubClient({"org/m1": {"error": cancel_exc}})
        with pytest.raises(type(cancel_exc)):
            ensure_side_downloaded(
                ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
                on_progress=lambda dl, tot: None,
                hub_client=client_cancel_plan,
            )
        client_cancel_dl = _FailingDownloadClient(repos_xet, cancel_exc)
        with pytest.raises(type(cancel_exc)):
            ensure_side_downloaded(
                ModelRef(raw="org/m1", kind="hf_hub", path="org/m1"),
                on_progress=lambda dl, tot: None,
                hub_client=client_cancel_dl,
            )

    # 10) Nonexistent repo on side B: pre-download skips, from_pretrained raises MODEL_NOT_FOUND with side == "b"
    missing_err = OSError("404 Client Error: Repository Not Found for url: org/missing")
    client_missing = _FakeHubClient(
        {
            "org/a": {"sha": "5" * 40, "siblings": [RepoFileEntry("config.json", 10)]},
            "org/missing": {"error": missing_err},
        }
    )
    monkeypatch.setattr(hd_mod, "_DefaultHubClient", lambda: client_missing)

    def _tok_missing_b(ref: ModelRef, **kw: Any) -> object:
        if ref.path == "org/missing":
            raise missing_err
        return object()

    monkeypatch.setattr(loader_mod, "load_tokenizer", _tok_missing_b)
    with pytest.raises(OSError) as err_info:
        loader_mod.load_model_pair(
            ModelRef(raw="org/a", kind="hf_hub", path="org/a"),
            ModelRef(raw="org/missing", kind="hf_hub", path="org/missing"),
            device="cpu",
            dtype="fp32",
            eager=False,
            on_download_progress=lambda s, dl, tot: None,
        )
    assert exception_load_side(err_info.value) == "b"
    classified = classify_model_load_error(err_info.value)
    assert classified is not None
    assert classified.error_code == "MODEL_NOT_FOUND"
    assert classified.details["side"] == "b"
