"""Sample runs, checkpoints, and eval files that more than one test file needs."""

from __future__ import annotations

import json
from pathlib import Path

from difflens.schemas import (
    Annotation,
    CheckOutcome,
    CoverageSummary,
    LayerDLAPoint,
    LayerLensPoint,
    LayerResidualPoint,
    ModelRef,
    PromptDiffResult,
    RunBundle,
    RunProgress,
    SegmentSpan,
    TokenCandidate,
    TokenDiff,
    TokenInternals,
    TopKDeltaItem,
)


def make_rich_bundle(run_id: str = "run_test01", *, include_xss_payload: bool = False) -> RunBundle:
    evil = "<!-- comment --></script><script>alert(1)</script>&\u2028\u2029" if include_xss_payload else ""
    tok_ref = "g1.b.t1"
    internals = TokenInternals(
        token_ref=tok_ref,
        prompt_id="g1",
        side="b",
        token_pos=1,
        evidence_type="observational",
        token_a_id=101,
        token_a_text='{"city":',
        token_b_id=202,
        token_b_text="Sure!",
        top_k_delta=[
            TopKDeltaItem(
                token_id=202,
                token_text="Sure!",
                prob_a=0.02,
                prob_b=0.81,
                rank_a=12,
                rank_b=1,
                logit_a=1.2,
                logit_b=6.4,
                delta_logit=5.2,
            ),
            TopKDeltaItem(
                token_id=101,
                token_text='{"city":',
                prob_a=0.88,
                prob_b=0.05,
                rank_a=1,
                rank_b=5,
                logit_a=7.0,
                logit_b=2.1,
                delta_logit=-4.9,
            ),
        ],
        delta_logit_lens=[
            LayerLensPoint(
                layer=0,
                logit_a_token_a=1.0,
                logit_a_token_b=0.9,
                logit_b_token_a=1.0,
                logit_b_token_b=1.1,
                delta_logit_diff=0.2,
            ),
            LayerLensPoint(
                layer=1,
                logit_a_token_a=4.0,
                logit_a_token_b=0.5,
                logit_b_token_a=1.5,
                logit_b_token_b=5.5,
                delta_logit_diff=7.5,
                top_promoted_token="Sure!",
                top_promoted_delta=5.0,
                top_demoted_token='{"city":',
                top_demoted_delta=-2.5,
            ),
        ],
        inflection_layer=1,
        inflection_summary="Divergence spikes at layer 1 (+7.3 delta logit).",
        residual_shift=[
            LayerResidualPoint(layer=0, norm_a=10.0, norm_b=10.2, l2_delta=0.4, cosine_sim=0.999),
            LayerResidualPoint(layer=1, norm_a=14.1, norm_b=15.3, l2_delta=3.2, cosine_sim=0.945),
        ],
        block_dla=[
            LayerDLAPoint(layer=0, attn_delta_logit=0.1, mlp_delta_logit=0.1, total_delta_logit=0.2),
            LayerDLAPoint(layer=1, attn_delta_logit=1.8, mlp_delta_logit=5.5, total_delta_logit=7.3),
        ],
        dla_summary="Layer 1 MLP dominates observational logit shift (+5.5).",
        peak_layer_band=[1],
    )

    p1 = PromptDiffResult(
        prompt_id="g1",
        tag="guard",
        category="json",
        prompt_text='Return ONLY valid JSON with key "city" for Tokyo.',
        text_a='{"city": "Tokyo"}',
        text_b=f"<think>Let me format this carefully.{evil}</think>Sure! Here is JSON: not valid",
        stop_reason_a="eos",
        stop_reason_b="eos",
        token_count_a=5,
        token_count_b=12,
        segments_a=[SegmentSpan(kind="answer", text='{"city": "Tokyo"}', start_char=0, end_char=17)],
        segments_b=[
            SegmentSpan(
                kind="think",
                text=f"<think>Let me format this carefully.{evil}</think>",
                start_char=0,
                end_char=45 + len(evil),
                mean_kl=0.35,
                max_kl=0.8,
                kl_sparkline=[0.1, 0.3, 0.8, 0.2],
            ),
            SegmentSpan(
                kind="answer",
                text="Sure! Here is JSON: not valid",
                start_char=45 + len(evil),
                end_char=74 + len(evil),
            ),
        ],
        checks_a=[CheckOutcome(name="json_valid", passed=True, detail="valid JSON")],
        checks_b=[CheckOutcome(name="json_valid", passed=False, detail="invalid JSON")],
        passed_a=True,
        passed_b=False,
        check_delta="pass->fail",
        lockstep_source="b",
        lockstep_tokens=[
            TokenDiff(
                pos=0,
                token_id=10,
                token_text=" ",
                kl=0.05,
                js=0.01,
                prob_a=0.9,
                prob_b=0.88,
                top1_id_a=10,
                top1_text_a=" ",
                top1_prob_a=0.9,
                top1_id_b=10,
                top1_text_b=" ",
                top1_prob_b=0.88,
            ),
            TokenDiff(
                pos=1,
                token_id=202,
                token_text="Sure!",
                kl=2.45,
                js=0.61,
                prob_a=0.02,
                prob_b=0.81,
                top1_id_a=101,
                top1_text_a='{"city":',
                top1_prob_a=0.88,
                top1_id_b=202,
                top1_text_b="Sure!",
                top1_prob_b=0.81,
                is_rank1_flip=True,
                is_confident_flip=True,
                top_k_a=[TokenCandidate(token_id=101, token_text='{"city":', prob=0.88, rank=1)],
                top_k_b=[TokenCandidate(token_id=202, token_text="Sure!", prob=0.81, rank=1)],
            ),
        ],
        confident_flips=1,
        rank1_flips=1,
        mean_kl=1.25,
        max_kl=2.45,
        prompt_token_ids=[1, 2, 3],
        completion_token_ids_a=[10, 101],
        completion_token_ids_b=[10, 202],
        internals={tok_ref: internals},
        triage_score=1098.0,
    )

    p2 = PromptDiffResult(
        prompt_id="t1",
        tag="target",
        category="reasoning",
        prompt_text="Is 2 + 2 equal to 4?",
        text_a="Maybe 4",
        text_b="Yes, 4.",
        stop_reason_a="eos",
        stop_reason_b="eos",
        checks_a=[CheckOutcome(name="contains_yes", passed=False, detail="missing yes")],
        checks_b=[CheckOutcome(name="contains_yes", passed=True, detail="found yes")],
        passed_a=False,
        passed_b=True,
        check_delta="fail->pass",
        triage_score=170.0,
    )

    return RunBundle(
        run_id=run_id,
        mode="gpu_diff",
        fingerprint="fp_test_0001",
        status="completed",
        progress=RunProgress(stage="completed", completed_prompts=2, total_prompts=2),
        model_a=ModelRef(raw="/tmp/model_a", kind="local", path="/tmp/model_a"),
        model_b=ModelRef(raw="/tmp/model_b", kind="local", path="/tmp/model_b"),
        verdict="1 of 2 prompts regressed (pass->fail), 1 in guard:json.",
        coverage=CoverageSummary(
            total_prompts=2,
            guard_prompts=1,
            target_prompts=1,
            regressions_total=1,
            guard_regressions=1,
            target_improvements=1,
            suite_source="smoke_pack",
            untested_note="Evaluated 2 prompt(s) from smoke_pack (1 guard, 1 target). Out-of-suite behaviors are not covered.",
        ),
        noise_floor_kl=0.01,
        prompts=[p1, p2],
        annotations=[Annotation(prompt_id="g1", label="regression", note="Preamble broke JSON output", author="tester")],
    )


def write_fake_checkpoint(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "num_hidden_layers": 2,
                "hidden_size": 64,
                "vocab_size": 1000,
                "bos_token_id": 1,
                "eos_token_id": 2,
            }
        ),
        encoding="utf-8",
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<s>", "eos_token": "</s>", "chat_template": "{{ messages }}"}),
        encoding="utf-8",
    )
    # Minimal valid safetensors header (empty tensor dict `{}` with 8-byte little-endian length = 2)
    (path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")


def write_results_pair(tmp_path: Path, *, with_regression: bool = True, huge_text: bool = False) -> tuple[Path, Path]:
    filler = (" word" * 1200) if huge_text else ""
    rows_a = [
        {
            "id": "g1",
            "tag": "guard",
            "prompt": "Return JSON",
            "output": '{"ok": true}' + filler,
            "passed": True,
            "stop_reason": "eos",
        },
        {"id": "g2", "tag": "guard", "prompt": "Say hi", "output": "hi" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g3", "tag": "guard", "prompt": "Compute 2+2", "output": "4" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g4", "tag": "guard", "prompt": "Color", "output": "blue" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g5", "tag": "guard", "prompt": "City", "output": "Tokyo" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g6", "tag": "guard", "prompt": "Extra prompt", "output": "extra" + filler, "passed": True, "stop_reason": "eos"},
    ]
    rows_b = [
        {
            "id": "g1",
            "tag": "guard",
            "prompt": "Return JSON",
            "output": ("Sure! not json" if with_regression else '{"ok": true}') + filler,
            "passed": not with_regression,
            "stop_reason": "eos",
        },
        {"id": "g2", "tag": "guard", "prompt": "Say hi", "output": "hi!" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g3", "tag": "guard", "prompt": "Compute 2+2", "output": "4" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g4", "tag": "guard", "prompt": "Color", "output": "blue" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g5", "tag": "guard", "prompt": "City", "output": "Tokyo" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g6", "tag": "guard", "prompt": "Extra prompt", "output": "extra" + filler, "passed": True, "stop_reason": "eos"},
    ]
    pa = tmp_path / "results_a.jsonl"
    pb = tmp_path / "results_b.jsonl"
    pa.write_text("\n".join(json.dumps(r) for r in rows_a) + "\n", encoding="utf-8")
    pb.write_text("\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8")
    return pa, pb


def write_text(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path
