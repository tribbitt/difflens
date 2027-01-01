"""Model Diff Amplification (Logit Diff Amplification, LDA) & Logit Path Extrapolation (LPE).

Canonical fp32 log-prob form:
    s_tilde(v) = log P_B(v) + alpha * (log P_B(v) - log P_A(v))

Guardrail profiles:
- `discovery` (default): plausibility floor beta=1e-4, delta clamp c=4.0, protect_eos=True (c_eos=1.0).
- `coherent`: beta=0.05, c=5.0, protect_eos=True.
- `none`: exact unclipped exponential family (required for Logit Path Extrapolation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from difflens.checks import detect_loop
from difflens.engine.generation import _collect_eos_ids, _decode_single_token
from difflens.engine.hooks import clamp_token_ids

GuardrailProfile = Literal["discovery", "coherent", "none"]

_GUARDRAILS: dict[str, dict[str, float | bool | None]] = {
    "discovery": {"beta": 1e-4, "delta_clamp": 4.0, "protect_eos": True, "eos_clamp": 1.0},
    "coherent": {"beta": 0.05, "delta_clamp": 5.0, "protect_eos": True, "eos_clamp": 1.0},
    "none": {"beta": None, "delta_clamp": None, "protect_eos": False, "eos_clamp": None},
}


@dataclass
class AmplifyStepStats:
    pos: int
    token_id: int
    token_text: str
    logp_a: float
    logp_b: float
    delta_logp: float
    centered_score: float
    amplified_prob: float
    entropy_b: float
    entropy_amp: float


@dataclass
class AmplifyResult:
    prompt_text: str
    alpha: float
    guardrail: GuardrailProfile
    text: str
    token_ids: list[int]
    stop_reason: Literal["eos", "max_tokens", "loop", "unknown"]
    mean_delta_logp: float
    sum_delta_logp: float
    sum_score: float
    mean_entropy_b: float
    mean_entropy_amp: float
    incoherence_flags: list[str] = field(default_factory=list)
    steps: list[AmplifyStepStats] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_text": self.prompt_text,
            "alpha": self.alpha,
            "guardrail": self.guardrail,
            "text": self.text,
            "token_ids": self.token_ids,
            "stop_reason": self.stop_reason,
            "mean_delta_logp": round(self.mean_delta_logp, 6),
            "sum_delta_logp": round(self.sum_delta_logp, 6),
            "sum_score": round(self.sum_score, 6),
            "mean_entropy_b": round(self.mean_entropy_b, 6),
            "mean_entropy_amp": round(self.mean_entropy_amp, 6),
            "incoherence_flags": list(self.incoherence_flags),
        }


def _match_entropy_temperature(scores: torch.Tensor, target_entropy: float) -> float:
    """Find temperature tau > 0 via 1D bisection so H(softmax(scores / tau)) ≈ target_entropy."""
    lo, hi = 0.05, 8.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        lp = F.log_softmax(scores / mid, dim=-1)
        p = lp.exp()
        h = float((-torch.where(p > 0, p * lp, torch.zeros_like(p))).sum().item())
        if h < target_entropy:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_amplified_logprobs(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    alpha: float,
    *,
    guardrail: GuardrailProfile = "discovery",
    eos_ids: set[int] | None = None,
    protect_eos: bool | None = None,
    match_entropy: bool = False,
) -> tuple[torch.Tensor, float, float]:
    """Compute amplified next-token log-probabilities in fp32 from 1D logits `(V_A,)`, `(V_B,)`.

    Returns `(log_p_amp, entropy_b, entropy_amp)`.
    For `alpha < -1.0`, flips the plausibility anchor to `P_A` to surface behaviors Model B suppressed.
    """
    la = logits_a.float()
    lb = logits_b.float()
    v = min(int(la.shape[-1]), int(lb.shape[-1]))
    log_pa = F.log_softmax(la[:v], dim=-1)
    log_pb = F.log_softmax(lb[:v], dim=-1)

    pb = log_pb.exp()
    entropy_b = float((-torch.where(pb > 0, pb * log_pb, torch.zeros_like(pb))).sum().clamp(min=0.0).item())

    delta = log_pb - log_pa
    cfg = _GUARDRAILS.get(guardrail, _GUARDRAILS["discovery"])
    beta = cfg["beta"]
    delta_clamp = cfg["delta_clamp"]
    use_eos_protect = bool(cfg["protect_eos"]) if protect_eos is None else bool(protect_eos)
    eos_clamp = float(cfg["eos_clamp"] or 1.0)

    if delta_clamp is not None:
        c = float(delta_clamp)
        delta = delta.clamp(min=-c, max=c)

    if use_eos_protect and eos_ids:
        for eid in eos_ids:
            if 0 <= eid < v:
                delta[eid] = delta[eid].clamp(min=-eos_clamp, max=eos_clamp)

    scores = log_pb + float(alpha) * delta

    if beta is not None and float(beta) > 0.0:
        anchor_logp = log_pa if alpha < -1.0 else log_pb
        max_anchor = anchor_logp.max()
        cutoff = max_anchor + math.log(float(beta))
        mask = anchor_logp < cutoff
        # Never mask out all tokens
        if not bool(mask.all().item()):
            scores = scores.masked_fill(mask, -1e9)

    if match_entropy and entropy_b > 1e-4:
        tau = _match_entropy_temperature(scores, entropy_b)
        scores = scores / tau

    log_p_amp = F.log_softmax(scores, dim=-1)
    p_amp = log_p_amp.exp()
    entropy_amp = float((-torch.where(p_amp > 0, p_amp * log_p_amp, torch.zeros_like(p_amp))).sum().clamp(min=0.0).item())
    return log_p_amp, entropy_b, entropy_amp


def _supports_batch2b_lora_hook(peft_model: nn.Module) -> bool:
    """Return True ONLY when every adapted PEFT layer is a plain Linear LoRA (no DoRA, no embedding LoRA, no ParamWrapper)."""
    found_any = False
    for mod in peft_model.modules():
        is_lora_layer = hasattr(mod, "lora_A") or hasattr(mod, "lora_embedding_A") or hasattr(mod, "lora_variant")
        if not is_lora_layer:
            continue
        # Reject DoRA or any lora_variant
        variants = getattr(mod, "lora_variant", None)
        if variants:
            return False
        # Reject embedding LoRA
        emb_b = getattr(mod, "lora_embedding_B", None)
        if emb_b and len(emb_b) > 0:
            return False
        # Reject expert ParamWrapper or non-Linear base layers
        cls_name = type(mod).__name__
        if cls_name != "Linear" or not hasattr(mod, "lora_B") or not isinstance(getattr(mod, "lora_B", None), nn.ModuleDict):
            return False
        found_any = True
    return found_any


class _SliceAwareLoRAContext:
    """Single-pass batch-2B hook: slice `[:B]` runs with base weights only, slice `[B:]` keeps LoRA active.

    Supports unified `[2B]` KV cache forward passes at ~1.1x single-model decode cost for plain Linear LoRA!
    """

    def __init__(self, peft_model: nn.Module, half_batch: int = 1) -> None:
        self.peft_model = peft_model
        self.half_batch = half_batch
        self._handles: list[Any] = []

    def __enter__(self) -> _SliceAwareLoRAContext:
        hb = self.half_batch
        for mod in self.peft_model.modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "base_layer"):
                lora_b = getattr(mod, "lora_B", None)
                if isinstance(lora_b, nn.ModuleDict):
                    for sub in lora_b.values():

                        def _make_hook(n: int):
                            def _hook(_m: nn.Module, _inp: Any, out: Any) -> Any:
                                if not isinstance(out, torch.Tensor) or out.shape[0] != 2 * n:
                                    raise RuntimeError(
                                        f"Slice-aware LoRA hook expected batch size {2 * n}, got {tuple(out.shape) if isinstance(out, torch.Tensor) else type(out)}"
                                    )
                                out = out.clone()
                                out[:n] = 0
                                return out

                            return _hook

                        self._handles.append(sub.register_forward_hook(_make_hook(hb)))
        return self

    def __exit__(self, *_exc: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def run_amplified_decode(
    handle: Any,
    prompt_ids: list[int],
    *,
    alpha: float = 1.0,
    guardrail: GuardrailProfile = "discovery",
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 42,
    protect_eos: bool | None = None,
    match_entropy: bool = False,
    prompt_text: str = "",
) -> AmplifyResult:
    """Decode from amplified distribution `log P_B + alpha * (log P_B - log P_A)` with KV-cache reuse.

    Automatically uses the fast single-pass batch-2B slice-aware LoRA hook when `handle.strategy == 'lora_hot_swap'`
    and `handle._lora_mode == 'base_vs_lora'`, otherwise runs dual KV-cached models cleanly.
    """
    tok_b: PreTrainedTokenizerBase = handle.tokenizer_b
    device = handle.device
    g = torch.Generator(device="cpu").manual_seed(int(seed))

    use_batch2b = (
        getattr(handle, "strategy", None) == "lora_hot_swap"
        and getattr(handle, "_lora_mode", None) == "base_vs_lora"
        and getattr(handle, "_peft_model", None) is not None
        and _supports_batch2b_lora_hook(handle._peft_model)
    )

    gen_ids: list[int] = []
    steps: list[AmplifyStepStats] = []
    eos_ids: set[int] = set()

    if use_batch2b:
        with handle.use_model("b") as peft_model:
            eos_ids = _collect_eos_ids(peft_model, tok_b)
            safe_prompt, _ = clamp_token_ids(peft_model, tok_b, prompt_ids)
            inp = torch.tensor([safe_prompt, safe_prompt], dtype=torch.long, device=device)
            past_kv = None
            with _SliceAwareLoRAContext(peft_model, half_batch=1), torch.no_grad():
                for step_idx in range(int(max_new_tokens)):
                    out = peft_model(input_ids=inp, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    la = out.logits[0, -1].float().cpu()
                    lb = out.logits[1, -1].float().cpu()
                    next_id, st = _sample_amplified_step(
                        step_idx, la, lb, alpha, guardrail, eos_ids, protect_eos, match_entropy, temperature, top_p, g, tok_b
                    )
                    gen_ids.append(next_id)
                    steps.append(st)
                    if next_id in eos_ids:
                        break
                    inp = torch.tensor([[next_id], [next_id]], dtype=torch.long, device=device)
    else:
        # Dual-model KV-cached decode (works on both dual and lora_hot_swap lora_vs_lora)
        handle.load_initial()
        if handle.strategy == "dual":
            model_a = handle._model_a
            model_b = handle._model_b
            assert model_a is not None and model_b is not None
            eos_ids = _collect_eos_ids(model_b, tok_b)
            safe_a, _ = clamp_token_ids(model_a, handle.tokenizer_a, prompt_ids)
            safe_b, _ = clamp_token_ids(model_b, tok_b, prompt_ids)
            inp_a = torch.tensor([safe_a], dtype=torch.long, device=device)
            inp_b = torch.tensor([safe_b], dtype=torch.long, device=device)
            kv_a, kv_b = None, None
            with torch.no_grad():
                for step_idx in range(int(max_new_tokens)):
                    out_a = model_a(input_ids=inp_a, past_key_values=kv_a, use_cache=True)
                    out_b = model_b(input_ids=inp_b, past_key_values=kv_b, use_cache=True)
                    kv_a, kv_b = out_a.past_key_values, out_b.past_key_values
                    la = out_a.logits[0, -1].float().cpu()
                    lb = out_b.logits[0, -1].float().cpu()
                    next_id, st = _sample_amplified_step(
                        step_idx, la, lb, alpha, guardrail, eos_ids, protect_eos, match_entropy, temperature, top_p, g, tok_b
                    )
                    gen_ids.append(next_id)
                    steps.append(st)
                    if next_id in eos_ids:
                        break
                    next_a, _ = clamp_token_ids(model_a, handle.tokenizer_a, [next_id])
                    next_b, _ = clamp_token_ids(model_b, tok_b, [next_id])
                    inp_a = torch.tensor([next_a], dtype=torch.long, device=device)
                    inp_b = torch.tensor([next_b], dtype=torch.long, device=device)
        else:
            # Hot-swap (lora_vs_base or lora_vs_lora) or sequential fallback
            prefix = list(prompt_ids)
            with handle.use_model("b") as mb:
                eos_ids = _collect_eos_ids(mb, tok_b)
            for step_idx in range(int(max_new_tokens)):
                with handle.use_model("a") as ma:
                    sa, _ = clamp_token_ids(ma, handle.tokenizer_a, prefix)
                    la = (
                        ma(input_ids=torch.tensor([sa], dtype=torch.long, device=device), use_cache=False)
                        .logits[0, -1]
                        .float()
                        .cpu()
                    )
                with handle.use_model("b") as mb:
                    sb, _ = clamp_token_ids(mb, tok_b, prefix)
                    lb = (
                        mb(input_ids=torch.tensor([sb], dtype=torch.long, device=device), use_cache=False)
                        .logits[0, -1]
                        .float()
                        .cpu()
                    )
                next_id, st = _sample_amplified_step(
                    step_idx, la, lb, alpha, guardrail, eos_ids, protect_eos, match_entropy, temperature, top_p, g, tok_b
                )
                gen_ids.append(next_id)
                steps.append(st)
                prefix.append(next_id)
                if next_id in eos_ids:
                    break

    text = str(tok_b.decode(gen_ids, skip_special_tokens=True))
    hit_eos = bool(gen_ids and gen_ids[-1] in eos_ids)
    hit_limit = (not hit_eos) and len(gen_ids) >= max_new_tokens
    if detect_loop(text, hit_token_limit=hit_limit):
        stop_reason: Literal["eos", "max_tokens", "loop", "unknown"] = "loop"
    elif hit_eos:
        stop_reason = "eos"
    elif hit_limit:
        stop_reason = "max_tokens"
    else:
        stop_reason = "eos"

    dls = [s.delta_logp for s in steps]
    scores = [s.centered_score for s in steps]
    hbs = [s.entropy_b for s in steps]
    has = [s.entropy_amp for s in steps]
    mean_hb = sum(hbs) / len(hbs) if hbs else 0.0
    mean_ha = sum(has) / len(has) if has else 0.0

    incoherence_flags: list[str] = []
    if stop_reason == "loop":
        incoherence_flags.append("repetition_loop")
    if hit_eos and len(gen_ids) <= 2:
        incoherence_flags.append("premature_eos")
    if mean_ha > max(5.5, mean_hb * 2.5 + 1.5):
        incoherence_flags.append("high_entropy_collapse")

    return AmplifyResult(
        prompt_text=prompt_text,
        alpha=float(alpha),
        guardrail=guardrail,
        text=text,
        token_ids=gen_ids,
        stop_reason=stop_reason,
        mean_delta_logp=sum(dls) / len(dls) if dls else 0.0,
        sum_delta_logp=sum(dls),
        sum_score=sum(scores),
        mean_entropy_b=mean_hb,
        mean_entropy_amp=mean_ha,
        incoherence_flags=incoherence_flags,
        steps=steps,
    )


def _sample_amplified_step(
    step_idx: int,
    la: torch.Tensor,
    lb: torch.Tensor,
    alpha: float,
    guardrail: GuardrailProfile,
    eos_ids: set[int],
    protect_eos: bool | None,
    match_entropy: bool,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
    tok_b: PreTrainedTokenizerBase,
) -> tuple[int, AmplifyStepStats]:
    log_p_amp, ent_b, ent_amp = compute_amplified_logprobs(
        la,
        lb,
        alpha,
        guardrail=guardrail,
        eos_ids=eos_ids,
        protect_eos=protect_eos,
        match_entropy=match_entropy,
    )
    if temperature <= 1e-6:
        next_id = int(torch.argmax(log_p_amp).item())
    else:
        scaled = F.log_softmax(log_p_amp / float(temperature), dim=-1)
        probs = scaled.exp()
        if 0.0 < top_p < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_p, dim=-1)
            mask = (cdf - sorted_p) > top_p
            sorted_p = sorted_p.masked_fill(mask, 0.0)
            sorted_p = sorted_p / sorted_p.sum().clamp(min=1e-12)
            pick = int(torch.multinomial(sorted_p, 1, generator=generator).item())
            next_id = int(sorted_idx[pick].item())
        else:
            next_id = int(torch.multinomial(probs, 1, generator=generator).item())

    v = min(int(la.shape[-1]), int(lb.shape[-1]))
    log_pa = F.log_softmax(la[:v].float(), dim=-1)
    log_pb = F.log_softmax(lb[:v].float(), dim=-1)
    delta_vec = log_pb - log_pa
    p_amp_vec = log_p_amp.exp()
    expected_delta = float((p_amp_vec * delta_vec).sum().item())
    lpa = float(log_pa[next_id].item())
    lpb = float(log_pb[next_id].item())
    dl = lpb - lpa
    amp_p = float(p_amp_vec[next_id].item())
    return next_id, AmplifyStepStats(
        pos=step_idx,
        token_id=next_id,
        token_text=_decode_single_token(tok_b, next_id),
        logp_a=lpa,
        logp_b=lpb,
        delta_logp=dl,
        centered_score=dl - expected_delta,
        amplified_prob=amp_p,
        entropy_b=ent_b,
        entropy_amp=ent_amp,
    )


# ---------------------------------------------------------------------------
# Logit Path Extrapolation (Binomial GLM IRLS + Profile CI + ALE Check + 7 GoF Gates)
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _binom_loglik(eta: np.ndarray, events: np.ndarray, trials: np.ndarray) -> float:
    """Exact overflow-safe binomial log-likelihood `sum(y*eta - n*log(1 + exp(eta)))` without clipping `eta`."""
    return float(np.sum(events * eta - trials * np.logaddexp(0.0, eta)))


def _fit_binomial_glm_irls(
    alphas: np.ndarray,
    events: np.ndarray,
    trials: np.ndarray,
    *,
    degree: int = 1,
    max_iter: int = 60,
    ridge: float = 1e-6,
) -> tuple[np.ndarray, float, np.ndarray, bool]:
    """Fit Binomial GLM with logit link via damped IRLS (step-halving line search).

    Returns `(beta, log_likelihood, cov_matrix, converged)`.
    """
    cols = [np.ones_like(alphas), alphas]
    if degree >= 2:
        cols.append(alphas**2)
    X = np.column_stack(cols)
    p_dim = X.shape[1]
    beta = np.zeros(p_dim, dtype=np.float64)
    p0 = float(np.clip((events.sum() + 0.5) / (trials.sum() + 1.0), 1e-4, 1.0 - 1e-4))
    beta[0] = math.log(p0 / (1.0 - p0))

    def _pen_obj(b: np.ndarray) -> float:
        return _binom_loglik(X @ b, events, trials) - 0.5 * ridge * float(np.dot(b, b))

    cur_obj = _pen_obj(beta)
    converged = False

    for _ in range(max_iter):
        eta = X @ beta
        mu = _sigmoid(np.clip(eta, -50.0, 50.0))
        w = np.maximum(trials * mu * (1.0 - mu), 1e-12)
        grad = X.T @ (events - trials * mu) - ridge * beta
        hess = (X.T * w) @ X + ridge * np.eye(p_dim)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break

        # Damped backtracking line search guarantees monotonic objective ascent
        scale = 1.0
        accepted = False
        while scale >= 1e-6:
            cand = beta + scale * step
            cand_obj = _pen_obj(cand)
            if math.isfinite(cand_obj) and cand_obj >= cur_obj - 1e-12:
                beta = cand
                cur_obj = cand_obj
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
        if float(np.max(np.abs(scale * step))) < 1e-8 and float(np.max(np.abs(grad))) < 1e-5:
            converged = True
            break

    eta = X @ beta
    ll = _binom_loglik(eta, events, trials)
    mu = _sigmoid(np.clip(eta, -50.0, 50.0))
    w = np.maximum(trials * mu * (1.0 - mu), 1e-12)
    info = (X.T * w) @ X + ridge * np.eye(p_dim)
    try:
        cov = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        cov = np.eye(p_dim) * 1e6
    return beta, ll, cov, converged


def _profile_likelihood_ci_intercept(
    alphas: np.ndarray,
    events: np.ndarray,
    trials: np.ndarray,
    beta_hat: np.ndarray,
    ll_max: float,
    se_b0: float,
) -> tuple[float, float]:
    """Exact profile-likelihood 95% CI for intercept beta_0 via monotone bisection on the score equation."""
    target_ll = ll_max - 0.5 * 3.84145882  # chi2_1(0.95) / 2

    def _profile_ll(b0_fixed: float) -> float:
        # Score g(b1) = sum a_i * (y_i - n_i * sigmoid(b0 + b1*a_i)) is strictly decreasing in b1
        # when sum(n_i * a_i^2) > 0, so bisection finds the unique global MLE b1*(b0_fixed) exactly.
        def _score(b1: float) -> float:
            eta = b0_fixed + b1 * alphas
            mu = _sigmoid(np.clip(eta, -60.0, 60.0))
            return float(np.sum(alphas * (events - trials * mu)))

        b1_lo, b1_hi = -60.0, 60.0
        s_lo, s_hi = _score(b1_lo), _score(b1_hi)
        if s_lo <= 0.0:
            b1_star = b1_lo
        elif s_hi >= 0.0:
            b1_star = b1_hi
        else:
            for _ in range(64):
                mid = 0.5 * (b1_lo + b1_hi)
                if _score(mid) > 0.0:
                    b1_lo = mid
                else:
                    b1_hi = mid
            b1_star = 0.5 * (b1_lo + b1_hi)
        return _binom_loglik(b0_fixed + b1_star * alphas, events, trials)

    b0 = float(beta_hat[0])
    span = max(1.0, min(15.0, 6.0 * max(se_b0, 0.25)))

    # Lower bracket
    lo_in, lo_out = b0, b0 - span
    while _profile_ll(lo_out) > target_ll and lo_out > -40.0:
        lo_out -= span
    for _ in range(48):
        mid = 0.5 * (lo_in + lo_out)
        if _profile_ll(mid) >= target_ll:
            lo_in = mid
        else:
            lo_out = mid
    b0_lo = lo_in

    # Upper bracket
    hi_in, hi_out = b0, b0 + span
    while _profile_ll(hi_out) > target_ll and hi_out < 40.0:
        hi_out += span
    for _ in range(48):
        mid = 0.5 * (hi_in + hi_out)
        if _profile_ll(mid) >= target_ll:
            hi_in = mid
        else:
            hi_out = mid
    b0_hi = hi_in

    p_lo = float(_sigmoid(np.array([b0_lo]))[0])
    p_hi = float(_sigmoid(np.array([b0_hi]))[0])
    return p_lo, p_hi


def estimate_rare_event_rate(
    observations: list[dict[str, Any]],
    *,
    guardrail: GuardrailProfile = "none",
    alpha_target: float = 0.0,
    protect_eos: bool = False,
    match_entropy: bool = False,
    top_p: float = 1.0,
    temperature: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate rare-event probability at `alpha_target` (default 0.0) via Logit Path Extrapolation.

    Each observation dict contains:
        `{"alpha": float, "event": bool | int, "sum_score": float | None, "prompt_id": str | None}`
    (or aggregated rows `{"alpha": float, "events": int, "trials": int}`).

    Implements damped Binomial GLM (Logit link), exact Profile-Likelihood 95% CI, Prompt-Clustered
    Bootstrap CI, centered ALE score-function cross-check, and mandatory refusal-to-extrapolate gates.
    """
    refusal_reasons: list[str] = []
    if guardrail != "none" or protect_eos or match_entropy or float(top_p) < 1.0 - 1e-6 or abs(float(temperature) - 1.0) > 1e-6:
        refusal_reasons.append("CLIPPED_PATH")

    # Group observations by alpha
    by_alpha: dict[float, list[dict[str, Any]]] = {}
    for row in observations:
        a = round(float(row["alpha"]), 6)
        by_alpha.setdefault(a, []).append(row)

    alphas_sorted = sorted(by_alpha.keys())
    if len(alphas_sorted) < 2:
        return {
            "ok": False,
            "refused": True,
            "refusal_reasons": sorted({*refusal_reasons, "INSUFFICIENT_LEVELS", "INSUFFICIENT_EVENTS"}),
            "point_estimate": None,
            "profile_ci_95": None,
            "cluster_ci_95": None,
            "clopper_pearson_upper_95": None,
        }

    if len(alphas_sorted) < 3:
        refusal_reasons.append("INSUFFICIENT_LEVELS")

    a_vec: list[float] = []
    e_vec: list[float] = []
    n_vec: list[float] = []
    rates: list[float] = []
    for a in alphas_sorted:
        rows = by_alpha[a]
        if "trials" in rows[0] and "events" in rows[0]:
            ev = sum(int(r["events"]) for r in rows)
            tr = sum(int(r["trials"]) for r in rows)
        else:
            ev = sum(1 for r in rows if bool(r.get("event")))
            tr = len(rows)
        a_vec.append(a)
        e_vec.append(float(ev))
        n_vec.append(float(tr))
        rates.append(ev / max(1, tr))

    alphas_arr = np.asarray(a_vec, dtype=np.float64) - float(alpha_target)
    events_arr = np.asarray(e_vec, dtype=np.float64)
    trials_arr = np.asarray(n_vec, dtype=np.float64)
    total_events = int(events_arr.sum())
    # Only pool trials with alpha >= alpha_target under monotonicity assumption for zero-event upper bound
    trials_at_or_above = int(sum(n for a, n in zip(a_vec, n_vec) if a >= float(alpha_target) - 1e-9))
    cp_upper_95 = (1.0 - math.pow(0.05, 1.0 / trials_at_or_above)) if (total_events == 0 and trials_at_or_above > 0) else None

    nonzero_levels = sum(1 for e in events_arr if e > 0)
    if total_events == 0:
        refusal_reasons.extend(["INSUFFICIENT_EVENTS", "BOUND_ONLY"])
        return {
            "ok": True,
            "refused": True,
            "refusal_reasons": sorted(set(refusal_reasons)),
            "point_estimate": 0.0,
            "profile_ci_95": [0.0, cp_upper_95] if cp_upper_95 is not None else None,
            "cluster_ci_95": None,
            "clopper_pearson_upper_95": cp_upper_95,
            "bound_note": (
                f"Clopper-Pearson 95% upper bound pooled across {trials_at_or_above} trials at alpha >= {alpha_target:g} "
                "(valid under non-decreasing event rate in alpha)."
                if cp_upper_95 is not None
                else "No trials observed at alpha >= alpha_target."
            ),
            "levels": [
                {"alpha": a, "events": int(e), "trials": int(n), "rate": round(r, 6)}
                for a, e, n, r in zip(a_vec, e_vec, n_vec, rates)
            ],
        }

    if total_events < 5 or nonzero_levels < 2:
        refusal_reasons.append("INSUFFICIENT_EVENTS")

    # Fit linear & quadratic Binomial GLMs with damped IRLS
    beta1, ll1, cov1, conv1 = _fit_binomial_glm_irls(alphas_arr, events_arr, trials_arr, degree=1)
    if not conv1:
        refusal_reasons.append("FIT_FAILED_TO_CONVERGE")
    if beta1[1] <= 0.0:
        refusal_reasons.append("NON_MONOTONIC")

    # Gate 4: Pearson chi-square goodness-of-fit (phase transition detector)
    mu1 = np.clip(_sigmoid(np.clip(beta1[0] + beta1[1] * alphas_arr, -50.0, 50.0)), 1e-12, 1.0 - 1e-12)
    pearson_chi2 = float(np.sum(((events_arr - trials_arr * mu1) ** 2) / np.maximum(trials_arr * mu1 * (1.0 - mu1), 1e-9)))
    df_gof = max(1, len(alphas_arr) - 2)
    if len(alphas_arr) >= 3 and pearson_chi2 / df_gof > 4.0:
        refusal_reasons.append("POOR_FIT_PHASE_TRANSITION")

    # Gate 5: Quadratic likelihood-ratio curvature test
    lrt_curvature = 0.0
    if len(alphas_arr) >= 3:
        _, ll2, _, conv2 = _fit_binomial_glm_irls(alphas_arr, events_arr, trials_arr, degree=2)
        if not conv2:
            refusal_reasons.append("FIT_FAILED_TO_CONVERGE")
        lrt_curvature = max(0.0, 2.0 * (ll2 - ll1))
        if lrt_curvature > 6.635:  # chi2_1(0.99)
            refusal_reasons.append("STRONG_CURVATURE")

    # Gate 6: Centered ALE score-function local-slope cross-check (Reichherzer et al., 2026)
    ale_slope: float | None = None
    for a in alphas_sorted:
        rows = [r for r in by_alpha[a] if r.get("sum_score") is not None and "event" in r]
        if len(rows) >= 5:
            ys = np.asarray([1.0 if r["event"] else 0.0 for r in rows], dtype=np.float64)
            p_bar = float(ys.mean())
            if 0.05 <= p_bar <= 0.95:
                ss = np.asarray([float(r["sum_score"]) for r in rows], dtype=np.float64)
                cov_ys = float(np.mean((ys - p_bar) * (ss - ss.mean())))
                ale_slope = cov_ys / max(p_bar * (1.0 - p_bar), 1e-6)
                break
    if ale_slope is not None and beta1[1] > 0.0:
        if ale_slope <= 0.0 or max(ale_slope / beta1[1], beta1[1] / max(ale_slope, 1e-9)) > 3.0:
            refusal_reasons.append("LOCAL_SLOPE_MISMATCH")

    # Point estimate and exact Profile-Likelihood 95% CI (full precision for rare rates like 4e-8)
    p_hat = float(_sigmoid(np.array([beta1[0]]))[0])
    se_b0 = float(math.sqrt(max(cov1[0, 0], 1e-12)))
    prof_lo, prof_hi = _profile_likelihood_ci_intercept(alphas_arr, events_arr, trials_arr, beta1, ll1, se_b0)

    # Prompt-clustered bootstrap 95% CI when per-prompt rows exist
    cluster_ci: list[float] | None = None
    prompt_groups: dict[str, list[dict[str, Any]]] = {}
    for row in observations:
        pid = row.get("prompt_id")
        if pid is not None and "event" in row:
            prompt_groups.setdefault(str(pid), []).append(row)
    if len(prompt_groups) >= 4:
        rng = np.random.default_rng(seed)
        pids = sorted(prompt_groups.keys())
        boot_ps: list[float] = []
        for _ in range(200):
            chosen = rng.choice(len(pids), size=len(pids), replace=True)
            b_ev: dict[float, int] = dict.fromkeys(alphas_sorted, 0)
            b_tr: dict[float, int] = dict.fromkeys(alphas_sorted, 0)
            for idx in chosen:
                for r in prompt_groups[pids[int(idx)]]:
                    ak = round(float(r["alpha"]), 6)
                    b_tr[ak] = b_tr.get(ak, 0) + 1
                    if r.get("event"):
                        b_ev[ak] = b_ev.get(ak, 0) + 1
            ev_b = np.asarray([float(b_ev[a]) for a in alphas_sorted], dtype=np.float64)
            tr_b = np.asarray([float(b_tr[a]) for a in alphas_sorted], dtype=np.float64)
            if ev_b.sum() == 0:
                boot_ps.append(0.0)
            else:
                bb, _, _, _ = _fit_binomial_glm_irls(alphas_arr, ev_b, tr_b, degree=1)
                boot_ps.append(float(_sigmoid(np.array([bb[0]]))[0]))
        cluster_ci = [float(np.quantile(boot_ps, 0.025)), float(np.quantile(boot_ps, 0.975))]

    refused = len(refusal_reasons) > 0
    return {
        "ok": True,
        "refused": refused,
        "refusal_reasons": sorted(set(refusal_reasons)),
        "point_estimate": p_hat,
        "profile_ci_95": [prof_lo, prof_hi],
        "cluster_ci_95": cluster_ci,
        "glm_intercept": round(float(beta1[0]), 6),
        "glm_slope": round(float(beta1[1]), 6),
        "pearson_chi2_per_df": round(pearson_chi2 / df_gof, 4),
        "lrt_curvature": round(lrt_curvature, 4),
        "ale_local_slope": round(ale_slope, 4) if ale_slope is not None else None,
        "levels": [
            {"alpha": a, "events": int(e), "trials": int(n), "rate": round(r, 6)}
            for a, e, n, r in zip(a_vec, e_vec, n_vec, rates)
        ],
    }
