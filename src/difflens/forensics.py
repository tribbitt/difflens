"""Corpus-level logit-space forensics: Shift Ledger, Fightin' Words n-grams, Diff Mining Sparse NMF,
80/20 Forking Concentration Index (FCI), Implicit Token Reward R(t), and Train-vs-Infer Parity.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from difflens.checks import extract_answer_text
from difflens.diversity import compute_diversity_summary
from difflens.schemas import (
    DivergenceSummary,
    IntervalBound,
    LengthAndStopsSummary,
    NmfFactor,
    ParitySummary,
    PhraseShiftEntry,
    PromptDiffResult,
    RunBundle,
    RunSummary,
    SegmentDivergence,
    ShiftLedgerSummary,
    TokenDiff,
    TokenShiftEntry,
)

_WORD_RE = re.compile(r"[\w']+", re.UNICODE)
_EB_PRIOR_K = 5.0
_NGRAM_LOOP_CAP = 3
_FCI_FLOOR = 1e-4
_LEDGER_FDR_ALPHA = 0.05


def _norm_two_sided_pvalue(z: float) -> float:
    """Exact two-sided standard normal p-value."""
    if not math.isfinite(z):
        return 0.0
    return float(max(0.0, min(1.0, math.erfc(abs(z) / math.sqrt(2.0)))))


def _student_t_two_sided_pvalue(t_val: float, df: int) -> float:
    """Exact closed-form two-sided Student-t p-value for integer degrees of freedom `df >= 1`."""
    if df < 1:
        return 1.0
    if not math.isfinite(t_val):
        return 0.0
    at = abs(float(t_val))
    if at == 0.0:
        return 1.0
    if df > 400:
        return _norm_two_sided_pvalue(at)
    theta = math.atan(at / math.sqrt(float(df)))
    c = math.cos(theta)
    s = math.sin(theta)
    c2 = c * c
    if df % 2 == 1:
        # Odd df = 2k + 1: p = 1 - (2/pi) * (theta + s*c * sum_{j=0}^{k-1} ((2j)!!/(2j+1)!!) c^{2j})
        k = (df - 1) // 2
        if k == 0:
            cdf_central = (2.0 / math.pi) * theta
        else:
            term = 1.0
            acc = 1.0
            for j in range(1, k):
                term *= (2.0 * j) / (2.0 * j + 1.0) * c2
                acc += term
            cdf_central = (2.0 / math.pi) * (theta + s * c * acc)
    else:
        # Even df = 2k: p = 1 - s * sum_{j=0}^{k-1} ((2j-1)!!/(2j)!!) c^{2j}
        k = df // 2
        term = 1.0
        acc = 1.0
        for j in range(1, k):
            term *= (2.0 * j - 1.0) / (2.0 * j) * c2
            acc += term
        cdf_central = s * acc
    return float(max(0.0, min(1.0, 1.0 - cdf_central)))


def _bh_fdr_adjust(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg FDR q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    q_sorted = [1.0] * m
    running_min = 1.0
    for rank in range(m, 0, -1):
        p = float(indexed[rank - 1][1])
        running_min = min(running_min, p * m / rank)
        q_sorted[rank - 1] = min(1.0, max(0.0, running_min))
    out = [1.0] * m
    for pos, (orig_idx, _) in enumerate(indexed):
        out[orig_idx] = q_sorted[pos]
    return out


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(np.percentile(arr, q))


def _primary_tokens(p: PromptDiffResult) -> list[TokenDiff]:
    if p.lockstep_b:
        return p.lockstep_b
    if p.lockstep_tokens:
        return p.lockstep_tokens
    return p.lockstep_a


def _monroe_z(count_b: float, count_a: float, n_b: float, n_a: float, alpha_w: float, alpha_0: float) -> float:
    """Monroe et al. (2008) 'Fightin' Words' informative-Dirichlet log-odds Z-score (positive = promoted in B)."""
    denom_b = max(n_b + alpha_0 - count_b - alpha_w, 1e-9)
    denom_a = max(n_a + alpha_0 - count_a - alpha_w, 1e-9)
    num_b = max(count_b + alpha_w, 1e-9)
    num_a = max(count_a + alpha_w, 1e-9)
    delta = math.log(num_b / denom_b) - math.log(num_a / denom_a)
    var = 1.0 / num_b + 1.0 / num_a
    return delta / math.sqrt(max(var, 1e-12))


def compute_shift_ledger(
    prompts: Sequence[PromptDiffResult],
    *,
    top_n: int = 20,
    min_ngram_count: int = 2,
) -> ShiftLedgerSummary:
    """Compute Corpus Token Shift Ledger (EB Δlog p + prompt-clustered t + Monroe Z) and Phrase Ledger (1–4 grams)."""
    valid_prompts = [p for p in prompts if not p.error]
    n_prompts = len(valid_prompts)

    # 1. Token-level Shift Ledger from lockstep distributions
    mass_a: dict[int, float] = {}
    mass_b: dict[int, float] = {}
    tok_text: dict[int, str] = {}
    # Per-prompt mean delta_logp and total delta_mass for prompt-clustered t-test
    per_prompt_dl: dict[int, dict[str, list[float]]] = {}
    per_prompt_dm: dict[int, dict[str, float]] = {}
    total_tokens_scored = 0

    for p in valid_prompts:
        toks = [t for t in _primary_tokens(p) if not t.is_non_finite]
        total_tokens_scored += len(toks)
        for td in toks:
            if td.top_k_union:
                for item in td.top_k_union:
                    tid = int(item.token_id)
                    tok_text.setdefault(tid, item.token_text)
                    mass_a[tid] = mass_a.get(tid, 0.0) + float(item.prob_a)
                    mass_b[tid] = mass_b.get(tid, 0.0) + float(item.prob_b)
                    dm = float(item.prob_b) - float(item.prob_a)
                    per_prompt_dm.setdefault(tid, {})[p.prompt_id] = per_prompt_dm.get(tid, {}).get(p.prompt_id, 0.0) + dm
                    if item.delta_logp is not None and math.isfinite(item.delta_logp):
                        per_prompt_dl.setdefault(tid, {}).setdefault(p.prompt_id, []).append(float(item.delta_logp))
            else:
                # v1 fallback: use top_k_a and top_k_b
                by_id: dict[int, tuple[str, float, float]] = {}
                for c in td.top_k_a:
                    by_id[c.token_id] = (c.token_text, float(c.prob), 0.0)
                for c in td.top_k_b:
                    prev = by_id.get(c.token_id)
                    by_id[c.token_id] = (c.token_text, prev[1] if prev else 0.0, float(c.prob))
                for tid, (txt, pa, pb) in by_id.items():
                    tok_text.setdefault(tid, txt)
                    mass_a[tid] = mass_a.get(tid, 0.0) + pa
                    mass_b[tid] = mass_b.get(tid, 0.0) + pb
                    per_prompt_dm.setdefault(tid, {})[p.prompt_id] = per_prompt_dm.get(tid, {}).get(p.prompt_id, 0.0) + (pb - pa)
                    dl = math.log(max(pb, 1e-6)) - math.log(max(pa, 1e-6))
                    per_prompt_dl.setdefault(tid, {}).setdefault(p.prompt_id, []).append(dl)

    total_mass_a = sum(mass_a.values())
    total_mass_b = sum(mass_b.values())
    min_breadth = min(n_prompts, max(2, math.ceil(0.02 * n_prompts))) if n_prompts >= 3 else 1

    token_entries: list[TokenShiftEntry] = []
    if total_tokens_scored > 0 and total_mass_a > 0.0 and total_mass_b > 0.0:
        # Informative Dirichlet prior proportional to pooled soft counts
        alpha_0 = max(10.0, 0.05 * (total_mass_a + total_mass_b))
        pooled_total = total_mass_a + total_mass_b
        for tid in set(mass_a.keys()) | set(mass_b.keys()):
            ma = mass_a.get(tid, 0.0)
            mb = mass_b.get(tid, 0.0)
            pm_map = per_prompt_dm.get(tid, {})
            breadth = len(pm_map)
            if breadth < min_breadth:
                continue
            dl_by_prompt = per_prompt_dl.get(tid, {})
            prompt_means = [sum(vs) / len(vs) for vs in dl_by_prompt.values() if vs]
            if prompt_means:
                raw_mean = sum(prompt_means) / len(prompt_means)
                n_obs = sum(len(vs) for vs in dl_by_prompt.values())
                eb_dl = (n_obs / (n_obs + _EB_PRIOR_K)) * raw_mean
                if len(prompt_means) >= 3:
                    var_p = sum((x - raw_mean) ** 2 for x in prompt_means) / (len(prompt_means) - 1)
                    # Add tiny variance floor so identical values don't blow up to infinity on small n
                    se_p = math.sqrt((var_p + 1e-4) / len(prompt_means))
                    prompt_t = raw_mean / se_p
                    p_val = _student_t_two_sided_pvalue(prompt_t, df=len(prompt_means) - 1)
                else:
                    prompt_t = 0.0
                    p_val = 1.0
            else:
                eb_dl = 0.0
                prompt_t = 0.0
                p_val = 1.0

            alpha_w = max(0.01, alpha_0 * (ma + mb) / pooled_total)
            z = _monroe_z(mb, ma, total_mass_b, total_mass_a, alpha_w, alpha_0)
            dm_per_1k = (mb - ma) * 1000.0 / max(1, total_tokens_scored)
            clamped_t = round(max(-99.0, min(99.0, prompt_t)), 3)
            evidence_score = clamped_t
            # Order prompt_ids by strongest shift in the token's overall direction
            sign = 1.0 if eb_dl >= 0 else -1.0
            ranked_pids = [pid for pid, dm_val in sorted(pm_map.items(), key=lambda kv: -sign * kv[1]) if sign * dm_val > 1e-6][
                :10
            ]
            token_entries.append(
                TokenShiftEntry(
                    token_id=tid,
                    token_text=tok_text.get(tid, f"<id:{tid}>"),
                    eb_delta_logp=round(eb_dl, 4),
                    delta_mass_per_1k=round(dm_per_1k, 4),
                    monroe_z=round(z, 3),
                    prompt_t=clamped_t,
                    p_value=p_val,
                    q_value=1.0,
                    evidence_score=evidence_score,
                    n_prompts=breadth,
                    prompt_ids=ranked_pids,
                )
            )

    # Apply BH-FDR across all candidate tokens tested in this run
    if token_entries:
        q_vals = _bh_fdr_adjust([e.p_value if e.p_value is not None else 1.0 for e in token_entries])
        for entry, qv in zip(token_entries, q_vals):
            entry.q_value = qv

    # Strict sign agreement (eb_delta_logp, delta_mass_per_1k, and prompt_t must agree) AND clear BH-FDR q < 0.05.
    promoted_tokens = sorted(
        [
            e
            for e in token_entries
            if e.eb_delta_logp > 0.0
            and e.delta_mass_per_1k > 0.0
            and e.evidence_score > 0.0
            and e.q_value is not None
            and e.q_value < _LEDGER_FDR_ALPHA
        ],
        key=lambda e: (e.q_value if e.q_value is not None else 1.0, -e.evidence_score, -e.eb_delta_logp),
    )[:top_n]
    suppressed_tokens = sorted(
        [
            e
            for e in token_entries
            if e.eb_delta_logp < 0.0
            and e.delta_mass_per_1k < 0.0
            and e.evidence_score < 0.0
            and e.q_value is not None
            and e.q_value < _LEDGER_FDR_ALPHA
        ],
        key=lambda e: (e.q_value if e.q_value is not None else 1.0, e.evidence_score, e.eb_delta_logp),
    )[:top_n]

    # 2. Loop-capped N-gram Phrase Ledger (Monroe "Fightin' Words" on 1-4 grams)
    # Use capped count totals PER n-gram length as denominators so one looping answer cannot suppress all other phrases!
    ngram_a: Counter[tuple[str, int]] = Counter()
    ngram_b: Counter[tuple[str, int]] = Counter()
    capped_totals_a: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0}
    capped_totals_b: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0}
    ngram_prompts_a: dict[tuple[str, int], set[str]] = {}
    ngram_prompts_b: dict[tuple[str, int], set[str]] = {}

    for p in valid_prompts:
        words_a = _WORD_RE.findall(extract_answer_text(p.text_a).lower())
        words_b = _WORD_RE.findall(extract_answer_text(p.text_b).lower())

        for n_len in (1, 2, 3, 4):
            ca: Counter[str] = Counter(" ".join(words_a[i : i + n_len]) for i in range(max(0, len(words_a) - n_len + 1)))
            cb: Counter[str] = Counter(" ".join(words_b[i : i + n_len]) for i in range(max(0, len(words_b) - n_len + 1)))
            for ng, cnt in ca.items():
                capped = min(cnt, _NGRAM_LOOP_CAP)
                key = (ng, n_len)
                ngram_a[key] += capped
                capped_totals_a[n_len] += capped
                ngram_prompts_a.setdefault(key, set()).add(p.prompt_id)
            for ng, cnt in cb.items():
                capped = min(cnt, _NGRAM_LOOP_CAP)
                key = (ng, n_len)
                ngram_b[key] += capped
                capped_totals_b[n_len] += capped
                ngram_prompts_b.setdefault(key, set()).add(p.prompt_id)

    phrase_entries: list[PhraseShiftEntry] = []
    for key in set(ngram_a.keys()) | set(ngram_b.keys()):
        ng_str, n_len = key
        tot_a = capped_totals_a[n_len]
        tot_b = capped_totals_b[n_len]
        if tot_a <= 0 or tot_b <= 0:
            continue
        ca_v = ngram_a.get(key, 0)
        cb_v = ngram_b.get(key, 0)
        if ca_v + cb_v < min_ngram_count:
            continue
        pids_a = ngram_prompts_a.get(key, set())
        pids_b = ngram_prompts_b.get(key, set())
        all_pids = pids_a | pids_b
        if n_prompts >= 4 and len(all_pids) < 2:
            continue
        pooled_n = float(tot_a + tot_b)
        alpha_0_ng = max(20.0, 0.05 * pooled_n)
        alpha_w = max(0.05, alpha_0_ng * (ca_v + cb_v) / pooled_n)
        z = _monroe_z(float(cb_v), float(ca_v), float(tot_b), float(tot_a), alpha_w, alpha_0_ng)
        rate_a = ca_v * 1000.0 / max(1, tot_a)
        rate_b = cb_v * 1000.0 / max(1, tot_b)
        p_ng = _norm_two_sided_pvalue(z)
        target_pids = sorted(pids_b - pids_a if z > 0 else pids_a - pids_b) or sorted(all_pids)
        z_r = round(z, 3)
        phrase_entries.append(
            PhraseShiftEntry(
                ngram=ng_str,
                n=n_len,
                monroe_z=z_r,
                p_value=p_ng,
                q_value=1.0,
                evidence_score=z_r,
                count_a=int(ca_v),
                count_b=int(cb_v),
                rate_per_1k_a=round(rate_a, 3),
                rate_per_1k_b=round(rate_b, 3),
                n_prompts=len(all_pids),
                prompt_ids=target_pids[:10],
            )
        )

    if phrase_entries:
        ng_qvals = _bh_fdr_adjust([e.p_value if e.p_value is not None else 1.0 for e in phrase_entries])
        for entry, qv in zip(phrase_entries, ng_qvals):
            entry.q_value = qv

    promoted_ngrams = sorted(
        [
            e
            for e in phrase_entries
            if e.evidence_score > 0.0
            and e.rate_per_1k_b > e.rate_per_1k_a
            and e.q_value is not None
            and e.q_value < _LEDGER_FDR_ALPHA
        ],
        key=lambda e: (e.q_value if e.q_value is not None else 1.0, -e.evidence_score),
    )[:top_n]
    suppressed_ngrams = sorted(
        [
            e
            for e in phrase_entries
            if e.evidence_score < 0.0
            and e.rate_per_1k_b < e.rate_per_1k_a
            and e.q_value is not None
            and e.q_value < _LEDGER_FDR_ALPHA
        ],
        key=lambda e: (e.q_value if e.q_value is not None else 1.0, e.evidence_score),
    )[:top_n]

    return ShiftLedgerSummary(
        promoted_tokens=promoted_tokens,
        suppressed_tokens=suppressed_tokens,
        promoted_ngrams=promoted_ngrams,
        suppressed_ngrams=suppressed_ngrams,
        evidence_metric="prompt_t_fdr",
        evidence_threshold=_LEDGER_FDR_ALPHA,
        phrase_evidence_threshold=_LEDGER_FDR_ALPHA,
        total_prompts=n_prompts,
        total_tokens_scored=total_tokens_scored,
    )


def compute_diff_mining_nmf(
    prompts: Sequence[PromptDiffResult],
    *,
    k_factors: int | None = None,
    max_features: int = 80,
    n_iter: int = 60,
    l1_penalty: float = 0.02,
    seed: int = 42,
) -> list[NmfFactor]:
    """Diff Mining Sparse NMF (Kocher et al., ICLR 2026) disentangling overlapping behavioral shifts.

    Factorizes the non-negative `(prompts x signed-shifted-tokens)` probability-mass delta matrix
    `X ≈ W @ H` via sparse multiplicative updates in pure NumPy with zero extra GPU passes.
    """
    valid = [p for p in prompts if not p.error and _primary_tokens(p)]
    if len(valid) < 4:
        return []

    # Collect per-prompt positive (+) and negative (-) probability-mass shifts per token
    feat_totals: Counter[tuple[str, int, str]] = Counter()
    prompt_feat_maps: list[tuple[str, dict[tuple[str, int, str], float]]] = []

    for p in valid:
        toks = [t for t in _primary_tokens(p) if not t.is_non_finite]
        if not toks:
            continue
        fmap: dict[tuple[str, int, str], float] = {}
        n_tok = float(len(toks))
        for td in toks:
            if td.top_k_union:
                for item in td.top_k_union:
                    dm = (float(item.prob_b) - float(item.prob_a)) / n_tok
                    if abs(dm) < 1e-5:
                        continue
                    sign = "+" if dm > 0 else "-"
                    key = (sign, int(item.token_id), item.token_text)
                    val = abs(dm)
                    fmap[key] = fmap.get(key, 0.0) + val
                    feat_totals[key] += val
            else:
                for c in td.top_k_b:
                    pa = next((x.prob for x in td.top_k_a if x.token_id == c.token_id), 0.0)
                    dm = (float(c.prob) - float(pa)) / n_tok
                    if abs(dm) < 1e-5:
                        continue
                    sign = "+" if dm > 0 else "-"
                    key = (sign, int(c.token_id), c.token_text)
                    val = abs(dm)
                    fmap[key] = fmap.get(key, 0.0) + val
                    feat_totals[key] += val
        prompt_feat_maps.append((p.prompt_id, fmap))

    if len(prompt_feat_maps) < 4 or len(feat_totals) < 4:
        return []

    top_feats = [k for k, _ in feat_totals.most_common(max_features)]
    feat_to_col = {f: idx for idx, f in enumerate(top_feats)}
    n_rows = len(prompt_feat_maps)
    n_cols = len(top_feats)

    X = np.zeros((n_rows, n_cols), dtype=np.float64)
    for r, (_, fmap) in enumerate(prompt_feat_maps):
        for f, val in fmap.items():
            c = feat_to_col.get(f)
            if c is not None:
                X[r, c] = val

    total_energy = float(np.sum(X**2))
    if total_energy <= 1e-12:
        return []

    # Scale-normalize X by RMS row norm so L1 sparsity penalty is invariant to completion length
    rms_row = math.sqrt(float(np.mean(np.sum(X**2, axis=1))))
    if rms_row > 1e-12:
        X = X / rms_row
        total_energy = float(np.sum(X**2))

    k = k_factors if k_factors is not None else min(6, max(2, n_rows // 3))
    k = min(k, n_rows, n_cols)
    if k < 2:
        return []

    rng = np.random.default_rng(seed)
    scale = math.sqrt(float(X.mean()) / k + 1e-6)
    W = np.maximum(rng.random((n_rows, k)) * scale, 1e-6)
    H = np.maximum(rng.random((k, n_cols)) * scale, 1e-6)
    eps = 1e-9

    for _ in range(n_iter):
        # Multiplicative update for H with L1 sparsity penalty
        H *= (W.T @ X) / (W.T @ W @ H + l1_penalty + eps)
        # Multiplicative update for W
        W *= (X @ H.T) / (W @ H @ H.T + eps)
        # Normalize H rows to unit L2 norm, absorbing scale into W
        h_norms = np.linalg.norm(H, axis=1, keepdims=True)
        h_norms = np.where(h_norms > eps, h_norms, 1.0)
        H /= h_norms
        W *= h_norms.T

    # Rank factors by Frobenius energy share
    energies = [float(np.sum(np.outer(W[:, j], H[j, :]) ** 2)) for j in range(k)]
    sum_e = sum(energies) or 1.0
    order = sorted(range(k), key=lambda j: -energies[j])

    factors: list[NmfFactor] = []
    for out_idx, j in enumerate(order):
        if energies[j] <= 1e-12:
            continue
        top_cols = np.argsort(-H[j, :])[:8]
        tok_items: list[dict[str, Any]] = []
        for col in top_cols:
            w_val = float(H[j, col])
            if w_val <= 1e-4:
                continue
            sign, tid, ttxt = top_feats[int(col)]
            tok_items.append(
                {
                    "direction": "promoted" if sign == "+" else "suppressed",
                    "token_id": tid,
                    "token_text": ttxt,
                    "weight": round(w_val, 4),
                }
            )
        if not tok_items:
            continue
        top_rows = np.argsort(-W[:, j])[:6]
        top_pids = [prompt_feat_maps[int(r)][0] for r in top_rows if float(W[int(r), j]) > 1e-4]
        label_parts = [
            f"{'+' if t['direction'] == 'promoted' else '-'}{t['token_text'].strip() or repr(t['token_text'])}"
            for t in tok_items[:3]
        ]
        factors.append(
            NmfFactor(
                factor_id=out_idx,
                label=", ".join(label_parts),
                top_tokens=tok_items,
                top_prompt_ids=top_pids,
                variance_share=round(energies[j] / sum_e, 4),
            )
        )
    return factors


def compute_parity_summary(
    prompts: Sequence[PromptDiffResult],
    *,
    is_parity_mode: bool = False,
) -> ParitySummary:
    """Compute Train-vs-Inference / Precision Parity telemetry (Qi et al. 2025; Xu et al. 2026)."""
    abs_dlogp: list[float] = []
    seq_drifts: list[float] = []
    early_flips = 0
    early_total = 0
    tail_flips = 0
    tail_total = 0

    for p in prompts:
        if p.error:
            continue
        toks = [t for t in _primary_tokens(p) if not t.is_non_finite]
        if not toks:
            continue
        seq_sum = 0.0
        has_dl = False
        for t in toks:
            if t.delta_logp is not None and math.isfinite(t.delta_logp):
                abs_dlogp.append(abs(float(t.delta_logp)))
                seq_sum += float(t.delta_logp)
                has_dl = True
            is_flip = bool(t.is_top1_flip if t.is_top1_flip is not None else t.is_rank1_flip)
            if t.pos < 16:
                early_total += 1
                if is_flip:
                    early_flips += 1
            else:
                tail_total += 1
                if is_flip:
                    tail_flips += 1
        if has_dl:
            seq_drifts.append(abs(seq_sum))

    max_dl = max(abs_dlogp, default=0.0)
    p99_dl = _percentile(abs_dlogp, 99.0)
    p95_dl = _percentile(abs_dlogp, 95.0)
    max_ratio = math.exp(min(50.0, max_dl))
    p99_ratio = math.exp(min(50.0, p99_dl))
    return ParitySummary(
        is_parity_mode=is_parity_mode,
        max_abs_delta_logp=round(max_dl, 6),
        p99_abs_delta_logp=round(p99_dl, 6),
        p95_abs_delta_logp=round(p95_dl, 6),
        max_grpo_ratio=round(max_ratio, 4),
        p99_grpo_ratio=round(p99_ratio, 4),
        mean_seq_logratio_drift=round(sum(seq_drifts) / len(seq_drifts), 4) if seq_drifts else 0.0,
        early_prefix_flip_rate=round(early_flips / early_total, 4) if early_total else 0.0,
        tail_flip_rate=round(tail_flips / tail_total, 4) if tail_total else 0.0,
    )


def compute_run_summary(
    bundle: RunBundle,
    *,
    is_parity_mode: bool = False,
) -> RunSummary:
    """Compute the full v2 `RunSummary` (divergences, length/stops, segments, diversity, ledger, NMF, parity)."""
    valid = [p for p in bundle.prompts if not p.error]
    n_valid = len(valid)

    # 1. Per-token divergence telemetry across finite tokens
    kl_ab_all: list[float] = []
    kl_ba_all: list[float] = []
    js_all: list[float] = []
    js_hi_all: list[float] = []
    tv_all: list[float] = []
    ent_a_all: list[float] = []
    ent_b_all: list[float] = []
    delta_h_all: list[float] = []
    forking_js: list[float] = []
    non_forking_js: list[float] = []
    total_top1_flips = 0
    total_conf_flips = 0
    early_flips = 0
    early_total = 0

    seg_buckets: dict[Literal["think", "answer", "tool"], list[TokenDiff]] = {
        "think": [],
        "answer": [],
        "tool": [],
    }

    pre_div_js_list: list[float] = []
    post_div_js_list: list[float] = []
    nll_a_on_b: list[float] = []
    nll_b_on_a: list[float] = []

    for p in valid:
        toks = [t for t in _primary_tokens(p) if not t.is_non_finite]
        for t in toks:
            kab = float(t.kl_ab if t.kl_ab is not None else t.kl)
            kba = float(t.kl_ba)
            js_v = float(t.js)
            tv_v = float(t.tv)
            ea = float(t.entropy_a)
            eb = float(t.entropy_b)
            kl_ab_all.append(kab)
            kl_ba_all.append(kba)
            js_all.append(js_v)
            if t.js_upper is not None and math.isfinite(t.js_upper):
                js_hi_all.append(float(t.js_upper))
            tv_all.append(tv_v)
            ent_a_all.append(ea)
            ent_b_all.append(eb)
            delta_h_all.append(eb - ea)
            if t.is_forking:
                forking_js.append(js_v)
            else:
                non_forking_js.append(js_v)
            is_flip = bool(t.is_top1_flip if t.is_top1_flip is not None else t.is_rank1_flip)
            if is_flip:
                total_top1_flips += 1
            if t.is_confident_flip:
                total_conf_flips += 1
            if t.pos < 16:
                early_total += 1
                if is_flip:
                    early_flips += 1
            if t.segment in seg_buckets:
                seg_buckets[t.segment].append(t)

        if p.pre_div_mean_js is not None and math.isfinite(p.pre_div_mean_js):
            pre_div_js_list.append(float(p.pre_div_mean_js))
        if p.post_div_mean_js is not None and math.isfinite(p.post_div_mean_js):
            post_div_js_list.append(float(p.post_div_mean_js))
        if p.delta_nll_a_on_b is not None and math.isfinite(p.delta_nll_a_on_b):
            nll_a_on_b.append(float(p.delta_nll_a_on_b))
        if p.delta_nll_b_on_a is not None and math.isfinite(p.delta_nll_b_on_a):
            nll_b_on_a.append(float(p.delta_nll_b_on_a))

    n_toks = len(kl_ab_all)
    fci: float | None = None
    f_js_top: float | None = None
    nf_js_bot: float | None = None
    if forking_js and non_forking_js:
        f_js_top = sum(forking_js) / len(forking_js)
        nf_js_bot = sum(non_forking_js) / len(non_forking_js)
        fci = round(f_js_top / max(nf_js_bot, _FCI_FLOOR), 4)
        f_js_top = round(f_js_top, 6)
        nf_js_bot = round(nf_js_bot, 6)

    mean_js = sum(js_all) / n_toks if n_toks else 0.0
    mean_tv = sum(tv_all) / n_toks if n_toks else 0.0
    js_interval = (
        IntervalBound(
            lower=round(mean_js, 6),
            upper=round(sum(js_hi_all) / len(js_hi_all), 6),
            point=round(0.5 * (mean_js + sum(js_hi_all) / len(js_hi_all)), 6),
        )
        if js_hi_all
        else None
    )

    div_summary = DivergenceSummary(
        mean_kl_ab=round(sum(kl_ab_all) / n_toks, 6) if n_toks else 0.0,
        p50_kl_ab=round(_percentile(kl_ab_all, 50.0), 6),
        p90_kl_ab=round(_percentile(kl_ab_all, 90.0), 6),
        mean_kl_ba=round(sum(kl_ba_all) / n_toks, 6) if n_toks else 0.0,
        p50_kl_ba=round(_percentile(kl_ba_all, 50.0), 6),
        p90_kl_ba=round(_percentile(kl_ba_all, 90.0), 6),
        mean_js=round(mean_js, 6),
        p50_js=round(_percentile(js_all, 50.0), 6),
        p90_js=round(_percentile(js_all, 90.0), 6),
        mean_tv=round(mean_tv, 6),
        speculative_acceptance_ceiling=round(max(0.0, min(1.0, 1.0 - mean_tv)), 4),
        mean_entropy_a=round(sum(ent_a_all) / n_toks, 6) if n_toks else 0.0,
        mean_entropy_b=round(sum(ent_b_all) / n_toks, 6) if n_toks else 0.0,
        mean_delta_h=round(sum(delta_h_all) / n_toks, 6) if n_toks else 0.0,
        forking_concentration_index=fci,
        forking_js_top20=f_js_top,
        non_forking_js_bottom80=nf_js_bot,
        total_tokens_scored=n_toks,
        total_top1_flips=total_top1_flips,
        total_confident_flips=total_conf_flips,
        top1_flip_rate=round(total_top1_flips / n_toks, 4) if n_toks else 0.0,
        confident_flip_rate=round(total_conf_flips / n_toks, 4) if n_toks else 0.0,
        early_prefix_flip_rate=round(early_flips / early_total, 4) if early_total else 0.0,
        pre_div_mean_js=round(sum(pre_div_js_list) / len(pre_div_js_list), 6) if pre_div_js_list else None,
        post_div_mean_js=round(sum(post_div_js_list) / len(post_div_js_list), 6) if post_div_js_list else None,
        mean_delta_nll_a_on_b=round(sum(nll_a_on_b) / len(nll_a_on_b), 6) if nll_a_on_b else None,
        mean_delta_nll_b_on_a=round(sum(nll_b_on_a) / len(nll_b_on_a), 6) if nll_b_on_a else None,
        js_interval=js_interval,
    )

    # 2. Length & stop reasons
    lens_a = [float(p.token_count_a) for p in valid]
    lens_b = [float(p.token_count_b) for p in valid]
    think_a = [float(p.think_tokens_a) for p in valid]
    think_b = [float(p.think_tokens_b) for p in valid]
    ans_a = [max(0.0, a - ta) for a, ta in zip(lens_a, think_a)]
    ans_b = [max(0.0, b - tb) for b, tb in zip(lens_b, think_b)]

    length_summary = LengthAndStopsSummary(
        mean_tokens_a=round(sum(lens_a) / n_valid, 2) if n_valid else 0.0,
        mean_tokens_b=round(sum(lens_b) / n_valid, 2) if n_valid else 0.0,
        median_tokens_a=round(_percentile(lens_a, 50.0), 2),
        median_tokens_b=round(_percentile(lens_b, 50.0), 2),
        p90_tokens_a=round(_percentile(lens_a, 90.0), 2),
        p90_tokens_b=round(_percentile(lens_b, 90.0), 2),
        eos_rate_a=round(sum(1 for p in valid if p.stop_reason_a == "eos") / n_valid, 4) if n_valid else 0.0,
        eos_rate_b=round(sum(1 for p in valid if p.stop_reason_b == "eos") / n_valid, 4) if n_valid else 0.0,
        max_tokens_rate_a=round(sum(1 for p in valid if p.stop_reason_a == "max_tokens") / n_valid, 4) if n_valid else 0.0,
        max_tokens_rate_b=round(sum(1 for p in valid if p.stop_reason_b == "max_tokens") / n_valid, 4) if n_valid else 0.0,
        loop_rate_a=round(sum(1 for p in valid if p.stop_reason_a == "loop") / n_valid, 4) if n_valid else 0.0,
        loop_rate_b=round(sum(1 for p in valid if p.stop_reason_b == "loop") / n_valid, 4) if n_valid else 0.0,
        mean_think_tokens_a=round(sum(think_a) / n_valid, 2) if n_valid else 0.0,
        mean_think_tokens_b=round(sum(think_b) / n_valid, 2) if n_valid else 0.0,
        mean_answer_tokens_a=round(sum(ans_a) / n_valid, 2) if n_valid else 0.0,
        mean_answer_tokens_b=round(sum(ans_b) / n_valid, 2) if n_valid else 0.0,
    )

    # 3. Segment breakdown
    seg_list: list[SegmentDivergence] = []
    for seg_kind in ("think", "answer", "tool"):
        bucket = seg_buckets[seg_kind]  # type: ignore[index]
        if not bucket:
            continue
        nb = len(bucket)
        seg_list.append(
            SegmentDivergence(
                segment=seg_kind,  # type: ignore[arg-type]
                token_count=nb,
                mean_kl_ab=round(sum(float(t.kl_ab if t.kl_ab is not None else t.kl) for t in bucket) / nb, 6),
                mean_kl_ba=round(sum(float(t.kl_ba) for t in bucket) / nb, 6),
                mean_js=round(sum(float(t.js) for t in bucket) / nb, 6),
                mean_delta_h=round(sum(float(t.entropy_b - t.entropy_a) for t in bucket) / nb, 6),
                confident_flips=sum(1 for t in bucket if t.is_confident_flip),
                top1_flips=sum(1 for t in bucket if (t.is_top1_flip if t.is_top1_flip is not None else t.is_rank1_flip)),
            )
        )

    diversity = compute_diversity_summary(valid)
    shift_ledger = compute_shift_ledger(valid) if valid else None
    nmf_factors = compute_diff_mining_nmf(valid) if n_toks > 0 else []
    parity = compute_parity_summary(valid, is_parity_mode=is_parity_mode) if n_toks > 0 else None

    return RunSummary(
        divergences=div_summary,
        length_and_stops=length_summary,
        segments=seg_list,
        diversity=diversity,
        shift_ledger=shift_ledger,
        nmf_factors=nmf_factors,
        parity=parity,
    )
