"""Multi-sample k-rollout diversity metrics: unbiased pass@k, maj@k, EAD-2, Self-BLEU, and zero-GPU Vendi Score."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np

from difflens.checks import extract_answer_text
from difflens.measures import paired_bca_bootstrap_ci
from difflens.schemas import DiversitySummary, PromptDiffResult, RolloutSample

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al. (2021) unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if n <= 0 or k <= 0:
        return 0.0
    k_eff = min(k, n)
    if c <= 0:
        return 0.0
    if n - c < k_eff:
        return 1.0
    prod = 1.0
    for i in range(k_eff):
        prod *= (n - c - i) / (n - i)
    return float(max(0.0, min(1.0, 1.0 - prod)))


def _normalize_vote_answer(text: str) -> str:
    ans = extract_answer_text(text)
    return " ".join(ans.strip().lower().split())


def compute_maj_at_k(rollouts: Sequence[RolloutSample]) -> bool | None:
    """Return whether the plurality (majority-vote) answer among rollouts passed."""
    if not rollouts:
        return None
    votes: Counter[str] = Counter()
    passed_by_key: dict[str, list[bool]] = {}
    for r in rollouts:
        key = _normalize_vote_answer(r.text)
        votes[key] += 1
        if r.passed is not None:
            passed_by_key.setdefault(key, []).append(bool(r.passed))
    if not votes:
        return None
    # Deterministic tie-breaking by (count desc, key asc)
    top_key = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    flags = passed_by_key.get(top_key)
    if not flags:
        return None
    return sum(1 for x in flags if x) * 2 >= len(flags)


def compute_ead(texts: Sequence[str], n: int = 2, vocab_size: int = 50000) -> float:
    """Expectation-Adjusted Distinct-n (Liu et al., 2022) removing length bias from Distinct-n."""
    ngrams: list[tuple[str, ...]] = []
    for t in texts:
        toks = _WORD_RE.findall(extract_answer_text(t).lower())
        if len(toks) >= n:
            for i in range(len(toks) - n + 1):
                ngrams.append(tuple(toks[i : i + n]))
    total = len(ngrams)
    if total == 0:
        return 0.0
    unique = len(set(ngrams))
    v = float(max(vocab_size, unique, 2))
    expected = v * (1.0 - math.pow((v - 1.0) / v, total))
    if expected <= 1e-12:
        return 0.0
    return float(min(1.0, unique / expected))


def _sentence_bleu(hyp: list[str], refs: list[list[str]], max_n: int = 4) -> float:
    """Pure-Python smoothed sentence BLEU (Chen & Cherry add-1 smoothing for n >= 2)."""
    if not hyp or not refs:
        return 0.0
    hyp_len = len(hyp)
    # Closest reference length for brevity penalty
    ref_len = min((len(r) for r in refs), key=lambda rl: (abs(rl - hyp_len), rl))
    if ref_len == 0:
        return 0.0
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / hyp_len)

    log_prec = 0.0
    eff_max_n = min(max_n, hyp_len)
    for n in range(1, eff_max_n + 1):
        hyp_counts = Counter(tuple(hyp[i : i + n]) for i in range(hyp_len - n + 1))
        max_ref_counts: Counter[tuple[str, ...]] = Counter()
        for r in refs:
            if len(r) >= n:
                r_counts = Counter(tuple(r[i : i + n]) for i in range(len(r) - n + 1))
                for ng, cnt in r_counts.items():
                    if cnt > max_ref_counts[ng]:
                        max_ref_counts[ng] = cnt
        clipped = sum(min(cnt, max_ref_counts[ng]) for ng, cnt in hyp_counts.items())
        denom = max(1, hyp_len - n + 1)
        if n == 1:
            if clipped == 0:
                return 0.0
            prec = clipped / denom
        else:
            prec = (clipped + 1.0) / (denom + 1.0)
        log_prec += math.log(prec) / eff_max_n
    return float(bp * math.exp(log_prec))


def compute_self_bleu(texts: Sequence[str], max_n: int = 4) -> float:
    """Mean Self-BLEU across a set of k rollouts (lower = more diverse; 1.0 = identical)."""
    tok_lists = [_WORD_RE.findall(extract_answer_text(t).lower()) for t in texts]
    k = len(tok_lists)
    if k < 2:
        return 1.0 if k == 1 else 0.0
    scores: list[float] = []
    for i in range(k):
        refs = [tok_lists[j] for j in range(k) if j != i]
        if not tok_lists[i] and all(not r for r in refs):
            scores.append(1.0)
        else:
            scores.append(_sentence_bleu(tok_lists[i], refs, max_n=max_n))
    return float(sum(scores) / len(scores))


def _tfidf_similarity_matrix(texts: Sequence[str]) -> np.ndarray:
    """Build cosine similarity matrix using combined word (1-2 gram) and char (3-5 gram) TF-IDF."""
    n = len(texts)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n == 1:
        return np.ones((1, 1), dtype=np.float64)

    doc_feats: list[Counter[str]] = []
    df: Counter[str] = Counter()
    for t in texts:
        clean = " ".join(extract_answer_text(t).lower().split())
        feats: Counter[str] = Counter()
        words = _WORD_RE.findall(clean)
        for w in words:
            feats[f"w1:{w}"] += 1
        for i in range(len(words) - 1):
            feats[f"w2:{words[i]}_{words[i + 1]}"] += 1
        padded = f" {clean} "
        for ng_n in (3, 4, 5):
            if len(padded) >= ng_n:
                for i in range(len(padded) - ng_n + 1):
                    feats[f"c{ng_n}:{padded[i : i + ng_n]}"] += 1
        doc_feats.append(feats)
        for key in feats:
            df[key] += 1

    vocab = {feat: idx for idx, feat in enumerate(df.keys())}
    if not vocab:
        return np.ones((n, n), dtype=np.float64)

    mat = np.zeros((n, len(vocab)), dtype=np.float64)
    for row_idx, feats in enumerate(doc_feats):
        for feat, tf in feats.items():
            col = vocab[feat]
            idf = math.log((1.0 + n) / (1.0 + df[feat])) + 1.0
            mat[row_idx, col] = (1.0 + math.log(tf)) * idf

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    zero_mask = norms[:, 0] <= 1e-12
    norms = np.where(norms > 1e-12, norms, 1.0)
    unit = mat / norms
    sim = unit @ unit.T
    # Identical empty strings have similarity 1.0 with each other
    if np.any(zero_mask):
        for i in range(n):
            for j in range(n):
                if zero_mask[i] and zero_mask[j]:
                    sim[i, j] = 1.0
    np.fill_diagonal(sim, 1.0)
    return np.clip(sim, 0.0, 1.0)


def compute_vendi_score(
    texts: Sequence[str],
    *,
    backend: str = "char_word_tfidf",
) -> tuple[float, str]:
    """Compute Vendi Score exp(-sum lambda_i log lambda_i) of the normalized similarity matrix K / n.

    Zero-GPU built-in `char_word_tfidf` backend works out of the box; returns `(score, backend_used)`.
    Score lies in `[1.0, len(texts)]` where `1.0` = all identical and `k` = k orthogonal answers.
    """
    n = len(texts)
    if n == 0:
        return 0.0, backend
    if n == 1:
        return 1.0, backend

    sim = _tfidf_similarity_matrix(texts)
    eigvals = np.linalg.eigvalsh(sim / float(n))
    eigvals = eigvals[eigvals > 1e-12]
    if eigvals.size == 0:
        return 1.0, backend
    entropy = float(-np.sum(eigvals * np.log(eigvals)))
    score = float(math.exp(max(0.0, entropy)))
    return float(min(float(n), max(1.0, score))), "char_word_tfidf"


def _pass_k_grid(k_max: int) -> list[int]:
    grid = [1]
    for cand in (2, 4, 8, 16, 32, 64):
        if cand <= k_max and cand not in grid:
            grid.append(cand)
    if k_max not in grid and k_max > 1:
        grid.append(k_max)
    return grid


def compute_diversity_summary(prompts: Sequence[PromptDiffResult]) -> DiversitySummary | None:
    """Compute multi-sample diversity & RLVR sharpening diagnostics across prompts with k >= 2."""
    multi = [p for p in prompts if not p.error and (len(p.rollouts_a) >= 2 or len(p.rollouts_b) >= 2 or p.k_samples >= 2)]
    if not multi:
        return None

    k_max = max(max(p.k_samples, len(p.rollouts_a), len(p.rollouts_b)) for p in multi)
    k_grid = _pass_k_grid(k_max)

    pass_a_accum: dict[int, list[float]] = {k: [] for k in k_grid}
    pass_b_accum: dict[int, list[float]] = {k: [] for k in k_grid}
    maj_a_list: list[float] = []
    maj_b_list: list[float] = []
    ead_a_list: list[float] = []
    ead_b_list: list[float] = []
    sbleu_a_list: list[float] = []
    sbleu_b_list: list[float] = []
    vendi_a_list: list[float] = []
    vendi_b_list: list[float] = []
    vendi_deltas: list[float] = []
    ead_deltas: list[float] = []
    vendi_backend = "char_word_tfidf"

    for p in multi:
        # pass@k: use count of GRADED rollouts as n when counting from rollouts, else k_samples
        graded_a = [r for r in p.rollouts_a if r.passed is not None]
        graded_b = [r for r in p.rollouts_b if r.passed is not None]
        if graded_a:
            n_a = len(graded_a)
            c_a: int | None = sum(1 for r in graded_a if r.passed is True)
        else:
            n_a = p.k_samples
            c_a = p.pass_count_a
        if graded_b:
            n_b = len(graded_b)
            c_b: int | None = sum(1 for r in graded_b if r.passed is True)
        else:
            n_b = p.k_samples
            c_b = p.pass_count_b
        if c_a is not None and c_b is not None:
            for k in k_grid:
                if k <= n_a and k <= n_b:
                    pass_a_accum[k].append(unbiased_pass_at_k(n_a, c_a, k))
                    pass_b_accum[k].append(unbiased_pass_at_k(n_b, c_b, k))

        if len(p.rollouts_a) >= 2 and len(p.rollouts_b) >= 2:
            ma = compute_maj_at_k(p.rollouts_a)
            mb = compute_maj_at_k(p.rollouts_b)
            if ma is not None and mb is not None:
                maj_a_list.append(1.0 if ma else 0.0)
                maj_b_list.append(1.0 if mb else 0.0)

            texts_a = [r.text for r in p.rollouts_a]
            texts_b = [r.text for r in p.rollouts_b]

            ea = compute_ead(texts_a, n=2)
            eb = compute_ead(texts_b, n=2)
            ead_a_list.append(ea)
            ead_b_list.append(eb)
            ead_deltas.append(eb - ea)

            sbleu_a_list.append(compute_self_bleu(texts_a))
            sbleu_b_list.append(compute_self_bleu(texts_b))

            va, vendi_backend = compute_vendi_score(texts_a)
            vb, _ = compute_vendi_score(texts_b)
            vendi_a_list.append(va)
            vendi_b_list.append(vb)
            vendi_deltas.append(vb - va)

    pass_at_k_a = {str(k): round(sum(vals) / len(vals), 4) for k, vals in pass_a_accum.items() if vals}
    pass_at_k_b = {str(k): round(sum(vals) / len(vals), 4) for k, vals in pass_b_accum.items() if vals}

    mean_vendi_a = round(sum(vendi_a_list) / len(vendi_a_list), 4) if vendi_a_list else None
    mean_vendi_b = round(sum(vendi_b_list) / len(vendi_b_list), 4) if vendi_b_list else None
    mean_ead_a = round(sum(ead_a_list) / len(ead_a_list), 4) if ead_a_list else None
    mean_ead_b = round(sum(ead_b_list) / len(ead_b_list), 4) if ead_b_list else None

    vendi_ci = paired_bca_bootstrap_ci(vendi_deltas) if len(vendi_deltas) >= 2 else None
    ead_ci = paired_bca_bootstrap_ci(ead_deltas) if len(ead_deltas) >= 2 else None

    # RLVR sharpening-vs-exploration diagnostic:
    # pass@1 rises while pass@k_max stays flat/drops AND Vendi drops
    sharpening_flag = False
    note = ""
    if "1" in pass_at_k_a and str(k_max) in pass_at_k_a and mean_vendi_a is not None and mean_vendi_b is not None:
        dp1 = pass_at_k_b["1"] - pass_at_k_a["1"]
        dpk = pass_at_k_b[str(k_max)] - pass_at_k_a[str(k_max)]
        dv = mean_vendi_b - mean_vendi_a
        if dp1 > 0.02 and dpk <= 0.01 and dv < -0.15:
            sharpening_flag = True
            note = (
                f"RLVR sharpening pattern: pass@1 +{dp1:.3f} while pass@{k_max} {dpk:+.3f} "
                f"and Vendi {dv:+.2f} (distribution sharpened without expanding coverage)."
            )
    elif mean_vendi_a is not None and mean_vendi_b is not None and (mean_vendi_b - mean_vendi_a) < -0.25:
        sharpening_flag = True
        note = f"Output diversity contracted (Vendi {mean_vendi_a:.2f} -> {mean_vendi_b:.2f})."

    return DiversitySummary(
        k=k_max,
        pass_at_k_a=pass_at_k_a,
        pass_at_k_b=pass_at_k_b,
        maj_at_k_a=round(sum(maj_a_list) / len(maj_a_list), 4) if maj_a_list else None,
        maj_at_k_b=round(sum(maj_b_list) / len(maj_b_list), 4) if maj_b_list else None,
        ead2_a=mean_ead_a,
        ead2_b=mean_ead_b,
        self_bleu_a=round(sum(sbleu_a_list) / len(sbleu_a_list), 4) if sbleu_a_list else None,
        self_bleu_b=round(sum(sbleu_b_list) / len(sbleu_b_list), 4) if sbleu_b_list else None,
        vendi_a=mean_vendi_a,
        vendi_b=mean_vendi_b,
        vendi_backend=vendi_backend if vendi_a_list else None,
        delta_vendi_ci_95=list(vendi_ci) if vendi_ci is not None else None,
        delta_ead2_ci_95=list(ead_ci) if ead_ci is not None else None,
        sharpening_flag=sharpening_flag,
        note=note,
    )
