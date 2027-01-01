"""Remote HTTP serving backend for SGLang, vLLM, and OpenAI-compatible endpoints (14B -> 671B+ Dense & MoE).

Capabilities:
- SGLang `/generate`: raw `input_ids`, `max_new_tokens: 0`, `return_logprob: true`, `logprob_start_len`,
  `top_logprobs_num: K`, AND `token_ids_logprob_rows` over plain HTTP (exact cross-model Top-K union!).
- vLLM `/v1/completions`: raw `prompt: list[int]`, `max_tokens: 0`, `prompt_logprobs: K`,
  `return_tokens_as_token_ids: true`, Multi-LoRA model routing.
- Generic OpenAI-compatible `/v1/completions`: plain Top-K logprobs -> exact Schur/KKT bounds via `compute_topk_bounds`.
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from difflens.checks import (
    build_prompt_index_row,
    compute_check_delta,
    compute_triage_score,
    detect_loop,
    evaluate_checks,
    segment_completion,
    summarize_coverage_and_verdict,
)
from difflens.engine.lockstep import compute_topk_bounds
from difflens.forensics import compute_run_summary
from difflens.schemas import (
    EstimationMeta,
    ModelRef,
    PromptDiffResult,
    PromptItem,
    RolloutSample,
    RunBundle,
    RunProgress,
    SamplingConfig,
    ThresholdConfig,
    TokenCandidate,
    TokenDiff,
    TopKUnionItem,
    utcnow_iso,
)
from difflens.specs import compute_run_fingerprint, fingerprint_model_ref

BackendFlavor = Literal["sglang", "vllm", "openai"]


@dataclass
class EndpointGenResult:
    text: str
    token_ids: list[int]
    stop_reason: Literal["eos", "max_tokens", "loop", "unknown"]


@dataclass
class EndpointStepLogprobs:
    token_id: int
    token_text: str
    logprob: float
    top_logprobs: dict[int, float]
    token_texts: dict[int, str]
    kth_prob_cap: float | None = None


def _url_origin(url: str) -> tuple[str, str, int]:
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    return scheme, host, port


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects that change scheme, hostname, or port so Bearer tokens cannot leak."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        orig_url = req.full_url
        resolved = urllib.parse.urljoin(orig_url, newurl)
        if _url_origin(orig_url) != _url_origin(resolved):
            raise urllib.error.HTTPError(
                orig_url,
                code,
                f"Refused cross-origin HTTP redirect to '{resolved}'",
                headers,
                fp,
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved)


_HTTP_OPENER = urllib.request.build_opener(_SameOriginRedirectHandler())


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with _HTTP_OPENER.open(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        detail = err_body or str(exc.reason)
        raise RuntimeError(f"Endpoint HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Endpoint connection failed for {url}: {exc.reason}") from exc


def _normalize_finish_reason(
    raw: Any, text: str, n_tokens: int, max_tokens: int
) -> Literal["eos", "max_tokens", "loop", "unknown"]:
    s = str(raw or "").strip().lower()
    hit_limit = s in {"length", "max_tokens", "max_length"} or (n_tokens >= max_tokens and s not in {"stop", "eos"})
    if detect_loop(text, hit_token_limit=hit_limit):
        return "loop"
    if s in {"stop", "eos", "end_turn", "stop_sequence"}:
        return "eos"
    if hit_limit:
        return "max_tokens"
    return "eos" if n_tokens < max_tokens else "unknown"


def _parse_token_id_str(key: str) -> int | None:
    """Parse strictly `token_id:<int>` (vLLM `return_tokens_as_token_ids=True`); never treat plain text as a token ID."""
    s = key.strip()
    if s.startswith("token_id:"):
        try:
            return int(s.split(":", 1)[1])
        except ValueError:
            return None
    return None


def _normalize_endpoint_base_url(raw_url: str) -> str:
    parsed = urllib.parse.urlsplit(raw_url)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            "Endpoint URL must not contain embedded credentials (user:pass@host). "
            "Pass API keys via DIFFLENS_API_KEY / DIFFLENS_API_KEY_A / DIFFLENS_API_KEY_B."
        )
    url = raw_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    return url.rstrip("/")


class EndpointClient:
    """Thin HTTP client normalizing SGLang `/generate`, vLLM `/v1/completions`, and OpenAI-compat APIs."""

    def __init__(
        self,
        ref: ModelRef,
        *,
        api_key: str | None = None,
        timeout_sec: float = 120.0,
        vocab_size: int = 128000,
    ) -> None:
        self.ref = ref
        self.base_url = _normalize_endpoint_base_url(ref.endpoint_url or ref.path)
        self.model_name = ref.path
        self.flavor: BackendFlavor = ref.backend_kind if ref.backend_kind in {"sglang", "vllm", "openai"} else "openai"  # type: ignore[assignment]
        self.timeout_sec = timeout_sec
        self.vocab_size = vocab_size
        self.headers: dict[str, str] = {}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

    def _resolve_model_name(self) -> str:
        """Resolve explicit model name, failing cleanly if a URL was passed without `#model_name` for vLLM/OpenAI."""
        if self.model_name and not self.model_name.startswith(("http://", "https://")):
            return self.model_name
        # Query /v1/models once if no `#model_name` fragment was given
        req = urllib.request.Request(f"{self.base_url}/v1/models", headers=self.headers, method="GET")
        try:
            with _HTTP_OPENER.open(req, timeout=min(self.timeout_sec, 15.0)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = data.get("data") or []
                if models and isinstance(models[0], dict) and models[0].get("id"):
                    self.model_name = str(models[0]["id"])
                    return self.model_name
        except Exception:
            pass
        raise ValueError(
            f"Endpoint '{self.ref.raw}' did not specify a model name (append '#<model_name>' to the URL, "
            "or ensure GET /v1/models returns a model ID)."
        )

    @property
    def supports_cross_lookup(self) -> bool:
        """SGLang `/generate` supports exact per-position `token_ids_logprob_rows` over plain HTTP."""
        return self.flavor == "sglang"

    def generate(
        self,
        prompt_text: str | None,
        prompt_ids: list[int] | None,
        sampling: SamplingConfig,
        *,
        sample_idx: int = 0,
    ) -> EndpointGenResult:
        if self.flavor == "sglang":
            sp: dict[str, Any] = {
                "max_new_tokens": int(sampling.max_new_tokens),
                "temperature": float(sampling.temperature) if sampling.mode == "sampled" else 0.0,
            }
            if sampling.mode == "sampled":
                sp["top_p"] = float(sampling.top_p)
                if sampling.top_k is not None:
                    sp["top_k"] = int(sampling.top_k)
                if sampling.min_p is not None:
                    sp["min_p"] = float(sampling.min_p)
                sp["sampling_seed"] = int(sampling.seed) + int(sample_idx)
            payload: dict[str, Any] = {"sampling_params": sp, "return_logprob": True}
            if prompt_ids is not None:
                payload["input_ids"] = prompt_ids
            else:
                payload["text"] = prompt_text or ""
            if self.ref.is_lora and self.model_name and not self.model_name.startswith("http"):
                payload["lora_path"] = self.model_name
            data = _http_post_json(f"{self.base_url}/generate", payload, headers=self.headers, timeout_sec=self.timeout_sec)
            text = str(data.get("text") or "")
            meta = data.get("meta_info") or {}
            out_lp = meta.get("output_token_logprobs") or []
            tok_ids = [int(row[1]) for row in out_lp if isinstance(row, (list, tuple)) and len(row) >= 2]
            finish = (
                (meta.get("finish_reason") or {}).get("type")
                if isinstance(meta.get("finish_reason"), dict)
                else meta.get("finish_reason")
            )
            stop_reason = _normalize_finish_reason(finish, text, len(tok_ids), sampling.max_new_tokens)
            return EndpointGenResult(text=text, token_ids=tok_ids, stop_reason=stop_reason)

        # vLLM / OpenAI `/v1/completions`
        model_id = self._resolve_model_name()
        payload = {
            "model": model_id,
            "prompt": prompt_ids if (prompt_ids is not None and self.flavor == "vllm") else (prompt_text or ""),
            "max_tokens": int(sampling.max_new_tokens),
            "temperature": float(sampling.temperature) if sampling.mode == "sampled" else 0.0,
            "logprobs": 1,
        }
        if sampling.mode == "sampled":
            payload["top_p"] = float(sampling.top_p)
            payload["seed"] = int(sampling.seed) + int(sample_idx)
            if self.flavor == "vllm":
                if sampling.top_k is not None:
                    payload["top_k"] = int(sampling.top_k)
                if sampling.min_p is not None:
                    payload["min_p"] = float(sampling.min_p)
        if self.flavor == "vllm":
            payload["return_tokens_as_token_ids"] = True
        data = _http_post_json(f"{self.base_url}/v1/completions", payload, headers=self.headers, timeout_sec=self.timeout_sec)
        choice = (data.get("choices") or [{}])[0]
        text = str(choice.get("text") or "")
        lp_block = choice.get("logprobs") or {}
        raw_toks = lp_block.get("tokens") or []
        tok_ids: list[int] = []
        for tk in raw_toks:
            parsed = _parse_token_id_str(str(tk))
            if parsed is None:
                tok_ids = []
                break
            tok_ids.append(parsed)
        finish = choice.get("finish_reason")
        stop_reason = _normalize_finish_reason(finish, text, len(tok_ids) or len(raw_toks), sampling.max_new_tokens)
        return EndpointGenResult(text=text, token_ids=tok_ids, stop_reason=stop_reason)

    def score_completion_logprobs(
        self,
        prompt_ids: list[int],
        completion_ids: list[int],
        *,
        top_k: int = 20,
        extra_token_ids_per_pos: list[list[int]] | None = None,
        token_decoder: dict[int, str] | None = None,
    ) -> list[EndpointStepLogprobs]:
        """Teacher-forced prefill logprobs (`max_tokens=0`) over `prompt_ids + completion_ids`."""
        if not completion_ids:
            return []
        full_ids = prompt_ids + completion_ids
        start_pos = max(0, len(prompt_ids))

        if self.flavor == "sglang":
            logprob_start = max(0, start_pos - 1)
            payload: dict[str, Any] = {
                "input_ids": full_ids,
                "sampling_params": {"max_new_tokens": 0, "temperature": 0.0},
                "return_logprob": True,
                "logprob_start_len": logprob_start,
                "top_logprobs_num": int(top_k),
            }
            if extra_token_ids_per_pos is not None:
                # SGLang requires exactly `len(input_ids) - logprob_start_len - 1 == len(completion_ids)` rows
                payload["token_ids_logprob_rows"] = [list(r) for r in extra_token_ids_per_pos]
            if self.ref.is_lora and self.model_name and not self.model_name.startswith("http"):
                payload["lora_path"] = self.model_name
            data = _http_post_json(f"{self.base_url}/generate", payload, headers=self.headers, timeout_sec=self.timeout_sec)
            meta = data.get("meta_info") or {}
            in_lps = meta.get("input_token_logprobs")
            in_tops = meta.get("input_top_logprobs") or []
            extra_lps = meta.get("input_token_ids_logprobs") or []

            if not isinstance(in_lps, list) or len(in_lps) < len(completion_ids):
                raise RuntimeError(
                    f"SGLang server returned {len(in_lps) if isinstance(in_lps, list) else 0} input_token_logprobs "
                    f"for {len(completion_ids)} completion token(s); cannot compute valid divergences."
                )

            offset = len(in_lps) - len(completion_ids)
            steps: list[EndpointStepLogprobs] = []
            for pos, tid in enumerate(completion_ids):
                idx = offset + pos
                row_lp = in_lps[idx]
                if not isinstance(row_lp, (list, tuple)) or len(row_lp) < 2 or row_lp[0] is None:
                    raise RuntimeError(f"SGLang returned missing logprob at completion position {pos}.")
                if int(row_lp[1]) != tid:
                    raise RuntimeError(f"SGLang token alignment mismatch at pos {pos}: expected token_id={tid}, got {row_lp[1]}.")
                lp_val = float(row_lp[0])
                tok_txt = (
                    str(row_lp[2])
                    if len(row_lp) >= 3 and row_lp[2] is not None
                    else (token_decoder or {}).get(tid, f"<id:{tid}>")
                )
                pure_topk_probs: list[float] = []
                top_dict: dict[int, float] = {}
                txt_dict: dict[int, str] = {}
                if idx < len(in_tops) and isinstance(in_tops[idx], list):
                    for item in in_tops[idx]:
                        if isinstance(item, (list, tuple)) and len(item) >= 2 and item[0] is not None:
                            cid = int(item[1])
                            lv = float(item[0])
                            top_dict[cid] = lv
                            pure_topk_probs.append(min(1.0, math.exp(lv)))
                            if len(item) >= 3 and item[2] is not None:
                                txt_dict[cid] = str(item[2])
                # Exact unseen-token cap comes strictly from the server's pure top-K (BEFORE appending extra lookups!)
                kth_cap = (
                    sorted(pure_topk_probs, reverse=True)[min(len(pure_topk_probs), int(top_k)) - 1]
                    if len(pure_topk_probs) >= int(top_k)
                    else 1.0
                )
                if idx < len(extra_lps) and isinstance(extra_lps[idx], list):
                    for item in extra_lps[idx]:
                        if isinstance(item, (list, tuple)) and len(item) >= 2 and item[0] is not None:
                            cid = int(item[1])
                            top_dict[cid] = float(item[0])
                            if len(item) >= 3 and item[2] is not None:
                                txt_dict[cid] = str(item[2])
                top_dict.setdefault(tid, lp_val)
                txt_dict.setdefault(tid, tok_txt)
                steps.append(EndpointStepLogprobs(tid, tok_txt, lp_val, top_dict, txt_dict, kth_prob_cap=kth_cap))
            return steps

        # vLLM / OpenAI `/v1/completions` with `echo=True, max_tokens=0`
        model_id = self._resolve_model_name()
        payload = {
            "model": model_id,
            "prompt": full_ids,
            "max_tokens": 0,
            "echo": True,
            "logprobs": int(top_k),
        }
        if self.flavor == "vllm":
            payload["prompt_logprobs"] = int(top_k)
            payload["return_tokens_as_token_ids"] = True
        data = _http_post_json(f"{self.base_url}/v1/completions", payload, headers=self.headers, timeout_sec=self.timeout_sec)
        choice = (data.get("choices") or [{}])[0]
        lp_block = choice.get("logprobs") or {}
        tok_lps = lp_block.get("token_logprobs")
        top_lps = lp_block.get("top_logprobs") or []
        raw_toks = lp_block.get("tokens") or []
        if not isinstance(tok_lps, list) or len(tok_lps) < start_pos + len(completion_ids):
            raise RuntimeError(
                f"Endpoint returned insufficient token_logprobs ({len(tok_lps) if isinstance(tok_lps, list) else 0}) "
                f"for {start_pos + len(completion_ids)} total tokens."
            )

        steps = []
        for pos, tid in enumerate(completion_ids):
            idx = start_pos + pos
            if tok_lps[idx] is None:
                raise RuntimeError(f"Endpoint returned null token_logprob at completion position {pos}.")
            lp_val = float(tok_lps[idx])
            tok_txt = (token_decoder or {}).get(tid, str(raw_toks[idx]) if idx < len(raw_toks) else f"<id:{tid}>")
            top_dict = {}
            txt_dict = {}
            pure_topk_probs = []
            if idx < len(top_lps) and isinstance(top_lps[idx], dict):
                for raw_k, raw_v in top_lps[idx].items():
                    if raw_v is None:
                        continue
                    cid = _parse_token_id_str(str(raw_k))
                    if cid is None:
                        continue
                    lv = float(raw_v)
                    top_dict[cid] = lv
                    pure_topk_probs.append(min(1.0, math.exp(lv)))
                    txt_dict[cid] = (token_decoder or {}).get(cid, str(raw_k))
            kth_cap = (
                sorted(pure_topk_probs, reverse=True)[min(len(pure_topk_probs), int(top_k)) - 1]
                if len(pure_topk_probs) >= int(top_k)
                else 1.0
            )
            top_dict.setdefault(tid, lp_val)
            txt_dict.setdefault(tid, tok_txt)
            steps.append(EndpointStepLogprobs(tid, tok_txt, lp_val, top_dict, txt_dict, kth_prob_cap=kth_cap))
        return steps


def token_diffs_from_topk_steps(
    steps_a: list[EndpointStepLogprobs],
    steps_b: list[EndpointStepLogprobs],
    thresholds: ThresholdConfig,
    *,
    vocab_size: int = 128000,
    cross_filled: bool = False,
    top_k: int | None = None,
) -> tuple[list[TokenDiff], float, float, float]:
    """Build v2 `TokenDiff` list with exact Schur/KKT bounds from paired endpoint Top-K logprob steps.

    Returns `(diffs, mean_tail_mass_a, mean_tail_mass_b, mean_js_bound_width)`.
    """
    n = min(len(steps_a), len(steps_b))
    diffs: list[TokenDiff] = []
    tail_a_list: list[float] = []
    tail_b_list: list[float] = []
    js_widths: list[float] = []

    for pos in range(n):
        sa = steps_a[pos]
        sb = steps_b[pos]
        bounds = compute_topk_bounds(
            sa.top_logprobs,
            sb.top_logprobs,
            vocab_size=vocab_size,
            cross_filled=cross_filled,
            top_k=top_k,
            cap_a=sa.kth_prob_cap,
            cap_b=sb.kth_prob_cap,
        )
        tail_a_list.append(bounds["tail_mass_a"])
        tail_b_list.append(bounds["tail_mass_b"])
        js_widths.append(max(0.0, bounds["js_upper"] - bounds["js_lower"]))

        sorted_a = sorted(sa.top_logprobs.items(), key=lambda kv: -kv[1])
        sorted_b = sorted(sb.top_logprobs.items(), key=lambda kv: -kv[1])
        top_k_a = [
            TokenCandidate(
                token_id=cid,
                token_text=sa.token_texts.get(cid, f"<id:{cid}>"),
                prob=round(min(1.0, math.exp(lp)), 6),
                logit=None,
                rank=r + 1,
            )
            for r, (cid, lp) in enumerate(sorted_a[:8])
        ]
        top_k_b = [
            TokenCandidate(
                token_id=cid,
                token_text=sb.token_texts.get(cid, f"<id:{cid}>"),
                prob=round(min(1.0, math.exp(lp)), 6),
                logit=None,
                rank=r + 1,
            )
            for r, (cid, lp) in enumerate(sorted_b[:8])
        ]
        rank_a = {c.token_id: c.rank for c in top_k_a}
        rank_b = {c.token_id: c.rank for c in top_k_b}

        union_ids: list[int] = []
        seen_u: set[int] = set()
        for c in (*top_k_b[:6], *top_k_a[:6]):
            if c.token_id not in seen_u:
                seen_u.add(c.token_id)
                union_ids.append(c.token_id)

        top_k_union: list[TopKUnionItem] = []
        for ui in union_ids:
            lpa = sa.top_logprobs.get(ui)
            lpb = sb.top_logprobs.get(ui)
            pa_u = min(1.0, math.exp(lpa)) if lpa is not None else 0.0
            pb_u = min(1.0, math.exp(lpb)) if lpb is not None else 0.0
            txt = sb.token_texts.get(ui) or sa.token_texts.get(ui) or f"<id:{ui}>"
            top_k_union.append(
                TopKUnionItem(
                    token_id=ui,
                    token_text=txt,
                    prob_a=round(pa_u, 6),
                    prob_b=round(pb_u, 6),
                    logp_a=round(lpa, 6) if lpa is not None else None,
                    logp_b=round(lpb, 6) if lpb is not None else None,
                    delta_logp=round(lpb - lpa, 6) if (lpa is not None and lpb is not None) else None,
                    rank_a=rank_a.get(ui),
                    rank_b=rank_b.get(ui),
                )
            )
        top_k_union.sort(key=lambda x: -max(x.prob_a, x.prob_b))

        t1_a = top_k_a[0] if top_k_a else TokenCandidate(token_id=sa.token_id, token_text=sa.token_text, prob=0.0, rank=1)
        t1_b = top_k_b[0] if top_k_b else TokenCandidate(token_id=sb.token_id, token_text=sb.token_text, prob=0.0, rank=1)
        margin_a = max(0.0, t1_a.prob - (top_k_a[1].prob if len(top_k_a) >= 2 else 0.0))
        margin_b = max(0.0, t1_b.prob - (top_k_b[1].prob if len(top_k_b) >= 2 else 0.0))
        pb_of_a1 = min(1.0, math.exp(sb.top_logprobs[t1_a.token_id])) if t1_a.token_id in sb.top_logprobs else 0.0
        pa_of_b1 = min(1.0, math.exp(sa.top_logprobs[t1_b.token_id])) if t1_b.token_id in sa.top_logprobs else 0.0

        is_top1_flip = t1_a.token_id != t1_b.token_id
        a_conf = (
            margin_a >= thresholds.confident_flip_margin and (t1_a.prob - pb_of_a1) >= thresholds.confident_flip_min_prob_delta
        )
        b_conf = (
            margin_b >= thresholds.confident_flip_margin and (t1_b.prob - pa_of_b1) >= thresholds.confident_flip_min_prob_delta
        )

        prob_a_tok = min(1.0, math.exp(sa.logprob)) if math.isfinite(sa.logprob) else 0.0
        prob_b_tok = min(1.0, math.exp(sb.logprob)) if math.isfinite(sb.logprob) else 0.0

        diffs.append(
            TokenDiff(
                pos=pos,
                token_id=sb.token_id,
                token_text=sb.token_text,
                segment="answer",
                kl=bounds["kl_ab_lower"],
                kl_ab=bounds["kl_ab_lower"],
                kl_ba=bounds["kl_ba_lower"],
                js=bounds["js_lower"],
                js_upper=bounds["js_upper"],
                tv=bounds["tv_lower"],
                entropy_a=bounds["entropy_a_lower"],
                entropy_a_upper=bounds["entropy_a_upper"],
                entropy_b=bounds["entropy_b_lower"],
                entropy_b_upper=bounds["entropy_b_upper"],
                logp_a=round(sa.logprob, 6),
                logp_b=round(sb.logprob, 6),
                delta_logp=round(sb.logprob - sa.logprob, 6),
                prob_a=round(prob_a_tok, 6),
                prob_b=round(prob_b_tok, 6),
                top1_id_a=t1_a.token_id,
                top1_text_a=t1_a.token_text,
                top1_prob_a=t1_a.prob,
                top1_id_b=t1_b.token_id,
                top1_text_b=t1_b.token_text,
                top1_prob_b=t1_b.prob,
                margin_a=round(margin_a, 6),
                margin_b=round(margin_b, 6),
                is_rank1_flip=is_top1_flip,
                is_top1_flip=is_top1_flip,
                is_confident_flip=is_top1_flip and (a_conf or b_conf),
                top_k_a=top_k_a,
                top_k_b=top_k_b,
                top_k_union=top_k_union,
            )
        )

    mean_ta = sum(tail_a_list) / len(tail_a_list) if tail_a_list else 0.0
    mean_tb = sum(tail_b_list) / len(tail_b_list) if tail_b_list else 0.0
    mean_w = sum(js_widths) / len(js_widths) if js_widths else 0.0
    return diffs, round(mean_ta, 6), round(mean_tb, 6), round(mean_w, 6)


class EndpointDiffEngine:
    """Differential logit-space engine for remote SGLang, vLLM, and OpenAI-compatible clusters."""

    def __init__(
        self,
        ref_a: ModelRef,
        ref_b: ModelRef,
        *,
        top_k: int = 20,
        api_key_a: str | None = None,
        api_key_b: str | None = None,
        vocab_size: int = 128000,
        tokenizer: Any | None = None,
        timeout_sec: float = 120.0,
    ) -> None:
        self.ref_a = ref_a
        self.ref_b = ref_b
        self.top_k = max(5, int(top_k))
        tok_vocab = getattr(tokenizer, "vocab_size", None) if tokenizer is not None else None
        self.vocab_size = (
            max(int(vocab_size), int(tok_vocab)) if isinstance(tok_vocab, int) and tok_vocab > 0 else int(vocab_size)
        )
        self.tokenizer = tokenizer
        self.client_a = EndpointClient(ref_a, api_key=api_key_a, timeout_sec=timeout_sec, vocab_size=vocab_size)
        self.client_b = EndpointClient(ref_b, api_key=api_key_b, timeout_sec=timeout_sec, vocab_size=vocab_size)

    def _encode_prompt(self, item: PromptItem) -> tuple[str, list[int] | None]:
        text = item.display_prompt()
        if self.tokenizer is not None:
            from difflens.engine.loader import render_prompt

            return render_prompt(self.tokenizer, item)
        return text, None

    def _score_pair(
        self,
        prompt_ids: list[int],
        completion_ids: list[int],
        thresholds: ThresholdConfig,
    ) -> tuple[list[TokenDiff], float, float, float, bool]:
        if not completion_ids:
            return [], 0.0, 0.0, 0.0, False
        steps_b = self.client_b.score_completion_logprobs(prompt_ids, completion_ids, top_k=self.top_k)
        cross_filled = False
        if self.client_a.supports_cross_lookup and self.client_b.supports_cross_lookup:
            # Two-way cross-fill on SGLang so both sides evaluate the exact union S_A U S_B!
            extra_for_a = [list(s.top_logprobs.keys()) for s in steps_b]
            steps_a = self.client_a.score_completion_logprobs(
                prompt_ids, completion_ids, top_k=self.top_k, extra_token_ids_per_pos=extra_for_a
            )
            extra_for_b = [list(set(sa.top_logprobs.keys()) - set(sb.top_logprobs.keys())) for sa, sb in zip(steps_a, steps_b)]
            if any(extra_for_b):
                steps_b = self.client_b.score_completion_logprobs(
                    prompt_ids, completion_ids, top_k=self.top_k, extra_token_ids_per_pos=extra_for_b
                )
            # Only mark cross_filled=True if every position actually returned matching union keys
            cross_filled = all(set(sa.top_logprobs.keys()) == set(sb.top_logprobs.keys()) for sa, sb in zip(steps_a, steps_b))
        else:
            steps_a = self.client_a.score_completion_logprobs(prompt_ids, completion_ids, top_k=self.top_k)
        diffs, ta, tb, width = token_diffs_from_topk_steps(
            steps_a, steps_b, thresholds, vocab_size=self.vocab_size, cross_filled=cross_filled, top_k=self.top_k
        )
        return diffs, ta, tb, width, cross_filled

    def run_diff(
        self,
        prompts: list[PromptItem],
        *,
        sampling: SamplingConfig | None = None,
        thresholds: ThresholdConfig | None = None,
        suite_source: str = "smoke_pack",
        run_id: str | None = None,
        bidirectional: bool = True,
        parity_mode: bool = False,
    ) -> RunBundle:
        sampling = sampling or SamplingConfig()
        thresholds = thresholds or ThresholdConfig()
        rid = run_id or f"ep_{uuid.uuid4().hex[:8]}"
        t0 = time.monotonic()
        started_at = utcnow_iso()

        results: list[PromptDiffResult] = []
        all_ta: list[float] = []
        all_tb: list[float] = []
        all_w: list[float] = []
        any_cross = False

        k_samples = max(1, int(sampling.k)) if sampling.mode == "sampled" else 1
        for item in prompts:
            rendered, p_ids = self._encode_prompt(item)
            outs_a = [self.client_a.generate(rendered, p_ids, sampling, sample_idx=i) for i in range(k_samples)]
            outs_b = [self.client_b.generate(rendered, p_ids, sampling, sample_idx=i) for i in range(k_samples)]
            prim_a, prim_b = outs_a[0], outs_b[0]

            checks_a, passed_a = evaluate_checks(item.checks, prim_a.text, prim_a.stop_reason)
            checks_b, passed_b = evaluate_checks(item.checks, prim_b.text, prim_b.stop_reason)
            rollouts_a: list[RolloutSample] = []
            rollouts_b: list[RolloutSample] = []
            pass_count_a: int | None = None
            pass_count_b: int | None = None
            if k_samples > 1:
                for i, o in enumerate(outs_a):
                    sc, ok = evaluate_checks(item.checks, o.text, o.stop_reason)
                    rollouts_a.append(
                        RolloutSample(
                            sample_idx=i,
                            text=o.text,
                            stop_reason=o.stop_reason,
                            token_count=len(o.token_ids),
                            passed=ok,
                            checks=sc,
                        )
                    )
                for i, o in enumerate(outs_b):
                    sc, ok = evaluate_checks(item.checks, o.text, o.stop_reason)
                    rollouts_b.append(
                        RolloutSample(
                            sample_idx=i,
                            text=o.text,
                            stop_reason=o.stop_reason,
                            token_count=len(o.token_ids),
                            passed=ok,
                            checks=sc,
                        )
                    )
                if item.checks:
                    pass_count_a = sum(1 for r in rollouts_a if r.passed is True)
                    pass_count_b = sum(1 for r in rollouts_b if r.passed is True)
                    passed_a = pass_count_a >= (k_samples + 1) // 2
                    passed_b = pass_count_b >= (k_samples + 1) // 2

            lockstep_b: list[TokenDiff] = []
            lockstep_a: list[TokenDiff] = []
            lockstep_source: Literal["a", "b", "none"] = "none"
            if p_ids is not None and prim_b.token_ids:
                lockstep_b, ta, tb, w, cf = self._score_pair(p_ids, prim_b.token_ids, thresholds)
                lockstep_source = "b"
                all_ta.append(ta)
                all_tb.append(tb)
                all_w.append(w)
                any_cross = any_cross or cf
                if bidirectional and prim_a.token_ids:
                    if prim_a.token_ids == prim_b.token_ids:
                        lockstep_a = list(lockstep_b)
                    else:
                        lockstep_a, _, _, _, _ = self._score_pair(p_ids, prim_a.token_ids, thresholds)

            primary = lockstep_b if lockstep_source == "b" else lockstep_a
            n_tok = len(primary)
            mean_kl_ab = sum(float(t.kl_ab or t.kl) for t in primary) / n_tok if n_tok else 0.0
            mean_kl_ba = sum(float(t.kl_ba) for t in primary) / n_tok if n_tok else 0.0
            mean_js = sum(float(t.js) for t in primary) / n_tok if n_tok else 0.0
            mean_tv = sum(float(t.tv) for t in primary) / n_tok if n_tok else 0.0
            mean_dh = sum(float(t.entropy_b - t.entropy_a) for t in primary) / n_tok if n_tok else 0.0
            max_kl = max((float(t.kl) for t in primary), default=0.0)
            conf_flips = sum(1 for t in primary if t.is_confident_flip)
            top1_flips = sum(1 for t in primary if t.is_top1_flip)

            pr = PromptDiffResult(
                prompt_id=item.id,
                tag=item.tag,
                category=item.category,
                prompt_text=item.display_prompt(),
                original_prompt=item.model_copy(deep=True),
                rendered_prompt_a=rendered,
                rendered_prompt_b=rendered,
                prompt_token_count_a=len(p_ids) if p_ids else 0,
                prompt_token_count_b=len(p_ids) if p_ids else 0,
                text_a=prim_a.text,
                text_b=prim_b.text,
                stop_reason_a=prim_a.stop_reason,
                stop_reason_b=prim_b.stop_reason,
                token_count_a=len(prim_a.token_ids),
                token_count_b=len(prim_b.token_ids),
                segments_a=segment_completion(prim_a.text),
                segments_b=segment_completion(prim_b.text),
                k_samples=k_samples,
                pass_count_a=pass_count_a,
                pass_count_b=pass_count_b,
                rollouts_a=rollouts_a,
                rollouts_b=rollouts_b,
                checks_a=checks_a,
                checks_b=checks_b,
                passed_a=passed_a,
                passed_b=passed_b,
                check_delta=compute_check_delta(passed_a, passed_b),  # type: ignore[arg-type]
                lockstep_source=lockstep_source,
                lockstep_tokens=primary,
                lockstep_a=lockstep_a,
                lockstep_b=lockstep_b,
                confident_flips=conf_flips,
                rank1_flips=top1_flips,
                top1_flips=top1_flips,
                mean_kl=round(mean_kl_ab, 6),
                mean_kl_ab=round(mean_kl_ab, 6),
                mean_kl_ba=round(mean_kl_ba, 6),
                mean_js=round(mean_js, 6),
                mean_tv=round(mean_tv, 6),
                mean_delta_h=round(mean_dh, 6),
                max_kl=round(max_kl, 6),
                prompt_token_ids=list(p_ids or []),
                prompt_token_ids_a=list(p_ids or []),
                prompt_token_ids_b=list(p_ids or []),
                completion_token_ids_a=prim_a.token_ids,
                completion_token_ids_b=prim_b.token_ids,
            )
            pr.triage_score = compute_triage_score(pr)
            results.append(pr)

        results.sort(key=lambda r: r.triage_score, reverse=True)
        coverage, verdict = summarize_coverage_and_verdict(results, suite_source=suite_source)
        run_fp = compute_run_fingerprint(
            fp_a=fingerprint_model_ref(self.ref_a),
            fp_b=fingerprint_model_ref(self.ref_b),
            prompts_payload=[p.model_dump() for p in prompts],
            sampling=sampling.model_dump(),
            dtype="endpoint",
            extra={"mode": "endpoint_diff", "top_k": self.top_k},
        )
        now = utcnow_iso()
        est_mode: Literal["topk_cross_lookup", "topk_plain", "results_only"] = (
            "results_only" if not all_ta else ("topk_cross_lookup" if any_cross else "topk_plain")
        )
        bundle = RunBundle(
            run_id=rid,
            mode="endpoint_diff",
            fingerprint=run_fp,
            created_at=now,
            started_at=started_at,
            updated_at=now,
            duration_sec=round(max(0.0, time.monotonic() - t0), 2),
            status="completed",
            progress=RunProgress(stage="completed", message=verdict, completed_prompts=len(results), total_prompts=len(results)),
            model_a=self.ref_a,
            model_b=self.ref_b,
            sampling=sampling,
            thresholds=thresholds,
            estimation=EstimationMeta(
                mode=est_mode,
                top_k=self.top_k,
                mean_tail_mass_a=round(sum(all_ta) / len(all_ta), 6) if all_ta else None,
                mean_tail_mass_b=round(sum(all_tb) / len(all_tb), 6) if all_tb else None,
                mean_js_bound_width=round(sum(all_w) / len(all_w), 6) if all_w else None,
                vocab_size_a=self.vocab_size,
                vocab_size_b=self.vocab_size,
            ),
            verdict=verdict,
            coverage=coverage,
            prompts=results,
            metadata={
                "backend": "endpoint",
                "flavor_a": self.client_a.flavor,
                "flavor_b": self.client_b.flavor,
                "top_k": self.top_k,
            },
        )
        bundle.summary = compute_run_summary(bundle, is_parity_mode=parity_mode)
        bundle.prompt_index = [build_prompt_index_row(p) for p in bundle.prompts]
        return bundle
