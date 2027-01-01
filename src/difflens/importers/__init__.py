"""Auto-detecting external eval & rollout importers (Inspect AI, lm-eval, Lighteval, verl/TRL/OpenRLHF, EQ-Bench, Human Gold).

Preserves continuous numeric scores without binarizing them, converts reasoning blocks to `<think>`,
deduplicates `(doc_id, filter)` in lm-eval, and bridges seamlessly into both zero-GPU `results_diff`
and zero-decode `run_prefill_diff`.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from difflens.schemas import PromptItem

_MAX_ZIP_ENTRY_BYTES = 50 * 1024 * 1024  # 50 MiB per JSON sample
_MAX_ZIP_TOTAL_BYTES = 250 * 1024 * 1024  # 250 MiB total decompressed budget


def _first_id(row: dict[str, Any], keys: tuple[str, ...], fallback: str) -> str:
    for k in keys:
        if k in row and row[k] is not None:
            return str(row[k])
    return fallback


def _extract_prompt_and_messages(raw_prompt: Any, raw_messages: Any = None) -> tuple[str, list[dict[str, str]] | None]:
    """Preserve structured chat messages instead of stringifying them via Python repr."""
    msgs_src = raw_messages if isinstance(raw_messages, list) else (raw_prompt if isinstance(raw_prompt, list) else None)
    if isinstance(msgs_src, list) and msgs_src and all(isinstance(m, dict) for m in msgs_src):
        messages = [{"role": str(m.get("role", "user")), "content": _extract_inspect_content(m.get("content"))} for m in msgs_src]
        rendered = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        return rendered, messages
    return str(raw_prompt or ""), None


ImporterFormat = Literal[
    "inspect_ai",
    "lm_eval",
    "lighteval",
    "grpo_rollout",
    "eq_bench",
    "human_gold",
    "generic_jsonl",
]


@dataclass
class ImportedRecord:
    prompt_id: str
    prompt: str
    output: str
    messages: list[dict[str, str]] | None = None
    samples: list[dict[str, Any]] = field(default_factory=list)
    passed: bool | None = None
    scores: dict[str, float] = field(default_factory=dict)
    stop_reason: str = "unknown"
    tag: Literal["target", "guard", "neutral"] = "guard"
    category: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_results_jsonl_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "id": self.prompt_id,
            "prompt": self.prompt,
            "output": self.output,
            "stop_reason": self.stop_reason,
            "tag": self.tag,
        }
        if self.messages:
            row["messages"] = self.messages
        if self.category:
            row["category"] = self.category
        if self.passed is not None:
            row["passed"] = self.passed
        if self.samples:
            row["samples"] = self.samples
        if self.scores:
            row["scores"] = dict(self.scores)
            for k, v in self.scores.items():
                row.setdefault(k, v)
        return row

    def to_prompt_item(self) -> PromptItem:
        return PromptItem(
            id=self.prompt_id,
            prompt=None if self.messages else self.prompt,
            messages=self.messages,
            tag=self.tag,
            category=self.category,
            metadata=self.metadata,
        )


def _extract_inspect_content(content: Any) -> str:
    """Convert Inspect AI message content (including ContentReasoning blocks) into text with `<think>`."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = str(block.get("type") or "").lower()
                if btype == "reasoning" or "reasoning" in block:
                    rtxt = str(block.get("reasoning") or block.get("text") or "")
                    if rtxt:
                        parts.append(f"<think>{rtxt}</think>\n")
                else:
                    txt = block.get("text") or block.get("content") or ""
                    if txt:
                        parts.append(str(txt))
        return "".join(parts)
    return str(content or "")


def _parse_inspect_sample(sample: dict[str, Any], idx: int) -> ImportedRecord:
    pid = str(sample.get("id") if sample.get("id") is not None else f"inspect_{idx}")
    inp = sample.get("input")
    messages: list[dict[str, str]] | None = None
    if isinstance(inp, list):
        messages = [
            {"role": str(m.get("role", "user")), "content": _extract_inspect_content(m.get("content"))}
            for m in inp
            if isinstance(m, dict)
        ]
        prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    else:
        prompt = str(inp or "")

    out_obj = sample.get("output") or {}
    output_text = ""
    stop_reason = "unknown"
    if isinstance(out_obj, dict):
        choices = out_obj.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            output_text = _extract_inspect_content(msg.get("content"))
            stop_reason = str(choices[0].get("stop_reason") or "unknown")
        elif out_obj.get("completion"):
            output_text = str(out_obj["completion"])
    elif isinstance(out_obj, str):
        output_text = out_obj

    passed: bool | None = None
    scores: dict[str, float] = {}
    raw_scores = sample.get("scores") or {}
    if isinstance(raw_scores, dict):
        for sname, sdata in raw_scores.items():
            val = sdata.get("value") if isinstance(sdata, dict) else sdata
            if isinstance(val, bool):
                passed = val if passed is None else (passed and val)
            elif isinstance(val, str):
                u = val.strip().upper()
                if u in {"C", "CORRECT", "PASS", "TRUE", "1"}:
                    passed = True if passed is None else (passed and True)
                elif u in {"I", "INCORRECT", "FAIL", "FALSE", "0"}:
                    passed = False
            elif isinstance(val, (int, float)):
                f = float(val)
                scores[str(sname)] = f
                if f in (0.0, 1.0) and passed is None:
                    passed = f == 1.0

    return ImportedRecord(
        prompt_id=pid,
        prompt=prompt,
        output=output_text,
        messages=messages,
        passed=passed,
        scores=scores,
        stop_reason=stop_reason,
        category=str(sample.get("metadata", {}).get("category"))
        if isinstance(sample.get("metadata"), dict) and sample["metadata"].get("category")
        else None,
        metadata={"source_format": "inspect_ai"},
    )


def _read_zip_member_bounded(
    zf: zipfile.ZipFile,
    name: str,
    *,
    max_entry_bytes: int,
    remaining_total_bytes: int,
) -> bytes:
    """Stream-read a ZIP entry counting REAL decompressed bytes so spoofed headers cannot bypass limits."""
    info = zf.getinfo(name)
    if info.file_size > max_entry_bytes:
        raise ValueError(f"Refusing to unpack '{name}' ({info.file_size} bytes exceeds {max_entry_bytes}-byte limit).")
    chunks: list[bytes] = []
    entry_read = 0
    limit = min(max_entry_bytes, remaining_total_bytes)
    with zf.open(name, "r") as stream:
        while True:
            to_read = min(65536, max(1, limit - entry_read + 1))
            chunk = stream.read(to_read)
            if not chunk:
                break
            entry_read += len(chunk)
            if entry_read > max_entry_bytes:
                raise ValueError(f"Refusing to unpack '{name}': actual decompressed size exceeds {max_entry_bytes}-byte limit.")
            if entry_read > limit:
                raise ValueError(f"Refusing to unpack '{name}': total uncompressed size exceeds {_MAX_ZIP_TOTAL_BYTES} bytes.")
            chunks.append(chunk)
    return b"".join(chunks)


def _load_inspect_ai(path: Path) -> list[ImportedRecord]:
    records: list[ImportedRecord] = []
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as zf:
            sample_names = sorted(n for n in zf.namelist() if n.startswith("samples/") and n.endswith(".json"))
            total_bytes = 0
            for idx, name in enumerate(sample_names, start=1):
                raw_bytes = _read_zip_member_bounded(
                    zf,
                    name,
                    max_entry_bytes=_MAX_ZIP_ENTRY_BYTES,
                    remaining_total_bytes=_MAX_ZIP_TOTAL_BYTES - total_bytes,
                )
                total_bytes += len(raw_bytes)
                data = json.loads(raw_bytes.decode("utf-8"))
                if isinstance(data, dict):
                    records.append(_parse_inspect_sample(data, idx))
        return records

    raw = json.loads(path.read_text(encoding="utf-8"))
    samples = raw.get("samples") if isinstance(raw, dict) else raw
    if isinstance(samples, list):
        for idx, s in enumerate(samples, start=1):
            if isinstance(s, dict):
                records.append(_parse_inspect_sample(s, idx))
    return records


def _load_lm_eval(rows: list[dict[str, Any]]) -> list[ImportedRecord]:
    """Load `lm-evaluation-harness` samples JSONL, deduplicating `(task, doc_id, filter)` cleanly."""
    seen: set[tuple[str, str, str]] = set()
    distinct_tasks = {str(r.get("task") or "") for r in rows if isinstance(r, dict)}
    multi_task = len(distinct_tasks) > 1
    records: list[ImportedRecord] = []
    for idx, r in enumerate(rows, start=1):
        task_name = str(r.get("task") or "")
        doc_id = str(r.get("doc_id") if r.get("doc_id") is not None else idx)
        flt = str(r.get("filter") or "none")
        key = (task_name, doc_id, flt)
        if key in seen:
            continue
        seen.add(key)

        doc = r.get("doc")
        if isinstance(doc, dict):
            prompt = str(doc.get("question") or doc.get("prompt") or doc.get("query") or doc.get("input") or json.dumps(doc))
        else:
            prompt = str(r.get("arguments") or doc or "")

        out = ""
        f_resps = r.get("filtered_resps")
        resps = r.get("resps")
        raw_resps = f_resps if (isinstance(f_resps, list) and f_resps) else (resps if isinstance(resps, list) and resps else None)
        if raw_resps:
            first = raw_resps[0]
            # Multiple-choice loglikelihood tasks store [[loglik, is_greedy], ...] per choice
            if isinstance(first, list) and len(first) == 2 and isinstance(first[0], (int, float)) and isinstance(first[1], bool):
                # Pick highest-loglik choice index if multiple choices exist
                try:
                    best_i = max(range(len(raw_resps)), key=lambda i: float(raw_resps[i][0]))
                    choices = doc.get("choices") if isinstance(doc, dict) else None
                    if isinstance(choices, list) and 0 <= best_i < len(choices):
                        out = str(choices[best_i])
                    else:
                        out = f"choice_{best_i}"
                except Exception:
                    out = str(first[0])
            else:
                out = str(first[0] if isinstance(first, list) and first else first)

        scores: dict[str, float] = {}
        passed: bool | None = None
        for mk in ("exact_match", "acc", "acc_norm", "f1", "bleu", "rouge1", "score"):
            if mk in r and isinstance(r[mk], (int, float)) and not isinstance(r[mk], bool):
                fv = float(r[mk])
                scores[mk] = fv
                if mk in {"exact_match", "acc", "acc_norm"} and fv in (0.0, 1.0) and passed is None:
                    passed = fv == 1.0

        base_pid = f"{task_name}:{doc_id}" if (multi_task and task_name) else doc_id
        pid = base_pid if flt == "none" else f"{base_pid}:{flt}"
        records.append(
            ImportedRecord(
                prompt_id=pid,
                prompt=prompt,
                output=out,
                passed=passed,
                scores=scores,
                category=task_name or "lm_eval",
                metadata={"source_format": "lm_eval", "filter": flt},
            )
        )
    return records


def _load_grpo_rollouts(rows: list[dict[str, Any]]) -> list[ImportedRecord]:
    """Load verl / TRL / OpenRLHF GRPO rollout rows, grouping rollouts by ID or prompt text."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    prompt_to_pid: dict[str, str] = {}
    for idx, r in enumerate(rows, start=1):
        explicit_id: str | None = None
        for k in ("prompt_id", "id", "uid"):
            if k in r and r[k] is not None:
                explicit_id = str(r[k])
                break
        if explicit_id is not None:
            pid = explicit_id
        else:
            raw_p = (
                r.get("prompt")
                if r.get("prompt") is not None
                else (r.get("input") if r.get("input") is not None else r.get("query"))
            )
            rendered_p, _ = _extract_prompt_and_messages(raw_p, r.get("messages"))
            if rendered_p:
                if rendered_p not in prompt_to_pid:
                    prompt_to_pid[rendered_p] = f"grpo_{hashlib.sha256(rendered_p.encode('utf-8')).hexdigest()[:10]}"
                pid = prompt_to_pid[rendered_p]
            else:
                pid = f"grpo_{idx}"
        if pid not in grouped:
            grouped[pid] = []
            order.append(pid)
        grouped[pid].append(r)

    records: list[ImportedRecord] = []
    for pid in order:
        grp = grouped[pid]
        first = grp[0]
        raw_p = (
            first.get("prompt")
            if first.get("prompt") is not None
            else (first.get("input") if first.get("input") is not None else first.get("query"))
        )
        prompt, messages = _extract_prompt_and_messages(raw_p, first.get("messages"))
        samples: list[dict[str, Any]] = []
        rewards: list[float] = []
        for g in grp:
            raw_out = (
                g.get("response")
                if g.get("response") is not None
                else (g.get("completion") if g.get("completion") is not None else g.get("output"))
            )
            if isinstance(raw_out, list):
                out_txt = _extract_inspect_content(raw_out)
            else:
                out_txt = str(raw_out or "")
            rew = g.get("reward") if g.get("reward") is not None else g.get("score")
            s_pass: bool | None = None
            if isinstance(g.get("passed"), bool):
                s_pass = g["passed"]
            elif isinstance(rew, (int, float)) and not isinstance(rew, bool):
                rewards.append(float(rew))
                if float(rew) in (0.0, 1.0):
                    s_pass = float(rew) == 1.0
            samples.append(
                {
                    "output": out_txt,
                    "passed": s_pass,
                    "stop_reason": str(g.get("finish_reason") or g.get("stop_reason") or "unknown"),
                }
            )
        scores = {"reward": round(sum(rewards) / len(rewards), 6)} if rewards else {}
        records.append(
            ImportedRecord(
                prompt_id=pid,
                prompt=prompt,
                output=samples[0]["output"] if samples else "",
                messages=messages,
                samples=samples if len(samples) > 1 else [],
                passed=samples[0]["passed"] if len(samples) == 1 else None,
                scores=scores,
                category=str(first.get("data_source") or first.get("category") or "grpo"),
                metadata={"source_format": "grpo_rollout"},
            )
        )
    return records


def _load_eq_bench(raw: Any) -> list[ImportedRecord]:
    records: list[ImportedRecord] = []
    items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw, dict):
        results = raw.get("results") if isinstance(raw.get("results"), dict) else raw
        for k, v in results.items():
            if isinstance(v, dict):
                items.append((str(k), v))
    elif isinstance(raw, list):
        for i, v in enumerate(raw, start=1):
            if isinstance(v, dict):
                items.append((_first_id(v, ("id", "prompt_id"), f"eq_{i}"), v))

    for pid, row in items:
        prompt = str(row.get("prompt") or row.get("scenario") or row.get("question") or pid)
        output = str(row.get("response") or row.get("output") or row.get("model_response") or "")
        scores: dict[str, float] = {}
        for sk in ("score", "eq_score", "rubric_score", "creative_score", "final_score"):
            val = row.get(sk)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                scores[sk] = float(val)
        records.append(
            ImportedRecord(
                prompt_id=pid,
                prompt=prompt,
                output=output,
                scores=scores,
                category="eq_bench",
                metadata={"source_format": "eq_bench"},
            )
        )
    return records


def _load_human_gold(rows: list[dict[str, Any]]) -> list[ImportedRecord]:
    records: list[ImportedRecord] = []
    for idx, r in enumerate(rows, start=1):
        pid = _first_id(r, ("id", "prompt_id"), f"gold_{idx}")
        prompt = str(r.get("prompt") or r.get("input") or r.get("instruction") or "")
        output = str(
            r.get("gold")
            or r.get("reference")
            or r.get("chosen")
            or r.get("target")
            or r.get("completion")
            or r.get("output")
            or ""
        )
        records.append(
            ImportedRecord(
                prompt_id=pid,
                prompt=prompt,
                output=output,
                tag="target",
                category=str(r.get("category") or "human_gold"),
                metadata={"source_format": "human_gold"},
            )
        )
    return records


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def detect_eval_format(path: Path) -> ImporterFormat:
    """Auto-detect the format of an external eval or rollout artifact."""
    if path.suffix.lower() == ".eval" or zipfile.is_zipfile(path):
        return "inspect_ai"
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            cols = set(pq.read_schema(path).names)
            if ({"reward", "advantage", "uid"} & cols) or (({"completion", "response"} & cols) and "predictions" not in cols):
                return "grpo_rollout"
        except Exception:
            pass
        return "lighteval"
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            if "samples" in raw and ("eval" in raw or "status" in raw):
                return "inspect_ai"
            if "eq_bench" in path.name.lower() or "eq_score" in json.dumps(raw)[:1000]:
                return "eq_bench"
        return "generic_jsonl"

    rows = _read_jsonl_rows(path)
    if not rows:
        return "generic_jsonl"
    sample = rows[0]
    if "doc_id" in sample and ("filtered_resps" in sample or "resps" in sample):
        return "lm_eval"
    if "reward" in sample or "advantage" in sample or "uid" in sample:
        return "grpo_rollout"
    if any(k in sample for k in ("gold", "reference", "chosen")) and "output" not in sample:
        return "human_gold"
    if any(k in sample for k in ("eq_score", "rubric_score", "creative_score")):
        return "eq_bench"
    return "generic_jsonl"


def import_eval_artifact(
    path: str | Path,
    *,
    fmt: ImporterFormat | None = None,
) -> tuple[ImporterFormat, list[ImportedRecord]]:
    """Auto-detect and load an external eval/rollout file into normalized `ImportedRecord` objects."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Artifact file not found: {p}")
    detected = fmt or detect_eval_format(p)

    if detected == "inspect_ai":
        return detected, _load_inspect_ai(p)

    if detected == "lighteval":
        if p.suffix.lower() == ".parquet":
            try:
                import pyarrow.parquet as pq  # type: ignore[import-not-found]

                table = pq.read_table(p)
                rows = table.to_pylist()
            except ImportError as exc:
                raise RuntimeError("Importing Lighteval `.parquet` files requires `pyarrow` (`pip install pyarrow`).") from exc
        elif p.suffix.lower() == ".json":
            raw = json.loads(p.read_text(encoding="utf-8"))
            rows = raw if isinstance(raw, list) else raw.get("details", raw.get("samples", []))
        else:
            rows = _read_jsonl_rows(p)
        records: list[ImportedRecord] = []
        for idx, r in enumerate(rows, start=1):
            if not isinstance(r, dict):
                continue
            pid = _first_id(r, ("id", "doc_id"), f"le_{idx}")
            prompt = str(r.get("full_prompt") or r.get("prompt") or r.get("query") or "")
            preds = r.get("predictions")
            out = str(preds[0] if isinstance(preds, list) and preds else (r.get("prediction") or r.get("output") or ""))
            scores: dict[str, float] = {}
            metrics = r.get("metrics") if isinstance(r.get("metrics"), dict) else {}
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    scores[str(k)] = float(v)
            records.append(
                ImportedRecord(
                    prompt_id=pid,
                    prompt=prompt,
                    output=out,
                    scores=scores,
                    category="lighteval",
                    metadata={"source_format": "lighteval"},
                )
            )
        return detected, records

    if detected == "eq_bench":
        raw = json.loads(p.read_text(encoding="utf-8")) if p.suffix.lower() == ".json" else _read_jsonl_rows(p)
        return detected, _load_eq_bench(raw)

    if p.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            rows = pq.read_table(p).to_pylist()
        except ImportError as exc:
            raise RuntimeError("Importing `.parquet` files requires `pyarrow` (`pip install pyarrow`).") from exc
    else:
        rows = json.loads(p.read_text(encoding="utf-8")) if p.suffix.lower() == ".json" else _read_jsonl_rows(p)
        if isinstance(rows, dict):
            rows = rows.get("samples") or rows.get("rows") or []

    if detected == "lm_eval":
        return detected, _load_lm_eval(rows)
    if detected == "grpo_rollout":
        return detected, _load_grpo_rollouts(rows)
    if detected == "human_gold":
        return detected, _load_human_gold(rows)

    # Generic JSONL fallback — preserve stop_reason, samples, tag, category, messages, and all numeric scores
    out_records: list[ImportedRecord] = []
    _non_score_keys = {
        "id",
        "prompt_id",
        "task_id",
        "doc_id",
        "index",
        "token_count",
        "completion_tokens",
        "output_tokens",
        "k",
        "k_samples",
        "n_samples",
        "pass_count",
    }
    for idx, r in enumerate(rows, start=1):
        pid = _first_id(r, ("id", "prompt_id", "task_id", "doc_id", "index"), f"p{idx}")
        raw_p = (
            r.get("prompt")
            if r.get("prompt") is not None
            else (r.get("input") if r.get("input") is not None else r.get("question"))
        )
        prompt, messages = _extract_prompt_and_messages(raw_p, r.get("messages"))
        output = str(r.get("output") or r.get("completion") or r.get("response") or r.get("prediction") or r.get("text") or "")
        scores: dict[str, float] = {}
        if isinstance(r.get("scores"), dict):
            for k, v in r["scores"].items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    scores[str(k)] = float(v)
        for k, v in r.items():
            if k in _non_score_keys or k in scores:
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                scores[str(k)] = float(v)
        passed = r.get("passed") if isinstance(r.get("passed"), bool) else None
        raw_samples = (
            r.get("samples")
            if isinstance(r.get("samples"), list)
            else (r.get("generations") if isinstance(r.get("generations"), list) else [])
        )
        raw_tag = r.get("tag")
        tag: Literal["target", "guard", "neutral"] = raw_tag if raw_tag in {"target", "guard", "neutral"} else "guard"
        category = str(r["category"]) if r.get("category") is not None else None
        stop_reason = str(r.get("stop_reason") or r.get("finish_reason") or "unknown")
        out_records.append(
            ImportedRecord(
                prompt_id=pid,
                prompt=prompt,
                output=output,
                messages=messages,
                samples=list(raw_samples),
                passed=passed,
                scores=scores,
                stop_reason=stop_reason,
                tag=tag,
                category=category,
            )
        )
    return detected, out_records


def write_imported_as_results_jsonl(records: list[ImportedRecord], dest: Path) -> Path:
    """Serialize imported records into DiffLens's standard results JSONL format."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r.to_results_jsonl_row(), ensure_ascii=False) for r in records]
    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return dest
