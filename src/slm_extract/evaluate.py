"""Strict scoring and a plain-generation evaluation CLI.

Scoring is strict on purpose: the output must be exactly one JSON object, with no
markdown fence and no prose around it. Fenced output counts as invalid and shows up
in `json_valid`, so models that need cleanup do not get credit for it.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from slm_extract.schemas import validate

METRICS = ("json_valid", "schema_valid", "exact_match", "field_f1")


def _norm(v: object, field: str | None = None) -> object:
    if isinstance(v, str):
        text = " ".join(v.casefold().split())
        if field == "unit" and len(text) > 2 and text.endswith("s"):
            text = text[:-1]  # cup / cups
        return text
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return round(float(v), 4)
    return v


# For lists of objects, entries are matched by this field; the other fields of an
# entry are scored separately, so a wrong quantity still leaves credit for the name.
_ANCHOR = {"items": "name", "ingredients": "item"}


def _facts(obj: dict) -> Counter:
    """Non-null fields as a multiset of comparable facts."""
    facts: Counter = Counter()
    for key, value in obj.items():
        if isinstance(value, list):
            anchor_key = _ANCHOR.get(key)
            for entry in value:
                if isinstance(entry, dict) and anchor_key:
                    anchor = _norm(entry.get(anchor_key))
                    for field, v in entry.items():
                        if v is not None:
                            facts[(key, anchor, field, _norm(v, field))] += 1
                elif entry is not None:
                    facts[(key, _norm(entry))] += 1
        elif value is not None:
            facts[(key, _norm(value))] += 1
    return facts


def score(pred_text: str, gold: dict, task: str) -> dict:
    out = {m: 0.0 for m in METRICS}
    try:
        obj = json.loads(pred_text.strip())
    except (ValueError, TypeError, AttributeError):
        return out
    out["json_valid"] = 1.0
    if not validate(task, obj):
        return out
    out["schema_valid"] = 1.0
    pred_facts, gold_facts = _facts(obj), _facts(gold)
    if not pred_facts and not gold_facts:
        out["exact_match"] = out["field_f1"] = 1.0
        return out
    out["exact_match"] = 1.0 if pred_facts == gold_facts else 0.0
    tp = sum((pred_facts & gold_facts).values())
    if tp:
        p, r = tp / sum(pred_facts.values()), tp / sum(gold_facts.values())
        out["field_f1"] = 2 * p * r / (p + r)
    return out


_FENCE = re.compile(r"\A\s*```(?:json)?\s*\n(.*?)\n?\s*```\s*\Z", re.S)


def unfence(text: str) -> str:
    """Remove one markdown fence that wraps the whole answer; anything else is unchanged."""
    m = _FENCE.match(text)
    return m.group(1) if m else text


def take(rows: list[dict], limit: int | None) -> list[dict]:
    """First `limit` rows, interleaved across tasks so a small run covers every domain."""
    if not limit:
        return rows
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    out: list[dict] = []
    i = 0
    while len(out) < min(limit, len(rows)):
        for rs in by_task.values():
            if i < len(rs) and len(out) < limit:
                out.append(rs[i])
        i += 1
    return out


def aggregate(rows: list[dict]) -> dict:
    """Mean of each metric per task and overall; rows are {'task': ..., **metrics}."""
    groups: dict[str, list[dict]] = {"all": list(rows)}
    for r in rows:
        groups.setdefault(r["task"], []).append(r)
    return {
        name: {"n": len(rs), **{m: sum(r[m] for r in rs) / len(rs) for m in METRICS}}
        for name, rs in groups.items()
    }


# --- generation (needs a GPU and transformers; run on the training machine) ----

_THINK = re.compile(r"<think>.*?</think>", re.S)


def _load(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    except Exception:  # multimodal checkpoints (e.g. Qwen3.5) may need another auto class
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    return tok, model.eval()


def generate_all(model_id: str, prompts: list[str], batch_size: int, max_new_tokens: int) -> tuple[list[str], dict]:
    import torch

    tok, model = _load(model_id)
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for p in prompts
    ]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outputs = [""] * len(texts)
    new_tokens, think_blocks = 0, 0
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b : b + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        gen = gen[:, enc["input_ids"].shape[1] :]
        for i, row in zip(idx, gen):
            n = int((row != tok.pad_token_id).sum())
            new_tokens += n
            text = tok.decode(row, skip_special_tokens=True)
            if "<think>" in text:
                think_blocks += 1
                text = _THINK.sub("", text)
            outputs[i] = text.strip()
        print(f"  {min(b + batch_size, len(order))}/{len(order)}", flush=True)
    elapsed = time.time() - start
    info = {
        "params_b": round(sum(p.numel() for p in model.parameters()) / 1e9, 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "tokens_per_s": round(new_tokens / elapsed, 1),
        "seconds": round(elapsed, 1),
        "outputs_with_think_block": think_blocks,
    }
    return outputs, info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hub id or local path")
    ap.add_argument("--name", required=True, help="short name for the results file")
    ap.add_argument("--data", default="data/eval.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    rows = take(rows, args.limit)
    preds, info = generate_all(args.model, [r["prompt"] for r in rows], args.batch_size, args.max_new_tokens)

    gold = [json.loads(r["completion"]) for r in rows]
    strict = [{"task": r["task"], **score(p, g, r["task"])} for r, p, g in zip(rows, preds, gold)]
    lenient = [{"task": r["task"], **score(unfence(p), g, r["task"])} for r, p, g in zip(rows, preds, gold)]
    result = {
        "model": args.model,
        "mode": "plain",
        "n": len(rows),
        **info,
        "scores_strict": aggregate(strict),  # raw output, no cleanup
        "scores_lenient": aggregate(lenient),  # one wrapping ``` fence removed
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out / f"{args.name}.preds.jsonl").open("w", encoding="utf-8") as f:
        for r, p, a, b in zip(rows, preds, strict, lenient):
            rec = {"task": r["task"], "pred": p, "gold": r["completion"], "strict": a, "lenient": b}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
