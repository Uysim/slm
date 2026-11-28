"""Convert the public datasets into (prompt, completion) examples for our schemas.

Pure functions take already-loaded rows so they are testable offline; main()
does the downloading (run it on a machine that can reach the Hugging Face Hub).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from slm_extract.dedup import dedup
from slm_extract.prompt import build_example
from slm_extract.schemas import validate

# --- numbers -----------------------------------------------------------------

_FRACTIONS = {"½": 0.5, "¼": 0.25, "¾": 0.75, "⅓": 1 / 3, "⅔": 2 / 3, "⅛": 0.125}


def parse_amount(raw: object) -> int | float | None:
    """'75,000' / '58.000' -> 75000 / 58000 (thousands separators); '12.50' -> 12.5."""
    if raw is None:
        return None
    s = re.sub(r"(?i)rp\.?", "", str(raw)).replace(" ", "")
    if re.fullmatch(r"-?\d{1,3}(?:[.,]\d{3})+", s):
        return int(re.sub(r"[.,]", "", s))
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+[.,]\d{1,2}", s):
        return float(s.replace(",", "."))
    return None


def parse_count(raw: object) -> int | None:
    """'x 3' -> 3."""
    if raw is None:
        return None
    m = re.search(r"\d+", str(raw))
    return int(m.group()) if m else None


def _parse_number_part(part: str) -> float | None:
    if part in _FRACTIONS:
        return _FRACTIONS[part]
    if re.fullmatch(r"\d+/\d+", part):
        a, b = part.split("/")
        return int(a) / int(b) if int(b) else None
    if re.fullmatch(r"\d+(?:\.\d+)?", part):
        return float(part)
    return None


def parse_quantity(raw: str) -> int | float | None:
    """NYT quantity token: '1$1/4' -> 1.25. Ranges and words give None."""
    total = 0.0
    for part in raw.split("$"):
        value = _parse_number_part(part)
        if value is None:
            return None
        total += value
    return int(total) if total == int(total) else round(total, 4)


# --- split -------------------------------------------------------------------


def is_eval(key: str, frac: float, seed: int = 42) -> bool:
    h = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 2**32
    return h < frac


def _example(task: str, text: str, obj: dict, source: str) -> dict:
    return {"task": task, **build_example(task, text, obj), "source": source}


# --- CORD receipts -----------------------------------------------------------


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def cord_receipt_text(valid_line: list[dict]) -> str:
    """Rebuild receipt text: group words by row_id, rows top-to-bottom, words left-to-right."""
    rows: dict[int, list[dict]] = {}
    for line in valid_line:
        for w in line.get("words", []):
            rows.setdefault(w["row_id"], []).append(w)

    def y(w: dict) -> float:
        q = w["quad"]
        return _mean([q["y1"], q["y2"], q["y3"], q["y4"]])

    def x(w: dict) -> float:
        q = w["quad"]
        return _mean([q["x1"], q["x2"], q["x3"], q["x4"]])

    ordered = sorted(rows.values(), key=lambda ws: _mean([y(w) for w in ws]))
    return "\n".join(" ".join(w["text"] for w in sorted(ws, key=x)) for ws in ordered)


def cord_to_example(row: dict) -> dict | None:
    """row = {'gt_parse': {...}, 'valid_line': [...]} from CORD's ground_truth JSON."""
    gt = row["gt_parse"]
    menu = gt.get("menu") or []
    if isinstance(menu, dict):
        menu = [menu]
    items = []
    for m in menu:
        if not isinstance(m, dict):
            continue
        name = m.get("nm")
        items.append(
            {
                "name": name if isinstance(name, str) and name.strip() else None,
                "quantity": parse_count(m.get("cnt")),
                "price": parse_amount(m.get("price")),
            }
        )
    st = gt.get("sub_total") if isinstance(gt.get("sub_total"), dict) else {}
    tot = gt.get("total") if isinstance(gt.get("total"), dict) else {}
    obj = {
        "items": items,
        "subtotal": parse_amount(st.get("subtotal_price")),
        "tax": parse_amount(st.get("tax_price")),
        "service_charge": parse_amount(st.get("service_price")),
        "discount": parse_amount(st.get("discount_price")),
        "total": parse_amount(tot.get("total_price")),
        "cash_paid": parse_amount(tot.get("cashprice")),
        "change": parse_amount(tot.get("changeprice")),
    }
    if not items and all(v is None for k, v in obj.items() if k != "items"):
        return None
    if not validate("receipt", obj):
        return None
    return _example("receipt", cord_receipt_text(row.get("valid_line", [])), obj, "cord")


# --- NYT ingredients ---------------------------------------------------------


def _detok(tokens: list[str]) -> str:
    text = " ".join(tokens)
    text = re.sub(r"\s+([,.;:)!?])", r"\1", text)
    return re.sub(r"\(\s+", "(", text)


def nyt_parse_phrase(rec: dict) -> dict | None:
    tokens, labels = rec["tokens"], rec["label"]
    if len(tokens) != len(labels):
        return None
    spans: dict[str, list[str]] = {"QTY": [], "UNIT": [], "NAME": []}  # COMMENT labels are noisy; ignored
    for tok, lab in zip(tokens, labels):
        kind = lab.split("-", 1)[1] if "-" in lab else None
        if kind in spans:
            spans[kind].append(tok)
    if not spans["NAME"]:
        return None
    return {
        "item": _detok(spans["NAME"]),
        "quantity": parse_quantity("$".join(spans["QTY"])) if spans["QTY"] else None,
        "unit": _detok(spans["UNIT"]) or None,
    }


def nyt_group_example(recs: list[dict]) -> dict | None:
    """Several ingredient phrases -> one ingredient-list example."""
    lines, parsed = [], []
    for rec in recs:
        p = nyt_parse_phrase(rec)
        if p is not None:
            lines.append(rec.get("display_input") or rec["input"])
            parsed.append(p)
    if not parsed:
        return None
    obj = {"ingredients": parsed}
    if not validate("ingredients", obj):
        return None
    return _example("ingredients", "\n".join(lines), obj, "nyt")


# --- HelixCipher job postings ------------------------------------------------

_HEADER_RE = re.compile(r"\A\s*#\s*Job Position.*?\n---\s*\n", re.S)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace("-", " ")).strip()


def _clean(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def job_to_example(rec: dict, keep_header: bool) -> dict | None:
    """Without the header the model must read the description; fields the text does
    not state are set to null so the label stays honest."""
    try:
        out = json.loads(rec["output"])
    except (TypeError, ValueError):
        return None
    if not isinstance(out, dict):
        return None
    text = rec["input"]
    if not keep_header:
        text, n = _HEADER_RE.subn("", text, count=1)
        if n == 0:
            return None
        text = text.strip()
    obj = {
        "title": _clean(out.get("job_title")),
        "company": _clean(out.get("company")),
        "location": _clean(out.get("location")),
        "work_type": _clean(out.get("work_type")),
    }
    if not keep_header:
        haystack = _norm(text)
        obj = {k: (v if v is not None and _norm(v) in haystack else None) for k, v in obj.items()}
        if sum(v is not None for v in obj.values()) < 2:
            return None  # too little stated in the text to be a fair extraction example
    if not validate("job_posting", obj):
        return None
    return _example("job_posting", text, obj, "helix")


# --- command line ------------------------------------------------------------


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_cord() -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset

    def rows(split: str) -> list[dict]:
        ds = load_dataset("naver-clova-ix/cord-v1", split=split, streaming=True).remove_columns("image")
        out = []
        for r in ds:
            gt = json.loads(r["ground_truth"])
            if not gt.get("valid_line"):
                continue
            ex = cord_to_example({"gt_parse": gt["gt_parse"], "valid_line": gt["valid_line"]})
            if ex and ex["prompt"].rsplit("Text:\n", 1)[-1].strip():
                out.append(ex)
        return out

    return rows("train") + rows("validation"), rows("test")


def _load_nyt(seed: int, n_train: int, n_eval: int) -> tuple[list[dict], list[dict]]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("napsternxg/nyt_ingredients", "nyt-ingredients.crf.jsonl", repo_type="dataset")
    seen: set[str] = set()
    train_recs, eval_recs = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            key = rec["input"].strip().lower()
            if key in seen:
                continue
            seen.add(key)
            (eval_recs if is_eval(key, 0.01, seed) else train_recs).append(rec)

    rng = random.Random(seed)

    def groups(recs: list[dict], limit: int) -> list[dict]:
        rng.shuffle(recs)
        out, i = [], 0
        while i < len(recs) and len(out) < limit:
            k = rng.randint(1, 8)
            ex = nyt_group_example(recs[i : i + k])
            i += k
            if ex:
                out.append(ex)
        return out

    return groups(train_recs, n_train), groups(eval_recs, n_eval)


def _load_jobs(seed: int, n_train: int, n_eval: int) -> tuple[list[dict], list[dict]]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("HelixCipher/job-training-data", "job_training_data.json", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    train, eval_ = [], []
    for rec in data:
        key = rec["input"]
        if is_eval(key, 0.06, seed):
            ex = job_to_example(rec, keep_header=False)  # evaluation always uses the harder form
            if ex and len(eval_) < n_eval:
                eval_.append(ex)
        elif len(train) < n_train:
            ex = job_to_example(rec, keep_header=is_eval(key + "|hdr", 0.25, seed))
            if ex:
                train.append(ex)
    return train, eval_


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--nyt-train", type=int, default=6000)
    ap.add_argument("--nyt-eval", type=int, default=200)
    ap.add_argument("--job-train", type=int, default=6000)
    ap.add_argument("--job-eval", type=int, default=200)
    args = ap.parse_args(argv)

    train, eval_ = [], []
    for loader in (
        _load_cord,
        lambda: _load_nyt(args.seed, args.nyt_train, args.nyt_eval),
        lambda: _load_jobs(args.seed, args.job_train, args.job_eval),
    ):
        t, e = loader()
        train += t
        eval_ += e

    before = len(train)
    train = dedup(train, eval_)
    print(f"dedup removed {before - len(train)} train rows that resembled eval rows")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "public_train.jsonl", train)
    _write(out / "eval.jsonl", eval_)
    for name, rows in (("train", train), ("eval", eval_)):
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["task"]] = counts.get(r["task"], 0) + 1
        print(name, len(rows), counts)


if __name__ == "__main__":
    main()
