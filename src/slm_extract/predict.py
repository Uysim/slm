"""Run the fine-tuned model on one text and print schema-checked JSON."""

from __future__ import annotations

import argparse
import json
import sys

from slm_extract.prompt import build_prompt
from slm_extract.schemas import SCHEMAS, validate


def parse_output(task: str, text: str) -> dict:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"model output is not valid JSON: {e}") from e
    if not validate(task, obj):
        raise ValueError(f"model output violates the {task} schema")
    return obj


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local merged dir or Hugging Face id")
    ap.add_argument("--task", required=True, choices=sorted(SCHEMAS))
    ap.add_argument("--text-file", help="read the text from this file (default: stdin)")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    text = open(args.text_file, encoding="utf-8").read() if args.text_file else sys.stdin.read()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto").eval()
    chat = tok.apply_chat_template(
        [{"role": "user", "content": build_prompt(args.task, text)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    enc = tok(chat, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)
    raw = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    print(json.dumps(parse_output(args.task, raw), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
