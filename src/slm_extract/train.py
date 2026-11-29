"""LoRA supervised fine-tuning with a plain PyTorch loop (no TRL, so the tokenization is exactly what evaluate.py uses)."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path


def load_rows(path: str, limit: int | None, seed: int) -> list[dict]:
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


def encode_example(tok, prompt: str, completion: str, max_len: int) -> dict | None:
    """Same chat framing as evaluate.generate_all; loss only on completion + end token."""
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    p = tok(text, add_special_tokens=False)["input_ids"]
    c = tok(completion + tok.eos_token, add_special_tokens=False)["input_ids"]
    if len(p) + len(c) > max_len:
        return None
    return {"input_ids": p + c, "labels": [-100] * len(p) + c}


def collate(batch: list[dict], pad_id: int) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    pad = lambda xs, v: xs + [v] * (n - len(xs))  # noqa: E731
    return {
        "input_ids": [pad(b["input_ids"], pad_id) for b in batch],
        "labels": [pad(b["labels"], -100) for b in batch],
        "attention_mask": [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch],
    }


def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--data", default="data/public_train.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="use only N training rows (smoke test)")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = load_rows(args.data, args.limit, args.seed)
    encoded = [encode_example(tok, r["prompt"], r["completion"], args.max_len) for r in rows]
    data = [e for e in encoded if e]
    print(f"examples: {len(data)} kept, {len(encoded) - len(data)} dropped for length > {args.max_len}")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=2 * args.lora_r,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # fp32 adapter weights, bf16 compute via autocast
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    micro_per_epoch = len(data) // args.batch_size
    total = int(micro_per_epoch * args.epochs) // args.grad_accum
    if args.max_steps:
        total = min(total, args.max_steps)
    warmup = max(1, int(0.05 * total))
    print(f"optimizer steps: {total} (effective batch {args.batch_size * args.grad_accum})")

    rng = random.Random(args.seed)
    order: list[int] = []
    def next_batch():
        nonlocal order
        if len(order) < args.batch_size:
            order = list(range(len(data)))
            rng.shuffle(order)
        idx, order = order[: args.batch_size], order[args.batch_size :]
        b = collate([data[i] for i in idx], tok.pad_token_id)
        return {k: torch.tensor(v, device="cuda") for k, v in b.items()}

    model.train()
    torch.cuda.reset_peak_memory_stats()
    start, tokens, losses = time.time(), 0, []
    for step in range(total):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, warmup, args.lr)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            b = next_batch()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**b).loss / args.grad_accum
            loss.backward()
            step_loss += loss.item()
            tokens += int(b["attention_mask"].sum())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(step_loss)
        if step % 10 == 0 or step == total - 1:
            el = time.time() - start
            print(f"step {step + 1}/{total} loss {step_loss:.4f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"{tokens / el:.0f} tok/s elapsed {el / 60:.1f} min", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "adapter")
    merged = model.merge_and_unload().to(torch.bfloat16)
    merged.save_pretrained(out / "merged")
    tok.save_pretrained(out / "merged")
    stats = {
        "base": args.model, "examples": len(data), "steps": total, "final_loss": losses[-1],
        "minutes": round((time.time() - start) / 60, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "args": vars(args),
    }
    (out / "train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
