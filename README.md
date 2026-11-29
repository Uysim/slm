# slm-extract

A small language model fine-tuned to turn messy text into strict JSON. It is Qwen3-1.7B with a LoRA adapter, trained on public labeled data for three tasks:

| Task | Input | Output fields |
|---|---|---|
| `receipt` | OCR text of a receipt | items (name, quantity, price), subtotal, tax, service_charge, discount, total, cash_paid, change |
| `ingredients` | one or more recipe ingredient lines | ingredients (item, quantity, unit) |
| `job_posting` | job ad text | title, company, location, work_type |

Every field is required and nullable. Anything the text does not state is `null`.

## Results

Held-out set of 478 rows (receipt 100, ingredients 183, job_posting 195), plain greedy decoding, strict scoring: the raw output must be exactly one JSON object, with no code fence.

| Model | Strict field F1 | Schema valid |
|---|---|---|
| **Qwen3-1.7B fine-tuned (this repo)** | **0.806** | **1.00** |
| Qwen3-4B, no fine-tuning | 0.540 | 0.99 |
| Qwen3.5-4B, no fine-tuning | 0.540 | 0.97 |
| Qwen3.5-2B, no fine-tuning | 0.438 | 0.98 |
| Qwen3.5-0.8B, no fine-tuning | 0.373 | 0.91 |
| Qwen3-1.7B, no fine-tuning | 0.198 | 0.54 |
| Qwen3-0.6B, no fine-tuning | 0.000 | 0.00 |

Fine-tuned model per task F1: receipt 0.922, ingredients 0.726, job_posting 0.822. The Qwen3-0.6B row scores 0.187 if one wrapping code fence is removed.

**Limits.** The eval rows come from the same sources and label styles as the training rows (near-duplicates removed). The job-posting source is machine-generated and templated. These numbers show the formats were learned, not that the model handles arbitrary documents. The ingredient labels come from a CRF tagger, so they are not perfect. Full details are in `docs/target.md`.

## Repository layout

```
src/slm_extract/
  schemas.py   the three JSON schemas, null_object(), skeleton(), validate()
  prompt.py    the one prompt format used for data, training and eval
  convert.py   public datasets -> data/public_train.jsonl and data/eval.jsonl
  dedup.py     removes near-duplicates between train and eval
  evaluate.py  scoring (strict and fence-tolerant) and the baseline/eval runner
  train.py     LoRA training loop, merges the adapter at the end
  predict.py   run the model on one text and print validated JSON
scripts/       check_env.py, inspect_data.py, run_baselines.ps1
tests/         pytest suite (no GPU or network needed)
docs/target.md the baseline table, the target and the result
DATA_LICENSES.md  where the data comes from and under which license
```

## Working on the repo

Tested on Windows 11, Python 3.12, an RTX 5070 Ti (16 GB), torch 2.11 with CUDA 12.8. A GPU is needed only for training, evaluation and prediction. Tests and data conversion run anywhere.

```powershell
git clone <this repo>; cd slm-extract
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train,dev]"
python scripts\check_env.py           # prints GPU, bf16 support, free VRAM
pytest                                # 108 tests, a few seconds
```

### The workflow, in order

1. **Build the data.** Downloads CORD, NYT ingredients and the job-posting set from Hugging Face, converts them, and writes `data/public_train.jsonl` (12,135 rows) and `data/eval.jsonl` (478 rows).
   ```powershell
   python -m slm_extract.convert --out data
   ```
2. **Baselines.** Scores six untouched models on the eval set, so any gain from fine-tuning is measured and not assumed. Results land in `results\<name>.json` and `<name>.preds.jsonl`. About 50 minutes.
   ```powershell
   .\scripts\run_baselines.ps1
   ```
3. **Train.** Add `--limit 256 --max-steps 8` first as a smoke test (under a minute). The full run (2 epochs, effective batch 16) took 55 minutes and peaked at 12 GB of VRAM. If you run out of memory, use `--batch-size 2 --grad-accum 8`.
   ```powershell
   python -m slm_extract.train --model Qwen/Qwen3-1.7B --out runs\qwen3-1.7b-ft --epochs 2
   ```
   Output: `runs\...\adapter` (the LoRA weights), `runs\...\merged` (a full model you can load directly) and `train_stats.json`.
4. **Evaluate.** Same command as the baselines, pointed at the merged folder. Always compare against the baseline table, not against the training loss.
   ```powershell
   python -m slm_extract.evaluate --model runs\qwen3-1.7b-ft\merged --name qwen3-1.7b-ft
   ```

### Rules that keep the numbers honest

- Evaluation data is real public labeled data only. Synthetic data, if added, is for training only.
- Change the prompt or schemas, and you must rebuild the data and re-run **all** baselines. The first baseline run in this project was wrong because the prompt did not say amounts are numbers. It is kept in `results_v1_untyped_prompt` as a record.
- Training and evaluation share the same chat framing (thinking off). `train.py` and `evaluate.py` must not drift apart.
- Write a failing test before changing code in `src/`.

## Serving the model

The merged folder is a normal Hugging Face model. Always use the same prompt format the model was trained on, which `slm_extract.prompt.build_prompt(task, text)` produces, and turn thinking off.

### 1. Command line (simplest)

```powershell
Get-Content receipt.txt -Raw | python -m slm_extract.predict --model runs\qwen3-1.7b-ft\merged --task receipt
```

It prints the JSON, or exits with an error if the output is not valid JSON or does not match the schema. `--model` also accepts a Hugging Face id once the model is published.

### 2. From Python

```python
import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from slm_extract.prompt import build_prompt
from slm_extract.predict import parse_output

path = "runs/qwen3-1.7b-ft/merged"          # or the Hugging Face id
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="auto").eval()

def extract(task: str, text: str) -> dict:
    chat = tok.apply_chat_template(
        [{"role": "user", "content": build_prompt(task, text)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tok(chat, return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=512, do_sample=False)
    return parse_output(task, tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip())

print(extract("ingredients", "2 cups wheat berries\n1/4 cup cilantro sprigs"))
```

Use greedy decoding (`do_sample=False`) as evaluated. Expect about 190 tokens per second and under 4 GB of VRAM on the RTX 5070 Ti. Always keep `parse_output` in the path: it is the guard that rejects the rare bad output.

### 3. As an HTTP API (OpenAI-compatible)

vLLM serves any Hugging Face model behind an OpenAI-style endpoint. It runs on Linux or WSL2, not natively on Windows.

```bash
pip install vllm
vllm serve runs/qwen3-1.7b-ft/merged --port 8000
```

```python
from openai import OpenAI
from slm_extract.prompt import build_prompt
c = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
r = c.chat.completions.create(
    model="runs/qwen3-1.7b-ft/merged", temperature=0, max_tokens=512,
    messages=[{"role": "user", "content": build_prompt("receipt", "...receipt text...")}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}})
print(r.choices[0].message.content)
```

Section 3 has not been run in this project. Check it against the vLLM version you install. Quantized formats (GGUF for llama.cpp or Ollama) have not been tested either, and quantizing could lower the scores, so re-run `evaluate.py` on any converted model before trusting it.

## Data and licenses

CORD (CC-BY-4.0), NYT ingredients (Apache-2.0) and the job-posting set (CC BY 4.0, attribution required). See `DATA_LICENSES.md` for attribution text. The base model, Qwen3-1.7B, is Apache 2.0.
