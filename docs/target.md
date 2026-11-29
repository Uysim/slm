# Fine-tuning target (decided 2026-11-29)

Eval: 478 held-out rows (receipt 100, ingredients 183, job_posting 195), real public labels only,
near-duplicates of training rows removed. Plain greedy decoding, strict scoring (raw output is exactly one JSON object).

| Model | strict F1 | schema valid |
|---|---|---|
| Qwen3-4B | 0.540 | 0.99 |
| Qwen3.5-4B | 0.540 | 0.97 |
| Qwen3.5-2B | 0.438 | 0.98 |
| Qwen3.5-0.8B | 0.373 | 0.91 |
| Qwen3-1.7B | 0.198 | 0.54 |
| Qwen3-0.6B | 0.000 | 0.00 |

Chosen base: **Qwen3-1.7B** (LoRA). Plain architecture, fits easily on 16 GB, fast on Windows.
Stretch: Qwen3-0.6B.

Target: strict field F1 > 0.540 (beat Qwen3-4B, a model 2.4x larger) and schema validity >= 0.99.
If missed, the README reports the real numbers and says so. No claim without a measurement.

## Result (2026-11-29): target met

Qwen3-1.7B + LoRA, 2 epochs on 12,135 rows (55.5 min, 12 GB peak VRAM), same 478 eval rows, plain greedy decoding, strict scoring:

| | strict F1 | schema valid | exact match |
|---|---|---|---|
| Qwen3-1.7B fine-tuned | **0.806** | **1.00** | 0.481 |
| Qwen3-4B (best baseline) | 0.540 | 0.99 | - |
| Qwen3-1.7B base | 0.198 | 0.54 | - |

Per task F1: receipt 0.922, ingredients 0.726, job_posting 0.822.

Caveats to state in the README: eval rows come from the same sources and label styles as the training rows
(same-distribution test, near-duplicates removed), and the job-posting source is machine-generated and templated.
The numbers show the model learned these formats, not that it generalizes to arbitrary documents.
