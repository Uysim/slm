"""Print the real structure of the three chosen datasets (small downloads only).

Run:  python scripts/inspect_data.py > inspect_output.txt
Then share inspect_output.txt. Needs: pip install datasets huggingface_hub
"""

from __future__ import annotations

import json
import sys


def cord() -> None:
    from datasets import load_dataset

    print("=== CORD (naver-clova-ix/cord-v1), streaming, images dropped ===")
    ds = load_dataset("naver-clova-ix/cord-v1", split="train", streaming=True)
    ds = ds.remove_columns("image")
    for i, row in enumerate(ds):
        gt = json.loads(row["ground_truth"])
        print(f"-- row {i}: top-level keys {list(gt)}")
        print("gt_parse:", json.dumps(gt["gt_parse"], ensure_ascii=False)[:600])
        lines = gt.get("valid_line", [])
        print("valid_line count:", len(lines))
        print("valid_line[0]:", json.dumps(lines[0], ensure_ascii=False)[:400] if lines else None)
        if i >= 2:
            break


def nyt() -> None:
    from huggingface_hub import hf_hub_download

    print("\n=== NYT ingredients ===")
    path = hf_hub_download(
        "napsternxg/nyt_ingredients", "nyt-ingredients.crf.jsonl", repo_type="dataset"
    )
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < 3:
                print(line.strip()[:500])
        print("total lines:", i + 1)


def helix() -> None:
    from huggingface_hub import hf_hub_download

    print("\n=== HelixCipher job-training-data ===")
    path = hf_hub_download(
        "HelixCipher/job-training-data", "job_training_data.json", repo_type="dataset"
    )
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    print("examples:", len(data))
    print("first example keys:", list(data[0]))
    print(json.dumps(data[0], ensure_ascii=False)[:1200])
    filled: dict[str, int] = {}
    for ex in data[:500]:
        try:
            out = json.loads(ex["output"])
        except Exception:
            continue
        for k, v in out.items():
            if v not in (None, "", []):
                filled[k] = filled.get(k, 0) + 1
    print("non-empty counts in first 500 outputs:", filled)


if __name__ == "__main__":
    for fn in (cord, nyt, helix):
        try:
            fn()
        except Exception as exc:  # keep going so one failure doesn't hide the others
            print(f"FAILED {fn.__name__}: {exc!r}", file=sys.stderr)
