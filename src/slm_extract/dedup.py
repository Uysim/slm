"""Near-duplicate removal between training and evaluation examples."""

from __future__ import annotations

import re

_TEXT_MARK = "Text:\n"


def _normalize(text: str) -> list[str]:
    return re.sub(r"\s+", " ", text.lower()).strip().split(" ")


def shingles(text: str, n: int = 5) -> frozenset[str]:
    """Word n-grams of the normalized text; texts shorter than n use the whole text."""
    words = _normalize(text)
    if len(words) <= n:
        return frozenset({" ".join(words)})
    return frozenset(" ".join(words[i : i + n]) for i in range(len(words) - n + 1))


def _input_text(example: dict) -> str:
    # Only the user text counts; the schema part of the prompt is identical for every row.
    return example["prompt"].rsplit(_TEXT_MARK, 1)[-1]


def dedup(train: list[dict], eval_: list[dict], threshold: float = 0.8) -> list[dict]:
    """Return train without rows whose text is >= threshold Jaccard-similar to any eval row."""
    eval_sets = [shingles(_input_text(e)) for e in eval_]
    index: dict[str, list[int]] = {}
    for j, s in enumerate(eval_sets):
        for sh in s:
            index.setdefault(sh, []).append(j)

    kept = []
    for ex in train:
        s = shingles(_input_text(ex))
        overlap: dict[int, int] = {}
        for sh in s:
            for j in index.get(sh, ()):
                overlap[j] = overlap.get(j, 0) + 1
        too_similar = any(
            c / (len(s) + len(eval_sets[j]) - c) >= threshold for j, c in overlap.items()
        )
        if not too_similar:
            kept.append(ex)
    return kept
