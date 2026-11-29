"""Prompt and training-example format shared by data, training and eval."""

from __future__ import annotations

import json

from slm_extract.schemas import skeleton

_TEMPLATE = (
    "Extract the {task} information from the text below.\n"
    "Return only a JSON object with exactly this structure. Use null for anything not "
    "stated in the text. Lists may hold any number of entries, or none.\n"
    "Amounts and quantities are plain JSON numbers: no currency symbols, no thousands "
    "separators (60.000 becomes 60000), fractions as decimals (1/4 becomes 0.25). "
    "Put a unit such as cups or grams in the unit field, never inside the quantity.\n\n"
    "Structure:\n{structure}\n\n"
    "Text:\n{text}"
)


def build_prompt(task: str, text: str) -> str:
    structure = json.dumps(skeleton(task), sort_keys=True, ensure_ascii=False)
    return _TEMPLATE.format(task=task, structure=structure, text=text)


def build_example(task: str, text: str, obj: dict) -> dict:
    return {
        "prompt": build_prompt(task, text),
        "completion": json.dumps(obj, ensure_ascii=False, sort_keys=True),
    }
