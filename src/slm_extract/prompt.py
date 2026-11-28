"""Prompt and training-example format shared by data, training and eval."""

from __future__ import annotations

import json

from slm_extract.schemas import SCHEMAS

_TEMPLATE = (
    "Extract the {task} information from the text below.\n"
    "Return only a JSON object that matches this schema, with null for "
    "anything not stated and [] for empty lists.\n\n"
    "Schema ({task}):\n{schema}\n\n"
    "Text:\n{text}"
)


def build_prompt(task: str, text: str) -> str:
    schema = json.dumps(SCHEMAS[task]["properties"], sort_keys=True, ensure_ascii=False)
    return _TEMPLATE.format(task=task, schema=schema, text=text)


def build_example(task: str, text: str, obj: dict) -> dict:
    return {
        "prompt": build_prompt(task, text),
        "completion": json.dumps(obj, ensure_ascii=False, sort_keys=True),
    }
