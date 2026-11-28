"""JSON Schemas for the six extraction domains.

Every property is required and nullable, so "nothing found" is the valid
all-null object and the model never has to invent a value. Unknown keys are
rejected (additionalProperties: false).
"""

from __future__ import annotations

from jsonschema import Draft202012Validator

_STR = {"type": ["string", "null"]}
_NUM = {"type": ["number", "null"]}
_INT = {"type": ["integer", "null"]}


def _array_of(item: dict) -> dict:
    return {"type": "array", "items": item}


def _object(props: dict) -> dict:
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


SCHEMAS: dict[str, dict] = {
    # Field names follow the public datasets they are converted from (CORD,
    # HelixCipher job data, NYT ingredient tagger, OA-Mine/MAVE-style products).
    "receipt": _object(
        {
            "items": _array_of(_object({"name": _STR, "quantity": _NUM, "price": _NUM})),
            "subtotal": _NUM,
            "tax": _NUM,
            "service_charge": _NUM,
            "discount": _NUM,
            "total": _NUM,
            "cash_paid": _NUM,
            "change": _NUM,
        }
    ),
    "job_posting": _object(
        {
            "title": _STR,
            "company": _STR,
            "location": _STR,
            "work_type": _STR,
        }
    ),
    # Provisional: final fields are fixed once the product dataset is chosen.
    "product_listing": _object(
        {
            "brand": _STR,
            "model_name": _STR,
            "color": _STR,
            "size": _STR,
            "material": _STR,
            "net_content": _STR,
            "pack_size": _STR,
        }
    ),
    "ingredients": _object(
        {
            "ingredients": _array_of(
                _object({"item": _STR, "quantity": _NUM, "unit": _STR})
            ),
        }
    ),
}

_VALIDATORS = {name: Draft202012Validator(schema) for name, schema in SCHEMAS.items()}


def null_object(task: str) -> dict:
    """The valid "nothing found" output: every field null, lists empty."""
    props = SCHEMAS[task]["properties"]
    return {k: ([] if v.get("type") == "array" else None) for k, v in props.items()}


def skeleton(task: str) -> dict:
    """Empty template shown in prompts: nulls, and one example entry for lists of objects."""
    out: dict = {}
    for key, prop in SCHEMAS[task]["properties"].items():
        if prop.get("type") == "array":
            item = prop["items"]
            out[key] = [{k: None for k in item["properties"]}] if item.get("type") == "object" else []
        else:
            out[key] = None
    return out


def validate(task: str, obj: object) -> bool:
    """True iff obj conforms to the task's schema. Unknown task -> KeyError."""
    return _VALIDATORS[task].is_valid(obj)
