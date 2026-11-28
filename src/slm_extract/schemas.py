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


def _nullable_enum(values: list[str]) -> dict:
    return {"enum": [*values, None]}


SCHEMAS: dict[str, dict] = {
    "invoice": _object(
        {
            "vendor": _STR,
            "invoice_number": _STR,
            "date": _STR,
            "currency": _STR,
            "total": _NUM,
            "tax": _NUM,
            "line_items": _array_of(
                _object({"description": _STR, "quantity": _NUM, "unit_price": _NUM})
            ),
        }
    ),
    "job_posting": _object(
        {
            "title": _STR,
            "company": _STR,
            "location": _STR,
            "employment_type": _STR,
            "salary_min": _NUM,
            "salary_max": _NUM,
            "salary_currency": _STR,
            "skills": _array_of({"type": "string"}),
        }
    ),
    "product_listing": _object(
        {
            "name": _STR,
            "brand": _STR,
            "price": _NUM,
            "currency": _STR,
            "color": _STR,
            "size": _STR,
            "condition": _STR,
            "features": _array_of({"type": "string"}),
        }
    ),
    "recipe": _object(
        {
            "title": _STR,
            "servings": _INT,
            "prep_minutes": _INT,
            "cook_minutes": _INT,
            "ingredients": _array_of(
                _object({"item": _STR, "quantity": _NUM, "unit": _STR})
            ),
            "steps": _array_of({"type": "string"}),
        }
    ),
    "event": _object(
        {
            "name": _STR,
            "date": _STR,
            "start_time": _STR,
            "end_time": _STR,
            "venue": _STR,
            "city": _STR,
            "organizer": _STR,
            "price": _NUM,
        }
    ),
    "support_ticket": _object(
        {
            "customer_name": _STR,
            "product": _STR,
            "issue_summary": _STR,
            "category": _STR,
            "priority": _nullable_enum(["low", "medium", "high", "urgent"]),
            "order_id": _STR,
            "requested_action": _STR,
        }
    ),
}

_VALIDATORS = {name: Draft202012Validator(schema) for name, schema in SCHEMAS.items()}


def null_object(task: str) -> dict:
    """The valid "nothing found" output: every field null, lists empty."""
    props = SCHEMAS[task]["properties"]
    return {k: ([] if v.get("type") == "array" else None) for k, v in props.items()}


def validate(task: str, obj: object) -> bool:
    """True iff obj conforms to the task's schema. Unknown task -> KeyError."""
    return _VALIDATORS[task].is_valid(obj)
