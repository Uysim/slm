import json

import pytest

from slm_extract.schemas import SCHEMAS, null_object, validate

TASKS = ["invoice", "job_posting", "product_listing", "recipe", "event", "support_ticket"]


def test_six_domains_defined():
    assert sorted(SCHEMAS) == sorted(TASKS)


@pytest.mark.parametrize("task", TASKS)
def test_validate_accepts_empty_fields(task):
    assert validate(task, null_object(task)) is True


@pytest.mark.parametrize("task", TASKS)
def test_validate_rejects_extra_key(task):
    obj = null_object(task)
    obj["unexpected"] = "x"
    assert validate(task, obj) is False


@pytest.mark.parametrize("task", TASKS)
def test_validate_rejects_missing_key(task):
    obj = null_object(task)
    obj.pop(next(iter(obj)))
    assert validate(task, obj) is False


def test_validate_rejects_wrong_type():
    obj = null_object("invoice")
    obj["total"] = "12.50"
    assert validate("invoice", obj) is False


def test_validate_rejects_non_dict():
    assert validate("invoice", ["not", "an", "object"]) is False


def test_priority_enum():
    obj = null_object("support_ticket")
    obj["priority"] = "urgent"
    assert validate("support_ticket", obj) is True
    obj["priority"] = "whenever"
    assert validate("support_ticket", obj) is False


def test_nested_line_items_validate():
    obj = null_object("invoice")
    obj["line_items"] = [{"description": "Café ñ", "quantity": 2, "unit_price": 3.5}]
    assert validate("invoice", obj) is True
    obj["line_items"] = [{"description": "x", "quantity": 2}]
    assert validate("invoice", obj) is False


def test_unknown_task_raises():
    with pytest.raises(KeyError):
        validate("flight_plan", {})


def test_no_aviation_vocabulary_in_schemas():
    text = json.dumps(SCHEMAS).lower()
    for word in ("flight", "aircraft", "airline", "airport", "aviation", "pilot"):
        assert word not in text
