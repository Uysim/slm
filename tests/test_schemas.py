import json

import pytest

from slm_extract.schemas import SCHEMAS, null_object, validate

TASKS = ["receipt", "job_posting", "product_listing", "ingredients"]


def test_four_domains_defined():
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
    obj = null_object("receipt")
    obj["total"] = "12.50"
    assert validate("receipt", obj) is False


def test_validate_rejects_non_dict():
    assert validate("receipt", ["not", "an", "object"]) is False


def test_receipt_items_validate():
    obj = null_object("receipt")
    obj["items"] = [{"name": "Café ñ", "quantity": 2, "price": 3.5}]
    assert validate("receipt", obj) is True
    obj["items"] = [{"name": "x", "quantity": 2}]  # price key missing
    assert validate("receipt", obj) is False


def test_ingredients_validate():
    obj = null_object("ingredients")
    obj["ingredients"] = [
        {"item": "carrots", "quantity": 1, "unit": "pound", "comment": "young ones"}
    ]
    assert validate("ingredients", obj) is True
    obj["ingredients"] = [{"item": "carrots", "quantity": "1"}]
    assert validate("ingredients", obj) is False


def test_job_salary_is_free_text():
    obj = null_object("job_posting")
    obj["salary"] = "$180,000 - $200,000"
    assert validate("job_posting", obj) is True


def test_null_object_lists_are_empty():
    assert null_object("receipt")["items"] == []
    assert null_object("ingredients")["ingredients"] == []


def test_unknown_task_raises():
    with pytest.raises(KeyError):
        validate("flight_plan", {})


def test_no_aviation_vocabulary_in_schemas():
    text = json.dumps(SCHEMAS).lower()
    for word in ("flight", "aircraft", "airline", "airport", "aviation", "pilot"):
        assert word not in text
