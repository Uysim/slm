import json

import pytest

from slm_extract.schemas import SCHEMAS, null_object, skeleton, validate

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
    obj["ingredients"] = [{"item": "carrots", "quantity": 1, "unit": "pound"}]
    assert validate("ingredients", obj) is True
    obj["ingredients"] = [{"item": "carrots", "quantity": "1", "unit": None}]
    assert validate("ingredients", obj) is False
    obj["ingredients"] = [{"item": "carrots", "quantity": 1, "unit": None, "comment": "x"}]
    assert validate("ingredients", obj) is False  # comment is no longer part of the schema


def test_job_posting_has_four_fields():
    assert set(null_object("job_posting")) == {"title", "company", "location", "work_type"}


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


@pytest.mark.parametrize("task", TASKS)
def test_skeleton_is_valid_and_all_null(task):
    sk = skeleton(task)
    assert validate(task, sk) is True
    assert set(sk) == set(null_object(task))


def test_skeleton_shows_one_example_entry_for_object_lists():
    assert skeleton("receipt")["items"] == [{"name": None, "quantity": None, "price": None}]
    assert skeleton("ingredients")["ingredients"] == [{"item": None, "quantity": None, "unit": None}]
