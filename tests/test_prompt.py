import json

from slm_extract.prompt import build_example, build_prompt
from slm_extract.schemas import null_object, validate


def test_prompt_contains_schema_name_and_text():
    prompt = build_prompt("receipt", "NASI GORENG 1 x 25.000 TOTAL 25.000")
    assert "receipt" in prompt
    assert "NASI GORENG 1 x 25.000 TOTAL 25.000" in prompt
    assert '"items"' in prompt  # schema keys are shown to the model


def test_prompt_is_deterministic():
    assert build_prompt("ingredients", "x") == build_prompt("ingredients", "x")


def test_completion_roundtrip_unicode():
    obj = null_object("job_posting")
    obj["title"] = "Café ñ 日本"
    ex = build_example("job_posting", "some text", obj)
    assert "Café ñ 日本" in ex["completion"]  # not \u-escaped
    assert json.loads(ex["completion"]) == obj
    assert validate("job_posting", json.loads(ex["completion"]))


def test_completion_keys_sorted_and_stable():
    obj = null_object("job_posting")
    ex1 = build_example("job_posting", "t", obj)
    ex2 = build_example("job_posting", "t", dict(reversed(list(obj.items()))))
    assert ex1["completion"] == ex2["completion"]


def test_example_has_prompt_and_completion_only():
    ex = build_example("ingredients", "t", null_object("ingredients"))
    assert set(ex) == {"prompt", "completion"}


def test_prompt_shows_an_empty_template_not_json_schema_notation():
    prompt = build_prompt("receipt", "x")
    assert '"type"' not in prompt and "properties" not in prompt
    assert '"items": [{"name": null, "price": null, "quantity": null}]' in prompt
    assert "null" in prompt


def test_prompt_keeps_text_marker_for_dedup():
    assert build_prompt("receipt", "ABC").endswith("Text:\nABC")


def test_prompt_states_value_types():
    p = build_prompt("receipt", "x")
    assert "plain JSON numbers" in p
    assert "no currency symbols" in p
    assert "no thousands separators" in p
    assert "unit" in p  # units belong in their own field, not in the quantity
