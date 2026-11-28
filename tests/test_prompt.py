import json

from slm_extract.prompt import build_example, build_prompt
from slm_extract.schemas import null_object, validate


def test_prompt_contains_schema_name_and_text():
    prompt = build_prompt("invoice", "ACME GmbH total 12,50 EUR")
    assert "invoice" in prompt
    assert "ACME GmbH total 12,50 EUR" in prompt
    assert '"vendor"' in prompt  # schema keys are shown to the model


def test_prompt_is_deterministic():
    assert build_prompt("recipe", "x") == build_prompt("recipe", "x")


def test_completion_roundtrip_unicode():
    obj = null_object("event")
    obj["name"] = "Café ñ 日本"
    ex = build_example("event", "some text", obj)
    assert "Café ñ 日本" in ex["completion"]  # not \u-escaped
    assert json.loads(ex["completion"]) == obj
    assert validate("event", json.loads(ex["completion"]))


def test_completion_keys_sorted_and_compact_stable():
    obj = null_object("event")
    ex1 = build_example("event", "t", obj)
    ex2 = build_example("event", "t", dict(reversed(list(obj.items()))))
    assert ex1["completion"] == ex2["completion"]


def test_example_has_prompt_and_completion_only():
    ex = build_example("recipe", "t", null_object("recipe"))
    assert set(ex) == {"prompt", "completion"}
