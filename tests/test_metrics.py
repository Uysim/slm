import json

from slm_extract.evaluate import aggregate, score
from slm_extract.schemas import null_object


def _gold():
    obj = null_object("receipt")
    obj["total"] = 25000
    obj["items"] = [{"name": "Nasi Goreng", "quantity": 1, "price": 25000}]
    return obj


def _score(pred, gold=None, task="receipt"):
    text = pred if isinstance(pred, str) else json.dumps(pred)
    return score(text, gold if gold is not None else _gold(), task)


def test_fenced_json_is_invalid():
    s = _score("```json\n" + json.dumps(_gold()) + "\n```")
    assert s == {"json_valid": 0.0, "schema_valid": 0.0, "exact_match": 0.0, "field_f1": 0.0}


def test_prose_prefixed_json_is_invalid():
    assert _score("Here is the JSON: " + json.dumps(_gold()))["json_valid"] == 0.0


def test_exact_object_scores_one():
    assert _score(_gold()) == {"json_valid": 1.0, "schema_valid": 1.0, "exact_match": 1.0, "field_f1": 1.0}


def test_case_and_whitespace_do_not_matter():
    pred = _gold()
    pred["items"][0]["name"] = "  nasi   goreng "
    assert _score(pred)["exact_match"] == 1.0


def test_list_order_does_not_matter():
    gold = _gold()
    gold["items"].append({"name": "Teh", "quantity": 2, "price": 5000})
    pred = json.loads(json.dumps(gold))
    pred["items"].reverse()
    assert _score(pred, gold)["exact_match"] == 1.0


def test_one_wrong_field_is_half_right():
    pred = _gold()
    pred["total"] = 26000
    s = _score(pred)
    assert s["exact_match"] == 0.0
    assert s["schema_valid"] == 1.0
    assert s["field_f1"] == 0.75  # 3 of 4 facts right: name, quantity, price; total wrong


def test_missing_fact_lowers_recall():
    pred = _gold()
    pred["items"] = []
    s = _score(pred)
    assert 0.0 < s["field_f1"] < 1.0 and s["exact_match"] == 0.0


def test_all_null_gold_and_prediction_scores_one():
    nothing = null_object("receipt")
    s = _score(nothing, nothing)
    assert s["field_f1"] == 1.0 and s["exact_match"] == 1.0


def test_hallucinated_value_on_empty_gold_scores_zero():
    pred = null_object("receipt")
    pred["total"] = 5
    s = _score(pred, null_object("receipt"))
    assert s["schema_valid"] == 1.0 and s["field_f1"] == 0.0 and s["exact_match"] == 0.0


def test_extra_key_is_json_valid_but_schema_invalid():
    pred = _gold()
    pred["notes"] = "x"
    s = _score(pred)
    assert s["json_valid"] == 1.0 and s["schema_valid"] == 0.0 and s["field_f1"] == 0.0


def test_non_object_json_is_schema_invalid():
    assert _score("[1, 2]")["schema_valid"] == 0.0


def test_aggregate_means_per_task_and_overall():
    rows = [
        {"task": "receipt", "json_valid": 1.0, "schema_valid": 1.0, "exact_match": 1.0, "field_f1": 1.0},
        {"task": "receipt", "json_valid": 1.0, "schema_valid": 0.0, "exact_match": 0.0, "field_f1": 0.0},
        {"task": "ingredients", "json_valid": 0.0, "schema_valid": 0.0, "exact_match": 0.0, "field_f1": 0.0},
    ]
    agg = aggregate(rows)
    assert agg["receipt"]["n"] == 2 and agg["receipt"]["field_f1"] == 0.5
    assert agg["ingredients"]["json_valid"] == 0.0
    assert agg["all"]["n"] == 3 and abs(agg["all"]["json_valid"] - 2 / 3) < 1e-9


# --- lenient view and subsetting --------------------------------------------

from slm_extract.evaluate import take, unfence  # noqa: E402


def test_unfence_removes_one_wrapping_fence():
    assert unfence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert unfence('```\n{"a": 1}\n```\n') == '{"a": 1}'


def test_unfence_leaves_bare_json_and_prose_alone():
    assert unfence('{"a": 1}') == '{"a": 1}'
    prose = 'Here you go:\n```json\n{"a": 1}\n```'
    assert unfence(prose) == prose  # only an exactly wrapped answer is unwrapped


def test_lenient_view_rescues_fenced_json_but_strict_does_not():
    text = "```json\n" + json.dumps(_gold()) + "\n```"
    assert score(text, _gold(), "receipt")["json_valid"] == 0.0
    assert score(unfence(text), _gold(), "receipt")["field_f1"] == 1.0


def test_take_interleaves_tasks():
    rows = [{"task": t, "i": i} for t in ("a", "b", "c") for i in range(5)]
    got = take(rows, 6)
    assert len(got) == 6
    assert sorted(r["task"] for r in got) == ["a", "a", "b", "b", "c", "c"]


def test_take_without_limit_returns_everything():
    rows = [{"task": "a"}, {"task": "b"}]
    assert take(rows, None) == rows


# --- entry-level partial credit ----------------------------------------------


def _ing(*entries):
    obj = null_object("ingredients")
    obj["ingredients"] = [dict(zip(("item", "quantity", "unit"), e)) for e in entries]
    return obj


def test_unit_plural_is_ignored():
    gold = _ing(("flour", 1, "cup"))
    assert score(json.dumps(_ing(("flour", 1, "cups"))), gold, "ingredients")["exact_match"] == 1.0


def test_wrong_quantity_keeps_partial_credit_for_name_and_unit():
    gold = _ing(("flour", 0.25, "cup"))
    s = score(json.dumps(_ing(("flour", 1, "cup"))), gold, "ingredients")
    assert s["exact_match"] == 0.0
    assert abs(s["field_f1"] - 2 / 3) < 1e-9  # item and unit right, quantity wrong


def test_wrong_item_name_gets_no_credit_for_that_entry():
    gold = _ing(("flour", 1, "cup"))
    assert score(json.dumps(_ing(("sugar", 1, "cup"))), gold, "ingredients")["field_f1"] == 0.0


def test_extra_predicted_entry_lowers_precision():
    gold = _ing(("flour", 1, "cup"))
    s = score(json.dumps(_ing(("flour", 1, "cup"), ("salt", None, None))), gold, "ingredients")
    assert 0.0 < s["field_f1"] < 1.0 and s["exact_match"] == 0.0
