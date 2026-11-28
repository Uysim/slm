import json

import pytest

from slm_extract.convert import (
    cord_receipt_text,
    cord_to_example,
    is_eval,
    job_to_example,
    nyt_group_example,
    nyt_parse_phrase,
    parse_amount,
    parse_count,
    parse_quantity,
)
from slm_extract.schemas import validate

# --- numbers -----------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("75,000", 75000),
        ("58.000", 58000),
        ("-16,000", -16000),
        ("12.50", 12.5),
        ("0", 0),
        ("Rp 25.000", 25000),
        ("abc", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_amount(raw, expected):
    assert parse_amount(raw) == expected


@pytest.mark.parametrize(
    "raw, expected", [("x 1", 1), ("4", 4), ("x 3", 3), ("", None), ("abc", None), (None, None)]
)
def test_parse_count(raw, expected):
    assert parse_count(raw) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [("1$1/4", 1.25), ("1/2", 0.5), ("2", 2), ("½", 0.5), ("1$½", 1.5), ("1-2", None), ("some", None)],
)
def test_parse_quantity(raw, expected):
    assert parse_quantity(raw) == expected


# --- CORD receipts -----------------------------------------------------------

ROW1 = {
    "gt_parse": {
        "menu": [
            {"nm": "SPGTHY BOLOGNASE", "cnt": "1", "price": "58,000"},
            {"nm": "PEPPER AUS", "cnt": "1", "price": "165,000", "sub_nm": "WELL DONE"},
        ],
        "sub_total": {"subtotal_price": "503,000", "service_price": "25,150", "tax_price": "52,815"},
        "total": {"total_price": "580,965"},
    },
    "valid_line": [],
}

ROW2 = {
    "gt_parse": {
        "menu": [{"nm": "HAKAU UDANG", "cnt": "4", "price": "92,000"}],
        "sub_total": {"subtotal_price": "334,000"},
        "total": {
            "total_price": "334,000",
            "cashprice": "350,000",
            "changeprice": "-16,000",
            "menutype_cnt": "5",
            "menuqty_cnt": "16",
        },
    },
    "valid_line": [],
}


def _word(text, x, y, row_id):
    return {
        "text": text,
        "row_id": row_id,
        "is_key": 0,
        "quad": {"x1": x, "y1": y, "x2": x + 10, "y2": y, "x3": x + 10, "y3": y + 10, "x4": x, "y4": y + 10},
    }


def test_receipt_labels_row1():
    ex = cord_to_example(ROW1)
    obj = json.loads(ex["completion"])
    assert obj["items"][1] == {"name": "PEPPER AUS", "quantity": 1, "price": 165000}
    assert (obj["subtotal"], obj["service_charge"], obj["tax"], obj["total"]) == (
        503000,
        25150,
        52815,
        580965,
    )
    assert obj["discount"] is None and obj["cash_paid"] is None and obj["change"] is None


def test_receipt_cash_and_negative_change():
    obj = json.loads(cord_to_example(ROW2)["completion"])
    assert obj["cash_paid"] == 350000
    assert obj["change"] == -16000


def test_receipt_example_is_valid_and_has_task():
    ex = cord_to_example(ROW1)
    assert validate("receipt", json.loads(ex["completion"]))
    assert ex["task"] == "receipt"
    assert "receipt" in ex["prompt"]


def test_menu_single_object_becomes_one_item():
    row = {"gt_parse": {"menu": {"nm": "TEA", "cnt": "2", "price": "10,000"}, "total": {"total_price": "20,000"}}, "valid_line": []}
    obj = json.loads(cord_to_example(row)["completion"])
    assert obj["items"] == [{"name": "TEA", "quantity": 2, "price": 10000}]


def test_receipt_without_menu_or_total_is_skipped():
    assert cord_to_example({"gt_parse": {}, "valid_line": []}) is None


def test_receipt_text_orders_rows_top_to_bottom_and_words_left_to_right():
    valid_line = [
        {"words": [_word("92,000", 400, 100, 1), _word("HAKAU", 100, 100, 1)], "category": "menu.price", "group_id": 1},
        {"words": [_word("UDANG", 200, 100, 1)], "category": "menu.nm", "group_id": 1},
        {"words": [_word("92,000", 400, 150, 2), _word("TOTAL", 100, 150, 2)], "category": "total.total_price", "group_id": 2},
    ]
    assert cord_receipt_text(valid_line) == "HAKAU UDANG 92,000\nTOTAL 92,000"


def test_receipt_text_is_in_the_prompt():
    row = dict(ROW2)
    row["valid_line"] = [{"words": [_word("HAKAU", 10, 10, 1)], "category": "menu.nm", "group_id": 1}]
    assert "HAKAU" in cord_to_example(row)["prompt"]


# --- NYT ingredients ---------------------------------------------------------


def _nyt(tokens, labels, text=None):
    return {"input": text or " ".join(tokens), "display_input": text or " ".join(tokens), "tokens": tokens, "label": labels}


def test_nyt_phrase_ignores_comment_tokens():
    rec = _nyt(
        ["1", "medium-size", "onion", ",", "peeled", "and", "chopped"],
        ["B-QTY", "B-COMMENT", "B-NAME", "B-COMMENT", "I-COMMENT", "I-COMMENT", "I-COMMENT"],
    )
    assert nyt_parse_phrase(rec) == {"item": "onion", "quantity": 1, "unit": None}


def test_nyt_phrase_mixed_number_and_unit():
    rec = _nyt(["1$1/4", "cups", "butternut", "squash"], ["B-QTY", "B-UNIT", "B-NAME", "I-NAME"])
    assert nyt_parse_phrase(rec) == {"item": "butternut squash", "quantity": 1.25, "unit": "cups"}


def test_nyt_phrase_without_name_is_dropped():
    assert nyt_parse_phrase(_nyt(["1", "cup"], ["B-QTY", "B-UNIT"])) is None


def test_nyt_phrase_without_quantity_has_null_quantity():
    rec = _nyt(["salt"], ["B-NAME"])
    assert nyt_parse_phrase(rec)["quantity"] is None


def test_nyt_group_example():
    recs = [
        _nyt(["1", "onion"], ["B-QTY", "B-NAME"], "1 onion"),
        _nyt(["2", "cups", "flour"], ["B-QTY", "B-UNIT", "B-NAME"], "2 cups flour"),
    ]
    ex = nyt_group_example(recs)
    assert ex["task"] == "ingredients"
    assert "1 onion\n2 cups flour" in ex["prompt"]
    obj = json.loads(ex["completion"])
    assert [i["item"] for i in obj["ingredients"]] == ["onion", "flour"]
    assert validate("ingredients", obj)


def test_nyt_group_skips_unparseable_phrases_but_keeps_text_aligned():
    recs = [_nyt(["1", "cup"], ["B-QTY", "B-UNIT"], "1 cup"), _nyt(["1", "egg"], ["B-QTY", "B-NAME"], "1 egg")]
    ex = nyt_group_example(recs)
    assert "1 cup" not in ex["prompt"].split("Text:")[1]  # unparseable phrase left out of the text too
    assert [i["item"] for i in json.loads(ex["completion"])["ingredients"]] == ["egg"]


# --- job postings ------------------------------------------------------------

JOB = {
    "instruction": "Extract all job fields as JSON object.",
    "input": (
        "# Job Position\n**Position:** Platform Engineer\n\n**Company:** DATAECONOMY\n\n"
        "**Location:** Charlotte, NC\n\n**Work Type:** Full-time\n\n---\n\n## Job Description\n\n"
        "Role: Platform engineerLocation: Charlotte, NC/ Tampa, FLFull time roleexperience: 9+yrs"
    ),
    "output": json.dumps(
        {
            "job_title": "Platform Engineer",
            "company": "DATAECONOMY",
            "location": "Charlotte, NC",
            "work_type": "Full-time",
            "description": "Role: ...",
            "experience_level": "9+ years",
            "salary": "",
        }
    ),
}


def test_job_with_header_keeps_all_gold_and_maps_keys():
    ex = job_to_example(JOB, keep_header=True)
    obj = json.loads(ex["completion"])
    assert obj["title"] == "Platform Engineer" and obj["company"] == "DATAECONOMY"
    assert "description" not in obj
    assert "**Position:**" in ex["prompt"]
    assert validate("job_posting", obj)


def test_job_without_header_strips_it_and_nulls_unsupported_fields():
    ex = job_to_example(JOB, keep_header=False)
    assert "**Position:**" not in ex["prompt"] and "DATAECONOMY" not in ex["prompt"]
    obj = json.loads(ex["completion"])
    assert obj["title"] == "Platform Engineer"  # appears case-insensitively in the description
    assert obj["location"] == "Charlotte, NC"
    assert obj["work_type"] == "Full-time"  # "Full time" matches after hyphen normalization
    assert obj["company"] is None  # not stated in the description text
    assert set(obj) == {"title", "company", "location", "work_type"}


def test_job_without_header_needs_two_supported_fields():
    rec = {
        "instruction": "",
        "input": (
            "# Job Position\n**Position:** Platform Engineer\n\n**Company:** ACME\n\n"
            "**Location:** Austin, TX\n\n**Work Type:** Contract\n\n---\n\n## Job Description\n\n"
            "We are hiring a platform engineer to build things."
        ),
        "output": json.dumps(
            {"job_title": "Platform Engineer", "company": "ACME", "location": "Austin, TX", "work_type": "Contract"}
        ),
    }
    assert job_to_example(rec, keep_header=False) is None  # only the title is stated
    assert job_to_example(rec, keep_header=True) is not None


def test_job_bad_output_json_is_skipped():
    assert job_to_example({"instruction": "", "input": "x", "output": "not json"}, keep_header=True) is None


# --- split -------------------------------------------------------------------


def test_is_eval_is_deterministic_and_roughly_proportional():
    keys = [f"text {i}" for i in range(2000)]
    first = [is_eval(k, 0.1, seed=42) for k in keys]
    assert first == [is_eval(k, 0.1, seed=42) for k in keys]
    assert 100 < sum(first) < 300
