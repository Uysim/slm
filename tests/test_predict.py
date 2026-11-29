import json

import pytest

from slm_extract.predict import parse_output
from slm_extract.schemas import null_object


def test_valid_output_is_returned_as_dict():
    obj = null_object("job_posting")
    assert parse_output("job_posting", json.dumps(obj)) == obj


def test_invalid_json_raises_value_error():
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_output("job_posting", "{nope")


def test_schema_violation_raises_value_error():
    with pytest.raises(ValueError, match="schema"):
        parse_output("job_posting", json.dumps({"title": 5}))
