from slm_extract.dedup import dedup, shingles


def _ex(text):
    return {"task": "ingredients", "prompt": f"Text:\n{text}", "completion": "{}"}


LONG = "two cups of all purpose flour sifted with one teaspoon of baking powder and a pinch of fine salt"


def test_shingles_normalize_case_and_whitespace():
    assert shingles("Hello   WORLD foo bar baz qux") == shingles("hello world foo bar baz qux")


def test_exact_duplicate_removed():
    assert dedup([_ex(LONG)], [_ex(LONG)]) == []


def test_near_duplicate_removed():
    near = LONG + " plus extra"
    assert dedup([_ex(near)], [_ex(LONG)], threshold=0.7) == []


def test_different_text_kept():
    other = "grilled salmon fillet with lemon butter sauce served beside steamed green beans and rice"
    kept = dedup([_ex(other)], [_ex(LONG)])
    assert len(kept) == 1


def test_short_text_uses_whole_text_so_exact_dupes_still_match():
    assert dedup([_ex("1 onion")], [_ex("1 Onion")]) == []
