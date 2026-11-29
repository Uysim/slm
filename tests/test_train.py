import json

from slm_extract.train import collate, encode_example, load_rows, lr_at


class FakeTok:
    eos_token = "<E>"
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False and add_generation_prompt is True and enable_thinking is False
        return "U:" + messages[0]["content"] + "|A:"

    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": [ord(c) for c in text]}


def test_labels_mask_prompt_and_train_on_completion_plus_eos():
    ex = encode_example(FakeTok(), "hi", "{}", max_len=100)
    n_prompt = len("U:hi|A:")
    assert ex["input_ids"][:n_prompt] == [ord(c) for c in "U:hi|A:"]
    assert ex["labels"][:n_prompt] == [-100] * n_prompt
    assert ex["labels"][n_prompt:] == ex["input_ids"][n_prompt:]
    assert len(ex["input_ids"]) == n_prompt + len("{}<E>")


def test_too_long_example_is_dropped_not_truncated():
    assert encode_example(FakeTok(), "x" * 50, "{}", max_len=20) is None


def test_collate_right_pads_and_masks():
    a = {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}
    b = {"input_ids": [4], "labels": [4]}
    out = collate([a, b], pad_id=0)
    assert out["input_ids"] == [[1, 2, 3], [4, 0, 0]]
    assert out["labels"] == [[-100, 2, 3], [4, -100, -100]]
    assert out["attention_mask"] == [[1, 1, 1], [1, 0, 0]]


def test_load_rows_is_deterministic_shuffled_and_limited(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(json.dumps({"prompt": str(i), "completion": "{}", "task": "x"}) for i in range(50)))
    a = load_rows(str(p), limit=10, seed=1)
    b = load_rows(str(p), limit=10, seed=1)
    assert a == b and len(a) == 10
    assert [r["prompt"] for r in a] != [str(i) for i in range(10)]


def test_lr_schedule_warmup_then_cosine_to_zero():
    assert lr_at(0, total=100, warmup=10, peak=1.0) == 0.1
    assert lr_at(9, total=100, warmup=10, peak=1.0) == 1.0
    assert 0.4 < lr_at(55, total=100, warmup=10, peak=1.0) < 0.6
    assert lr_at(100, total=100, warmup=10, peak=1.0) == 0.0
