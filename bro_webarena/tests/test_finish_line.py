"""A `done` line maps to the answer record WebArena-Verified scores, and a malformed one to none."""

import pytest
from bro_webarena.finish_line import OUTCOMES, parse_finish


def test_retrieve_carries_its_json_data():
    assert parse_finish('retrieve [{"name": "A", "count": 3}]') == {
        "task_type": "retrieve",
        "status": "SUCCESS",
        "retrieved_data": [{"name": "A", "count": 3}],
    }


def test_a_bare_value_is_a_one_item_list():
    assert parse_finish("retrieve 42")["retrieved_data"] == [42]
    assert parse_finish('retrieve "2023-03-11"')["retrieved_data"] == ["2023-03-11"]


@pytest.mark.parametrize("operation", ["mutate", "navigate", "retrieve"])
@pytest.mark.parametrize("word", sorted(OUTCOMES))
def test_outcome_words_set_the_status_and_no_data(operation, word):
    assert parse_finish(f"{operation} {word}") == {
        "task_type": operation,
        "status": OUTCOMES[word],
        "retrieved_data": None,
    }


@pytest.mark.parametrize(
    "text",
    ["", "retrieve", "mutate", "The price is $5", "purchase ok", "mutate [1]", "navigate done", 'retrieve ["a"'],
)
def test_malformed_lines_give_no_record(text):
    assert parse_finish(text) is None
