"""Scoring separates a wrong answer from an episode nobody can judge."""

import json

import pytest

pytest.importorskip("webarena_verified")

from bro_webarena.scoring import Scorer  # noqa: E402
from bro_webarena.sites import load_sites  # noqa: E402

# Task 338 asks for a date; task 22 expects "not found" and takes no data; task 700's evaluator raises on anything.
RETRIEVE_TASK, NOT_FOUND_TASK, BROKEN_TASK = 338, 22, 700


@pytest.fixture(scope="module")
def scorer():
    return Scorer(load_sites())


@pytest.fixture
def trace(tmp_path):
    request = {"method": "GET", "url": "http://localhost:7770/", "headers": [{"name": "accept", "value": "text/html"}]}
    response = {"status": 200, "headers": [], "redirectURL": "", "content": {}}
    path = tmp_path / "trace.har"
    path.write_text(json.dumps({"log": {"version": "1.2", "entries": [{"request": request, "response": response}]}}))
    return path


def test_the_right_answer_succeeds_and_a_wrong_one_fails(scorer, trace):
    assert scorer.score(RETRIEVE_TASK, 'retrieve ["2022-12-04"]', trace).success
    wrong = scorer.score(RETRIEVE_TASK, 'retrieve ["2022-12-05"]', trace)
    assert (wrong.success, wrong.invalid) == (False, False)


def test_no_answer_and_a_malformed_one_fail(scorer, trace):
    for answer in (None, "the date is 2022-12-04"):
        score = scorer.score(RETRIEVE_TASK, answer, trace)
        assert (score.success, score.invalid) == (False, False)


def test_an_answer_the_evaluator_raises_on_is_a_failure_not_an_unjudged_episode(scorer, trace):
    assert scorer.score(NOT_FOUND_TASK, "retrieve not_found", trace).success
    score = scorer.score(NOT_FOUND_TASK, 'retrieve ["badkat"]', trace)
    assert (score.success, score.invalid) == (False, False)


def test_a_task_whose_evaluator_raises_on_anything_is_unjudged(scorer, trace):
    assert scorer.score(BROKEN_TASK, "mutate ok", trace).invalid
    assert scorer.score(BROKEN_TASK, None, trace).invalid


def test_an_empty_trace_is_unjudged(scorer, tmp_path):
    path = tmp_path / "empty.har"
    path.write_text(json.dumps({"log": {"entries": []}}))
    assert scorer.score(RETRIEVE_TASK, 'retrieve ["2022-12-04"]', path).invalid
