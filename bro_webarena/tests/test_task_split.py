"""The split keeps templates and their paraphrases on one side, deterministically."""

import hashlib
import json
import os
from pathlib import Path

import pytest
from bro_webarena.task_split import (
    build_rows,
    build_split,
    group_templates,
    is_read_only,
    normalize_template,
    select_tasks,
    split_tasks,
)

SPLIT_PATH = Path(__file__).parent.parent / "split.json"


def _task(task_id: int, template_id: int, template: str, site: str = "shopping") -> dict:
    return {"task_id": task_id, "intent_template_id": template_id, "intent_template": template, "sites": [site]}


def _tasks() -> list[dict]:
    wordings = [
        "How much did I spend on {{item}} in {{year}}?",
        "How much did I spend on {{item}} during {{year}}",
        "Open the review page of {{product}}",
        "Add {{product}} to my wish list",
        "Tell me the name of the customer with the most orders",
        "List the top {{n}} search terms in my store",
        "Change the delivery address of my last order to {{address}}",
        "Reply to the latest post in {{forum}} with {{text}}",
    ]
    return [
        _task(10 * template_id + copy, template_id, wording)
        for template_id, wording in enumerate(wordings)
        for copy in range(5)
    ]


def test_placeholders_and_punctuation_do_not_separate_templates():
    assert normalize_template("How much did I spend on {{item}}?") == normalize_template(
        "how much did I spend on {{ thing }}"
    )


def test_select_tasks_drops_other_and_multi_site_tasks():
    tasks = [_task(1, 1, "a"), _task(2, 2, "b", site="gitlab"), {**_task(3, 3, "c"), "sites": ["shopping", "reddit"]}]
    assert [task["task_id"] for task in select_tasks(tasks)] == [1]


def test_select_tasks_drops_tasks_no_evaluator_can_score():
    assert select_tasks([_task(699, 1, "a"), _task(5, 1, "a")]) == [_task(5, 1, "a")]


def test_paraphrased_templates_form_one_group():
    assert [0, 1] in group_templates(_tasks())


def test_no_template_group_straddles_the_split():
    tasks = _tasks()
    split = split_tasks(tasks)
    side_of = {task_id: side for side, ids in split.items() for task_id in ids}
    assert sorted(side_of) == sorted(task["task_id"] for task in tasks)
    assert set(split["train"]).isdisjoint(split["eval"])
    template_of = {task["task_id"]: task["intent_template_id"] for task in tasks}
    for group in group_templates(tasks):
        assert len({side_of[task_id] for task_id in side_of if template_of[task_id] in group}) == 1


def test_split_holds_out_the_requested_share_and_is_seeded():
    tasks = _tasks()
    split = split_tasks(tasks, eval_fraction=0.3)
    assert 0.3 * len(tasks) <= len(split["eval"]) < len(tasks)
    assert split == split_tasks(list(reversed(tasks)), eval_fraction=0.3)
    assert any(split_tasks(tasks, seed=seed) != split for seed in range(1, 6))


@pytest.mark.skipif("WEBARENA_VERIFIED_TASKS" not in os.environ, reason="needs the WebArena-Verified task file")
def test_committed_split_and_rows_are_what_the_task_file_gives():
    raw = Path(os.environ["WEBARENA_VERIFIED_TASKS"]).read_bytes()
    tasks = json.loads(raw)
    split = build_split(tasks, hashlib.sha256(raw).hexdigest())
    assert json.loads(SPLIT_PATH.read_text()) == split
    for name, side in (("train", "train"), ("test", "eval")):
        lines = (SPLIT_PATH.parent / "data" / f"{name}.jsonl").read_text().splitlines()
        assert [json.loads(line) for line in lines] == build_rows(tasks, split[side])


def test_a_task_is_read_only_unless_it_asks_for_a_change():
    def task(operation):
        answer = {"evaluator": "AgentResponseEvaluator", "expected": {"task_type": operation}}
        return {"eval": [answer, {"evaluator": "NetworkEventEvaluator", "expected": {"url": "x"}}]}

    assert is_read_only(task("retrieve"))
    assert is_read_only(task("navigate"))
    assert not is_read_only(task("mutate"))


def test_rows_carry_the_instruction_and_the_task_id():
    task = {**_task(7, 3, "Open {{page}}", site="reddit"), "intent": "Open the wiki"}
    assert build_rows([task], [7]) == [
        {"prompt": "Open the wiki", "task_id": 7, "site": "reddit", "intent_template_id": 3}
    ]
