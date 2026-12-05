"""Supervised rows keep what Bro ran from the shortest solved episodes, and nothing from failed ones."""

import pytest

pytest.importorskip("bro.fast.dsl", reason="needs the Bro checkout on PYTHONPATH")

from bro_webarena.prompts import SYSTEM_PROMPT  # noqa: E402
from bro_webarena.sft_rows import action_lines, build_rows, select_episodes  # noqa: E402


def _episode(task_id, replies, success=True, invalid=False):
    turns = [{"prompt": f"prompt {i}", "reply": reply} for i, reply in enumerate(replies, 1)]
    return {"task_id": task_id, "success": success, "invalid": invalid, "steps": len(replies), "turns": turns}


def test_only_the_lines_bro_runs_are_kept_as_written():
    reply = 'I need to open Reports.\n<function=click 8\nclick 8\nnote "Q1 total is $5"\ndone retrieve [5]\nclick 9'
    assert action_lines(reply) == 'click 8\nnote "Q1 total is $5"\ndone retrieve [5]'
    assert action_lines("Let me think about this.") == ""
    assert action_lines("click 1\nclick 2\nclick 3\nclick 4") == "click 1\nclick 2\nclick 3"


def test_the_shortest_distinct_solved_episodes_of_each_task_are_selected():
    episodes = [
        _episode(1, ["click 1", "click 2", "done navigate ok"]),
        _episode(1, ["goto /x", "done navigate ok"]),
        _episode(1, ["goto /x", "done navigate ok"]),
        _episode(1, ["click 5", "done navigate ok"], success=False),
        _episode(2, ["done retrieve [1]"], invalid=True),
        _episode(3, ["read", "done retrieve [2]"]),
    ]
    selected = select_episodes(episodes, per_task=2)
    assert [(episode["task_id"], episode["steps"]) for episode in selected] == [(1, 2), (1, 3), (3, 2)]


def test_a_row_is_one_planner_call_and_a_turn_with_no_action_gives_none():
    rows = build_rows([_episode(7, ["I will look around.", "Opening it.\nclick 4", "done navigate ok"])])
    assert rows == [
        {
            "task_id": 7,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "prompt 2"},
                {"role": "assistant", "content": "click 4"},
            ],
        },
        {
            "task_id": 7,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "prompt 3"},
                {"role": "assistant", "content": "done navigate ok"},
            ],
        },
    ]
