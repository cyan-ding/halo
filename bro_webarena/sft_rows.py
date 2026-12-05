"""Supervised rows from recorded episodes: the turns of the shortest solved episodes of each task.

    python bro_webarena/sft_rows.py rollouts.jsonl --output rows.jsonl

Each row is one planner call: Bro's system prompt, the prompt of that turn, and the action lines Bro ran from the
reply. Lines Bro ignored (prose, a call in another format) are left out of the target.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from bro.fast.dsl import parse_line

from bro_webarena.prompts import SYSTEM_PROMPT

# Bro runs at most this many actions of a reply, and nothing after a done line.
MAX_ACTIONS = 3
EPISODES_PER_TASK = 3


def action_lines(reply: str) -> str:
    """Return the lines of `reply` that Bro would run, as it wrote them; empty when it would run none."""
    kept = []
    for line in reply.splitlines():
        action = parse_line(line)
        if action is None:
            continue
        kept.append(line.strip())
        if action.name == "done" or len(kept) == MAX_ACTIONS:
            break
    return "\n".join(kept)


def select_episodes(episodes: list[dict], per_task: int = EPISODES_PER_TASK) -> list[dict]:
    """Return, per task, its `per_task` shortest solved episodes that differ in what the planner did."""
    solved = defaultdict(list)
    for episode in episodes:
        if episode["success"] and not episode["invalid"] and episode["turns"]:
            solved[episode["task_id"]].append(episode)
    selected = []
    for task_id in sorted(solved):
        seen = set()
        for episode in sorted(solved[task_id], key=lambda episode: episode["steps"]):
            actions = tuple(action_lines(turn["reply"]) for turn in episode["turns"])
            if actions not in seen and len(seen) < per_task:
                seen.add(actions)
                selected.append(episode)
    return selected


def build_rows(episodes: list[dict]) -> list[dict]:
    """Return one chat row per turn of `episodes` whose reply held an action Bro ran."""
    rows = []
    for episode in episodes:
        for turn in episode["turns"]:
            target = action_lines(turn["reply"])
            if target:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": turn["prompt"]},
                    {"role": "assistant", "content": target},
                ]
                rows.append({"messages": messages, "task_id": episode["task_id"]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "rollouts", type=Path, nargs="+", help="episodes written by bro_webarena/drive.py --keep-turns"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-task", type=int, default=EPISODES_PER_TASK)
    args = parser.parse_args()
    episodes = [json.loads(line) for path in args.rollouts for line in path.read_text().splitlines() if line.strip()]
    rows = build_rows(select_episodes(episodes, args.per_task))
    args.output.write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
