"""Train/eval split of WebArena-Verified tasks that keeps every intent template, and every group of
near-identical templates, on one side, and the dataset rows of each side."""

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

SITES = ("shopping", "shopping_admin", "reddit")
# Tasks whose evaluator in webarena-verified 1.2.3 raises whatever the answer, so no episode on them can be scored.
UNJUDGEABLE_TASKS = (699, 700)
EVAL_FRACTION = 0.3
SEED = 0
# Two templates whose wording matches at least this closely are one group: a paraphrase of a training
# template in the eval set would be a near-duplicate.
TEMPLATE_SIMILARITY = 0.8

_PLACEHOLDER = re.compile(r"\{\{.*?\}\}")
_NON_WORD = re.compile(r"[^a-z0-9{} ]+")


def normalize_template(template: str) -> str:
    """Lower-case a template, reduce each placeholder to `{}` and drop punctuation."""
    text = _PLACEHOLDER.sub("{}", template.lower())
    return " ".join(_NON_WORD.sub(" ", text).split())


def select_tasks(tasks: list[dict], sites: tuple[str, ...] = SITES) -> list[dict]:
    """Return the tasks that run on exactly one of `sites`, without the `UNJUDGEABLE_TASKS`."""
    return [
        task
        for task in tasks
        if len(task["sites"]) == 1 and task["sites"][0] in sites and task["task_id"] not in UNJUDGEABLE_TASKS
    ]


def group_templates(tasks: list[dict], threshold: float = TEMPLATE_SIMILARITY) -> list[list[int]]:
    """Return template ids grouped by near-identical wording, each group and the list sorted."""
    wording = {}
    for task in tasks:
        wording.setdefault(task["intent_template_id"], normalize_template(task["intent_template"]))
    ids = sorted(wording)
    parent = {template_id: template_id for template_id in ids}

    def root(template_id: int) -> int:
        while parent[template_id] != template_id:
            parent[template_id] = parent[parent[template_id]]
            template_id = parent[template_id]
        return template_id

    for i, first in enumerate(ids):
        for second in ids[i + 1 :]:
            if SequenceMatcher(None, wording[first], wording[second]).ratio() >= threshold:
                parent[root(second)] = root(first)
    groups = defaultdict(list)
    for template_id in ids:
        groups[root(template_id)].append(template_id)
    return sorted(groups.values())


def _rank(seed: int, group: list[int]) -> str:
    return hashlib.sha256(f"{seed}:{group[0]}".encode()).hexdigest()


def split_tasks(tasks: list[dict], eval_fraction: float = EVAL_FRACTION, seed: int = SEED) -> dict[str, list[int]]:
    """Return sorted `train` and `eval` task ids.

    Whole template groups go to eval, in a seeded order, until each site holds at least `eval_fraction`
    of its tasks there. A group that spans sites counts toward the site most of its tasks run on.
    """
    by_template = defaultdict(list)
    for task in tasks:
        by_template[task["intent_template_id"]].append(task)
    by_site = defaultdict(list)
    for group in group_templates(tasks):
        members = [task for template_id in group for task in by_template[template_id]]
        sites = sorted({task["sites"][0] for task in members})
        home = max(sites, key=lambda site: sum(task["sites"][0] == site for task in members))
        by_site[home].append((group, members))
    split = {"train": [], "eval": []}
    for site in sorted(by_site):
        groups = sorted(by_site[site], key=lambda entry: _rank(seed, entry[0]))
        quota = math.ceil(eval_fraction * sum(len(members) for _, members in groups))
        held_out = 0
        for _, members in groups:
            side = "eval" if held_out < quota else "train"
            held_out += len(members) if side == "eval" else 0
            split[side].extend(task["task_id"] for task in members)
    return {side: sorted(ids) for side, ids in split.items()}


def build_rows(tasks: list[dict], task_ids: list[int]) -> list[dict]:
    """Return one dataset row per task id: the instruction as `prompt`, and what identifies the task."""
    by_id = {task["task_id"]: task for task in tasks}
    return [
        {
            "prompt": by_id[task_id]["intent"],
            "task_id": task_id,
            "site": by_id[task_id]["sites"][0],
            "intent_template_id": by_id[task_id]["intent_template_id"],
        }
        for task_id in task_ids
    ]


def is_read_only(task: dict) -> bool:
    """Whether the task asks to look something up or open a page, so that no rollout of it changes its site."""
    answer = next(check for check in task["eval"] if check["evaluator"] == "AgentResponseEvaluator")
    return answer["expected"]["task_type"] in ("retrieve", "navigate")


def build_split(tasks: list[dict], source_sha256: str) -> dict:
    """Return the split record of a task file's tasks, with the file's digest."""
    selected = select_tasks(tasks)
    return {
        "source": "https://github.com/ServiceNow/webarena-verified assets/dataset/webarena-verified.json",
        "source_sha256": source_sha256,
        "sites": list(SITES),
        "eval_fraction": EVAL_FRACTION,
        "seed": SEED,
        "template_similarity": TEMPLATE_SIMILARITY,
        **split_tasks(selected),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path, help="webarena-verified.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "split.json")
    parser.add_argument("--rows", type=Path, default=Path(__file__).parent / "data", help="directory of the rows")
    args = parser.parse_args()
    raw = args.tasks.read_bytes()
    tasks = json.loads(raw)
    split = build_split(tasks, hashlib.sha256(raw).hexdigest())
    args.output.write_text(json.dumps(split, indent=1) + "\n")
    args.rows.mkdir(parents=True, exist_ok=True)
    # The held-out side is the dataset's `test` split, which the trainer evaluates on.
    for name, side in (("train", "train"), ("test", "eval")):
        rows = build_rows(tasks, split[side])
        (args.rows / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    # The training tasks that leave their site as it was: concurrent rollouts of them cannot disturb each other.
    by_id = {task["task_id"]: task for task in tasks}
    rows = build_rows(tasks, [task_id for task_id in split["train"] if is_read_only(by_id[task_id])])
    (args.rows / "read_only").mkdir(exist_ok=True)
    (args.rows / "read_only" / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
