"""Reduces held-out eval outputs to one CSV row per episode, and prints each model's solved count per pass.

    python bro_webarena/eval_table.py --protocol A --model base qwen4-base-test-seed{1,2,3}.jsonl \
        --protocol B --model step20 step20.json --output competition/results/held_out.csv

A `.jsonl` is one pass of bro_webarena/drive.py, its seed read from the episodes; a `.json` is a
bro_webarena/evaluate.py report, whose samples are numbered as passes. Each `--model` takes the `--protocol` given
before it.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

FIELDS = ("protocol", "model", "pass", "task_id", "site", "success", "steps")


def drive_rows(path: Path, number: int) -> list[dict]:
    """One pass of drive.py; an unjudged episode counts as unsolved, as in the reported pass rates."""
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            episode = json.loads(line)
            rows.append(
                {"pass": number, "task_id": episode["task_id"], "site": episode.get("site", ""),
                 "success": int(bool(episode["success"]) and not episode.get("invalid")), "steps": episode["steps"]}
            )  # fmt: skip
    return rows


def evaluate_rows(path: Path) -> list[dict]:
    rows = []
    for example in json.loads(path.read_text()):
        for number, sample in enumerate(example["samples"], start=1):
            rows.append(
                {"pass": number, "task_id": example["id"], "site": example.get("group", ""),
                 "success": int(bool(sample["success"])), "steps": sample["stats"]["generations"]}
            )  # fmt: skip
    return rows


def parse(argv: list[str]) -> tuple[list[tuple[str, str, list[Path]]], Path]:
    """`[(protocol, model, files)]` from the repeated `--protocol P --model NAME FILE...` groups, and the output."""
    groups, protocol, output, index = [], None, None, 0
    while index < len(argv):
        flag = argv[index]
        if flag == "--protocol":
            protocol, index = argv[index + 1], index + 2
        elif flag == "--output":
            output, index = Path(argv[index + 1]), index + 2
        elif flag == "--model":
            if protocol is None:
                raise SystemExit("--model needs a --protocol before it")
            name, files, index = argv[index + 1], [], index + 2
            while index < len(argv) and not argv[index].startswith("--"):
                files.append(Path(argv[index]))
                index += 1
            groups.append((protocol, name, files))
        elif flag in ("-h", "--help"):
            raise SystemExit(__doc__)
        else:
            raise SystemExit(f"unknown argument {flag}")
    if output is None or not groups:
        raise SystemExit("needs --output and at least one --model")
    return groups, output


def main() -> None:
    groups, output = parse(sys.argv[1:])
    rows = []
    for protocol, name, files in groups:
        model_rows = []
        for number, path in enumerate(files, start=1):
            model_rows += drive_rows(path, number) if path.suffix == ".jsonl" else evaluate_rows(path)
        rows += [{"protocol": protocol, "model": name, **row} for row in model_rows]
        solved = defaultdict(int)
        for row in model_rows:
            solved[row["pass"]] += row["success"]
        episodes = len(model_rows)
        sys.stdout.write(
            f"{protocol} {name}: solved per pass {[solved[number] for number in sorted(solved)]}, "
            f"{100 * sum(solved.values()) / episodes:.1f}% of {episodes} episodes\n"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as out:
        writer = csv.DictWriter(out, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
