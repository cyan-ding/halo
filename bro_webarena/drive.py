"""Runs WebArena tasks through the worker with any OpenAI-compatible chat endpoint as Bro's planner, without Halo.

    python bro_webarena/drive.py --worker http://localhost:8010 --base-url http://127.0.0.1:8001/v1 \
        --model mlx-community/Qwen3.6-35B-A3B-4bit --tasks bro_webarena/data/test.jsonl --out results.jsonl

It serves what Halo's eval cannot reach: a hosted API, or the quantized build a laptop serves. Each line of `--out`
is one episode: its task, verdict, steps and token counts, and with `--keep-turns` every prompt and reply.
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

import httpx

# Bro's own sampling for its planner: greedy, replies of at most three action lines.
TEMPERATURE = 0.0
MAX_TOKENS = 400
MAX_STEPS = 25


async def complete(client: httpx.AsyncClient, args: argparse.Namespace, system: str, prompt: str) -> dict:
    """Return the endpoint's reply to one of Bro's prompts as `{"text", "prompt_tokens", "completion_tokens"}`."""
    body = {
        "model": args.model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        **json.loads(args.extra_body),
    }
    if args.seed is not None:
        body["seed"] = args.seed
    response = await client.post(f"{args.base_url.rstrip('/')}/chat/completions", json=body)
    response.raise_for_status()
    payload = response.json()
    usage = payload.get("usage") or {}
    return {
        "text": payload["choices"][0]["message"].get("content") or "",
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }


async def run_episode(
    worker: httpx.AsyncClient, model: httpx.AsyncClient, args: argparse.Namespace, row: dict
) -> dict:
    """Play one task to its outcome. A worker or endpoint failure is recorded as an invalid episode, not raised."""
    record = {"task_id": row["task_id"], "site": row.get("site"), "turns": [], "prompt_tokens": 0}
    record["completion_tokens"] = 0
    started = time.monotonic()
    episode_id = None
    try:
        turn = (await worker.post("/episodes", json={"task_id": row["task_id"], "max_steps": args.max_steps})).json()
        episode_id = turn["episode_id"]
        while turn["prompt"] is not None:
            prompt = turn["prompt"] + args.hints.get(row["task_id"], "")
            reply = await complete(model, args, args.system or turn["system"], prompt)
            record["prompt_tokens"] += reply["prompt_tokens"]
            record["completion_tokens"] += reply["completion_tokens"]
            if args.keep_turns:
                record["turns"].append({"prompt": turn["prompt"], "reply": reply["text"]})
            response = await worker.post(f"/episodes/{episode_id}/reply", json={"reply": reply["text"]})
            response.raise_for_status()
            turn = response.json()
        record.update(turn["outcome"])
    except (httpx.HTTPError, KeyError, ValueError) as error:
        record.update({"success": False, "invalid": True, "detail": f"{type(error).__name__}: {error}", "steps": 0})
        if episode_id is not None:
            await worker.delete(f"/episodes/{episode_id}")
    record["seconds"] = round(time.monotonic() - started, 1)
    return record


def summarize(records: list[dict]) -> dict:
    """Return the pass rate over judged episodes, steps and seconds on solved ones, and the count left unjudged."""
    judged = [record for record in records if not record["invalid"]]
    solved = [record for record in judged if record["success"]]
    summary = {
        "episodes": len(records),
        "invalid": len(records) - len(judged),
        "solved": len(solved),
        "pass_rate": round(len(solved) / len(judged), 4) if judged else None,
        "mean_steps": round(statistics.mean(record["steps"] for record in judged), 2) if judged else None,
        "mean_steps_solved": round(statistics.mean(record["steps"] for record in solved), 2) if solved else None,
        "median_seconds_solved": statistics.median(record["seconds"] for record in solved) if solved else None,
    }
    for site in sorted({record["site"] for record in judged if record["site"]}):
        on_site = [record for record in judged if record["site"] == site]
        summary[f"solved/{site}"] = f"{sum(record['success'] for record in on_site)}/{len(on_site)}"
    return summary


async def drive(args: argparse.Namespace) -> list[dict]:
    rows = [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    rows = (rows[: args.limit] if args.limit else rows) * args.samples
    headers = {}
    if args.api_key_env:
        headers["Authorization"] = f"Bearer {os.environ[args.api_key_env]}"
    limit = asyncio.Semaphore(args.concurrency)
    # No pooled connections: an episode's requests to either side are seconds apart, long enough for a proxy to
    # drop an idle one just as it is reused.
    fresh = httpx.Limits(max_keepalive_connections=0)
    async with (
        httpx.AsyncClient(base_url=args.worker.rstrip("/"), timeout=args.timeout, limits=fresh) as worker,
        httpx.AsyncClient(headers=headers, timeout=args.timeout, limits=fresh) as model,
    ):

        async def bounded(row: dict) -> dict:
            async with limit:
                record = await run_episode(worker, model, args, row)
            with args.out.open("a") as out:
                out.write(json.dumps(record) + "\n")
            return record

        return await asyncio.gather(*(bounded(row) for row in rows))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", required=True, help="address of a running bro_webarena.worker")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint, ending in /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", help="environment variable holding the endpoint's key")
    parser.add_argument("--tasks", type=Path, required=True, help="rows as bro_webarena.task_split writes them")
    parser.add_argument("--out", type=Path, required=True, help="JSONL of episodes; appended to")
    parser.add_argument("--limit", type=int, default=0, help="first N tasks only (0 = all)")
    parser.add_argument("--samples", type=int, default=1, help="episodes per task")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds per request")
    parser.add_argument(
        "--extra-body",
        default='{"chat_template_kwargs": {"enable_thinking": false}}',
        help="JSON merged into each chat request; the default closes the reasoning block, as Bro does",
    )
    parser.add_argument("--keep-turns", action="store_true", help="record every prompt and reply")
    parser.add_argument("--system-file", type=Path, help="system prompt sent in place of the worker's")
    parser.add_argument(
        "--hints", type=Path, help='JSONL of {"task_id", "hint"}: text appended to every prompt of that task'
    )
    args = parser.parse_args(argv)
    args.system = args.system_file.read_text() if args.system_file else None
    hints = args.hints.read_text().splitlines() if args.hints else []
    args.hints = {row["task_id"]: row["hint"] for row in map(json.loads, hints)}
    return args


def main() -> None:
    records = asyncio.run(drive(parse_args()))
    sys.stdout.write(json.dumps(summarize(records), indent=1) + "\n")


if __name__ == "__main__":
    main()
