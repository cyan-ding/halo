"""The driver plays each task between a worker and a chat endpoint, records the outcome and summarizes."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from bro_webarena.drive import drive, parse_args, summarize


class _Server(BaseHTTPRequestHandler):
    """A worker and a chat endpoint in one: two prompts per episode, solved when the reply is a done line."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        state = self.server.state
        if self.path == "/v1/chat/completions":
            state["chat"].append({"body": body, "authorization": self.headers.get("Authorization")})
            last = body["messages"][-1]["content"]
            text = "done navigate ok" if last == "prompt 2" else "click 1"
            payload = {"choices": [{"message": {"content": text}}]}
            payload["usage"] = {"prompt_tokens": 100, "completion_tokens": 5}
        elif self.path == "/episodes":
            if body["task_id"] == 13:
                return self._send({"detail": "no such task"}, status=404)
            state["episodes"] += 1
            payload = {"episode_id": f"e{body['task_id']}", "system": "SYSTEM", "prompt": "prompt 1", "outcome": None}
        elif body["reply"] == "click 1":
            payload = {"episode_id": "e", "system": "SYSTEM", "prompt": "prompt 2", "outcome": None}
        else:
            outcome = {"success": True, "invalid": False, "detail": "", "steps": 2, "answer": "navigate ok"}
            payload = {"episode_id": "e", "system": "SYSTEM", "prompt": None, "outcome": outcome}
        self._send(payload)

    def _send(self, payload, status=200):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    http = ThreadingHTTPServer(("127.0.0.1", 0), _Server)
    http.state = {"chat": [], "episodes": 0}
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield http
    http.shutdown()


def _args(server, tmp_path, rows, *extra):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("".join(json.dumps(row) + "\n" for row in rows))
    url = f"http://127.0.0.1:{server.server_port}"
    base = ["--worker", url, "--base-url", f"{url}/v1", "--model", "planner", "--tasks", str(tasks)]
    return parse_args([*base, "--out", str(tmp_path / "out.jsonl"), *extra])


def test_an_episode_is_played_to_its_outcome_and_written(server, tmp_path):
    args = _args(server, tmp_path, [{"task_id": 375, "site": "shopping_admin"}], "--keep-turns")
    records = asyncio.run(drive(args))
    assert records == [json.loads(line) for line in args.out.read_text().splitlines()]
    record = records[0]
    assert (record["success"], record["invalid"], record["steps"]) == (True, False, 2)
    assert (record["prompt_tokens"], record["completion_tokens"]) == (200, 10)
    assert record["turns"] == [
        {"prompt": "prompt 1", "reply": "click 1"},
        {"prompt": "prompt 2", "reply": "done navigate ok"},
    ]


def test_the_endpoint_gets_bros_two_messages_greedy_with_thinking_closed(server, tmp_path, monkeypatch):
    monkeypatch.setenv("PLANNER_KEY", "k")
    asyncio.run(drive(_args(server, tmp_path, [{"task_id": 1}], "--api-key-env", "PLANNER_KEY", "--seed", "7")))
    request = server.state["chat"][0]
    assert request["authorization"] == "Bearer k"
    assert request["body"] == {
        "model": "planner",
        "messages": [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "prompt 1"}],
        "temperature": 0.0,
        "max_tokens": 400,
        "chat_template_kwargs": {"enable_thinking": False},
        "seed": 7,
    }


def test_a_task_the_worker_refuses_is_an_invalid_episode_and_the_rest_still_run(server, tmp_path):
    records = asyncio.run(drive(_args(server, tmp_path, [{"task_id": 13}, {"task_id": 2}])))
    assert [(record["task_id"], record["invalid"]) for record in records] == [(13, True), (2, False)]


def test_samples_and_limit_set_how_many_episodes_run(server, tmp_path):
    rows = [{"task_id": 1}, {"task_id": 2}, {"task_id": 3}]
    asyncio.run(drive(_args(server, tmp_path, rows, "--limit", "2", "--samples", "3")))
    assert server.state["episodes"] == 6


def test_the_summary_leaves_invalid_episodes_out_of_the_pass_rate():
    records = [
        {"site": "reddit", "success": True, "invalid": False, "steps": 4, "seconds": 10.0},
        {"site": "reddit", "success": False, "invalid": False, "steps": 25, "seconds": 90.0},
        {"site": "shopping", "success": True, "invalid": False, "steps": 6, "seconds": 20.0},
        {"site": "shopping", "success": False, "invalid": True, "steps": 0, "seconds": 1.0},
    ]
    assert summarize(records) == {
        "episodes": 4,
        "invalid": 1,
        "solved": 2,
        "pass_rate": 0.6667,
        "mean_steps": 11.67,
        "mean_steps_solved": 5,
        "median_seconds_solved": 15.0,
        "solved/reddit": "1/2",
        "solved/shopping": "1/1",
    }
