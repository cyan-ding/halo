"""The Halo environment relays the worker's prompts, shows the engine only the newest one, and grades from the
worker's outcome. A scripted HTTP server stands in for the worker. Runs in the Halo image."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("halo.environments.environment_base", reason="needs the Halo image")

from bro_webarena.environment import ENVIRONMENT_TYPE, TASK_ID_KEY, BroWebArenaEnvironment  # noqa: E402

from halo.configs.grpo_environmental import EnvironmentConfig  # noqa: E402
from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY, SOLVE_RATE_KEY  # noqa: E402
from halo.environments.registry import build_environment  # noqa: E402

SOLVED = {"success": True, "invalid": False, "detail": "", "steps": 3, "answer": "navigate ok"}
UNSOLVED = {**SOLVED, "success": False}
UNANSWERED = {**UNSOLVED, "answer": None}
SITE_DOWN = {
    "success": False,
    "invalid": True,
    "detail": "the browser recorded no request",
    "steps": 1,
    "answer": None,
}


class _Worker(BaseHTTPRequestHandler):
    """Answers `prompts_before_outcome` replies with a prompt, then the scripted outcome; records what it was sent."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        script = self.server.script
        script["requests"].append((self.path, body))
        if self.path == "/episodes":
            turn = {"episode_id": "e1", "system": "SYSTEM", "prompt": "prompt 1", "outcome": None}
        elif len(script["requests"]) - 1 <= script["prompts_before_outcome"]:
            turn = {"episode_id": "e1", "system": "SYSTEM", "prompt": f"prompt {len(script['requests'])}"}
            turn["outcome"] = None
        else:
            turn = {"episode_id": "e1", "system": "SYSTEM", "prompt": None, "outcome": script["outcome"]}
        self._send(turn)

    def do_GET(self):
        self._send({"status": "ok"})

    def do_DELETE(self):
        self.server.script["requests"].append((self.path, "DELETE"))
        self._send(None)

    def _send(self, payload):
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def worker():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Worker)
    server.script = {"requests": [], "prompts_before_outcome": 0, "outcome": SOLVED}
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


def _env(worker, **kwargs) -> BroWebArenaEnvironment:
    return BroWebArenaEnvironment(worker_url=f"http://127.0.0.1:{worker.server_port}", **kwargs)


def _play(env, replies, contexts=None):
    """Run one episode on one event loop: the environment's HTTP client belongs to the loop that first used it."""

    async def run():
        ids, first = await env.reset_async(["Go to the theme page"], [{TASK_ID_KEY: 375}])
        steps = [first[0]]
        for i, reply in enumerate(replies):
            steps.append((await env.step_async(ids, [reply], [(contexts or {}).get(i, {})]))[0])
        return ids, steps

    return asyncio.run(run())


@pytest.mark.cpu
def test_the_name_resolves_through_the_registry(worker):
    config = EnvironmentConfig(
        environment_type=ENVIRONMENT_TYPE,
        environment_kwargs={"worker_url": f"http://127.0.0.1:{worker.server_port}"},
    )
    assert isinstance(build_environment(ENVIRONMENT_TYPE, config.to_env_config()), BroWebArenaEnvironment)


@pytest.mark.cpu
def test_reset_opens_the_rows_task_and_shows_bros_first_prompt(worker):
    _, steps = _play(_env(worker), [])
    assert worker.script["requests"] == [("/episodes", {"task_id": 375, "max_steps": 25})]
    assert [(m["role"], m["content"]) for m in steps[0].observation] == [("system", "SYSTEM"), ("user", "prompt 1")]


@pytest.mark.cpu
def test_each_turn_shows_only_the_newest_prompt_while_the_trajectory_keeps_them_all(worker):
    worker.script["prompts_before_outcome"] = 1
    _, steps = _play(_env(worker), ["click 3"])
    assert [(m["role"], m["content"]) for m in steps[1].observation] == [("system", "SYSTEM"), ("user", "prompt 2")]
    assert [m.role for m in steps[1].trajectory.messages] == ["system", "user", "assistant", "user"]
    assert not steps[1].done


@pytest.mark.cpu
def test_a_solved_episode_pays_the_objective_less_its_steps(worker):
    env = _env(worker, step_penalty=0.02)
    _, steps = _play(env, ["done navigate ok"])
    trajectory = steps[-1].trajectory
    assert steps[-1].done and not steps[-1].truncated
    assert trajectory.total_reward == pytest.approx(1.0 - 0.02 * SOLVED["steps"])
    metrics = env.rollout_metrics(trajectory)
    assert metrics[SOLVE_RATE_KEY] == 1.0
    assert metrics["episode/steps"] == 3.0


@pytest.mark.cpu
@pytest.mark.parametrize("steps_taken", [1, 20])
def test_an_unsolved_episode_scores_zero_at_any_length(worker, steps_taken):
    worker.script["outcome"] = {**UNSOLVED, "steps": steps_taken}
    env = _env(worker)
    _, steps = _play(env, ["done navigate ok"])
    assert steps[-1].trajectory.total_reward == 0.0
    assert env.rollout_metrics(steps[-1].trajectory)[SOLVE_RATE_KEY] == 0.0


@pytest.mark.cpu
def test_a_wrong_answer_costs_the_penalty_and_running_out_of_steps_does_not(worker):
    env = _env(worker, wrong_answer_penalty=0.1)
    worker.script["outcome"] = UNSOLVED
    _, steps = _play(env, ["done navigate ok"])
    assert steps[-1].trajectory.total_reward == pytest.approx(-0.1)
    worker.script["outcome"] = UNANSWERED
    worker.script["requests"].clear()
    _, steps = _play(env, ["click 1"])
    assert steps[-1].trajectory.total_reward == 0.0


@pytest.mark.cpu
def test_repeats_past_the_free_ones_cost_up_to_the_cap(worker):
    worker.script["outcome"] = UNANSWERED
    worker.script["prompts_before_outcome"] = 5
    env = _env(worker, repeat_penalty=0.02, max_repeat_cost=0.03)
    _, steps = _play(env, ["click 3"] * 6)
    # Six identical replies are three past the three free ones: 0.06, capped at 0.03.
    assert steps[-1].trajectory.total_reward == pytest.approx(-0.03)


@pytest.mark.cpu
def test_running_out_of_steps_is_a_truncated_episode(worker):
    worker.script["outcome"] = UNANSWERED
    _, steps = _play(_env(worker), ["scroll down"])
    assert steps[-1].done and steps[-1].truncated


@pytest.mark.cpu
def test_an_unjudged_episode_is_invalid_and_reports_no_verdict(worker):
    worker.script["outcome"] = SITE_DOWN
    env = _env(worker)
    _, steps = _play(env, ["click 1"])
    trajectory = steps[-1].trajectory
    assert trajectory.info[EPISODE_INVALID_KEY] is True
    assert trajectory.total_reward == 0.0
    assert SOLVE_RATE_KEY not in env.rollout_metrics(trajectory)


@pytest.mark.cpu
def test_a_reply_the_engine_cut_reaches_bro_empty(worker):
    worker.script["prompts_before_outcome"] = 1
    _play(_env(worker), ['type 4 "half a que'], contexts={0: {"finish_reason": "length"}})
    assert worker.script["requests"][-1] == ("/episodes/e1/reply", {"reply": ""})


@pytest.mark.cpu
def test_cleanup_closes_an_episode_the_worker_still_holds(worker):
    worker.script["prompts_before_outcome"] = 1
    env = _env(worker)

    async def run():
        ids, _ = await env.reset_async(["task"], [{TASK_ID_KEY: 375}])
        env.cleanup(ids)
        await asyncio.gather(*env._background_tasks)

    asyncio.run(run())
    assert worker.script["requests"][-1] == ("/episodes/e1", "DELETE")


@pytest.mark.cpu
def test_cleanup_leaves_a_scored_episode_alone(worker):
    env = _env(worker)
    ids, _ = _play(env, ["done navigate ok"])
    env.cleanup(ids)
    assert all(body != "DELETE" for _, body in worker.script["requests"])


@pytest.mark.cpu
def test_a_row_without_a_task_id_is_refused(worker):
    env = _env(worker)
    with pytest.raises(ValueError, match="context_fields"):
        asyncio.run(env.reset_async(["task"], [{}]))


@pytest.mark.cpu
def test_the_worker_address_falls_back_to_the_launch_environment(worker, monkeypatch):
    monkeypatch.setenv("BRO_WEBARENA_WORKER_URL", f"http://127.0.0.1:{worker.server_port}/")
    assert BroWebArenaEnvironment().worker_url == f"http://127.0.0.1:{worker.server_port}"


@pytest.mark.cpu
def test_construction_refuses_a_missing_worker_and_a_penalty_that_outweighs_success(worker, monkeypatch):
    monkeypatch.delenv("BRO_WEBARENA_WORKER_URL", raising=False)
    with pytest.raises(ValueError, match="worker_url"):
        BroWebArenaEnvironment()
    with pytest.raises(ValueError, match="step_penalty"):
        _env(worker, step_penalty=0.05, max_turns=25)


@pytest.mark.cpu
def test_verify_backend_raises_when_no_worker_answers(worker):
    _env(worker).verify_backend()
    port = worker.server_port
    worker.shutdown()
    worker.server_close()
    with pytest.raises(RuntimeError, match="no bro_webarena worker answered"):
        BroWebArenaEnvironment(worker_url=f"http://127.0.0.1:{port}").verify_backend()
