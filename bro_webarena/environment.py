"""Halo environment for Bro on WebArena: each turn is one of Bro's prompts, answered through the worker.

Importing this module registers the environment as `bro_webarena`.
"""

import os
from collections.abc import Sequence
from typing import Any

import httpx

from halo.environments.environment_base import AsyncEnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.registry import register_environment
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

ENVIRONMENT_TYPE = "bro_webarena"
# Where the worker runs, for a run whose config names none: the address differs at every launch of its host.
WORKER_URL_VARIABLE = "BRO_WEBARENA_WORKER_URL"
# Dataset column, and row-context key, of the WebArena-Verified task an episode runs.
TASK_ID_KEY = "task_id"

_WORKER_EPISODE_KEY = "worker_episode"
_OUTCOME_KEY = "outcome"


class BroWebArenaEnvironment(AsyncEnvironmentBase):
    """One WebArena task per episode. The worker runs Bro's loop and the browser; this class relays its prompts.

    Bro rebuilds its prompt every step, so a turn's request is the system prompt and the newest prompt alone.
    """

    DEFAULT_MAX_TURNS = 25
    SHAPING_COMPONENTS = ("step_cost",)
    rewrites_history_in_view = True

    def __init__(
        self,
        worker_url: str | None = None,
        step_penalty: float = 0.01,
        worker_timeout: float = 300.0,
        **kwargs,
    ):
        """`step_penalty` is what each step of a solved episode costs; an unsolved one scores 0 at any length, so
        the penalty never pays for giving up early."""
        super().__init__(**kwargs)
        worker_url = worker_url or os.environ.get(WORKER_URL_VARIABLE)
        if not worker_url:
            raise ValueError(
                "BroWebArenaEnvironment needs the address of a running bro_webarena.worker: set "
                f"environment_kwargs.worker_url, or {WORKER_URL_VARIABLE} in the launch environment."
            )
        if not 0 <= step_penalty * self.max_turns < 1:
            raise ValueError(
                f"step_penalty={step_penalty} over max_turns={self.max_turns} must cost a solved episode less "
                "than its objective of 1: lower step_penalty."
            )
        self.worker_url = worker_url.rstrip("/")
        self.step_penalty = step_penalty
        self.worker_timeout = worker_timeout
        self._client: httpx.AsyncClient | None = None

    def verify_backend(self) -> None:
        """Raises when the worker does not answer, so a bad `worker_url` fails the launch."""
        super().verify_backend()
        try:
            httpx.get(f"{self.worker_url}/health", timeout=30).raise_for_status()
        except httpx.HTTPError as error:
            raise RuntimeError(
                f"no bro_webarena worker answered at {self.worker_url}/health ({error}): start one with "
                f"`uvicorn bro_webarena.worker:build_app --factory` and point environment_kwargs.worker_url or "
                f"{WORKER_URL_VARIABLE} at it."
            ) from error

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        """The system prompt and the newest prompt: Bro's history lives inside each prompt, not in earlier turns."""
        last_prompt = max(i for i, message in enumerate(messages) if message.role == "user")
        return [*(message for message in messages if message.role == "system"), messages[last_prompt]]

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        outcome = trajectory.info.get(_OUTCOME_KEY)
        if outcome is not None and not outcome["invalid"]:
            metrics[SOLVE_RATE_KEY] = 1.0 if outcome["success"] else 0.0
            metrics["episode/steps"] = float(outcome["steps"])
            metrics["outcome/answered"] = 1.0 if outcome["answer"] is not None else 0.0
        return metrics

    def close(self) -> None:
        super().close()
        if self._client is not None:
            self._run_or_schedule(self._client.aclose())
            self._client = None

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        raise NotImplementedError("BroWebArenaEnvironment talks to its worker asynchronously: use reset_async")

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        raise NotImplementedError("BroWebArenaEnvironment talks to its worker asynchronously: use step_async")

    async def _reset_single_async(
        self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None
    ) -> Trajectory:
        task_id = (context or {}).get(TASK_ID_KEY)
        if task_id is None:
            raise ValueError(
                f"the dataset row carries no {TASK_ID_KEY!r}: name the column in context_fields, so the worker knows "
                "which WebArena task to open."
            )
        turn = await self._post("/episodes", {"task_id": int(task_id), "max_steps": self.max_turns})
        if turn["prompt"] is None:
            raise RuntimeError(f"the worker ended task {task_id} before its first prompt: {turn['outcome']['detail']}")
        return self._init_trajectory(
            turn["prompt"],
            context,
            system_prompt=turn["system"],
            extra_info={_WORKER_EPISODE_KEY: turn["episode_id"], _OUTCOME_KEY: None},
        )

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        # A reply the engine cut is a fragment: Bro gets an empty one, which it counts as a step with no action.
        cut = (context or {}).get("finish_reason") in ENGINE_CUT_FINISH_REASONS
        turn = await self._post(
            f"/episodes/{trajectory.info[_WORKER_EPISODE_KEY]}/reply", {"reply": "" if cut else action}
        )
        if turn["prompt"] is not None:
            trajectory.add_message(Message.user(turn["prompt"]))
            return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})
        outcome = turn["outcome"]
        trajectory.info[_OUTCOME_KEY] = outcome
        trajectory.info[COMPLETED_KEY] = outcome["answer"] is not None
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=outcome["answer"] is None, info={})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        outcome = trajectory.info.get(_OUTCOME_KEY)
        if outcome is None:
            return self._invalid_grade(trajectory, "the episode ended before the worker scored it")
        if outcome["invalid"]:
            return self._invalid_grade(trajectory, outcome["detail"])
        if not outcome["success"]:
            return EpisodeGrade(0.0, {"step_cost": 0.0})
        return EpisodeGrade(1.0, {"step_cost": -self.step_penalty * outcome["steps"]})

    def _release_episode(self, episode_id: int) -> None:
        trajectory = self._trajectories.get(episode_id)
        if trajectory is not None and trajectory.info.get(_OUTCOME_KEY) is None:
            self._run_or_schedule(self._delete(f"/episodes/{trajectory.info[_WORKER_EPISODE_KEY]}"))

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            # No pooled connections: a planner call sits between two requests of an episode, long enough for the
            # worker to drop an idle one just as it is reused.
            self._client = httpx.AsyncClient(
                base_url=self.worker_url,
                timeout=self.worker_timeout,
                limits=httpx.Limits(max_keepalive_connections=0),
            )
        return self._client

    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        response = await self._http().post(path, json=body)
        response.raise_for_status()
        return response.json()

    async def _delete(self, path: str) -> None:
        await self._http().delete(path)


register_environment(ENVIRONMENT_TYPE, lambda env_config: BroWebArenaEnvironment(**env_config))
