"""HTTP service that runs WebArena episodes beside the sites: it owns the browser, Bro's loop and the scoring.

Start it with `uvicorn bro_webarena.worker:build_app --factory`.
"""

import asyncio
import os
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from patchright.async_api import async_playwright
from pydantic import BaseModel

from bro_webarena.episode import Episode
from bro_webarena.prompts import SYSTEM_PROMPT
from bro_webarena.scoring import Scorer
from bro_webarena.sites import load_sites

MAX_STEPS = 25
# An episode nobody has stepped for this long lost its driver: its browser context is closed.
IDLE_SECONDS = 900


class StartRequest(BaseModel):
    task_id: int
    max_steps: int = MAX_STEPS


class ReplyRequest(BaseModel):
    reply: str


class Outcome(BaseModel):
    """A finished episode. `invalid` means a browser, site or evaluator fault left it unjudged."""

    success: bool
    invalid: bool
    detail: str
    steps: int
    answer: str | None


class Turn(BaseModel):
    """The prompt the planner answers next, or the outcome once the episode has ended."""

    episode_id: str
    system: str = SYSTEM_PROMPT
    prompt: str | None = None
    outcome: Outcome | None = None


class Worker:
    """The open episodes of one browser."""

    def __init__(self, browser, scorer: Scorer, trace_dir: Path):
        self._browser = browser
        self._scorer = scorer
        self._trace_dir = trace_dir
        self._episodes: dict[str, Episode] = {}
        self._last_used: dict[str, float] = {}

    async def start(self, task_id: int, max_steps: int) -> Turn:
        await self._close_idle()
        task = self._scorer.get_task(task_id)
        episode_id = uuid.uuid4().hex
        episode = await Episode.open(self._browser, task, self._trace_dir / f"{episode_id}.har", max_steps)
        self._episodes[episode_id] = episode
        return await self._turn(episode_id, await episode.next_prompt())

    async def reply(self, episode_id: str, text: str) -> Turn:
        episode = self._episodes.get(episode_id)
        if episode is None:
            raise KeyError(episode_id)
        return await self._turn(episode_id, await episode.reply(text))

    async def close(self, episode_id: str) -> None:
        episode = self._episodes.pop(episode_id, None)
        self._last_used.pop(episode_id, None)
        if episode is not None:
            await episode.close()
            episode.trace_path.unlink(missing_ok=True)

    async def close_all(self) -> None:
        for episode_id in list(self._episodes):
            await self.close(episode_id)

    async def _turn(self, episode_id: str, prompt: str | None) -> Turn:
        if prompt is not None:
            self._last_used[episode_id] = time.monotonic()
            return Turn(episode_id=episode_id, prompt=prompt)
        episode = self._episodes.pop(episode_id)
        self._last_used.pop(episode_id, None)
        result = await episode.close()
        try:
            if result.fault is not None:
                outcome = Outcome(success=False, invalid=True, detail=result.fault, steps=result.steps, answer=None)
            else:
                score = await asyncio.to_thread(
                    self._scorer.score, episode.task.task_id, result.answer, episode.trace_path
                )
                outcome = Outcome(
                    success=score.success,
                    invalid=score.invalid,
                    detail=score.detail,
                    steps=result.steps,
                    answer=result.answer,
                )
        finally:
            episode.trace_path.unlink(missing_ok=True)
        return Turn(episode_id=episode_id, outcome=outcome)

    async def _close_idle(self) -> None:
        cutoff = time.monotonic() - IDLE_SECONDS
        for episode_id in [episode_id for episode_id, used in self._last_used.items() if used < cutoff]:
            await self.close(episode_id)


def build_app() -> FastAPI:
    """Return the service. `BRO_WEBARENA_CHROME_CHANNEL` picks an installed Chrome over Patchright's Chromium."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                headless=True, channel=os.environ.get("BRO_WEBARENA_CHROME_CHANNEL")
            )
            with tempfile.TemporaryDirectory() as trace_dir:
                app.state.worker = Worker(browser, Scorer(load_sites()), Path(trace_dir))
                yield
                await app.state.worker.close_all()
            await browser.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/episodes")
    async def start(request: StartRequest) -> Turn:
        try:
            return await app.state.worker.start(request.task_id, request.max_steps)
        except ValueError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

    @app.post("/episodes/{episode_id}/reply")
    async def reply(episode_id: str, request: ReplyRequest) -> Turn:
        try:
            return await app.state.worker.reply(episode_id, request.reply)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=f"no open episode {episode_id}") from error

    @app.delete("/episodes/{episode_id}")
    async def close(episode_id: str) -> None:
        await app.state.worker.close(episode_id)

    return app
