"""One WebArena task run through Bro's fast loop, with the planner's completions supplied from outside.

Bro owns the loop and asks its chat model for each completion. `PromptRelay` stands in for that model, so
whoever drives the episode reads each prompt and answers it: Halo during training, a served model in eval.
"""

import asyncio
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from bro.fast.agent import FastAgent
from bro.fast.browser import prepare_page
from bro.fast.llm import Completion
from bro.fast.prompts import FINAL_STEP_SUFFIX as BRO_FINAL_STEP_SUFFIX
from patchright.async_api import Browser, BrowserContext, Page

from bro_webarena.prompts import FINAL_STEP_SUFFIX, SYSTEM_PROMPT
from bro_webarena.scoring import Task

WINDOW = {"width": 1440, "height": 1100}
# The message Bro ends a run with when the planner's replies stop parsing: the policy's failure, not the site's.
_UNPARSED_REPLIES = "model produced no valid actions"
# Bro's hint after a reply it could not parse names its own free-text finish; the benchmark's is in the system prompt.
_BRO_FINISH_HINT = 'reply done "answer"'
_FINISH_HINT = "reply with a done line"


@dataclass(frozen=True)
class EpisodeResult:
    """How a run ended. `answer` is the text of its `done` line; `fault` is a browser or site failure."""

    steps: int
    answer: str | None
    fault: str | None


class PromptRelay:
    """Bro's chat model for one episode: parks each prompt until `reply` supplies its completion."""

    def __init__(self) -> None:
        self.prompts: asyncio.Queue[str] = asyncio.Queue(maxsize=1)
        self._replies: asyncio.Queue[str] = asyncio.Queue(maxsize=1)

    async def complete(
        self, system: str, user: str, stop: list[str] | None = None, image_b64: str | None = None
    ) -> Completion:
        user = user.replace(BRO_FINAL_STEP_SUFFIX, FINAL_STEP_SUFFIX).replace(_BRO_FINISH_HINT, _FINISH_HINT)
        await self.prompts.put(user)
        return Completion(text=await self._replies.get())

    def reply(self, text: str) -> None:
        self._replies.put_nowait(text)


class Episode:
    """A browser context signed in to the task's site, and the Bro run inside it."""

    def __init__(self, task: Task, context: BrowserContext, page: Page, trace_path: Path, max_steps: int):
        self.task = task
        self.trace_path = trace_path
        self._context = context
        self._relay = PromptRelay()
        agent = FastAgent("webarena-relay")
        agent.llm = self._relay
        agent.system = SYSTEM_PROMPT
        self._run = asyncio.ensure_future(agent.run(context, page, task.intent, task.start_url, max_steps))

    @classmethod
    async def open(cls, browser: Browser, task: Task, trace_path: Path, max_steps: int) -> "Episode":
        """Start the run. Requests to any address but the task's site are refused, so the run cannot leave it."""
        context = await browser.new_context(
            record_har_path=str(trace_path),
            extra_http_headers={task.site.login_header: task.site.login},
            viewport=WINDOW,
            locale="en-US",
            reduced_motion="reduce",
        )
        try:
            # Host and port: the sites of one machine differ only in their port.
            site = urlsplit(task.site.url).netloc
            await context.route(lambda url: urlsplit(url).netloc != site, lambda route: route.abort())
            page = await context.new_page()
            await prepare_page(page)
        except BaseException:
            await context.close()
            raise
        return cls(task, context, page, trace_path, max_steps)

    async def next_prompt(self) -> str | None:
        """Return the prompt Bro is waiting on, or `None` once the run has ended."""
        prompt = asyncio.ensure_future(self._relay.prompts.get())
        await asyncio.wait({prompt, self._run}, return_when=asyncio.FIRST_COMPLETED)
        if prompt.done():
            return prompt.result()
        prompt.cancel()
        return None

    async def reply(self, text: str) -> str | None:
        """Answer the waiting prompt and return the next one, or `None` once the run has ended."""
        self._relay.reply(text)
        return await self.next_prompt()

    async def close(self) -> EpisodeResult:
        """End the run, cancelling one still waiting on a reply, and close the context, which writes the trace."""
        if not self._run.done():
            self._run.cancel()
        try:
            result = await self._run
        except asyncio.CancelledError:
            return EpisodeResult(steps=0, answer=None, fault="the episode was closed before its run ended")
        finally:
            await self._context.close()
        fault = result.error if result.error and _UNPARSED_REPLIES not in result.error else None
        return EpisodeResult(steps=len(result.steps), answer=result.answer if result.finished else None, fault=fault)
