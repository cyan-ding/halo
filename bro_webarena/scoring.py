"""Scores a finished episode with WebArena-Verified's evaluators: the finish line and the browser's network trace."""

import json
from dataclasses import dataclass
from pathlib import Path

from webarena_verified.api import WebArenaVerified
from webarena_verified.types.config import WebArenaVerifiedConfig
from webarena_verified.types.eval import EvalStatus
from webarena_verified.types.tracing import NetworkTrace

from bro_webarena.finish_line import parse_finish
from bro_webarena.sites import Site


@dataclass(frozen=True)
class Task:
    """What an episode needs of a task: the instruction, the site and the page it starts on."""

    task_id: int
    intent: str
    site: Site
    start_url: str


@dataclass(frozen=True)
class Score:
    """An episode's verdict. `invalid` marks one the evaluator could not judge, with the cause in `detail`."""

    success: bool
    invalid: bool = False
    detail: str = ""


class Scorer:
    """Holds the WebArena-Verified tasks and evaluators for the configured sites."""

    def __init__(self, sites: dict[str, Site]):
        self._sites = sites
        self._verified = WebArenaVerified(
            config=WebArenaVerifiedConfig(
                environments={site.placeholder: {"urls": [site.url]} for site in sites.values()}
            )
        )

    def get_task(self, task_id: int) -> Task:
        """Return a single-site task; raises `ValueError` for an unknown id or a task on a site not configured."""
        task = self._verified.get_task(task_id)
        names = [str(site) for site in task.sites]
        if len(names) != 1 or names[0] not in self._sites:
            raise ValueError(f"task {task_id} runs on {names}, not on one of {sorted(self._sites)}")
        start_url = self._verified.config.render_url(task.start_urls[0], sites=task.sites)
        return Task(task_id=task_id, intent=task.intent, site=self._sites[names[0]], start_url=start_url)

    def score(self, task_id: int, answer: str | None, trace_path: Path) -> Score:
        """Judge `answer`, the text of the episode's `done` line (`None` when it ended without one).

        An answer the evaluator raises on is a failure: it raises, for one, on data given for a task that has none.
        The episode is invalid only when the evaluator raises with no answer too, so the fault is not the answer's.
        """
        entries = json.loads(trace_path.read_text())["log"]["entries"] if trace_path.exists() else []
        if not entries:
            return Score(success=False, invalid=True, detail="the browser recorded no request")
        trace = NetworkTrace.from_har(trace_path)
        response = parse_finish(answer) if answer is not None else None
        result = self._verified.evaluate_task(task_id=task_id, agent_response=response, network_trace=trace)
        if result.status != EvalStatus.ERROR:
            return Score(success=result.score >= 1.0)
        if response is not None:
            unanswered = self._verified.evaluate_task(task_id=task_id, agent_response=None, network_trace=trace)
            if unanswered.status != EvalStatus.ERROR:
                return Score(success=False, detail="the evaluator raised on the answer")
        return Score(success=False, invalid=True, detail=result.error_msg or "the evaluator raised")
