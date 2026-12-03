"""The worker runs Bro against a site, relays its prompts and scores the episode from the answer and the trace.

A local page stands in for the shopping admin site: task 375 asks to open the Luma theme's settings page.
"""

import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("bro.fast.agent", reason="needs the Bro checkout on PYTHONPATH")
pytest.importorskip("webarena_verified")

from bro_webarena.worker import build_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

NAVIGATE_TASK = 375
THEME_PATH = "/admin/admin/system_design_theme/edit/id/3"
PAGES = {
    "/admin": f'<html><body><h1>Dashboard</h1><a href="{THEME_PATH}">Magento Luma theme</a></body></html>',
    THEME_PATH: "<html><body><h1>Magento Luma</h1><p>Theme settings</p></body></html>",
}


class _Site(BaseHTTPRequestHandler):
    def do_GET(self):
        body = PAGES.get(self.path.split("?")[0])
        self.send_response(200 if body else 404)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write((body or "<html><body>Not found</body></html>").encode())

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def client():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("BRO_WEBARENA_SHOPPING_ADMIN_URL", f"http://127.0.0.1:{server.server_port}/admin")
        with TestClient(build_app()) as test_client:
            yield test_client
    server.shutdown()


def _start(client) -> dict:
    response = client.post("/episodes", json={"task_id": NAVIGATE_TASK, "max_steps": 4})
    assert response.status_code == 200, response.text
    return response.json()


def _reply(client, turn: dict, text: str) -> dict:
    response = client.post(f"/episodes/{turn['episode_id']}/reply", json={"reply": text})
    assert response.status_code == 200, response.text
    return response.json()


def _link_id(prompt: str) -> str:
    return re.search(r"\[(\d+)\]<a[^\n]*Magento Luma theme", prompt).group(1)


def test_first_turn_is_bros_prompt_for_the_task(client):
    turn = _start(client)
    assert "done navigate ok" in turn["system"]
    assert "Task: Go to the Magento Luma theme settings page" in turn["prompt"]
    assert "Magento Luma theme" in turn["prompt"]
    assert turn["outcome"] is None
    client.delete(f"/episodes/{turn['episode_id']}")


def test_opening_the_page_then_finishing_succeeds(client):
    turn = _start(client)
    turn = _reply(client, turn, f"click {_link_id(turn['prompt'])}")
    assert "Theme settings" in turn["prompt"]
    turn = _reply(client, turn, "done navigate ok")
    assert turn["outcome"] == {"success": True, "invalid": False, "detail": "", "steps": 2, "answer": "navigate ok"}


def test_finishing_without_opening_the_page_fails(client):
    turn = _reply(client, _start(client), "done navigate ok")
    assert turn["outcome"]["success"] is False
    assert turn["outcome"]["invalid"] is False


def test_the_wrong_operation_fails_on_the_right_page(client):
    turn = _start(client)
    turn = _reply(client, turn, f"click {_link_id(turn['prompt'])}")
    assert _reply(client, turn, "done mutate ok")["outcome"]["success"] is False


def test_running_out_of_steps_ends_unanswered(client):
    turn = _start(client)
    for _ in range(4):
        assert turn["outcome"] is None
        turn = _reply(client, turn, "scroll down")
    assert turn["outcome"]["success"] is False
    assert turn["outcome"]["answer"] is None
    assert turn["outcome"]["steps"] == 4


def test_the_last_step_asks_for_a_done_line_in_the_benchmarks_format(client):
    turn = _start(client)
    for _ in range(3):
        turn = _reply(client, turn, "scroll down")
    assert "Reply only with a done line" in turn["prompt"]
    assert 'done "<best answer' not in turn["prompt"]
    client.delete(f"/episodes/{turn['episode_id']}")


def test_an_unparsed_reply_is_answered_with_the_benchmarks_finish_format(client):
    turn = _reply(client, _start(client), "I think the page is already open.")
    assert "reply with a done line" in turn["prompt"]
    assert 'reply done "answer"' not in turn["prompt"]
    client.delete(f"/episodes/{turn['episode_id']}")


def test_another_port_of_the_sites_host_is_refused(client):
    turn = _reply(client, _start(client), "goto http://127.0.0.1:9/")
    assert "chrome-error://" in turn["prompt"].split("Page:")[1].splitlines()[0]
    client.delete(f"/episodes/{turn['episode_id']}")


def test_a_request_off_the_site_is_refused(client):
    turn = _reply(client, _start(client), "goto https://example.com")
    assert "chrome-error://" in turn["prompt"].split("Page:")[1].splitlines()[0]
    client.delete(f"/episodes/{turn['episode_id']}")


def test_unknown_task_and_episode_are_not_found(client):
    assert client.post("/episodes", json={"task_id": 10**6}).status_code == 404
    assert client.post("/episodes/nope/reply", json={"reply": "read"}).status_code == 404
