"""The line that ends a WebArena episode: `done <operation> <outcome>`, and the answer record it stands for."""

import json

OPERATIONS = ("retrieve", "mutate", "navigate")
OUTCOMES = {
    "ok": "SUCCESS",
    "not_found": "NOT_FOUND_ERROR",
    "not_allowed": "ACTION_NOT_ALLOWED_ERROR",
    "permission_denied": "PERMISSION_DENIED_ERROR",
    "invalid_data": "DATA_VALIDATION_ERROR",
}


def parse_finish(text: str) -> dict | None:
    """Return the WebArena-Verified answer record of a `done` line's text, or `None` when it is malformed.

    The outcome is an `OUTCOMES` word, or for `retrieve` the data as JSON: a bare value counts as a one-item list.
    """
    operation, _, outcome = text.strip().partition(" ")
    outcome = outcome.strip()
    if operation not in OPERATIONS or not outcome:
        return None
    if outcome in OUTCOMES:
        return {"task_type": operation, "status": OUTCOMES[outcome], "retrieved_data": None}
    if operation != "retrieve":
        return None
    try:
        data = json.loads(outcome)
    except json.JSONDecodeError:
        return None
    return {"task_type": operation, "status": "SUCCESS", "retrieved_data": data if isinstance(data, list) else [data]}
