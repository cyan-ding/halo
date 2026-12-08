"""The done-line finder of on-policy distillation."""

import pytest

from bro_webarena.opd_trainer import finish_line_start

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    ("pieces", "expected"),
    [
        (["done", " retrieve", " [1]"], 0),
        (["note", " x", "\n", "done", " navigate"], 3),
        (["note x", "\ndone", " navigate"], 1),
        (["note abandoned", "\n\n  ", "done ok"], 2),
        (["click", " [3]"], None),
        (["note", " abandoned", " the search"], None),
    ],
)
def test_finish_line_start(pieces, expected):
    assert finish_line_start(pieces) == expected
