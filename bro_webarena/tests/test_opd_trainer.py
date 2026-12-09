"""Where on-policy distillation stops training a done line."""

import pytest

from bro_webarena.opd_trainer import finish_data_start

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    ("pieces", "expected"),
    [
        (["done", " retrieve", " [", "1", "]"], 2),
        (["done", " retrieve [", "1]"], 1),
        (["note", " x", "\n", "done", " retrieve", " not", "_found"], 5),
        (["note x", "\ndone", " navigate", " ok", "<|im_end|>"], 3),
        (["done", " retrieve"], None),
        (["click", " [3]"], None),
    ],
)
def test_finish_data_start(pieces, expected):
    assert finish_data_start(pieces) == expected
