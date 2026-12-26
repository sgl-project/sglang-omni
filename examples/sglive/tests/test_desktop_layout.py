"""Score synthetic desktop clicks without permissions or a model server."""

import json

import httpx
import pytest
from bench.desktop_layout import hit, run


@pytest.mark.parametrize(
    "line, controls, expected",
    [
        ("click #1", False, None),
        ("click #2\nwait", True, 2),
        ("click #0", True, None),
        ("click #3", True, None),
        ("click #bad", True, None),
        ("click 250 500 Save", False, 1),
        ("click 750 500 Cancel", True, 2),
        ("click 500 500 Save", False, None),
        ("done\nclick #1", True, None),
        ("", False, None),
    ],
)
def test_first_click(line: str, controls: bool, expected: int | None) -> None:
    assert hit(line, controls) == expected


def test_fixed_first_button_only_wins_half_the_pairs() -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        text = json.loads(request.content)["messages"][1]["content"][1]["text"]
        command = "click #1" if "Controls:" in text else "click 250 500 Left"
        return httpx.Response(
            200, json={"choices": [{"message": {"content": command}}]}
        )

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        rows = list(run(client, "test", "http://localhost"))
    assert len(rows) == 16
    for case in range(4):
        for controls in (False, True):
            pair = [
                row
                for row in rows
                if row["case"] == case and row["controls"] == controls
            ]
            assert {row["layout"] for row in pair} == {0, 1}
            assert sum(row["ok"] for row in pair) == 1
