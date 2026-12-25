"""The check of the request against the screen before a done counts, run against a local page with scripted model replies."""

import pytest
from gateway.executor import executor
from test_executor_lines import run_script

PAGE = """<button style="position:absolute;left:0;top:0;width:640px;height:400px"
onclick="this.textContent='Sent '+(window.presses=(window.presses||0)+1)">Send</button>"""
CLICK = "click 250 250 Send\n"
ASKED = "WHAT THE SCREENSHOT SHOWS NOW"


@pytest.fixture(autouse=True)
def with_check(without_check: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(executor, "CHECKS", True)


def test_a_bare_done_is_compared_with_the_screen_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert [ASKED in text for text in texts] == [False, False, True]
        # The done changed nothing, which must not read as if the click before it had failed.
        assert "NO EFFECT" not in texts[2]
        assert answer == "It is sent."
        assert await page.evaluate("window.presses") == 1

    run_script(
        monkeypatch,
        [CLICK, "done It is sent.", "- sent | Sent 1 | yes\ndone"],
        check,
        PAGE,
    )


def test_a_done_after_actions_is_compared_in_the_look_that_follows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert [ASKED in text for text in texts] == [False, True]
        assert answer == "It is sent."

    run_script(
        monkeypatch,
        [CLICK + "done It is sent.", "- sent | Sent 1 | yes\ndone"],
        check,
        PAGE,
    )


def test_a_missing_part_is_done_and_stays_in_the_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.presses") == 1
        assert "done   NOT YET, still missing: send it | Send | no\n" in texts[2]
        assert [ASKED in text for text in texts] == [False, True, False, True]
        assert answer == "Now it is sent."

    run_script(
        monkeypatch,
        [
            "done It is sent.",
            "- the page | Send | yes\n- send it | Send | no\n" + CLICK,
            "done Now it is sent.",
            "- send it | Sent 1 | yes\ndone",
        ],
        check,
        PAGE,
    )


def test_the_done_after_the_last_check_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert len(texts) == 2 * executor.MAX_CHECKS + 1
        assert answer == "Giving up."

    missing = "- send it twice | Send | no\n" + CLICK
    run_script(
        monkeypatch,
        ["done", missing] * executor.MAX_CHECKS + ["done Giving up."],
        check,
        PAGE,
    )


def test_a_done_on_the_last_step_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(executor, "MAX_STEPS", 2)

    async def check(page, runner, answer, texts) -> None:
        assert len(texts) == 2
        assert answer == "It is sent."

    run_script(monkeypatch, [CLICK, "done It is sent."], check, PAGE)


def test_a_progress_line_keeps_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert [ASKED in text for text in texts] == [False, True]
        assert answer == "It is sent."

    run_script(
        monkeypatch,
        [CLICK + "done It is sent.", "- sent | Sent 1 | yes\nprogress Checked.\ndone"],
        check,
        PAGE,
    )
