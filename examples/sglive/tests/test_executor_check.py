"""The check of the request against the screen before a done counts, run against a local page with scripted model replies."""

import json

import httpx
import pytest
from gateway.executor import browser, executor, model
from gateway.executor.prompts import FRESH_VERIFIER_PROMPT, NO_ACTION_NOTE
from gateway.executor.requests import start_turn
from test_executor_lines import run_script

BUTTON = """<button style="position:absolute;left:0;top:0;width:640px;height:400px"
onclick="window.presses=(window.presses||0)+1;{after}">{name}</button>"""
PAGE = BUTTON.format(name="Send", after="this.textContent='Sent '+window.presses")
PLAIN = BUTTON.format(name="Save", after="this.textContent='Saved '+window.presses")
# Its Delete opens a dialog of the page, whose own Delete button does it.
DIALOG = BUTTON.format(
    name="Delete", after="this.onclick=()=>window.deleted=true;this.append(' it?')"
)
CLICK, SAVE = "click 250 250 Send\n", "click 250 250 Save\n"
MARKED_SEND = "ask " + CLICK
CONFIRMED_SEND = (MARKED_SEND, MARKED_SEND)
ASKED = "WHAT THE SCREENSHOT SHOWS NOW"
MISSING = "- send it | Send | no\n" + MARKED_SEND
UNFOUND = "- find it | not here | no\nwait 100\n"
UNSAVED = "- save it | Save | no\n" + SAVE


@pytest.fixture(autouse=True)
def with_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(executor, "CHECKS", True)
    monkeypatch.setattr(model, "CHECKS", True)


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


def test_lines_from_before_the_guess_do_not_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.presses") == 1
        assert answer == "It is saved."

    run_script(
        monkeypatch,
        [UNSAVED + "\ndone It is saved.", "done It is saved."],
        check,
        PLAIN,
    )


def test_a_missing_part_is_done_and_stays_in_the_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.presses") == 1
        assert "done   NOT YET, still missing: save it | Save | no\n" in texts[2]
        assert [ASKED in text for text in texts] == [False, True, False, True]
        assert answer == "Now it is saved."

    run_script(
        monkeypatch,
        [
            "done It is saved.",
            "- the page | Save | yes\n" + UNSAVED,
            "done Now it is saved.",
            "- save it | Saved 1 | yes\ndone",
        ],
        check,
        PLAIN,
    )


def test_what_was_not_sent_yet_is_sent_once_the_user_confirms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.presses") == 1
        assert "SKIPPED" in texts[2]
        assert runner.confirm.await_count == 1
        assert answer == "It is sent."

    run_script(
        monkeypatch,
        [
            "done",
            MISSING,
            MARKED_SEND,
            "done It is sent.",
            "- send it | Sent 1 | yes\ndone",
        ],
        check,
        PAGE,
    )


@pytest.mark.parametrize(
    ("replies", "told"),
    [
        ([*CONFIRMED_SEND, "done", MISSING], "Missing: send it."),
        (
            [*CONFIRMED_SEND, "done", "- send it | Sent 1 | yes\n" + CLICK],
            "Done: send it.",
        ),
        (
            [
                *CONFIRMED_SEND,
                "done",
                "- a copy | no | no\nask click 250 250 it",
            ],
            "Missing: a copy.",
        ),
        (
            [*CONFIRMED_SEND, "done", UNFOUND, "done", MISSING],
            "Missing: send it.",
        ),
        ([*CONFIRMED_SEND, "done", UNFOUND, CLICK], "Missing: find it."),
        (["done", MISSING, MARKED_SEND, CLICK], "Missing: send it."),
        (["done", MISSING, MARKED_SEND, "done", MISSING], "Missing: send it."),
    ],
)
def test_a_rejected_done_leads_to_no_second_confirmation(
    monkeypatch: pytest.MonkeyPatch, replies: list[str], told: str
) -> None:
    events: list[dict] = []

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.presses") == 1
        assert runner.confirm.await_count == 1
        assert answer is None
        assert events[-1]["type"] == "done"
        assert events[-1]["status"] == "stuck"
        assert events[-1]["answer"].startswith("Not finished: ")
        assert told in events[-1]["answer"]
        assert not any(event["type"] == "declined" for event in events)

    run_script(
        monkeypatch, replies, check, PAGE, events=events, settle_s=browser.SETTLE_S
    )


@pytest.mark.parametrize(("first", "questions"), [(CONFIRMED_SEND, 1), ((CLICK,), 0)])
@pytest.mark.parametrize("retry", ["enter", "scroll 400", CLICK, MARKED_SEND])
def test_a_check_cannot_send_again_with_page_input(
    monkeypatch: pytest.MonkeyPatch, first: tuple[str, ...], questions: int, retry: str
) -> None:
    events: list[dict] = []
    page = BUTTON.format(name="Send", after="document.querySelector('input').focus()")
    page += """<input onkeydown="if (event.key === 'Enter') window.presses++">"""
    page += """<script>addEventListener("wheel", () => window.presses++)</script>"""

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.presses") == 1
        assert runner.confirm.await_count == questions
        assert len(texts) == len(first) + 2
        assert answer is None
        assert events[-1]["status"] == "stuck"
        assert "Missing: send it." in events[-1]["answer"]

    run_script(
        monkeypatch,
        [*first, "done Sent.", f"- send it | still in editor | no\n{retry}"],
        check,
        page,
        events=events,
    )


def test_a_check_can_answer_a_question_without_another_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == "Meet at noon."
        assert len(texts) == 2
        assert await page.evaluate("window.presses") is None

    run_script(
        monkeypatch,
        ["done The message says meet at noon.", "done Meet at noon."],
        check,
        PAGE,
    )


def test_a_check_can_echo_the_headings(monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == "Sent."
        assert await page.evaluate("window.presses") == 1

    run_script(
        monkeypatch,
        [
            CLICK + "done Sent.",
            "- WHAT WAS ASKED | WHAT THE SCREENSHOT SHOWS NOW | ANSWER\n"
            "- send it | Sent 1 | ANSWER: yes\ndone",
        ],
        check,
        PAGE,
    )


@pytest.mark.parametrize("last", ["done", "done Sent.", "note Draft\ndone Sent."])
@pytest.mark.parametrize(
    "parts",
    [
        ["- send it | no receipt | no\n"],
        ["- send it | no receipt | no\n", "", "- title | Draft | yes\n", ""],
        ["- Request | Observation | Answer\nsend it | no receipt | no\n", ""],
        ["- send it | no receipt | no\nnote Draft\n", ""],
    ],
)
def test_a_negative_check_does_not_confirm_the_guess(
    monkeypatch: pytest.MonkeyPatch, last: str, parts: list[str]
) -> None:
    events: list[dict] = []

    async def check(page, runner, answer, texts) -> None:
        assert answer is None
        assert events[-1]["status"] == "stuck"
        assert "Missing: send it." in events[-1]["answer"]
        assert "Sent." not in events[-1]["answer"]

    run_script(
        monkeypatch,
        ["done Sent.", *parts[:-1], parts[-1] + last],
        check,
        PAGE,
        events=events,
    )


def test_a_later_line_replaces_the_one_written_with_a_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == "It is saved."

    run_script(
        monkeypatch,
        [
            "done It is saved.",
            "- save it | still saving | no\nnote Draft\n",
            "-  save it| Saved 1 | yes\ndone",
        ],
        check,
        PLAIN,
    )


@pytest.mark.parametrize("prefix", ["", "progress Checking.\n"])
def test_a_check_can_put_the_dash_only_on_the_heading(
    monkeypatch: pytest.MonkeyPatch,
    prefix: str,
) -> None:
    events: list[dict] = []

    async def check(page, runner, answer, texts) -> None:
        assert answer is None
        assert events[-1]["status"] == "stuck"
        assert "Missing: Approve all 5 pull requests." in events[-1]["answer"]

    run_script(
        monkeypatch,
        [
            "done All approved.",
            prefix + "- WHAT WAS ASKED | WHAT THE SCREENSHOT SHOWS NOW | ANSWER\n"
            "Approve all 5 pull requests | 1 of 5 approved | no\n"
            "done The request is not finished.",
        ],
        check,
        PAGE,
        events=events,
    )


def test_a_negative_check_can_follow_the_answer() -> None:
    assert model.list_rows(
        "done I could not complete the order.\n- two mugs | No website loaded | No"
    ) == ["- two mugs | No website loaded | No"]


def test_a_table_value_is_not_a_verdict() -> None:
    assert not model.list_rows(
        "- WHAT WAS ASKED | WHAT THE SCREENSHOT SHOWS NOW | ANSWER\n"
        "invoice amount | Paid $640.00 | $640.00\n"
        "done The invoice was $640.00."
    )


def test_answer_text_is_not_a_check_row() -> None:
    assert model.list_rows(
        "- WHAT WAS ASKED | WHAT THE SCREENSHOT SHOWS NOW | ANSWER\n"
        "- read the table | three columns | yes\n"
        "done Option | Enabled | Selected\n"
        "Dark mode | yes | no"
    ) == ["- read the table | three columns | yes"]


def test_the_dialog_of_the_page_is_left_open_and_the_user_is_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[dict] = []

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("[window.presses, window.deleted]") == [1, None]
        assert events[-1]["status"] == "stuck"
        assert events[-1]["answer"] == (
            'Not finished: I stopped before "Delete it?" to avoid repeating an action. '
            "Check the result before trying again. "
            "Done: open the folder. Missing: delete the old one."
        )

    run_script(
        monkeypatch,
        [
            "click 250 250 Delete\ndone I deleted the old one.",
            "- open the folder | open | yes\n- delete the old one | Delete it? | no\nclick 250 250 Delete",
        ],
        check,
        DIALOG,
        events=events,
    )


@pytest.mark.parametrize("empty_replies", [0, 1], ids=["same-screen", "new-screen"])
def test_a_list_without_an_action_is_continued(
    monkeypatch: pytest.MonkeyPatch, empty_replies: int
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert (
            "ended after this list, so nothing was done:\n- save it | Save | no\n"
            in texts[2 + empty_replies]
        )
        assert "still missing: save it | Save | no\n" in texts[3 + empty_replies]
        assert await page.evaluate("window.presses") == 1
        assert answer == "It is saved."

    run_script(
        monkeypatch,
        [
            "done",
            "- save it | Save | no\n",
            *([""] * empty_replies),
            SAVE,
            "done It is saved.",
            "- save it | Saved 1 | yes\ndone",
        ],
        check,
        PLAIN,
    )


def test_not_given_is_missing_when_an_action_follows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert "still missing: the price | not on this page | not given\n" in texts[2]
        assert answer == "The page does not say the price."

    run_script(
        monkeypatch,
        [
            "done I found no price.",
            "- the price | not on this page | not given\nscroll 500",
            "done The page does not say the price.",
            "- the price | on no page | not given\ndone The page does not say the price.",
        ],
        check,
        PLAIN,
    )


def test_a_fact_marked_not_given_cannot_confirm_a_guessed_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[dict] = []

    async def check(page, runner, answer, texts) -> None:
        assert answer is None
        assert events[-1]["status"] == "stuck"
        assert events[-1]["answer"] == "Not finished. Missing: the price."

    run_script(
        monkeypatch,
        ["done 99 dollars.", "- the price | absent | not given\ndone"],
        check,
        PLAIN,
        events=events,
    )


def test_what_the_page_does_not_say_counts_once_the_user_is_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert len(texts) == 2
        assert answer == "The page does not say the price."

    run_script(
        monkeypatch,
        [
            "done I found no price.",
            "- the price | not on the page | not given\ndone The page does not say the price.",
        ],
        check,
        PAGE,
    )


@pytest.mark.parametrize(
    "first, report",
    [("done Sent.", "Not confirmed: Sent."), ("done", "Not confirmed.")],
)
@pytest.mark.parametrize("noted", [[], ["- title | Draft | yes\nnote Draft\n"]])
def test_a_bare_done_without_a_list_cannot_confirm_a_guess(
    monkeypatch: pytest.MonkeyPatch, noted: list[str], first: str, report: str
) -> None:
    events: list[dict] = []

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.presses") is None
        assert events[-1]["status"] == "stuck"
        assert answer is None
        assert events[-1]["answer"] == report
        assert "had no such lines" in texts[-1]

    run_script(
        monkeypatch,
        [first, *noted, "done", "done"],
        check,
        PAGE,
        events=events,
    )


def test_without_the_list_nothing_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[dict] = []

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.presses") == 1
        assert [ASKED in text for text in texts] == [False, True, True]
        assert "had no such lines" in texts[2]
        assert events[-1]["status"] == "stuck"
        assert events[-1]["answer"] == "Not confirmed: It is saved."

    run_script(
        monkeypatch,
        [SAVE + "done It is saved.", SAVE, SAVE],
        check,
        PLAIN,
        events=events,
    )


def test_the_done_after_the_last_check_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert len(texts) == 2 * executor.MAX_CHECKS + 1
        assert answer == "Giving up."

    run_script(
        monkeypatch,
        ["done", UNSAVED] * executor.MAX_CHECKS + ["done Giving up."],
        check,
        PLAIN,
    )


def test_without_the_option_a_reply_of_only_a_list_gets_the_usual_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(executor, "CHECKS", False)
    monkeypatch.setattr(model, "CHECKS", False)

    async def check(page, runner, answer, texts) -> None:
        assert NO_ACTION_NOTE in texts[1]
        assert "ended after this list" not in texts[1]
        assert answer == "It is sent."

    run_script(
        monkeypatch,
        ["- send it | Send | no", CLICK, "done It is sent."],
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


def run_verified(
    monkeypatch: pytest.MonkeyPatch,
    response: httpx.Response,
    check,
    events: list[dict],
    replies: tuple[str, ...] = (
        "done It is saved.",
        SAVE + "done It is saved.",
        "done",
    ),
    content: str = PLAIN,
    checks: bool = False,
) -> list[dict]:
    """A run of a page, by default without the page check, with the verifier's requests answered by response."""
    monkeypatch.setattr(executor, "CHECKS", checks)
    monkeypatch.setattr(model, "CHECKS", checks)
    sent: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return response

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(answer), base_url="http://model"
    )

    def connect(runner: executor.Executor, count: int) -> None:
        runner.notes_client = client
        start_turn(runner.emit, "turn")

    run_script(
        monkeypatch,
        list(replies),
        check,
        content,
        events=events,
        on_request=connect,
    )
    return sent


def test_a_wrong_done_is_reported_back_and_corrected_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(executor, "FRESH_VERIFIER", True)
    events: list[dict] = []
    verdict = "- save it | not saved | no\n- title | Draft | yes\nVERDICT no"

    async def check(page, runner, answer, texts) -> None:
        assert answer == "It is saved."
        assert await page.evaluate("window.presses") == 1
        assert "found: save it | not saved | no\n" in texts[1] + "\n"

    sent = run_verified(
        monkeypatch,
        httpx.Response(200, json={"choices": [{"message": {"content": verdict}}]}),
        check,
        events,
    )
    [body] = sent
    system, user = body["messages"]
    assert system["content"] == FRESH_VERIFIER_PROMPT
    image, text = user["content"]
    assert image["type"] == "image_url"
    assert text["text"].startswith("Request: request\n")
    assert "Controls:" not in text["text"]
    assert text["text"].endswith(
        "Actions already done for what the user now says:\nnone"
    )
    assert body["reasoning_effort"] == "low"
    assert "fresh_verifier" in [event.get("kind") for event in events]


def test_a_verifier_no_after_the_page_check_lets_the_correction_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(executor, "FRESH_VERIFIER", True)
    verdict = "- save it | not saved | no\nVERDICT no"

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.presses") == 2

    run_verified(
        monkeypatch,
        httpx.Response(200, json={"choices": [{"message": {"content": verdict}}]}),
        check,
        [],
        replies=(
            SAVE,
            "done It is saved.",
            "- save it | Saved 1 | yes\ndone It is saved.",
            SAVE,
            "done It is saved.",
            "- save it | Saved 2 | yes\ndone It is saved.",
        ),
        checks=True,
    )


@pytest.mark.parametrize("is_on", [False, True], ids=["off", "error"])
def test_the_done_counts_when_the_verifier_is_off_or_fails(
    monkeypatch: pytest.MonkeyPatch, is_on: bool
) -> None:
    monkeypatch.setattr(executor, "FRESH_VERIFIER", is_on)

    async def check(page, runner, answer, texts) -> None:
        assert answer == "It is saved."
        assert len(texts) == 1

    assert len(run_verified(monkeypatch, httpx.Response(500), check, [])) == is_on


def test_a_verifier_no_cannot_send_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(executor, "FRESH_VERIFIER", True)
    events: list[dict] = []
    verdict = "- send it | still in editor | no\nVERDICT no"

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.presses") == 1
        assert events[-1]["status"] == "stuck"
        assert "Missing: send it." in events[-1]["answer"]

    run_verified(
        monkeypatch,
        httpx.Response(200, json={"choices": [{"message": {"content": verdict}}]}),
        check,
        events,
        replies=(*CONFIRMED_SEND, "done Sent.", CLICK),
        content=PAGE,
    )
