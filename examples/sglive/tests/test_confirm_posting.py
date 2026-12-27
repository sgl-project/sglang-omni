"""Posting, ordering and sending money ask first, also on a button that a script handles without a form."""

import pytest
from gateway.executor.actions import RISKY
from test_executor_lines import run_script

BUTTON = """<body style="margin:0"><div role=button tabindex=0 onclick="window.done = true"
 style="position:absolute;left:0;top:0;width:100%;height:100vh">{label}</div>"""


@pytest.mark.parametrize(
    "label, asks",
    [
        ("Post", True),
        ("Post all", True),
        ("Publish now", True),
        ("Tweet", True),
        ("Post comment", False),
        ("Publish changes", True),
        ("Place your order", True),
        ("发布", True),
        ("发 帖", True),
        ("立即发表", True),
        ("发布文章", True),
        ("发表评论", False),
        ("确认转账", True),
        ("Blog posts", False),
        ("Post office opening hours", False),
        ("Postpone", False),
        ("Replace order", False),
        ("Marketplace orders", False),
        ("发布时间", False),
        ("新品发布会", False),
    ],
)
def test_a_button_that_posts_asks_first(
    monkeypatch: pytest.MonkeyPatch, label: str, asks: bool
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.done") is True
        assert runner.confirm.await_count == asks

    # The model names no control, so only what the page says can raise the question.
    run_script(monkeypatch, ["click 500 500\n"], check, BUTTON.format(label=label))


@pytest.mark.parametrize("words", ["Post button", "the Post button", "发布按钮"])
def test_the_models_own_words_for_the_button_ask_too(words: str) -> None:
    assert RISKY.search(words)
