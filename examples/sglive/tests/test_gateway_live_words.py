"""The bar keeps all the words of a long speech that is cut into parts while it is judged."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import Mock

import pytest
from gateway.bar.state import Bar
from gateway.session.speech import Heard
from test_gateway_pause import working_gateway


def part(before: Heard | None = None, **words: str) -> Heard:
    return Heard(
        progress=None,
        confirmation_id=0,
        question_id=None,
        conversation_generation=0,
        lead=0,
        caption=None,
        before=before,
        **words,
    )


def hearing() -> Bar:
    bar = Bar(chinese=True)
    bar.apply({"type": "speech_started"})
    return bar


def test_the_words_of_all_the_parts_before_are_kept_in_order() -> None:
    first = part(text="帮我把发票找出来。")
    # Not transcribed to its end yet: the longest reading of its beginning stands for it.
    second = part(first, partial="按日期排好，")
    assert part(second).words_before() == "帮我把发票找出来。按日期排好，"
    assert first.words_before() == ""


def test_the_bar_shows_the_parts_before_ahead_of_the_live_words() -> None:
    for event in (
        {"type": "speech_preview", "text": "然后打开网站"},
        {"type": "user_text", "text": "然后打开网站", "partial": True},
    ):
        bar = hearing()
        bar.apply(event | {"earlier": "按日期排好。"})
        assert bar.view(time.monotonic()).preview == "按日期排好。然后打开网站"
        bar.apply({"type": "speech_preview", "text": "另一句话"})
        assert bar.view(time.monotonic()).preview == "另一句话"


def test_the_gateway_sends_the_parts_before_with_both_kinds_of_live_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            gateway.bar = Mock()
            gateway.hearing = part(part(text="按日期排好。"))
            await gateway.first_words.hear("然后打开网站", is_final=False)
            preview = gateway.broadcast.await_args_list[0].args[0]
            assert preview["type"] == "speech_preview"
            assert preview["earlier"] == "按日期排好。"
            gateway.routed = gateway.hearing
            assert gateway.transcript("然后打开网站", True)["earlier"] == "按日期排好。"
            assert "earlier" not in gateway.transcript("然后打开网站", False)

    asyncio.run(run())
