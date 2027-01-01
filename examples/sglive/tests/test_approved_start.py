"""What the bar says once SGLive has started, as Chenyang chose it. Please do not change it without Chenyang's permission.

The sounds of a start, its first words and their width are in Voxt/app/sglive_start_test.go."""

import pytest
from gateway.bar.state import Bar


def started_bar(chinese: bool) -> Bar:
    bar = Bar(chinese=chinese)
    bar.apply({"type": "session_state", "connected": True})
    bar.apply({"type": "started", "shown": True})
    return bar


@pytest.mark.parametrize(
    ("chinese", "words", "listening"),
    [
        (True, "SGLive 启动成功", "正在监听"),
        (False, "SGLive is ready", "Listening"),
    ],
)
def test_the_bar_says_that_sglive_has_started(
    chinese: bool, words: str, listening: str
) -> None:
    bar = started_bar(chinese)
    assert bar.view().brief == words
    # Also when the microphone turns on meanwhile.
    bar.apply({"type": "mic_state", "active": True, "pending": False})
    assert bar.view().brief == words
    bar.apply({"type": "started", "shown": False})
    assert bar.view().brief == listening


def test_what_the_user_needs_to_know_comes_first() -> None:
    bar = started_bar(chinese=True)
    bar.apply(
        {
            "type": "mic_state",
            "active": False,
            "pending": False,
            "message": "没有麦克风",
        }
    )
    assert bar.view().brief == "没有麦克风"
    bar = started_bar(chinese=True)
    bar.apply({"type": "speech_started"})
    assert bar.view().brief == "正在听"
