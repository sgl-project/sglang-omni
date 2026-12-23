"""Keep the pending action readable while the user answers a confirmation."""

import sys

import pytest
from gateway.bar import Bar, Phase

if sys.platform == "darwin":
    from gateway import bar_macos


@pytest.mark.parametrize(
    "chinese, action, prompt",
    [
        (True, "点击 发送", "请说“确认”或“取消”"),
        (False, "click Send", 'Say "confirm" or "cancel"'),
    ],
)
def test_confirmation_names_the_action_before_reply_instructions(
    chinese: bool, action: str, prompt: str
) -> None:
    bar = Bar(chinese=chinese)
    view = bar.apply(
        {
            "type": "confirm_request",
            "action": {"action": "click", "target": "发送" if chinese else "Send"},
        }
    )
    assert view.status == f"{action} · {prompt}"
    assert view.confirming


@pytest.mark.parametrize(
    "resolution",
    [
        {"type": "action_started", "action": {"action": "click", "target": "Send"}},
        {"type": "declined", "action": {"action": "click", "target": "Send"}},
        {"type": "done", "answer": "Sent"},
        {"type": "stopped", "reason": "key"},
        {"type": "session_state", "connected": False},
    ],
)
def test_confirmation_remains_pending_through_speech_until_resolved(
    resolution: dict[str, object],
) -> None:
    bar = Bar()
    prompt = bar.apply(
        {"type": "confirm_request", "action": {"action": "click", "target": "Send"}}
    )
    for event in (
        {"type": "speech_started"},
        {"type": "phase", "phase": "recognizing"},
        {"type": "user_text", "text": "confirm"},
        {"type": "error", "message": "No clear speech"},
    ):
        view = bar.apply(event)
        assert view.phase is Phase.HEARING and view.confirming
        assert view.status == prompt.status
    assert bar.apply({"type": "speech_stopped"}).confirming
    assert not bar.apply(resolution).confirming


@pytest.mark.skipif(sys.platform != "darwin", reason="Native macOS layout")
def test_native_confirmation_stays_expanded_until_answer_and_editing_end() -> None:
    bar = Bar(chinese=True)
    idle = bar.view()
    prompt = bar.apply(
        {"type": "confirm_request", "action": {"action": "click", "target": "发送"}}
    )
    hearing = bar.apply({"type": "speech_started"})
    resolved = bar.apply({"type": "done", "answer": "已发送"})
    assert [
        bar_macos.capsule_width(idle, False),
        bar_macos.capsule_width(prompt, False),
        bar_macos.capsule_width(hearing, False),
        bar_macos.capsule_width(prompt, True),
        bar_macos.capsule_width(prompt, False),
        bar_macos.capsule_width(resolved, True),
        bar_macos.capsule_width(resolved, False),
    ] == [220, 340, 340, 340, 340, 340, 220]
    font = bar_macos.AppKit.NSFont.systemFontOfSize_weight_(
        12, bar_macos.AppKit.NSFontWeightMedium
    )
    text = bar_macos.AppKit.NSAttributedString.alloc().initWithString_attributes_(
        prompt.status, {bar_macos.AppKit.NSFontAttributeName: font}
    )
    assert text.size().width < bar_macos.capsule_width(prompt, False) - 28 - 34
