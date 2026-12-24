"""Keep the pending action readable while the user answers a confirmation."""

import sys

import pytest
from gateway.bar.state import LINE_CHARACTERS, Bar, Phase

if sys.platform == "darwin":
    from gateway.bar import macos as bar_macos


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
    assert view.confirmation_action == action
    assert view.confirming


@pytest.mark.parametrize(
    "chinese,question",
    [(True, "点击 Start（结账页面）"), (False, "click Start on a checkout page")],
)
def test_the_question_says_that_it_is_a_checkout_page(
    chinese: bool, question: str
) -> None:
    action = {"action": "click", "target": "Start", "checkout": True}
    view = Bar(chinese=chinese).apply({"type": "confirm_request", "action": action})
    assert view.confirmation_action == question


@pytest.mark.parametrize(
    "target",
    [
        "发送这封邮件给所有审批人，包含附件和本月完整财务报表。" * 12 + "最终收件人",
        "https://example.org/" + "long-target-without-spaces" * 20 + "/final-target",
    ],
)
def test_long_confirmation_keeps_the_complete_action_beyond_short_status(
    target: str,
) -> None:
    """The pending action's tail was lost when its shared status was shortened."""
    view = Bar(chinese=True).apply(
        {"type": "confirm_request", "action": {"action": "click", "target": target}}
    )
    assert view.confirmation_action == f"点击 {target}"
    assert len(view.confirmation_action) > LINE_CHARACTERS
    assert len(view.status) == LINE_CHARACTERS
    assert target[-12:] not in view.status


def test_confirmation_keeps_unicode_and_removes_incomplete_surrogates() -> None:
    """Native text receives complete Unicode without losing the action's contents."""
    target = "提交 👨‍👩‍👧‍👦 的 cafe\u0301 文件\n完整目标\ud800末尾"
    view = Bar(chinese=True).apply(
        {
            "type": "confirm_request",
            "action": {"action": "click", "target": target, "again": True},
        }
    )
    assert (
        view.confirmation_action
        == "再次：点击 提交 👨‍👩‍👧‍👦 的 cafe\u0301 文件\n完整目标末尾"
    )
    assert view.confirmation_action.encode("utf-8").decode() == view.confirmation_action


def test_replacement_confirmation_has_only_the_new_action() -> None:
    """A second confirmation must replace the old full action while hearing."""
    bar = Bar()
    first_target = "old action " * 30 + "old-only-tail"
    first = bar.apply(
        {
            "type": "confirm_request",
            "action": {"action": "click", "target": first_target},
        }
    )
    bar.apply({"type": "speech_started"})
    replacement = bar.apply(
        {
            "type": "confirm_request",
            "action": {"action": "click", "target": "new action"},
        }
    )
    assert first.confirmation_action.endswith("old-only-tail")
    assert replacement.phase is Phase.HEARING and replacement.confirming
    assert replacement.confirmation_action == "click new action"
    assert (
        bar.apply({"type": "speech_stopped"}).confirmation_action == "click new action"
    )


@pytest.mark.parametrize(
    "resolution",
    [
        {"type": "action_started", "action": {"action": "click", "target": "Send"}},
        {
            "type": "action",
            "action": {"action": "click", "target": "Send"},
            "step": 0,
        },
        {"type": "declined", "action": {"action": "click", "target": "Send"}},
        {"type": "done", "answer": "Sent"},
        {"type": "stopped", "reason": "key"},
        {"type": "session_state", "connected": False},
        {"type": "task", "route": "look"},
        {"type": "action_feedback", "status": "failed", "message": "Blocked"},
        {"type": "dictation", "on": True},
        {"type": "error", "message": "Task failed", "terminal": True},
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
        {"type": "ignored", "text": "", "reason": "no_speech"},
    ):
        view = bar.apply(event)
        assert view.phase is Phase.HEARING and view.confirming
        assert view.status == prompt.status
        assert view.confirmation_action == prompt.confirmation_action == "click Send"
    assert bar.apply({"type": "speech_stopped"}).confirming
    resolved = bar.apply(resolution)
    assert not resolved.confirming and resolved.confirmation_action == ""
    assert bar.apply({"type": "speech_started"}).confirmation_action == ""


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
