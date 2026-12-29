"""The look prompt tells the model which vocabulary names the transcript already spells right."""

import pytest
from gateway.session.gateway import Gateway
from gateway.session.memory import EventKind
from patching import patch_all

PLAIN = "fix misheard names, for example SGLang, SGLive, vLLM. "


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> Gateway:
    patch_all(monkeypatch, "session", "VOCABULARY", "SGLang, SGLive, vLLM")
    return Gateway()


@pytest.mark.parametrize(
    "text,examples",
    [
        ("搜一下 SGLive", "SGLive, SGLang, vLLM; already spelled right: SGLive. "),
        (
            "compare vLLM with SGLive",
            "SGLive, vLLM, SGLang; already spelled right: SGLive, vLLM. ",
        ),
    ],
)
def test_a_name_heard_right_comes_first_and_is_marked(
    gateway: Gateway, text: str, examples: str
) -> None:
    assert f"for example {examples}" in gateway.look_task(text)


def test_a_name_of_an_earlier_request_is_marked_too(gateway: Gateway) -> None:
    gateway.memory.record(EventKind.INSTRUCTION, "正文说这周完成了 SGLive 的 API 模式")
    assert "already spelled right: SGLive. " in gateway.look_task("继续")


def test_names_follow_multiline_user_entries(gateway: Gateway) -> None:
    """A second line was missed in user speech but counted in an answer quoting a user."""
    gateway.memory.record(EventKind.INSTRUCTION, "Read about\nSGLive")
    gateway.memory.record(EventKind.DICTATION, "Meeting notes:\nSGLang")
    gateway.memory.record(EventKind.RESULT, 'Transcript:\nUser: "Look up vLLM"')
    assert "already spelled right: SGLang, SGLive. " in gateway.look_task("Continue.")


@pytest.mark.parametrize("text", ["搜一下 s g live", "scroll down"])
def test_a_request_without_such_a_name_keeps_the_plain_list(
    gateway: Gateway, text: str
) -> None:
    assert PLAIN in gateway.look_task(text)


def test_a_name_only_the_executor_typed_is_not_marked(gateway: Gateway) -> None:
    """The user corrected a wrongly typed name, and the prompt called that name already spelled right."""
    gateway.memory.record(EventKind.INSTRUCTION, "把标题改成 SG Live")
    gateway.memory.record(EventKind.ACTION, "type_text SGLang")
    gateway.memory.record(EventKind.RESULT, "Set the title to SGLang.")
    assert PLAIN in gateway.look_task("不对，是 SG Live")
