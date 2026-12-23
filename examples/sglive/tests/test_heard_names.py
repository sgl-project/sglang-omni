"""The look prompt tells the model which vocabulary names the transcript already spells right."""

import pytest
from gateway import server
from gateway.memory import EventKind

PLAIN = "fix misheard names, for example SGLang, SGLive, vLLM. "


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> server.Gateway:
    monkeypatch.setattr(server, "VOCABULARY", "SGLang, SGLive, vLLM")
    return server.Gateway()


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
    gateway: server.Gateway, text: str, examples: str
) -> None:
    assert f"for example {examples}" in gateway.look_task(text)


def test_a_name_of_an_earlier_request_is_marked_too(gateway: server.Gateway) -> None:
    gateway.memory.record(EventKind.INSTRUCTION, "正文说这周完成了 SGLive 的 API 模式")
    assert "already spelled right: SGLive. " in gateway.look_task("继续")


@pytest.mark.parametrize("text", ["搜一下 s g live", "scroll down"])
def test_a_request_without_such_a_name_keeps_the_plain_list(
    gateway: server.Gateway, text: str
) -> None:
    assert PLAIN in gateway.look_task(text)
