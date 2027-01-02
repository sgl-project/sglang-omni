"""The answers to "resume the previous task?" that need no model."""

import pytest
from gateway.session.phrases import resume_answer


@pytest.mark.parametrize(
    "text",
    ["No, thanks.", "no, thank you", "Don’t resume.", "不用，谢谢。", "不用了，谢谢"],
)
def test_a_polite_no_declines_the_resume(text: str) -> None:
    assert resume_answer(text) is False


@pytest.mark.parametrize("text", ["No, search for vLLM.", "不用了，打开邮件", "thanks"])
def test_a_request_is_not_a_no(text: str) -> None:
    assert resume_answer(text) is None
