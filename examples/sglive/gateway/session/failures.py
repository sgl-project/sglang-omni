"""Says why a request failed, to a client, to the user of SGLive's own bar and to the log."""

from __future__ import annotations

import json
import os
import re
import traceback
from pathlib import Path
from urllib.parse import urlsplit

import anthropic
import httpx
from gateway.child_process import is_credential
from gateway.executor.checks import Unanswered
from gateway.session.options import ASR_URL
from playwright.async_api import Error as PlaywrightError

# The words of Playwright and of the two desktop backends for a key they do not have.
UNKNOWN_KEY = re.compile(r"unknown (key|macos (shortcut|keys))", re.IGNORECASE)
# The words of the desktop backends when the user took a permission away, and for a dialog that only the user may answer.
LOST_PERMISSION = re.compile(r"lost desktop control permission", re.IGNORECASE)
SYSTEM_DIALOG = re.compile(r"(macos|windows) is asking you", re.IGNORECASE)
# Voxt looks for these words on standard error (Voxt/internal/sglive/process.go).
LOG_PREFIX = "SGLive could not do a request: "
SHORTEST_SECRET = 8
# A validator can write the request itself after this word, and a server can quote a part of it.
ECHOED_INPUT = re.compile(r"\binput(?:_value)?\b['\"]?\s*[=:]", re.IGNORECASE)
QUOTE = re.compile(r"(?<!\w)(['\"`])(.*?)(?:\1(?!\w)|$)", re.DOTALL)


def error_code(error: Exception) -> str:
    """What failed, for a client that shows its own words instead of the message."""
    if isinstance(error, (httpx.HTTPError, anthropic.APIError)):
        return "model"
    elif isinstance(error, PlaywrightError) and not UNKNOWN_KEY.search(str(error)):
        return "screen"
    else:
        return "internal"


def failure_sentence(error: Exception, is_recognizing: bool, chinese: bool) -> str:
    """One line for SGLive's bar in Voxt, in the language of the bar."""
    if is_recognizing:
        sentences = (
            "语音识别失败，请到 Voxt 的“AI 与语音”检查。",
            "Speech recognition failed. Check AI and speech in Voxt.",
        )
    elif isinstance(error, (httpx.HTTPStatusError, anthropic.APIStatusError)):
        status_code = error.response.status_code
        if status_code in (401, 403):
            sentences = (
                "模型服务拒绝了 API Key，请到 Voxt 的“AI 与语音”检查。",
                "The model refused the API key. Check AI and speech in Voxt.",
            )
        elif status_code == 429:
            sentences = (
                "模型服务请求太多或额度已用完，请稍后再试，或检查账户。",
                "The model service is over its limit. Try later or check your account.",
            )
        else:
            sentences = (
                "模型服务出错，请稍后再试，或到 Voxt 的“设置 › SGLive”换模型。",
                "The model service failed. Try later or choose another model in Voxt.",
            )
    elif isinstance(
        error, (httpx.TimeoutException, anthropic.APITimeoutError)
    ) and not isinstance(error, httpx.ConnectTimeout):
        sentences = (
            "模型没有及时回答，请稍后再试，或检查网络。",
            "The model did not answer in time. Try later or check the network.",
        )
    elif isinstance(error, (httpx.HTTPError, anthropic.APIError)):
        sentences = (
            "连不上模型，请检查网络，或到 Voxt 的“设置 › SGLive”检查。",
            "No connection to the model. Check the network, or SGLive in Voxt.",
        )
    elif isinstance(error, Unanswered):
        sentences = (
            "App 没有及时回应，可能已经完成，请先看一下屏幕，再决定是否重试。",
            "The app did not answer, but it may be done. Look before you retry.",
        )
    elif UNKNOWN_KEY.search(str(error)):
        sentences = (
            "SGLive 不认识这个按键，请换一种说法。",
            "SGLive does not know this key. Say it in another way.",
        )
    elif LOST_PERMISSION.search(str(error)):
        sentences = (
            "缺少辅助功能或输入监控权限，请在“系统设置 → 隐私与安全性”允许 Voxt。",
            "Allow Voxt Accessibility and Input Monitoring in System Settings.",
        )
    elif SYSTEM_DIALOG.search(str(error)):
        sentences = (
            "系统正在等你回答一个系统对话框，请先回答，再试一次。",
            "The system is asking you something. Answer it, then try again.",
        )
    else:
        sentences = (
            "这次没有完成，请再试一次。原因见 Voxt 的“日志”页。",
            "That did not work. Try again. The reason is under Logs in Voxt.",
        )
    return sentences[0] if chinese else sentences[1]


def paused_task_instruction(chinese: bool) -> str:
    if chinese:
        return "原任务已暂停。要继续原任务吗？请说“是”或“继续原任务”来继续，说“不”来停止，或重说指令。"
    else:
        return "The original task is paused. Would you like to resume it? Say yes or 'resume previous task' to continue, no to stop, or repeat your instruction."


def paused_sentence(reason: str, chinese: bool, *, change: bool = False) -> str:
    """What the user reads when their words during a task were lost."""
    if change:
        if chinese:
            return f"指令未能确认。{paused_task_instruction(True)}（{reason}）"
        else:
            return f"The instruction could not be confirmed. {paused_task_instruction(False)} ({reason})"
    else:
        pass
    if chinese:
        return f"没听清，任务先停在这里。请再说一遍，或说“停”。（{reason}）"
    else:
        return f"Not heard, so the task waits. Say it again, or say stop. ({reason})"


def refusal(error: httpx.HTTPStatusError) -> str:
    """What the server wrote about a request that it refused. Of its quotes, only names of the request's fields stay."""
    try:
        body = error.response.json()
        reason = body.get("error") or body.get("message") or body.get("detail")
        reason = reason.get("message") if isinstance(reason, dict) else reason
    except (AttributeError, ValueError, httpx.ResponseNotRead):
        return ""
    if not isinstance(reason, str):
        return ""
    request = error.request
    # The body of an upload cannot be read again, and it has no fields to name.
    is_json = request.headers.get("Content-Type", "").startswith("application/json")
    sent = request.content.decode(errors="replace") if is_json else ""
    # A reason that names no field of the request can repeat the user's words without quotes.
    if is_json and not any(
        re.search(rf"\b{re.escape(field)}\b", reason) for field in json.loads(sent)
    ):
        return ""

    def field_name(quote: re.Match[str]) -> str:
        return quote[0] if f'"{quote[2]}":' in sent else "[…]"

    # Without the secrets before it is cut, which could leave a part of one.
    return without_secrets(QUOTE.sub(field_name, ECHOED_INPUT.split(reason)[0]))[:200]


def without_secrets(text: str) -> str:
    keys = [value.strip() for name, value in os.environ.items() if is_credential(name)]
    # The longest first, as one can be the start of another.
    for secret in sorted(
        [*keys, urlsplit(ASR_URL).path.removesuffix("/v1")], key=len, reverse=True
    ):
        if len(secret) >= SHORTEST_SECRET:
            text = text.replace(secret, "[hidden]")
        else:
            pass
    return text


def failure_log_line(error: Exception) -> str:
    """Why a request failed in one line, without the key, the secret path of the speech address and the user's words."""
    if isinstance(error, (httpx.HTTPError, anthropic.APIError)):
        reason = refusal(error) if isinstance(error, httpx.HTTPStatusError) else ""
        text = " ".join(f"{type(error).__name__}: {reason} {error}".split())
    else:
        # Note (Jiaxin Deng): the text of these errors can quote the request, the model's reply or the screen.
        place = traceback.extract_tb(error.__traceback__)[-1]
        text = f"{type(error).__name__} in {Path(place.filename).name}:{place.lineno}"
    return f"{LOG_PREFIX}{without_secrets(text)[:500]}"
