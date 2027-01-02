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
from gateway.bar.state import describe, one_line
from gateway.child_process import is_credential
from gateway.executor.browser import UserActed
from gateway.executor.checks import Unanswered
from gateway.executor.model import BrokenReply, FilteredReply
from gateway.executor.requests import LOG_PREFIX
from gateway.remote import TakenOver
from gateway.session.options import ASR_URL
from playwright.async_api import Error as PlaywrightError

# The words of Playwright and of the two desktop backends for a key they do not have.
UNKNOWN_KEY = re.compile(r"unknown (key|macos (shortcut|keys))", re.IGNORECASE)
# The words of the desktop backends when the user took a permission away, and for a dialog that only the user may answer.
LOST_PERMISSION = re.compile(r"lost desktop control permission", re.IGNORECASE)
MONITORING_STOPPED = re.compile(r"input monitoring stopped", re.IGNORECASE)
SYSTEM_DIALOG = re.compile(r"(macos|windows) is asking you", re.IGNORECASE)
SHORTEST_SECRET = 8
# The type or code of an error is one word, such as "invalid_request_error".
ERROR_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,59}")
LONGEST_ACTION = 40
# Why the executor ended a task, and what the user can do about it.
ENDINGS = {
    "no_command": (
        "模型多次未给出可执行的操作。",
        "The model gave no usable step several times.",
        "请重新说一遍，或更换模型。",
        "Say it again, or choose another model.",
    ),
    "refused": (
        "模型拒绝执行此请求。",
        "The model refused to do this.",
        "请换一种说法，或更换模型。",
        "Say it in another way, or choose another model.",
    ),
    "gave_up": (
        "模型无法继续，且未说明原因。",
        "The model gave up and did not say why.",
        "请描述得更具体，或每次只提一项要求。",
        "Say it in more detail, or one thing at a time.",
    ),
    "no_effect": (
        "同一操作已重复多次，画面无明显变化。",
        "The same action was repeated and the screen hardly changed.",
        "请查看屏幕，手动完成这一步，或换一种说法。",
        "Look at the screen, then do this step yourself or say it in another way.",
    ),
    "same_download": (
        "同一文件已连续下载三次。",
        "The same download was started three times in a row.",
        "请查看“下载”文件夹，再说明剩余的要求。",
        "Look in the Downloads folder, then say what is left to do.",
    ),
    "step_failed": (
        "同一操作连续三次失败。",
        "The same step failed three times in a row.",
        "请查看屏幕，手动完成这一步，或稍后重试。",
        "Look at the screen, then do this step yourself or try again later.",
    ),
    "page_silent": (
        "要打开的页面没有响应。",
        "The page to open does not answer.",
        "请检查网络，或稍后重试。",
        "Check the network, or try again later.",
    ),
    "action_limit": (
        "任务已达到步数上限。",
        "The task used all the steps it may take.",
        "请查看屏幕，再说明剩余的要求。",
        "Look at the screen, then say what is left to do.",
    ),
}


def error_code(error: Exception) -> str:
    """What failed, for a client that shows its own words instead of the message."""
    if isinstance(
        error, (httpx.HTTPError, anthropic.APIError, BrokenReply, FilteredReply)
    ):
        return "model"
    elif isinstance(error, PlaywrightError) and not UNKNOWN_KEY.search(str(error)):
        return "screen"
    else:
        return "internal"


def may_pass(error: Exception) -> bool:
    """Whether trying again may help: not when the user must act first or did, and a model that failed was asked again already."""
    return not isinstance(
        error,
        (
            httpx.HTTPError,
            anthropic.APIError,
            BrokenReply,
            FilteredReply,
            Unanswered,
            TakenOver,
        ),
    ) and not any(
        words.search(str(error))
        for words in (
            UNKNOWN_KEY,
            LOST_PERMISSION,
            MONITORING_STOPPED,
            SYSTEM_DIALOG,
        )
    )


def lost_permission(error: Exception) -> bool:
    return isinstance(error, PlaywrightError) and bool(
        LOST_PERMISSION.search(str(error))
    )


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
                "模型服务请求过多或额度已用完，请稍后重试，或检查账户。",
                "The model service is over its limit. Try later or check your account.",
            )
        else:
            sentences = (
                "模型服务出错，请稍后重试，或到 Voxt 的“设置 › SGLive”换模型。",
                "The model service failed. Try later or choose another model in Voxt.",
            )
    elif isinstance(
        error, (httpx.TimeoutException, anthropic.APITimeoutError)
    ) and not isinstance(error, httpx.ConnectTimeout):
        sentences = (
            "模型响应超时，请稍后重试，或检查网络。",
            "The model did not answer in time. Try later or check the network.",
        )
    elif isinstance(error, (httpx.HTTPError, anthropic.APIError)):
        sentences = (
            "无法连接模型，请检查网络，或到 Voxt 的“设置 › SGLive”检查。",
            "No connection to the model. Check the network, or SGLive in Voxt.",
        )
    elif isinstance(error, BrokenReply):
        sentences = (
            "模型的回复多次中断，请稍后重试，或更换模型。",
            "The model's replies kept breaking off. Try later or choose another.",
        )
    elif isinstance(error, FilteredReply):
        sentences = (
            "这一步被模型服务的内容过滤拦截，请换一种说法。",
            "The model service filtered this step. Say it in another way.",
        )
    elif isinstance(error, Unanswered):
        sentences = (
            "应用响应超时，操作可能已完成，请先查看屏幕，再决定是否重试。",
            "The app did not answer, but it may be done. Look before you retry.",
        )
    elif isinstance(error, UserActed):
        sentences = (
            "您同时操作了鼠标或键盘，这一步没有做完，请再说一遍。",
            "You used the mouse or keyboard at the same time. Say it again.",
        )
    elif UNKNOWN_KEY.search(str(error)):
        sentences = (
            "SGLive 不支持此按键，请换一种说法。",
            "SGLive does not know this key. Say it in another way.",
        )
    elif lost_permission(error):
        sentences = (
            "缺少辅助功能、屏幕录制或输入监控权限，请在“系统设置”里允许 Voxt。",
            "Voxt needs Accessibility, Screen Recording and Input Monitoring.",
        )
    elif MONITORING_STOPPED.search(str(error)):
        sentences = (
            "SGLive 收不到键盘和鼠标的动静了，请关掉再打开。",
            "SGLive stopped seeing your keys. Close it and open it again.",
        )
    elif SYSTEM_DIALOG.search(str(error)):
        sentences = (
            "系统对话框正在等待处理，请先处理，再重试。",
            "The system is asking you something. Answer it, then try again.",
        )
    else:
        sentences = (
            "任务未完成，请重试。原因见 Voxt 的“日志”页。",
            "That did not work. Try again. The reason is under Logs in Voxt.",
        )
    return sentences[0] if chinese else sentences[1]


def stopped_at(steps: list[dict[str, object]], may_repeat: bool, chinese: bool) -> str:
    """How far a task got before it ended, and whether saying it again can do something twice."""
    if not steps:
        return (
            "任务已停止，未完成任何操作。"
            if chinese
            else "Stopped before any step was done."
        )
    else:
        last = steps[-1]
        action = one_line(describe(last.get("action", {}), chinese), LONGEST_ACTION)
        count = last.get("step", 0) + 1
        failed = last.get("status") == "failed"
    if chinese:
        place = (
            f"执行 {count} 步后停止，最后一步：{action}（失败）。"
            if failed
            else f"执行 {count} 步后停止，最后一步：{action}。"
        )
        warning = "部分操作可能已生效，请先检查，再决定是否重做。"
    else:
        step_count = "1 step" if count == 1 else f"{count} steps"
        place = (
            f"Stopped after {step_count}, the last one: {action} (failed)."
            if failed
            else f"Stopped after {step_count}, the last one: {action}."
        )
        warning = (
            " Some actions may have taken effect, so check before you repeat them."
        )
    return place + (warning if may_repeat else "")


def ending_sentence(reason: str, chinese: bool, partial: str = "") -> str:
    why_chinese, why, advice_chinese, advice = ENDINGS[reason]
    if partial:
        advice_chinese = f"任务未完成，目前的结果：{partial}"
        advice = f"It is not finished. {partial}"
    return why_chinese + advice_chinese if chinese else f"{why} {advice}"


def paused_task_instruction(chinese: bool) -> str:
    if chinese:
        return "原任务已暂停。是否继续？请说“是”或“继续原任务”继续，说“不”停止，或重新说出指令。"
    else:
        return "The original task is paused. Would you like to resume it? Say yes or 'resume previous task' to continue, no to stop, or repeat your instruction."


def unheard_sentence(chinese: bool) -> str:
    """Why a step that sends, deletes or pays waits after words that got no verdict."""
    if chinese:
        return "刚才有人说话，我没能确定是不是对我说的，所以这一步还没有执行。"
    else:
        return "Someone spoke just now and I could not tell whether it was meant for me, so this step has not been done yet. "


def paused_sentence(reason: str, chinese: bool) -> str:
    """What the user reads when a change to the running task failed."""
    if chinese:
        return f"指令未能确认。{paused_task_instruction(True)}（{reason}）"
    else:
        return f"The instruction could not be confirmed. {paused_task_instruction(False)} ({reason})"


def refusal(error: httpx.HTTPStatusError) -> str:
    """The type of a refusal and the fields of the request it names. Its other words can repeat what the user said."""
    try:
        body = error.response.json()
        reason = body.get("error") or body.get("message") or body.get("detail")
    except (AttributeError, ValueError, httpx.ResponseNotRead):
        return ""
    if isinstance(reason, dict):
        words = [reason.get("type"), reason.get("code")]
        reason = reason.get("message")
    else:
        words = [body.get("type"), body.get("code")]
    found = [w for w in words if isinstance(w, str) and ERROR_WORD.fullmatch(w)]
    request = error.request
    # The body of an upload cannot be read again, and it has no fields to name.
    if isinstance(reason, str) and request.headers.get("Content-Type", "").startswith(
        "application/json"
    ):
        found += [
            field
            for field in json.loads(request.content)
            if re.search(rf"\b{re.escape(field)}\b", reason)
        ]
    else:
        pass
    return f"({', '.join(dict.fromkeys(found))})" if found else ""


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
