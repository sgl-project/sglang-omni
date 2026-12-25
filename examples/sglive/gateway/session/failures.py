"""Says why a request failed, to a client, to the user of SGLive's own bar and to the log."""

from __future__ import annotations

import os
import re
import traceback
from pathlib import Path
from urllib.parse import urlsplit

import anthropic
import httpx
from gateway.executor.checks import Unanswered
from gateway.session.options import ASR_URL
from playwright.async_api import Error as PlaywrightError

# The words of Playwright and of the two desktop backends for a key they do not have.
UNKNOWN_KEY = re.compile(r"unknown (key|macos (shortcut|keys))", re.IGNORECASE)
# The words of the macOS backend when the user took a permission away, and for a dialog that only the user may answer.
LOST_PERMISSION = re.compile(r"lost desktop control permission", re.IGNORECASE)
SYSTEM_DIALOG = re.compile(r"macos is asking you", re.IGNORECASE)
# Voxt looks for these words on standard error (Voxt/internal/sglive/process.go).
LOG_PREFIX = "SGLive could not do a request: "
SHORTEST_SECRET = 8


def error_code(error: Exception) -> str:
    """What failed, for a client that shows its own words instead of the message."""
    if isinstance(error, (httpx.HTTPError, anthropic.APIError)):
        return "model"
    elif isinstance(error, PlaywrightError) and not UNKNOWN_KEY.search(str(error)):
        return "screen"
    else:
        return "internal"


def failure_sentence(error: Exception, is_recognizing: bool) -> str:
    """One line for SGLive's bar in Voxt, which is Chinese only."""
    if is_recognizing:
        return "语音识别失败，请到 Voxt 的“设置 → 语音识别模型”检查。"
    elif isinstance(error, (httpx.HTTPStatusError, anthropic.APIStatusError)):
        status_code = error.response.status_code
        if status_code in (401, 403):
            return "模型服务拒绝了 API Key，请到 Voxt 的“设置 → 语言模型”检查。"
        elif status_code == 429:
            return "模型服务请求太多或额度已用完，请稍后再试，或检查账户。"
        else:
            return "模型服务出错，请稍后再试，或到 Voxt 的“设置 → SGLive”换模型。"
    elif isinstance(
        error, (httpx.TimeoutException, anthropic.APITimeoutError)
    ) and not isinstance(error, httpx.ConnectTimeout):
        return "模型没有及时回答，请稍后再试，或检查网络。"
    elif isinstance(error, (httpx.HTTPError, anthropic.APIError)):
        return "连不上模型，请检查网络，或到 Voxt 的“设置 → SGLive”检查。"
    elif isinstance(error, Unanswered):
        return "App 没有及时回应，可能已经完成，请先看一下屏幕，再决定是否重试。"
    elif UNKNOWN_KEY.search(str(error)):
        return "SGLive 不认识这个按键，请换一种说法。"
    elif LOST_PERMISSION.search(str(error)):
        return "缺少辅助功能或输入监控权限，请在“系统设置 → 隐私与安全性”允许 Voxt。"
    elif SYSTEM_DIALOG.search(str(error)):
        return "macOS 正在等你回答一个系统对话框，请先回答，再试一次。"
    else:
        return "这次没有完成，请再试一次。原因见 Voxt 的“日志”页。"


def failure_log_line(error: Exception) -> str:
    """Why a request failed in one line, without the key, the secret path of the speech address and the user's words."""
    if isinstance(error, (httpx.HTTPError, anthropic.APIError)):
        text = " ".join(f"{type(error).__name__}: {error}".split())
    else:
        # Note (Jiaxin Deng): the text of these errors can quote the request, the model's reply or the screen.
        place = traceback.extract_tb(error.__traceback__)[-1]
        text = f"{type(error).__name__} in {Path(place.filename).name}:{place.lineno}"
    for secret in (
        os.environ.get("EXECUTOR_API_KEY", "").strip(),
        urlsplit(ASR_URL).path.removesuffix("/v1"),
    ):
        if len(secret) >= SHORTEST_SECRET:
            text = text.replace(secret, "[hidden]")
        else:
            pass
    return f"{LOG_PREFIX}{text[:500]}"
