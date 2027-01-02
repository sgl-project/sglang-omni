"""What the launch arguments and the environment choose for the executor."""

from __future__ import annotations

import sys
from pathlib import Path

from gateway.config import settings
from gateway.tick import phone_context

# Note (Jiaxin Deng): MACOS stays false with CLIENT, because the client touches the Mac and this process must not. Only
# the words of the prompts and the names of the keys are those of a Mac.
CLIENT = settings.client_screen
DESKTOP = settings.desktop or CLIENT
MACOS = DESKTOP and not CLIENT and sys.platform == "darwin"
WINDOWS = DESKTOP and not CLIENT and sys.platform == "win32"
# Note (Jiaxin Deng): inside Voxt a misheard word or a stray Esc ended tasks, so there only its shortcut, the button of the
# bar and quitting stop one.
VOICE_STOPS = not settings.supervised
ANNOTATE = (
    settings.annotate
    and WINDOWS
    and settings.status_bar
    and settings.executor_style == "line"
)
# "tools" drives a Holo-style GUI model: function calling, <observation> screenshots, a multi-turn history.
# note (luojiaxuan): "tick" drives the streaming tick policy of gateway.tick on a phone-sized page.
STYLE = settings.executor_style
# note (luojiaxuan): the isolated browser's context; the tick policy sees the phone screen it was trained on.
CONTEXT = (
    phone_context() if STYLE == "tick" else {"viewport": {"width": 1280, "height": 800}}
)
VIEWPORT = CONTEXT["viewport"]
# note (luojiaxuan): the phone page renders at three device pixels per CSS pixel; the client gets CSS-sized frames, the size action positions are given in.
PREVIEW_SCALE = {"scale": "css"} if STYLE == "tick" else {}
# Debugging aid: every screenshot and the actions taken on it are written here.
DUMP_DIR = settings.dump_dir
if DUMP_DIR:
    Path(DUMP_DIR).mkdir(parents=True, exist_ok=True)

# Let the model write down what it reads on a page, or in a window on the desktop, before it leaves it; line style.
NOTES = settings.executor_notes and STYLE == "line"
# Compare every part of the request with the page before a done counts; only measured in the browser.
CHECKS = settings.executor_check and STYLE == "line" and not DESKTOP
# Offer select "TEXT", which selects in a rich-text editor of the page.
SELECT_TEXT = settings.executor_select_text and STYLE == "line" and not DESKTOP


# Ask a model that did not do the task about the first done; only measured in the browser.
FRESH_VERIFIER = settings.fresh_verifier and STYLE == "line" and not DESKTOP


def dump(text: str) -> None:
    """Adds to the action log of DUMP_DIR, and does nothing without one."""
    if DUMP_DIR:
        with open(Path(DUMP_DIR, "log.txt"), "a", encoding="utf-8") as log:
            log.write(text + "\n")
    else:
        pass
