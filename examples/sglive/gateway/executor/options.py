"""What the launch arguments and the environment choose for the executor."""

from __future__ import annotations

import sys

from gateway.config import settings

# Note (Jiaxin Deng): MACOS stays false with CLIENT, because the client touches the Mac and this process must not. Only
# the words of the prompts and the names of the keys are those of a Mac.
CLIENT = settings.client_screen
DESKTOP = settings.desktop or CLIENT
MACOS = DESKTOP and not CLIENT and sys.platform == "darwin"
VIEWPORT = {"width": 1280, "height": 800}

# "tools" drives a Holo-style GUI model: function calling, <observation> screenshots, a multi-turn history.
STYLE = settings.executor_style
# Let the model write down what it reads on a page, or in a window on the desktop, before it leaves it; line style.
NOTES = settings.executor_notes and STYLE == "line"
