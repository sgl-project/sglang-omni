"""Input that a browser takes for itself, which a key press sent to the page does not reach."""

from __future__ import annotations

import sys
from typing import Literal

from playwright.async_api import Page

BrowserCommand = Literal[
    "back", "forward", "reload", "open_blank", "close", "reopen", "next", "previous"
]
COMMANDS: dict[str, BrowserCommand] = {
    "alt+arrowleft": "back",
    "alt+arrowright": "forward",
    "f5": "reload",
    "control+r": "reload",
    "control+t": "open_blank",
    "control+w": "close",
    "control+shift+t": "reopen",
    "control+tab": "next",
    "control+shift+tab": "previous",
}
MAC_COMMANDS: dict[str, BrowserCommand] = {
    "meta+arrowleft": "back",
    "meta+arrowright": "forward",
    "meta+r": "reload",
    "meta+t": "open_blank",
    "meta+w": "close",
    "meta+shift+t": "reopen",
}
# Note (Jiaxin Deng): frameworks copy the value into the attribute that a reset goes back to, so a typed-in field may
# look untouched; the focus, or :user-valid once it is left, gives it away. A rich-text box has no value to compare.
EDITED_JS = """fields=>fields.some(field=>{
if((field.value??field.innerText.trim())&&field.matches(':read-write:is(:focus,:user-valid,:user-invalid,[contenteditable])'))return true;
const form=document.createElement('form'),clean=field.cloneNode(true);form.append(clean);
HTMLFormElement.prototype.reset.call(form);return field.value!==clean.value||field.checked!==clean.checked})"""


def browser_key(combination: str) -> BrowserCommand | None:
    """The Tabs method a key combination calls in a browser, or None for a key that goes to the page."""
    *modifiers, key = combination.lower().split("+")
    name = "+".join([*sorted(modifiers), key])
    if sys.platform == "darwin":
        return COMMANDS.get(name) or MAC_COMMANDS.get(name)
    else:
        return COMMANDS.get(name)


async def has_edits(page: Page) -> bool:
    """Whether a field of the page, in any of its frames, holds something else than the page put there."""
    for frame in page.frames:
        fields = frame.locator("input,textarea,select,[contenteditable]")
        if await fields.evaluate_all(EDITED_JS):
            return True
        else:
            pass
    return False
