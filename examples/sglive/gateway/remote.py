"""The screen of the connected client, which reads and operates it for the gateway. Behind --client-screen."""

from __future__ import annotations

import asyncio
import base64
import itertools
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from playwright.async_api import Error as PlaywrightError
from pydantic import ConfigDict, FiniteFloat, PositiveFloat, PositiveInt, TypeAdapter

ACTIONS = {"type_text": "type", "press_key": "key"}
MAX_APP_CHARACTERS = 100
LOOK_TIMEOUT_S = 10
# Why the client did not act, when the reason is the user and not the screen.
USER_REFUSALS = ("declined", "stopped", "user_input", "user_spoke")
WINDOW_SIZE = TypeAdapter(
    tuple[PositiveFloat, PositiveFloat], config=ConfigDict(allow_inf_nan=False)
)
IMAGE_SIZE = TypeAdapter(tuple[PositiveInt, PositiveInt])
CONTROL_RECTANGLE = TypeAdapter(
    tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
)


def client_result(output: dict) -> tuple[str, str]:
    """What an act of the client came to, and a sentence about it.

    done, unchanged, view_changed, failed and unsure are about the action. The other values say that the client refused it
    for the user: declined, stopped, user_input and user_spoke.
    """
    result, reason = output.get("result"), output.get("reason")
    message = str(output.get("message") or "")[:200]
    if result == "done":
        return (
            ("done", "")
            if output.get("change") == "seen"
            else ("unchanged", "no change seen")
        )
    elif result == "refused" and reason in USER_REFUSALS:
        return reason, message
    elif result in ("refused", "failed"):
        return "failed", message or "The client did not do it."
    elif result == "view_changed":
        return result, message or "The window, the focus or the target changed."
    else:
        return "unsure", message or "This may have been done."


@dataclass(frozen=True)
class ClientWindow:
    """The window of a look. Equal only for the same window in the same place."""

    id: str
    size: tuple[float, float]


@dataclass(frozen=True)
class ClientLook:
    view: str
    app: str
    window: ClientWindow
    title: str
    image: bytes
    image_size: tuple[int, int]
    controls: list[dict]


class TakenOver(PlaywrightError):
    """The user stopped the task, or clicked, typed or scrolled, which is no error."""


def read_look(output: dict, image: object) -> ClientLook:
    if "error" in output and output.get("reason") in ("stopped", "user_input"):
        raise TakenOver(str(output["error"])[:200])
    elif "error" in output:
        raise PlaywrightError(str(output["error"])[:200])
    try:
        controls = [
            {
                "role": str(entry["role"]),
                "name": str(entry["name"]),
                "state": f" [{entry['state']}]" if entry.get("state") else "",
                "rect": CONTROL_RECTANGLE.validate_python(entry["rect"]),
            }
            for entry in output["controls"]
        ]
        return ClientLook(
            str(output["view"]),
            str(output["app"]),
            ClientWindow(
                str(output["window"]), WINDOW_SIZE.validate_python(output["size"])
            ),
            str(output["title"]),
            base64.b64decode(image, validate=True),
            IMAGE_SIZE.validate_python(output["image_size"]),
            controls,
        )
    except (KeyError, TypeError, ValueError):
        raise PlaywrightError("The client sent a look that cannot be read") from None


def control_at(action: dict, look: ClientLook) -> int | None:
    """The number of the smallest listed control at the position of a click."""
    x, y = (action[axis] / 1000 * size for axis, size in zip("xy", look.window.size))
    under = [
        ((right - left) * (bottom - top), number)
        for number, control in enumerate(look.controls, 1)
        for left, top, right, bottom in [control["rect"]]
        if left <= x < right and top <= y < bottom
    ]
    return min(under)[1] if under else None


def is_named(control: dict, element: str) -> bool:
    """Whether element is the control's name, with or without its role after it."""
    # Note (Jiaxin Deng): the whole name. A click that lands beside its target must not take "Don't Save" for "Save".
    name, role, said = (
        " ".join(text.split()).casefold()
        for text in (control["name"], control["role"], element)
    )
    return said in (name, f"{name} {role}")


def client_click_target(
    action: dict, number: int | None, look: ClientLook
) -> tuple[int | None, str]:
    """Check that a requested click names a control, without sending a client call."""
    if action["action"] != "click" or "modifiers" in action:
        return None, "only click works on this screen yet"
    elif number is not None:
        return number, ""
    else:
        message = "only a control in the Controls list can be clicked, with click #N"
        number = control_at(action, look)
        if number is None:
            return None, message
        control = look.controls[number - 1]
        element = str(action.get("element", ""))
        if not is_named(control, element):
            return None, f"\"{control['name']}\" is there; {message}"
        else:
            return number, ""


class ClientScreen:
    """Stands in for the page of a browser. Each call to the client has an id, and the client answers it once."""

    url = "desktop://client"

    def __init__(self, send: Callable[[dict], Awaitable[None]]) -> None:
        self.send = send
        # Whether the client said that it answers calls.
        self.ready = False
        # The app where the user began to speak.
        self.app = ""
        # The window of the newest look, for the model: a task can lead to another app than the user's.
        self.shown = ""
        self.call_ids = itertools.count(1)
        self.waiting: dict[str, asyncio.Future[dict]] = {}

    async def title(self) -> str:
        return self.app or "unknown"

    async def act(self, action: dict) -> dict:
        """Has no timeout: the client may ask the user first."""
        name = ACTIONS.get(action["action"], action["action"])
        return await self.call("act", {**action, "action": name})

    async def wait_idle(self) -> None:
        """A follow-up must not ask for a view while the held task still has a client call in flight."""
        try:
            async with asyncio.timeout(LOOK_TIMEOUT_S):
                while self.waiting:
                    await asyncio.wait(tuple(self.waiting.values()))
        except TimeoutError:
            raise PlaywrightError("The previous client call is still running") from None

    async def look(self) -> ClientLook:
        try:
            async with asyncio.timeout(LOOK_TIMEOUT_S):
                output = await self.call("look", {})
        except TimeoutError:
            raise PlaywrightError(
                "The client did not show its screen in time"
            ) from None
        look = read_look(output, output.get("image"))
        self.shown = " - ".join(filter(None, (look.app, look.title)))
        return look

    async def click(self, action: dict, number: int | None, look: ClientLook) -> dict:
        """Clicks control number of look, or the listed control of the action's name at its position."""
        element = str(action.get("element", ""))
        number, message = client_click_target(action, number, look)
        if number is None:
            return {"result": "failed", "message": message}
        else:
            pass
        return await self.call(
            "act",
            {
                "action": "click",
                "view": look.view,
                "control": number,
                "element": element[:100],
            },
        )

    async def call(self, name: str, arguments: dict) -> dict:
        call_id = f"call-{next(self.call_ids)}"
        result = self.waiting[call_id] = asyncio.get_running_loop().create_future()
        try:
            await self.send(
                {
                    "type": "call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                }
            )
            return await result
        finally:
            del self.waiting[call_id]

    def answer(self, call_id: object, output: object, image: object = None) -> None:
        """Ignores a result that nothing waits for: a stop leaves its call at once, and the client still answers."""
        result = self.waiting.get(call_id) if isinstance(call_id, str) else None
        if result is not None and not result.done():
            answered = dict(output) if isinstance(output, dict) else {}
            if image is not None:
                answered["image"] = image
            result.set_result(answered)
