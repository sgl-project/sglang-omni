"""Runs one request with the tick policy of gateway.tick: it watches the page as video and decides every 0.2 s."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from gateway.executor.browser import released_on_cancel
from gateway.executor.executor import Executor, StepMetric
from gateway.executor.requests import (
    data_url,
    executor_headers,
    model_call,
    screen_upload,
    with_call_id,
)
from gateway.tick import TickPolicy, messages
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

# note (luojiaxuan): a tick task stops after this many seconds on its clock if the policy has not completed it.
TICK_LIMIT_S = 120.0
PRESSES = {"CLICK": "click", "DOUBLE_TAP": "double_click", "LONGPRESS": "long_press"}


def gated(action: dict) -> dict:
    """A tick policy action in the executor's own action format, for the confirmation gate and the clients."""

    def at(name: str) -> tuple[float, float]:
        # note (XXXXRT666): the phone takes the middle of the screen for a missing point, so the gate must judge that place.
        x, y = action.get(name, (500, 500))
        return float(x), float(y)

    match action["action"]:
        case "CLICK" | "DOUBLE_TAP" | "LONGPRESS" as kind:
            x, y = at("point")
            return {"action": PRESSES[kind], "x": x, "y": y}
        case "DRAG" | "SWIPE":
            (x, y), (to_x, to_y) = at("point1"), at("point2")
            return {"action": "drag", "x": x, "y": y, "to_x": to_x, "to_y": to_y}
        case "TYPE":
            return {"action": "type", "text": str(action.get("value", ""))}
        case "ENTER" | "BACK" | "ANSWER" | "AWAKE" | "HOME" | "RECENT" as kind:
            return {"action": kind.lower()}
        case other:
            raise ValueError(f"Unknown Tick action: {other}")


class TickExecutor(Executor):
    """The executor of --executor-style tick, which shares only the browser, the confirmation and the events with the others."""

    def policy(self) -> TickPolicy:
        return TickPolicy(
            self.base_url, self.model, headers=executor_headers(self.key_variable)
        )

    def pixel(self, action: dict) -> tuple[float, float]:
        """Where the phone's press lands in the layout viewport, for DOM hit tests."""
        x, y = self.phone.css((action["x"], action["y"]))
        left, top = self.phone.pan
        return x + left, y + top

    async def warm(self, task: str, frame: bytes) -> None:
        """Sends one request of the policy whose frames all show the same screen, and leaves its reply unread."""
        policy = self.policy()
        times = [tick * policy.config.tick_s for tick in range(policy.config.frames)]
        window = [(seconds, data_url(frame)) for seconds in times]
        chat = messages(policy.system, task, [], window, times[-1])
        reply = await self.http.post(
            f"{policy.base_url}/chat/completions",
            json=policy.body(chat),
            headers=policy.headers,
        )
        reply.raise_for_status()

    async def run(self, task: str) -> str | None:
        """Plays task until the policy completes it, TICK_LIMIT_S passes, or the caller cancels this coroutine."""

        async def follow() -> Page | None:
            if self.tabs.opening:
                return None
            # A script can fill an about:blank popup long after the load event.
            for page in reversed(self.tabs.opened):
                if page.is_closed():
                    continue
                if page.url == "about:blank":
                    try:
                        if not await self.answered(
                            page.evaluate(
                                "!!(document.body?.childElementCount || document.body?.textContent.trim())"
                            )
                        ):
                            return None
                    except PlaywrightError:
                        return None
                break
            self.tabs.follow()
            return self.page

        self.tabs.follow()

        judged: dict = {}
        preview_pixel = super().pixel

        @asynccontextmanager
        async def step_request(body: dict) -> AsyncIterator[dict]:
            async with model_call("step") as call_id:
                yield with_call_id(body, call_id, self.base_url)

        def check_tab() -> None:
            if (
                self.tabs.opening
                or self.tabs.opened
                or self.page is not self.phone.page
            ):
                self.forget_press(judged)
                raise PlaywrightError("A new tab opened during the decision")

        async def gate(action: dict) -> bool:
            nonlocal judged
            target = self.tabs.typing_target
            judged = gated(action)
            check_tab()
            if not await self.allowed(
                judged, None, decision_permission=episode.permission
            ):
                return False
            else:
                check_tab()
                if (
                    self.heard_out_at is not None
                    and self.heard_out_at.limit_s is not None
                    and self.words_wait()
                ):
                    raise PlaywrightError("Speech began before the form submission")
                episode.permission = self.may_act.generation
                self.phone.may_press = lambda: (
                    not self.stopped.is_set()
                    and not self.words_wait()
                    and not episode.interrupted()
                    and self.phone.page is self.page
                    and target == self.tabs.typing_target
                    and not self.tabs.opening
                    and all(page.is_closed() for page in self.tabs.opened)
                )
                return True

        async def check_type_focus() -> None:
            if await self.focused_kind() == "press":
                raise PlaywrightError(
                    "The focused control is not a text field; click a text field first"
                )
            self.check_typing(self.phone.page, episode.permission)

        async def on_action(action: dict, rec: dict) -> None:
            if rec["kind"] == "dropped":
                self.forget_press(judged)
            else:
                pass
            point = action.get("point") or action.get("point1")
            metric = StepMetric(
                step=rec["tick"],
                model_ms=rec["answer_s"] * 1000,
                exec_ms=rec["exec_s"] * 1000,
                # note (luojiaxuan): the usage that carries prompt_tokens arrives after the action has started.
                prompt_tokens=None,
                cached_tokens=None,
                # note (XXXXRT666): the gate has added the name of the control that a press lands on.
                action={**judged, **gated(action)},
            )
            self.metrics.append(metric)
            await self.emit(
                {
                    "type": "action",
                    "t": time.time(),
                    "px": (
                        preview_pixel({"x": point[0], "y": point[1]}) if point else None
                    ),
                    "action_id": len(self.metrics),
                    "status": "failed" if "error" in rec else "succeeded",
                    "message": rec.get("error", ""),
                    "failed": "error" in rec,
                    "step": metric.step,
                    "model_ms": metric.model_ms,
                    "exec_ms": metric.exec_ms,
                    "prompt_tokens": metric.prompt_tokens,
                    "action": metric.action,
                }
            )

        episode = self.policy().episode(
            self.page,
            task,
            limit_s=TICK_LIMIT_S,
            stopped=self.stopped,
            gate=gate,
            follow=follow,
            may_act=self.may_act,
            on_action=on_action,
            step_request=step_request,
            client=self.http,
        )
        self.phone = episode.phone
        self.phone.first_tap = lambda: self.first_click(judged)
        self.phone.check_type_focus = check_type_focus
        # The Send buttons of earlier steps are needed until the task ends.
        async with (
            self.reading(),
            screen_upload(self.emit),
            released_on_cancel(self.tabs),
        ):
            await episode.play()
        if self.stopped.is_set() or episode.held:
            return None
        else:
            record = episode.record()
        finished = record["completed"] or record["answer"]
        answer = (
            record["error"]
            or record["answer"]
            or ("Done." if finished else f"Not finished after {TICK_LIMIT_S:g} s.")
        )
        await self.emit(
            {
                "type": "done",
                "status": "completed" if finished else "stuck",
                "answer": answer,
            }
        )
        return answer
