"""Runs one request with the tick policy of gateway.tick: it watches the page as video and decides every 0.2 s."""

from __future__ import annotations

import time

from gateway.executor.browser import released_on_cancel
from gateway.executor.executor import Executor, StepMetric
from gateway.executor.requests import executor_headers, screen_upload
from gateway.tick import TickPolicy

# note (luojiaxuan): a tick task stops after this many seconds on its clock if the policy has not completed it.
TICK_LIMIT_S = 120.0


def gated(action: dict) -> dict:
    """A tick policy action in the executor's own action format, for the confirmation gate and the clients."""
    kind = action["action"]
    point = action.get("point")
    if kind in ("CLICK", "DOUBLE_TAP", "LONGPRESS") and point:
        return {"action": "click", "x": point[0], "y": point[1]}
    elif kind == "TYPE":
        return {"action": "type", "text": str(action.get("value", ""))}
    else:
        return {"action": kind.lower()}


class TickExecutor(Executor):
    """The executor of --executor-style tick, which shares only the browser, the confirmation and the events with the others."""

    async def run(self, task: str) -> str | None:
        """Plays task until the policy completes it, TICK_LIMIT_S passes, or the caller cancels this coroutine."""
        self.tabs.follow()
        policy = TickPolicy(
            self.base_url, self.model, headers=executor_headers(self.key_variable)
        )

        async def gate(action: dict) -> bool:
            return await self.allowed(gated(action), None)

        async def on_action(action: dict, rec: dict) -> None:
            point = action.get("point") or action.get("point1")
            metric = StepMetric(
                step=rec["tick"],
                model_ms=rec["answer_s"] * 1000,
                exec_ms=rec["exec_s"] * 1000,
                # note (luojiaxuan): the usage that carries prompt_tokens arrives after the action has started.
                prompt_tokens=None,
                cached_tokens=None,
                action=gated(action),
            )
            self.metrics.append(metric)
            await self.emit(
                {
                    "type": "action",
                    "t": time.time(),
                    "px": self.pixel({"x": point[0], "y": point[1]}) if point else None,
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

        episode = policy.episode(
            self.page,
            task,
            limit_s=TICK_LIMIT_S,
            stopped=self.stopped,
            gate=gate,
            may_act=self.may_act,
            on_action=on_action,
            client=self.http,
        )
        async with screen_upload(self.emit), released_on_cancel(self.page):
            await episode.play()
        if self.stopped.is_set() or episode.held:
            return None
        else:
            record = episode.record()
        finished = record["completed"] or record["answer"]
        answer = record["answer"] or (
            "Done." if finished else f"Not finished after {TICK_LIMIT_S:g} s."
        )
        await self.emit(
            {
                "type": "done",
                "status": "completed" if finished else "stuck",
                "answer": answer,
            }
        )
        return answer
