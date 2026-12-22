"""Listen ahead: plan the first step of a request from partial transcripts while the user is still talking.

Nothing is performed before the utterance is committed. At commit, a draft that still holds for the final transcript
is performed instead of waiting for the router and a fresh first step. A draft whose target could send, submit, delete
or pay is never performed: that step is left to the executor and its own confirmation.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from contextlib import aclosing
from dataclasses import dataclass

import httpx
from gateway.executor import (
    DESKTOP,
    RISKY,
    STYLE,
    Executor,
    ScreenSample,
    executor_headers,
    looks_same,
)
from playwright.async_api import Error as PlaywrightError

LISTEN_AHEAD = os.environ.get("LISTEN_AHEAD", "0") == "1"
if LISTEN_AHEAD and DESKTOP:
    raise RuntimeError("LISTEN_AHEAD=1 requires the browser executor")
# Commit after this much silence instead of the usual wait, once a settled draft is revocable and the sentence ended.
SHORT_SILENCE = os.environ.get("SHORT_SILENCE", "0") == "1"
SHORT_SILENCE_S = (
    float(os.environ.get("SHORT_SILENCE_S", "0.3")) if SHORT_SILENCE else 0.3
)
if SHORT_SILENCE and not LISTEN_AHEAD:
    raise RuntimeError("SHORT_SILENCE=1 requires LISTEN_AHEAD=1")
# The microphone loop waits for the early check, and it also reads Stop, so a busy page may not hold it for long.
EARLY_CHECK_S = 0.25
SENTENCE_END = re.compile(r"[.!?。！？]\s*$")
# A new partial transcript every this much speech.
PARTIAL_EVERY_S = (
    float(os.environ.get("PARTIAL_EVERY_S", "1.0")) if LISTEN_AHEAD else 1.0
)
MIN_PARTIAL_CHARS = 4
# Drafting stops once this many drafts in a row plan the same first action.
STABLE_DRAFTS = 2
# Only these are performed from a draft: the next step undoes each of them (refocus, retype, rescroll).
SAFE_KINDS = ("click", "type", "select", "scroll")
# Words that revise, cancel or put a condition on the action; a sentence with one goes to the verifier.
REVISION = re.compile(
    r"不对|不是|而是|说错|算了|等等|等一下|先|改成|改为|取消|不要|别|停|之前|之后|以前|以后|如果|除非|要是|[?？]"
    r"|actually|instead|no\b|not\b|cancel|wait|first|never ?mind|stop"
    r"|\b(?:after|before|once|until|unless|if|when|sorry|rather|i mean|i meant|don['’]?t)\b",
    re.IGNORECASE,
)
VERIFY_PROMPT = (
    "A voice agent controlling a web browser planned its first action from the beginning of the user's sentence, before "
    "the user finished. The action is only the first of several; later steps handle the rest of the sentence. Answer yes "
    "when the full sentence still starts with this same action (the same control, and any typed text exactly what the "
    "full sentence asks for there). Answer no when the rest of the sentence changes or cancels it, asks for something "
    "else first, or is not a request at all. Reply with one word: yes or no."
)
# What a draft depends on, read from the live page: the address, the control at the point (tag, id and label), the
# focused control, whether the control submits a form (any method), whether the focus takes typed text, and the text of
# the row around the control, which tells one unlabelled checkbox from the next.
PAGE_JS = (
    "([x,y,point])=>{const d=e=>e?e.tagName+'#'+(e.id||'')+':'+(e.innerText||e.value||e.getAttribute('aria-label')"
    "||e.name||'').slice(0,30):'';const e=point?document.elementFromPoint(x,y):null;"
    "const c=e&&(e.closest('button,a,input,select,textarea,label,[role=button]')||e);"
    "const p=c&&c.tagName==='LABEL'&&c.control||e&&e.closest('button,input')||c;"
    "const submits=!!p&&!!p.form&&p.matches('button:not([type=button]):not([type=reset]),input[type=submit],input[type=image]');"
    "const a=document.activeElement;const typing=!!a&&(a.isContentEditable||a.matches('textarea,input')&&"
    "!a.matches('input[type=submit],input[type=button],input[type=reset],input[type=image],input[type=checkbox],input[type=radio]'));"
    "const r=c&&(c.closest('li,tr,[role=row],[role=listitem]')||c.parentElement);"
    "const row=r?(r.innerText||'').slice(0,200):'';"
    "return {url:location.href,elem:point?d(c):'',focus:d(a),submits,typing,row}}"
)


def norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


def literal(text: str) -> str:
    """Typed text and options are compared with their punctuation: 1.50 is not 150."""
    return " ".join(text.split()).lower()


@dataclass
class Draft:
    text: str
    shot: bytes = b""
    action: dict | None = None
    line: str = ""
    elem: str = ""
    row: str = ""
    url: str = ""
    focus: str = ""
    ms: float = 0.0
    done: bool = False
    used: bool = False
    generation: int = 0

    def key(self) -> tuple:
        return (self.action["action"], self.elem) if self.elem else (self.line,)


async def no_events(event: dict) -> None:
    pass


async def never(action: dict) -> bool:
    return False


class ListenAhead:
    """The seam every transcript source feeds: hear(text, is_final). A partial may start a draft; a final returns the
    draft that still holds for it. reset() marks the start of a new utterance."""

    def __init__(self, gateway) -> None:
        self.gateway = gateway
        self.drafts: list[Draft] = []
        self.job: asyncio.Task | None = None
        self.sources: list[AsrPartials] = []
        # A draft is performed only within the utterance it was drafted for.
        self.generation = 0
        # The utterance whose transcript ended a sentence with a settled draft, and the one committed early.
        self.short: tuple[asyncio.Task, Draft] | None = None
        self.early: asyncio.Task | None = None
        gateway.samples.update(draft_ms=[], partial_asr_ms=[])

    def reset(self, keep: Draft | None = None) -> None:
        """Forgets the drafts and the work in flight; keep is the draft the new task was settled with, if any."""
        if self.job and not self.job.done():
            self.job.cancel()
        for source in self.sources:
            source.reset()
        self.job, self.drafts, self.short = None, [], None
        self.generation += 1
        if keep is not None and keep.generation == self.generation - 1:
            keep.generation = self.generation

    async def hear(self, text: str, is_final: bool) -> Draft | None:
        if is_final:
            return await self.settle(text)
        await self.partial(text)
        return None

    async def partial(self, text: str) -> None:
        from gateway import server

        gateway = self.gateway
        if server.STOP_WORDS.search(text):
            self.reset()
            # Note (Jiaxin Deng): "等等" opens corrections too ("等等，改搜 vLLM"), so a partial only holds the task;
            # the final transcript decides between stop and correction, as without listen ahead.
            if gateway.executor:
                gateway.executor.may_act.clear()
            return
        if (
            gateway.dictating
            or server.DICTATION_ON.match(text)
            or (gateway.pending_confirm and not gateway.pending_confirm.done())
            or len(norm(text)) < MIN_PARTIAL_CHARS
            or (self.job and not self.job.done())
            or (self.drafts and norm(self.drafts[-1].text) == norm(text))
            or self.stable()
        ):
            return
        draft = Draft(text, generation=self.generation)
        self.drafts.append(draft)
        self.job = asyncio.create_task(self.plan(draft))

    def stable(self) -> bool:
        done = [draft for draft in self.drafts if draft.done and draft.action]
        return (
            len(done) >= STABLE_DRAFTS
            and len({draft.key() for draft in done[-STABLE_DRAFTS:]}) == 1
            and done[-1].action["action"] in SAFE_KINDS
        )

    def agreeing(self, draft: Draft) -> int:
        """How many completed drafts in a row, ending with this one, planned the same first action."""
        done = [d for d in self.drafts if d.done and d.action]
        count = 0
        for other in reversed(done[: done.index(draft) + 1] if draft in done else []):
            if other.key() != draft.key():
                break
            count += 1
        return count

    async def plan(self, draft: Draft) -> None:
        """The executor's first step for the words so far, with the same prompt as the real request; nothing runs."""
        from gateway import server

        gateway = self.gateway
        planner = Executor(
            server.EXECUTOR_URL, server.VISION_MODEL, gateway.tabs, no_events, never
        )
        started = time.perf_counter()
        try:
            draft.shot = await planner.screenshot()
            prompt = gateway.look_task(draft.text)
            async with aclosing(
                planner.ask_model(gateway.http, prompt, [], "", draft.shot)
            ) as stream:
                async for action, call in stream:
                    draft.action = action
                    draft.line = (
                        " ".join(str(value) for value in action.values())
                        if STYLE == "tools"
                        else call
                    )
                    break
            if draft.action and draft.action["action"] == "click":
                await planner.snap(draft.action)
            if draft.action:
                state = await self.read_page(planner, draft.action)
                draft.url, draft.elem, draft.row, draft.focus = (
                    state["url"],
                    state["elem"],
                    state["row"],
                    state["focus"],
                )
            draft.done = True
        except (httpx.HTTPError, PlaywrightError, ValueError) as exc:
            draft.action = None
            draft.line = f"failed: {type(exc).__name__}"
        finally:
            draft.ms = (time.perf_counter() - started) * 1000
            gateway.record("draft_ms", draft.ms)
        await gateway.broadcast(
            {
                "type": "draft",
                "text": draft.text,
                "line": draft.line,
                "ms": round(draft.ms, 1),
            }
        )

    async def settle(self, text: str) -> Draft | None:
        """The latest completed draft, if it still holds for the final transcript and its screen."""
        draft = next(
            (d for d in reversed(self.drafts) if d.done and d.action and not d.used),
            None,
        )
        if draft is None:
            return None
        ok, why = await self.verify(draft, text)
        if ok:
            from gateway import server

            checker = Executor(
                server.EXECUTOR_URL,
                server.VISION_MODEL,
                self.gateway.tabs,
                no_events,
                never,
            )
            why = await self.recheck(checker, draft)
            ok = not why
        await self.gateway.broadcast(
            {
                "type": "draft_check",
                "text": draft.text,
                "final": text,
                "line": draft.line,
                "ok": ok,
                "why": why,
            }
        )
        return draft if ok else None

    async def verify(self, draft: Draft, text: str) -> tuple[bool, str]:
        from gateway import server

        action = draft.action
        if action["action"] not in SAFE_KINDS:
            return False, f"kind {action['action']}"
        if action["action"] == "type" and literal(action["text"]) not in literal(text):
            return False, "typed text not in the final transcript"
        if action["action"] == "select" and literal(action["option"]) not in literal(
            text
        ):
            return False, "option not in the final transcript"
        if norm(draft.text) == norm(text):
            return True, "same transcript"
        # Note (Jiaxin Deng): one draft from a few words can be a guess, so the rule needs two in a row that agree;
        # words that only continue the sentence add later steps, which the text verifier wrongly refused.
        if (
            action["action"] != "type"
            and self.agreeing(draft) >= 2
            and norm(text).startswith(norm(draft.text))
            and not REVISION.search(text)
        ):
            return True, "continuation"
        body = {
            "model": server.EXECUTOR_MODEL,
            "temperature": 0,
            "max_tokens": 2,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": VERIFY_PROMPT},
                {
                    "role": "user",
                    "content": f'Beginning of the sentence: "{draft.text}"\nFull sentence: "{text}"\nPlanned first action: {draft.line}',
                },
            ],
        }
        try:
            reply = await self.gateway.http.post(
                f"{server.EXECUTOR_URL}/chat/completions",
                json=body,
                headers=executor_headers(),
            )
            answer = reply.raise_for_status().json()["choices"][0]["message"]
        except httpx.HTTPError as exc:
            return False, f"verifier: {type(exc).__name__}"
        answer = (answer.get("content") or "").strip().lower()
        return answer.startswith("yes"), f"verifier: {answer}"

    async def read_page(self, executor: Executor, action: dict) -> dict:
        point = [*executor.pixel(action), True] if "x" in action else [0, 0, False]
        return await executor.page.evaluate(PAGE_JS, point)

    async def live_check(self, executor: Executor, action: dict, draft: Draft) -> str:
        """Why the draft must not run on the page as it is now, or "" when it may."""
        if action["action"] == "type" and re.search(r"[\r\n]", action["text"]):
            return "typed text presses Enter"
        # The executor's own check; whatever it would ask about is never performed from a draft.
        if await executor.is_risky(dict(action)):
            return "risky target"
        try:
            state = await self.read_page(executor, action)
        except PlaywrightError:
            return "page changed"
        if state["url"] != draft.url:
            return "page changed"
        if state["elem"] != draft.elem or state["row"] != draft.row:
            return "target changed"
        if state["submits"] or RISKY.search(state["elem"]):
            return "submits or risky"
        if action["action"] == "type" and (
            not state["typing"] or state["focus"] != draft.focus
        ):
            return "focus changed"
        return ""

    async def recheck(self, executor: Executor, draft: Draft) -> str:
        """Read-only: the screen looks as it did when drafted, and the live page still allows the draft."""
        shot = await executor.screenshot()
        if not looks_same(ScreenSample(shot), ScreenSample(draft.shot)):
            return "screen changed"
        return await self.live_check(executor, dict(draft.action), draft)

    def current(self, executor: Executor, draft: Draft) -> bool:
        return (
            executor.may_act.is_set()
            and not executor.stopped.is_set()
            and draft.generation == self.generation
        )

    async def perform(
        self, executor: Executor, draft: Draft, settle: bool = True
    ) -> str:
        """Performs a settled draft as the task's first action; returns the note for the executor's prompt, or "".
        settle waits for the page after a click, for an executor that has not looked at the screen yet.
        """
        action = dict(draft.action)
        await executor.may_act.wait()
        why = "superseded"
        if self.current(executor, draft):
            why = await self.live_check(executor, action, draft)
        # Note (Jiaxin Deng): nothing is awaited between the last read and the input call, so a stop, newer words or
        # a changed page found by that read always wins; allowed() is not used, as it may confirm and then act.
        if why or not self.current(executor, draft):
            await self.gateway.broadcast(
                {
                    "type": "draft_dropped",
                    "line": draft.line,
                    "why": why or "superseded",
                }
            )
            return ""
        started = time.perf_counter()
        try:
            await executor.execute(action)
        except PlaywrightError:
            # A failed draft changed nothing; the executor's own first step goes ahead as if there were no draft.
            return ""
        draft.used = True
        await self.gateway.on_executor_event(
            {
                "type": "action",
                "t": time.time(),
                "px": executor.pixel(action) if "x" in action else None,
                "step": -1,
                "model_ms": draft.ms,
                "exec_ms": (time.perf_counter() - started) * 1000,
                "prompt_tokens": None,
                "action": action,
                "from_draft": True,
            }
        )
        if settle and action["action"] == "click":
            # Note (Jiaxin Deng): the executor's first step does not know about this click, so it would look at the
            # screen from before it and could click again.
            await executor.settle("", [], None, None)
        return f"\n(Already done for this request: {draft.line}. Carry on from the screenshot.)"

    async def route(self, text: str, routing) -> tuple[Draft | None, dict]:
        """Routes the final transcript; a draft that still holds makes it a screen request without waiting."""
        routed = asyncio.ensure_future(routing)
        routed.add_done_callback(lambda task: task.cancelled() or task.exception())
        try:
            draft = await self.hear(text, True)
            if draft is not None:
                if SENTENCE_END.search(text):
                    self.short = (asyncio.current_task(), draft)
                return draft, {"action": "look"}
            return None, await routed
        finally:
            routed.cancel()

    async def commits_early(
        self, pending: asyncio.Task | None, silence_s: float
    ) -> bool:
        """Whether the utterance can be committed before the usual silence: its draft passes every check right now."""
        from gateway import server

        if not (
            SHORT_SILENCE
            and pending is not None
            and self.short is not None
            and self.short[0] is pending
            and silence_s >= SHORT_SILENCE_S
        ):
            return False
        draft = self.short[1]
        checker = Executor(
            server.EXECUTOR_URL,
            server.VISION_MODEL,
            self.gateway.tabs,
            no_events,
            never,
        )
        try:
            why = await asyncio.wait_for(self.recheck(checker, draft), EARLY_CHECK_S)
        except (TimeoutError, PlaywrightError):
            return False
        if why or draft.generation != self.generation:
            return False
        self.early = pending
        return True

    async def hold_back(
        self, draft: Draft, since: float | None, silence_s: float
    ) -> bool:
        """After an early commit whose draft was dropped, waits out the rest of the usual silence; False if the user
        spoke again, so the newer words supersede the truncated request."""
        if self.early is not asyncio.current_task() or since is None:
            return True
        await asyncio.sleep(max(0.0, since + silence_s - time.perf_counter()))
        return draft.generation == self.generation


class AsrPartials:
    """A transcript source: the speech so far, transcribed every PARTIAL_EVERY_S of speech, fed to the seam."""

    def __init__(self, gateway, seam: ListenAhead) -> None:
        self.gateway, self.seam = gateway, seam
        self.heard_s = 0.0
        self.job: asyncio.Task | None = None
        seam.sources.append(self)

    def reset(self) -> None:
        if self.job and not self.job.done() and self.job is not asyncio.current_task():
            self.job.cancel()
        self.job, self.heard_s = None, 0.0

    def feed(self, speech: list[bytes], spoken_s: float) -> None:
        if spoken_s - self.heard_s < PARTIAL_EVERY_S or (
            self.job and not self.job.done()
        ):
            return
        self.heard_s = spoken_s
        self.job = asyncio.create_task(self.transcribe(b"".join(speech)))

    async def transcribe(self, pcm: bytes) -> None:
        try:
            text = await self.gateway.transcribe(pcm, sample="partial_asr_ms")
        except httpx.HTTPError:
            return
        if text:
            await self.seam.hear(text, False)
