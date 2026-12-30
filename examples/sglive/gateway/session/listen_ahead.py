"""Listen ahead: plan the first step of a request from partial transcripts while the user is still talking.

Nothing is performed before the utterance is committed. At commit, a draft that still holds for the final transcript
is performed instead of waiting for the router and a fresh first step. A draft whose target could send, submit, delete
or pay is never performed: that step is left to the executor and its own confirmation.
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import time
from contextlib import aclosing
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx
from gateway.executor.actions import RISKY
from gateway.executor.browser import released_on_cancel
from gateway.executor.executor import Executor
from gateway.executor.options import DESKTOP, MACOS, STYLE
from gateway.executor.page_scripts import ONE_WORD
from gateway.executor.prefill import FramePrefill, HostedDraft
from gateway.executor.requests import executor_headers, is_own_server, with_reasoning
from gateway.executor.screen import ScreenSample, looks_same
from gateway.session import phrases
from gateway.session.phrases import norm
from gateway.session.speech import MIC_RATE
from playwright.async_api import Error as PlaywrightError

if TYPE_CHECKING:
    from gateway.session.first_words import FirstWords
else:
    pass

LISTEN_AHEAD = os.environ.get("LISTEN_AHEAD", "0") == "1"
if LISTEN_AHEAD and DESKTOP and not MACOS:
    raise RuntimeError("LISTEN_AHEAD=1 requires the browser executor")
elif LISTEN_AHEAD and STYLE == "tick":
    raise RuntimeError("LISTEN_AHEAD=1 cannot plan a step for --executor-style tick")
else:
    pass
# A new partial transcript every this much speech.
# 0.6 s drafted 4.6 times a voice request against 3.4 at 1.0 s, with the same first action time.
PARTIAL_EVERY_S = 1.0
# Heard twice where long speech is cut, so that a word on the cut is whole once.
OVERLAP_S = 0.5
MIN_PARTIAL_CHARS = 4
# Drafting stops once this many drafts in a row plan the same first action.
STABLE_DRAFTS = 2
# Only these are performed from a draft: the next step undoes each of them (refocus, retype, rescroll).
SAFE_KINDS = ("click", "type", "select", "scroll")
# Words that revise, cancel or put a condition on the action; a sentence with one goes to the verifier.
REVISION = re.compile(
    r"不对|不是|而是|说错|算了|等等|等一下|先|改成|改为|取消|不要|(?<!特)别|停|之前|之后|以前|以后|如果|除非|要是|[?？]"
    r"|actually|instead|(?<![a-z])no\b|not\b|cancel|wait|first|never ?mind|stop"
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
    "([x,y,point,option])=>{const d=e=>e?e.tagName+'#'+(e.id||'')+':'+(e.innerText||e.value||e.getAttribute('aria-label')"
    f"||e.name||''){ONE_WORD}.slice(0,30):'';const e=point?document.elementFromPoint(x,y):null;"
    "const c=e&&(e.closest('button,a,input,select,textarea,label,[role=button]')||e);"
    "const p=c&&c.tagName==='LABEL'&&c.control||e&&e.closest('button,input')||c;"
    "const submits=!!p&&!!p.form&&p.matches('button:not([type=button]):not([type=reset]),input[type=submit],input[type=image]');"
    "const a=document.activeElement;const typing=!!a&&(a.isContentEditable||a.matches('textarea,input')&&"
    "!a.matches('input[type=submit],input[type=button],input[type=reset],input[type=image],input[type=checkbox],input[type=radio]'));"
    "const r=c&&(c.closest('li,tr,[role=row],[role=listitem]')||c.parentElement);"
    # Note (Shichang Liao): a space can continue the option itself, as in New York or 150 000.
    "const longer=[];if(option&&c?.matches('select'))for(const item of c.options){"
    r"const label=item.label.trim().replace(/\s+/g,' ').toLowerCase();"
    "if(label.startsWith(option+' '))longer.push(label)}"
    "const row=r?(r.innerText||'').slice(0,200):'';"
    "const field=c&&c.matches('textarea,input')&&['text','search','email','tel','url','textarea'].includes(c.type)"
    "&&!c.disabled&&!c.readOnly?(c.getAttribute('aria-label')||c.placeholder||'').slice(0,100):'';"
    "return {url:location.href,elem:point?d(c):'',focus:d(a),submits,typing,row,field,longer}}"
)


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
    queued: bool = False
    field: str = ""
    native_prefill: FramePrefill | None = None
    native_target: str | None = None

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
        self.pending_partial: str | None = None
        self.sources: list[AsrPartials] = []
        # A draft is performed only within the utterance it was drafted for.
        self.generation = 0
        self.native_prefill = None
        self.hosted_sent = False
        self.native_capture_lease = None
        self.partial_text = None
        gateway.samples.update(draft_ms=[], partial_asr_ms=[])

    def reset(self, keep: Draft | None = None) -> None:
        """Forgets the drafts and the work in flight; keep is the draft the new task was settled with, if any."""
        if self.job and not self.job.done():
            self.job.cancel()
        for source in self.sources:
            source.reset()
        if isinstance(self.native_prefill, HostedDraft):
            self.hosted_sent |= bool(self.native_prefill.sent)
            # An unsent owner must not dispatch after being detached.
            if not self.native_prefill.sent and keep is not None:
                self.native_prefill.close()
                keep.native_prefill = None
        if self.native_prefill is not None and (
            keep is None or keep.native_prefill is not self.native_prefill
        ):
            self.native_prefill.close()
        self.native_prefill = None
        if self.native_capture_lease is not None:
            page, generation = self.native_capture_lease
            task = self.gateway.task
            if keep is None and (task is None or task.done()):
                asyncio.create_task(page.stop_capture(generation))
            self.native_capture_lease = None
        self.partial_text = None
        self.pending_partial = None
        self.job, self.drafts = None, []
        self.generation += 1
        if keep is not None and keep.generation == self.generation - 1:
            keep.generation = self.generation

    def start_utterance(self) -> None:
        self.reset()
        self.hosted_sent = False

    async def hear(self, text: str, is_final: bool) -> Draft | None:
        if is_final:
            for source in self.sources:
                source.reset()
            self.pending_partial = None
            return await self.settle(text)
        await self.partial(text)
        return None

    async def partial(self, text: str) -> None:
        self.pending_partial = None
        gateway = self.gateway
        if phrases.is_stop(text):
            # Note (Jiaxin Deng): "等等" opens corrections too ("等等，改搜 vLLM"), so nothing is drafted from it; the
            # final transcript decides between stop and correction, as without listen ahead.
            self.reset()
            return
        if self.partial_text is not None and norm(self.partial_text) == norm(text):
            return
        if not self.can_draft(text):
            if MACOS and self.native_prefill is not None:
                self.native_prefill.close()
            return
        if self.job and not self.job.done():
            if MACOS:
                self.job.cancel()
            else:
                self.pending_partial = text
                return
        # Hosted requests can incur charges even when cancelled. The owner
        # survives partial changes, and sent is incremented at HTTP dispatch.
        if MACOS and self.native_prefill:
            if isinstance(self.native_prefill, HostedDraft):
                self.hosted_sent |= bool(self.native_prefill.sent)
            self.native_prefill.close()
        if MACOS and self.hosted_sent:
            return
        gateway.close_screen()
        self.partial_text = text
        self.job = asyncio.create_task(self.plan_partials(text))

    def can_draft(self, text: str) -> bool:
        gateway = self.gateway
        return not (
            gateway.dictating
            or gateway.held_progress is not None
            or gateway.locked_task() is not None
            or phrases.match_dictation_start(text)
            or (gateway.pending_confirm and not gateway.pending_confirm.done())
            or (gateway.pending_question and not gateway.pending_question.done())
            or len(norm(text)) < MIN_PARTIAL_CHARS
            or (self.drafts and norm(self.drafts[-1].text) == norm(text))
            or self.stable()
        )

    async def plan_partials(self, text: str) -> None:
        queued = False
        while True:
            draft = Draft(text, generation=self.generation, queued=queued)
            self.drafts.append(draft)
            await self.plan(draft)
            if draft.generation != self.generation or self.pending_partial is None:
                return
            text, self.pending_partial = self.pending_partial, None
            queued = True
            if not self.can_draft(text):
                return

    def stable(self) -> bool:
        done = [draft for draft in self.drafts if draft.done and draft.action]
        return (
            len(done) >= STABLE_DRAFTS
            and len({draft.key() for draft in done[-STABLE_DRAFTS:]}) == 1
            and done[-1].action["action"] in SAFE_KINDS
        )

    def agreeing(self, draft: Draft) -> int:
        """Count consecutive matching drafts that were planned without waiting in the queue."""
        done = [d for d in self.drafts if d.done and d.action]
        count = 0
        for other in reversed(done[: done.index(draft) + 1] if draft in done else []):
            if other.queued or other.key() != draft.key():
                break
            count += 1
        return count

    async def plan(self, draft: Draft) -> None:
        """The executor's first step for the words so far, with the same prompt as the real request; nothing runs."""
        gateway = self.gateway
        planner = gateway.make_executor(True, gateway.broadcast, never)
        started = time.perf_counter()
        try:
            if MACOS:
                if planner.claude:
                    draft.done = True
                    return
                target = planner.page.foreground()
                self.native_capture_lease = (
                    planner.page,
                    planner.page.screen_stream.generation,
                )
                observation = planner.page.observation(
                    target, 0, lambda: draft.generation == self.generation
                )
                sample = await observation.capture(time.monotonic() + 2)
                if sample is None or observation.controls is None:
                    draft.done = True
                    return
                planner.table = observation.controls
                draft.shot = sample.data
                draft.native_target = repr(target)
                kind = FramePrefill if is_own_server(planner.base_url) else HostedDraft
                if self.native_prefill is None:
                    self.native_prefill = kind(
                        planner.base_url,
                        gateway.http,
                        gateway.broadcast,
                        planner.key_variable,
                    )
                draft.native_prefill = self.native_prefill
                body = await planner.step_request(
                    gateway.look_task(draft.text), [], draft.shot
                )
                draft.native_prefill.warm(body, origin="listen_ahead")
                draft.done = True
                return
            draft.shot = await planner.screenshot()
            prompt = gateway.look_task(draft.text)
            async with aclosing(
                planner.ask_model(gateway.http, prompt, [], "", draft.shot)
            ) as stream:
                async for action, call in stream:
                    if action["action"] in ("progress", "question", "note"):
                        break
                    draft.action = action
                    draft.line = (
                        planner.tool_line(action, call) if STYLE == "tools" else call
                    )
                    break
            if draft.action and draft.action["action"] == "click":
                await planner.snap(draft.action)
            if draft.action:
                state = await self.read_page(planner, draft.action)
                draft.field = state["field"]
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
            checker = self.gateway.make_executor(True, no_events, never)
            why = await self.recheck(checker, draft, text)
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
        from gateway.session import options

        action = draft.action
        if action["action"] not in SAFE_KINDS or "modifiers" in action:
            return False, f"kind {action['action']}"
        if action["action"] == "type" and literal(action["text"]) not in literal(text):
            return False, "typed text not in the final transcript"
        if action["action"] == "select" and literal(action["option"]) not in literal(
            text
        ):
            return False, "option not in the final transcript"
        if norm(draft.text) == norm(text):
            if action["action"] in ("type", "select") and literal(
                draft.text
            ) != literal(text):
                return False, "literal request changed"
            else:
                return True, "same transcript"
        elif (
            action["action"] == "select"
            and norm(text).startswith(norm(draft.text))
            and not literal(text).startswith(f"{literal(draft.text)} ")
        ):
            return False, "selection changed"
        else:
            pass
        # Note (Jiaxin Deng): one draft from a few words can be a guess, so the rule needs two in a row that agree;
        # words that only continue the sentence add later steps, which the text verifier wrongly refused.
        if (
            action["action"] != "type"
            and (
                action["action"] != "click"
                or (norm(draft.field) and norm(draft.field) in norm(draft.text))
            )
            and self.agreeing(draft) >= 2
            and norm(text).startswith(norm(draft.text))
            and not REVISION.search(text)
        ):
            return True, "continuation"
        body = {
            "model": options.EXECUTOR_MODEL,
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
                f"{options.EXECUTOR_URL}/chat/completions",
                json=with_reasoning(
                    body, options.EXECUTOR_REASONING, options.EXECUTOR_URL
                ),
                headers=executor_headers(),
            )
            answer = reply.raise_for_status().json()["choices"][0]["message"]
        except httpx.HTTPError as exc:
            return False, f"verifier: {type(exc).__name__}"
        answer = (answer.get("content") or "").strip().lower()
        return answer.startswith("yes"), f"verifier: {answer}"

    async def read_page(self, executor: Executor, action: dict) -> dict:
        point = [*executor.pixel(action), True] if "x" in action else [0, 0, False]
        option = literal(action.get("option", ""))
        return await executor.page.evaluate(PAGE_JS, [*point, option])

    async def live_check(
        self, executor: Executor, action: dict, draft: Draft, final_text: str = ""
    ) -> str:
        """Why the draft must not run on the page as it is now, or "" when it may."""
        if action["action"] == "type" and re.search(r"[\r\n]", action["text"]):
            return "typed text presses Enter"
        # The executor's own check; whatever it would ask about is never performed from a draft.
        if await executor.is_risky(dict(action)):
            return "risky target"
        try:
            if await executor.dropdown_blocks(action):
                return "dropdown open"
            state = await self.read_page(executor, action)
        except PlaywrightError:
            return "page changed"
        if any(label in final_text for label in state["longer"]):
            return "selection changed"
        if state["url"] != draft.url:
            return "page changed"
        if (
            state["elem"] != draft.elem
            or state["row"] != draft.row
            or state["field"] != draft.field
        ):
            return "target changed"
        if state["submits"] or RISKY.search(state["elem"]):
            return "submits or risky"
        if action["action"] == "type" and (
            not state["typing"] or state["focus"] != draft.focus
        ):
            return "focus changed"
        return ""

    async def recheck(self, executor: Executor, draft: Draft, text: str) -> str:
        """Read-only: the screen looks as it did when drafted, and the live page still allows the draft."""
        shot = await executor.screenshot()
        if not looks_same(ScreenSample(shot), ScreenSample(draft.shot)):
            return "screen changed"
        return await self.live_check(executor, dict(draft.action), draft, literal(text))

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
        if MACOS:
            if not self.current(executor, draft):
                if draft.native_prefill:
                    draft.native_prefill.close()
                return ""
            executor.first_prefill = draft.native_prefill
            executor.native_draft_target = draft.native_target
            executor.native_draft_permission = executor.may_act.generation
            return ""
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
            async with released_on_cancel(executor.page):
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
                "status": "succeeded",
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
            if MACOS:
                route = await routed
                draft = next(
                    (
                        d
                        for d in reversed(self.drafts)
                        if d.done and d.native_prefill and d.text == text
                    ),
                    None,
                )
                if route.get("action") != "look":
                    draft = None
                if draft is None:
                    self.reset()
                return draft, route
            draft = await self.hear(text, True)
            if draft is not None:
                return draft, {"action": "look"}
            return None, await routed
        except BaseException:
            if MACOS:
                self.reset()
            raise
        finally:
            routed.cancel()


class AsrPartials:
    """A transcript source: the speech so far, transcribed every every_s of speech, fed to the seam."""

    def __init__(
        self,
        gateway,
        seam: ListenAhead | FirstWords,
        every_s: float = PARTIAL_EVERY_S,
        longest_s: float = math.inf,
    ) -> None:
        self.gateway, self.seam, self.every_s = gateway, seam, every_s
        self.longest_s = longest_s
        self.heard_s = 0.0
        # The words of the first settled_bytes of the speech, which are not transcribed again.
        self.settled_text, self.settled_bytes = "", 0
        # The newest transcript of this speech that had words.
        self.heard_text = ""
        self.job: asyncio.Task | None = None
        seam.sources.append(self)

    def reset(self) -> None:
        self.pause()
        self.settled_text, self.settled_bytes = "", 0
        self.heard_text = ""

    def pause(self) -> None:
        """The user is silent for a moment and may go on with the same speech."""
        if self.job and not self.job.done() and self.job is not asyncio.current_task():
            self.job.cancel()
        self.job, self.heard_s = None, 0.0

    def feed(self, speech: list[bytes], spoken_s: float) -> None:
        if spoken_s - self.heard_s < self.every_s or (self.job and not self.job.done()):
            return
        else:
            pass
        self.heard_s = spoken_s
        self.job = asyncio.create_task(
            self.transcribe(b"".join(speech)[self.settled_bytes :])
        )

    async def transcribe(self, pcm: bytes) -> None:
        try:
            text = await self.gateway.transcribe(pcm, sample="partial_asr_ms")
        except httpx.HTTPError:
            return
        if text and self.job is asyncio.current_task():
            text = f"{self.settled_text} {text}".strip()
            self.heard_text = text
            if len(pcm) >= self.longest_s * 2 * MIC_RATE:
                self.settled_text = text
                self.settled_bytes += len(pcm) - int(OVERLAP_S * MIC_RATE) * 2
            else:
                pass
            await self.seam.hear(text, False)
        else:
            pass
