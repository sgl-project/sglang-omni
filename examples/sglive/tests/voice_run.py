"""Plays recorded utterances into the gateway as a live microphone would (real-time pacing, silence in between) and logs every event.

Usage: voice_run.py WS_URL WAV_DIR SCENARIO   with SCENARIO one of form_confirm, form_interrupt_stop, wiki, wiki_interrupt

With FRONT_WS set to the gateway's --front-ws, the first utterance waits for the full-duplex front to be ready.
With CDP_PORT set to the gateway's --cdp-port, these scenarios end with RESULT PASS or FAIL, judged from the gateway's own page.
"""

import asyncio
import contextlib
import json
import os
import sys
import time
import wave

import websockets

CHUNK = 2048  # samples, the size the web client sends
# The scenarios on the local test pages, whose outcome can be read off the page.
JUDGED = ("form_confirm", "form_interrupt_stop", "wiki", "wiki_interrupt")


def pcm(path: str) -> bytes:
    with wave.open(path) as wav:
        return wav.readframes(wav.getnframes())


async def judge(scenario: str, answer: str) -> tuple[bool, str]:
    """Whether the run did what the scenario asked: the form's fields, or the paragraph the agent read out."""
    from playwright.async_api import async_playwright

    async with async_playwright() as playwright:
        browser = await playwright.chromium.connect_over_cdp(
            f"http://127.0.0.1:{os.environ['CDP_PORT']}"
        )
        name = "form.html" if scenario.startswith("form") else "/wiki/"
        pages = [page for context in browser.contexts for page in context.pages]
        page = next((page for page in pages if name in page.url), None)
        if page is None:
            return False, f"no page with {name} in its address is open"
        if scenario.startswith("wiki"):
            want = "vLLM" if scenario == "wiki_interrupt" else "SGLang"
            # The search page carries the wanted name in its query, so only the article's own address counts.
            ok = page.url.endswith(f"/wiki/{want}.html") and want in answer
            ok = ok and any(
                word in answer for word in ("open-source", "PagedAttention", "开源")
            )
            return ok, f"page={page.url.rsplit('/', 1)[-1]} answer={answer[:100]!r}"
        fields = {
            name: await page.eval_on_selector(
                f"#{name}", "e => e.type === 'checkbox' ? e.checked : e.value"
            )
            for name in ("name", "email", "track", "lunch")
        }
        result = await page.text_content("#result") or ""
        if scenario == "form_confirm":
            want = {
                "name": "Ada Lovelace",
                "email": "ada@example.com",
                "track": "Agents",
                "lunch": True,
            }
            ok = fields == want and result.startswith("SUBMITTED")
        else:
            ok = fields["name"] == "Grace Hopper" and fields["track"] == "Training"
            ok = ok and not result
        return ok, f"{fields} submitted={bool(result)}"


async def main(url: str, wavs: str, scenario: str) -> None:
    queue: asyncio.Queue[bytes] = asyncio.Queue()
    marks: dict[str, float] = {}

    async def mic(ws) -> None:
        silence, pending = bytes(CHUNK * 2), b""
        while True:
            if not pending and not queue.empty():
                pending = queue.get_nowait()
            chunk, pending = (
                (pending[: CHUNK * 2].ljust(CHUNK * 2, b"\0"), pending[CHUNK * 2 :])
                if pending
                else (silence, b"")
            )
            await ws.send(chunk)
            await asyncio.sleep(CHUNK / 16000)

    def say(name: str) -> None:
        marks[name] = time.perf_counter()
        print(f"{time.perf_counter():.3f} >>> PLAY {name}", flush=True)
        queue.put_nowait(pcm(f"{wavs}/{name}.wav"))

    async with websockets.connect(url, max_size=None) as ws:
        sender = asyncio.create_task(mic(ws))
        if os.environ.get("FRONT_WS"):
            # Note (Jiaxin Deng): speech sent before the front's session is open is lost. A front left open by an earlier
            # run sends no event, so the wait is bounded.
            with contextlib.suppress(asyncio.TimeoutError):
                async with asyncio.timeout(10):
                    while json.loads(await ws.recv())["type"] != "front_ready":
                        pass
        else:
            await asyncio.sleep(2)
        say(
            "wiki"
            if scenario.startswith("wiki")
            else "wiki_real" if scenario.startswith("realwiki") else "form"
        )
        actions, phase, front_audio, front_text, deadline = (
            0,
            "first",
            0,
            "",
            time.perf_counter() + 150,
        )
        stopped_at, late, speaking, during_speech = None, 0, False, 0
        # The change was played but not taken up yet: a "done" now belongs to the request it replaces.
        change_pending = False
        summary, answer = {}, ""
        while time.perf_counter() < deadline:
            try:
                event = json.loads(await asyncio.wait_for(ws.recv(), 1))
            except asyncio.TimeoutError:
                continue
            kind = event["type"]
            if kind == "frame":
                continue
            elif kind == "front_audio":
                front_audio += 1
                continue
            elif kind == "front_text":
                front_text += event["text"]
                continue
            if kind == "speech_started":
                speaking = True
            elif kind in ("speech_stopped", "task", "ignored", "stopped"):
                speaking = False
            elif kind == "action" and speaking:
                during_speech += 1
            print(
                f"{time.perf_counter():.3f} {json.dumps({k: v for k, v in event.items() if k != 'summary'}, ensure_ascii=False)[:300]}",
                flush=True,
            )
            if kind == "task":
                change_pending, answer = False, ""
            if kind == "action":
                actions += 1
                if stopped_at:
                    late += 1
                if (
                    phase == "first"
                    and actions == 2
                    and scenario
                    in ("form_interrupt_stop", "wiki_interrupt", "realwiki_interrupt")
                ):
                    phase = "changed"
                    change_pending = True
                    say("change_wiki" if "wiki" in scenario else "change_form")
                elif (
                    phase == "changed"
                    and scenario == "form_interrupt_stop"
                    and not change_pending
                    and not event.get("failed")
                    and event["action"].get("action") == "select"
                ):
                    phase = "stopping"
                    say("stop")
            elif kind == "confirm_request" and scenario == "form_confirm":
                await asyncio.sleep(2.5)  # let the spoken confirmation prompt play
                say("confirm")
            elif (
                kind == "stopped"
                and event["reason"] == "voice"
                # Note (Jiaxin Deng): a change that opens with "等等" is also a stop when the speaker pauses after it.
                and phase == "stopping"
            ):
                stopped_at = time.perf_counter()
                deadline = stopped_at + 4
            elif (
                kind == "done" and scenario == "realwiki_followup" and phase == "first"
            ):
                phase = "changed"
                await asyncio.sleep(1.5)
                say("change_wiki")
            elif kind == "declined" or (kind == "done" and not change_pending):
                deadline = time.perf_counter() + 2
            if kind == "done":
                answer = event.get("answer", "")
            if "summary" in event:
                summary = event["summary"]
        sender.cancel()
        print(
            "ACTIONS_AFTER_VOICE_STOP",
            late,
            "ACTIONS_WHILE_USER_SPEAKING",
            during_speech,
        )
        print("FRONT_AUDIO_CHUNKS", front_audio, "FRONT_TEXT", front_text[:300])
        print(
            "SPEECH_END_TO_FIRST_ACTION_MS",
            json.dumps(summary.get("speech_end_to_first_action_ms")),
        )
        if os.environ.get("CDP_PORT") and scenario in JUDGED:
            ok, found = await judge(scenario, answer)
            print("RESULT", "PASS" if ok else "FAIL", found)


# The lines quote the gateway's events, Chinese transcripts among them; written to a file or a pipe on Windows, stdout
# would otherwise use the locale encoding and the first such line would end the log with an error.
sys.stdout.reconfigure(encoding="utf-8")
asyncio.run(main(*sys.argv[1:4]))
