"""Run the native consumer against delayed microphone input, without a GPU."""

import asyncio
import concurrent.futures
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.server import Harness, Session


async def run(
    *, enabled=True, voiced=(), state="listen", inject=False, protect=None, paced=False
):
    h = Harness.__new__(Harness)
    s = Session("test", 400, False)
    s.catch_up = enabled
    if protect:
        setattr(s, protect, 1)
    events, blocks = [], []
    h.pool = None
    h.tasks = SimpleNamespace(
        event=lambda sid, kind, data: events.append((kind, data["audio_seq"])),
        injections=lambda sid: [(45, "summary")] if inject and len(events) == 5 else [],
        injected=lambda seqs: None,
        close_session=lambda sid: None,
    )

    def step(sid, audio, prefix, ms):
        blocks.append((float(audio[0]), prefix))
        future = concurrent.futures.Future()
        future.set_result(dict(state=state, text="", turn_eos=False, token_ids=[]))
        return future

    h.frontend = SimpleNamespace(step_async=step)

    async def speak(*args):
        pass

    h.speak = speak
    task = asyncio.create_task(h.loop(s))
    for i in range(14):
        wave = np.zeros(6400, np.float32)
        if i in voiced:
            wave[0] = i + 1
        s.queue.put_nowait((i, wave, time.perf_counter()))
        if paced:
            await asyncio.wait_for(s.queue.join(), 1)
    await asyncio.wait_for(s.queue.join(), 2)
    s.queue.put_nowait(None)
    await task
    assert not s.failed and [i for _, i in events] == list(range(14))
    assert [v for v, _ in blocks if v] == [i + 1 for i in voiced]
    assert [p for _, p in blocks if p] == (["summary"] if inject else [])
    return [i for kind, i in events if kind == "input_skipped"]


async def main():
    assert await run() == list(range(4, 12))
    assert await run(voiced=(4, 10)) == [9]
    assert await run(inject=True) == [4, 10, 11]
    assert not await run(enabled=False)
    assert not await run(paced=True)
    assert not await run(state="response")
    for key in (
        "speech_input_open",
        "speech_readers",
        "tag_opened_at",
        "delegation_audio_seq",
    ):
        # listen explicitly abandons an open delegation. A silence tick
        # leaves it open and the remaining tag still needs decoding.
        assert not await run(protect=key, state="silence"), key
    assert await run(protect="tag_opened_at", state="listen") == list(range(4, 12))
    print(
        "CATCHUP_PASS: order, voice, turn, pacing, injection, TTS, delegation, opt-in"
    )


asyncio.run(main())
