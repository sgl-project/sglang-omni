"""Delegation tails drain in order; fresh user audio and explicit interrupts win."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.server import Harness, Session


def result(text="", **values):
    return dict(
        dict(state="response", text_token_ids=list(map(ord, text)), turn_eos=False),
        **values,
    )


async def main():
    h = Harness.__new__(Harness)
    events, calls, readers = [], [], {}
    h.tasks = SimpleNamespace(event=lambda sid, kind, data: events.append((kind, data)))
    h.frontend = SimpleNamespace(
        info={"tts_token_transport": "llada_live_ids"},
        tokenizer=SimpleNamespace(decode=lambda ids, **kw: "".join(map(chr, ids))),
    )
    count = 0
    block_tokens = False
    token_started, token_release = asyncio.Event(), asyncio.Event()

    async def request(r):
        nonlocal count
        calls.append(
            (r.method, r.url.path, json.loads(r.content) if r.content else None)
        )
        if block_tokens and r.url.path.endswith("/tokens"):
            token_started.set()
            await token_release.wait()
            return httpx.Response(404, json={"detail": "cancelled stream"})
        if r.url.path == "/speech/streams":
            count += 1
            return httpx.Response(200, json={"speech_id": str(count)})
        if r.method == "DELETE" and r.url.path.split("/")[-1] in readers:
            readers[r.url.path.split("/")[-1]].set()
        return httpx.Response(200, json={})

    async def reader(s, rid, epoch, seq):
        readers[rid] = asyncio.Event()
        try:
            await readers[rid].wait()
            if epoch == s.epoch:
                await s.audio.put({"speech_id": rid, "epoch": epoch})
        finally:
            s.speech_readers.pop(rid, None)

    h.speech_audio = reader
    h.client = httpx.AsyncClient(
        base_url="http://tts.test", transport=httpx.MockTransport(request)
    )
    sessions = []
    try:
        s = Session("delegation", 400, True)
        sessions.append(s)
        await h.speak(s, result("我查一下", delegation_started=True), 0)
        await asyncio.wait_for(s.speech_commands.join(), 1)
        await asyncio.sleep(0)
        assert count == 1 and not s.speech_input_open and s.epoch == 0
        assert ("POST", "/speech/1/finish", None) in calls
        # Quiet listen after delegation must not discard queued/playing PCM.
        await h.speak(s, dict(state="listen"), 1)
        assert s.epoch == 0 and not any(method == "DELETE" for method, _, _ in calls)
        # A quick backend response queues behind the old synthesis, without
        # blocking the foreground or taking a second worker slot.
        s.last_user_audio_seq = 2  # A brief backchannel is not a model interruption.
        await asyncio.wait_for(h.speak(s, result("查到结果了", turn_eos=True), 2), 0.1)
        await asyncio.sleep(0.01)
        assert count == 1 and not s.failed and s.epoch == 0
        readers["1"].set()
        await asyncio.wait_for(s.speech_commands.join(), 1)
        await asyncio.sleep(0)
        assert count == 2 and (await s.audio.get())["speech_id"] == "1"
        assert not any(kind == "playback_cancel" for kind, _ in events)
        # The next listen can have the same state as a previously suppressed
        # listen. New user audio still makes it a real interruption.
        s.last_user_audio_seq = 0
        await h.speak(s, dict(state="listen"), 3)
        s.last_user_audio_seq = 4
        await h.speak(s, dict(state="listen"), 4)
        assert s.epoch == 1 and s.delegation_audio_seq is None
        assert any(
            kind == "playback_cancel" and data["reason"] == "model_listen"
            for kind, data in events
        )
        assert s.audio.empty()
        # Explicit user interruption does not depend on energy or model state.
        await h.speak(s, result("稍等", delegation_started=True), 5)
        await asyncio.wait_for(s.speech_commands.join(), 1)
        starts = count
        await h.speak(s, result("尚未轮到播放的结果", turn_eos=True), 6)
        await asyncio.sleep(0.01)
        assert count == starts
        await h.interrupt(s)
        await asyncio.wait_for(s.speech_commands.join(), 1)
        assert count == starts  # Pending result never takes another TTS slot.
        assert s.epoch == 2 and events[-1][1]["reason"] == "manual"
        # Ordinary response replacement retains its previous cancellation rule.
        n = Session("normal", 400, True)
        sessions.append(n)
        await h.speak(n, result("第一句", turn_eos=True), 0)
        await asyncio.wait_for(n.speech_commands.join(), 1)
        await h.speak(n, result("新的回答"), 1)
        await asyncio.wait_for(n.speech_commands.join(), 1)
        assert n.epoch == 1 and any(
            kind == "playback_cancel" and data["reason"] == "new_response"
            for kind, data in events
        )
        assert not s.failed and not n.failed
        # Cancellation may DELETE a stream while its token request is pending.
        r = Session("cancel-race", 400, True)
        sessions.append(r)
        block_tokens = True
        await h.speak(r, result("正在发送"), 0)
        await asyncio.wait_for(token_started.wait(), 1)
        await h.interrupt(r)
        block_tokens = False
        token_release.set()
        starts = count
        await h.speak(r, result("仍在生成"), 1)
        await h.speak(r, result("旧回复尾巴", turn_eos=True), 2)
        await asyncio.wait_for(r.speech_commands.join(), 1)
        assert not r.failed and r.epoch == 1 and count == starts
        await h.speak(r, result("下一轮正常回复"), 3)
        await asyncio.wait_for(r.speech_commands.join(), 1)
        assert count == starts + 1
        await h.interrupt(r)
        await h.speak(r, result("残留"), 4)
        await h.speak(r, result(state="listen"), 5)
        await h.speak(r, result("新要求", turn_eos=True), 6)
        await asyncio.wait_for(r.speech_commands.join(), 1)
        assert count == starts + 2 and not r.failed
        # Attribute-only chunks must not lose an earlier, higher-priority label
        # or start speech before its text arrives.
        a = Session("attributes", 400, True)
        sessions.append(a)
        starts = count
        earlier = result(attributes=["粤语"])
        await h.speak(a, earlier, 0)
        await h.speak(a, result(attributes=["喜悦", "音量大"]), 1)
        assert count == starts and earlier["attributes"] == ["粤语"]
        await h.speak(a, result("你好"), 2)
        await asyncio.wait_for(a.speech_commands.join(), 1)
        options = [body for method, path, body in calls if path == "/speech/streams"][
            -1
        ]
        assert options["attributes"] == ["粤语", "喜悦", "音量大"]
        await h.speak(a, result("继续", attributes=["恐惧"]), 3)
        assert a.speech_attributes == ["粤语", "喜悦", "音量大"]
        await h.interrupt(a)
    finally:
        for s in sessions:
            if s.speech_writer:
                s.speech_writer.cancel()
                await asyncio.gather(s.speech_writer, return_exceptions=True)
            for task in list(s.speech_readers.values()):
                task.cancel()
            await asyncio.gather(
                *list(s.speech_readers.values()), return_exceptions=True
            )
        await h.client.aclose()
    print(
        "DELEGATION_PLAYBACK_PASS: quiet tail, ordered follow-up, nonblocking ingress, user/model cancellation, normal replacement"
    )


asyncio.run(main())
