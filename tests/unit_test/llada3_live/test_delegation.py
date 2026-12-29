"""Native result adapter -> speech ingress -> leased backend task, without GPUs."""

import asyncio
import concurrent.futures
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import httpx

from sglang_omni.models.llada3_live.duplex_live.llada_live_frontend import LLaDA3LiveAdapter
from sglang_omni.models.llada3_live.duplex_live.thinker_api import DelegationStream
from sglang_omni.models.llada3_live.duplex_live.server import Harness, Session
from sglang_omni.models.llada3_live.duplex_live.tasks import TaskManager


class TextTokenizer:
    def decode(self, tokens, **kwargs):
        assert kwargs.get("skip_special_tokens") is False
        return "".join(chr(t) for t in tokens)


async def main(missing_states=False):
    ids = dict(
        silence=157201,
        response=157202,
        backchannel=157203,
        listen=157204,
        turn_eos=157205,
        im_end=157198,
    )
    opening, closing = 157206, 157207
    special = set(ids.values()) | {opening, closing}
    rows = [
        [
            ids["response"],
            *map(ord, "我查下"),
            opening,
            *map(ord, "查杭州天"),
            ids["im_end"],
        ],
        [ids["response"], ord("气"), ids["im_end"]],
        [ids["response"], closing, ids["turn_eos"], ids["im_end"]],
        [ids["silence"], ids["im_end"]],
    ]
    if missing_states:
        # The acknowledgement is complete before a tag-only block. Both
        # the opening and the continuation arrive without a state token.
        rows[:3] = [
            [ids["response"], *map(ord, "我查下"), ids["im_end"]],
            [opening, *map(ord, "查杭州天"), ids["im_end"]],
            [ord("气"), closing, ids["turn_eos"], ids["im_end"]],
        ]
    engine = SimpleNamespace(
        ids=ids,
        special=special,
        attributes={},
        speech_decode=SimpleNamespace(finish=lambda *args: None),
        delegation=True,
        delegation_open=opening,
        delegation_streams={"a": DelegationStream(opening, closing)},
        tokenizer=TextTokenizer(),
    )
    adapter = LLaDA3LiveAdapter(engine)
    requests, injected = [], []

    def step(sid, audio, prefix, ms):
        seq = len(injected)
        injected.append(prefix)
        payload = SimpleNamespace(request_id=f"chunk_{seq}", data=None)
        data = SimpleNamespace(
            model_inputs={
                "meta": {"owner": sid},
                "built_at": time.perf_counter(),
            },
            output_ids=rows[seq],
            req=SimpleNamespace(origin_input_ids=[]),
        )
        result = adapter.finish(payload, data).data
        future = concurrent.futures.Future()
        future.set_result(result)
        return future

    async def speech(request):
        body = json.loads(request.content) if request.content else None
        requests.append((request.url.path, body))
        return httpx.Response(200, json={"speech_id": "speech"})

    async def reader(*args):
        await asyncio.Event().wait()

    with tempfile.TemporaryDirectory() as tmp:
        tools = json.loads(Path("config/protocol.json").read_text())["tools"]
        h = Harness.__new__(Harness)
        h.tasks = TaskManager(Path(tmp) / "tasks.db", tools)
        h.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        h.frontend = SimpleNamespace(
            step_async=step,
            tokenizer=engine.tokenizer,
            info={"tts_token_transport": "llada_live_ids", "automatic_delegation": True},
        )
        h.client = httpx.AsyncClient(
            base_url="http://speech.test", transport=httpx.MockTransport(speech)
        )
        h.speech_audio = reader
        s = Session(
            "a", 400, True, backend_model="test-fallback", delegation_mode="execute"
        )
        s.task = asyncio.create_task(h.loop(s))
        try:
            for seq in range(3):
                await s.queue.put((seq, [], time.perf_counter()))
                await asyncio.wait_for(s.queue.join(), 2)
                if seq < 2:
                    assert not h.tasks.list(s.id)
                await asyncio.wait_for(s.speech_commands.join(), 2)
                if seq == int(missing_states):
                    assert s.active_speech is None
                    assert any(p.endswith("/finish") for p, _ in requests)
            assert not s.task.done(), s.failed
            events = h.tasks.events(s.id)
            spoken = "".join(e["text"] for e in events if e["kind"] == "spoken_text")
            assert spoken == "我查下"
            if not missing_states:
                assert next(e for e in events if e["kind"] == "spoken_text")["turn_eos"]
            sent = [b["token_ids"] for p, b in requests if p.endswith("/tokens")]
            assert sent == [list(map(ord, "我查下"))]
            tasks = h.tasks.list(s.id)
            if missing_states:
                assert not tasks
                assert any(
                    "invalid_first_state" in e.get("protocol_errors", [])
                    for e in events
                )
                print("MALFORMED_PASS: no private speech or dispatch across blocks")
                return
            assert len(tasks) == 1 and tasks[0]["goal"] == "查杭州天气"
            assert tasks[0]["backend_model"] == "test-fallback"
            assert not h.tasks.list("other")
            # Replayed completion IDs cannot create duplicate work.
            h.dispatch_delegation(s, {"id": "chunk_2:0", "content": "查杭州天气"})
            assert len(h.tasks.list(s.id)) == 1
            task = h.tasks.claim("test-worker")
            h.tasks.report(
                **{k: task[k] for k in ["session", "task_id", "revision", "lease"]},
                status="completed",
                result="测试结果",
                foreground_summary="测试摘要",
            )
            await s.queue.put((3, [], time.perf_counter()))
            await asyncio.wait_for(s.queue.join(), 2)
            assert "测试摘要" in injected[-1]
            assert (
                "<tool_response>" not in injected[-1]
                and "tool_call_id" not in injected[-1]
            )
            assert not h.tasks.injections(s.id)
            assert not s.task.done(), s.failed
            engine.delegation = False
            engine.delegation_streams["a"].reset()
            disabled = SimpleNamespace(request_id="disabled")
            data = SimpleNamespace(
                model_inputs={
                    "meta": {"owner": "a"},
                    "built_at": time.perf_counter(),
                },
                output_ids=[
                    ids["response"],
                    opening,
                    ord("隐"),
                    closing,
                    ids["im_end"],
                ],
                req=SimpleNamespace(origin_input_ids=[]),
            )
            result = adapter.finish(disabled, data).data
            assert [goal["content"] for goal in result["delegations"]] == ["隐"]
            assert not result["text_token_ids"]
            assert "delegation_disabled" not in result["protocol_errors"]
            h.frontend.info["automatic_delegation"] = False
            for mode in ("disabled", "preview", "execute"):
                s.delegation_mode = mode
                h.dispatch_delegation(s, result["delegations"][0])
            assert not h.tasks.claim("test-worker")
        finally:
            await s.queue.put(None)
            await s.task
            if s.speech_writer:
                s.speech_writer.cancel()
                await asyncio.gather(s.speech_writer, return_exceptions=True)
            for task in s.speech_readers.values():
                task.cancel()
            await asyncio.gather(*s.speech_readers.values(), return_exceptions=True)
            await h.client.aclose()
            h.pool.shutdown()
            h.tasks.close()
    print(
        "DELEGATION_PASS: native adapter, cross-chunk privacy, speech tokens, idempotent task, lease/result injection, disabled dispatch"
    )


asyncio.run(main())
asyncio.run(main(missing_states=True))
