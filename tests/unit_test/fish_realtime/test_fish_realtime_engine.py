# SPDX-License-Identifier: Apache-2.0
import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.fish_realtime.engine import FishThinkerScheduler, completion_for
from sglang_omni.proto import OmniRequest, StagePayload


def payload(stream=False):
    return StagePayload(
        "turn-1",
        OmniRequest(
            inputs=[{"role": "user", "content": "question"}],
            params={
                "temperature": 0,
                "max_new_tokens": 8,
                "stop": [],
                "stream": stream,
            },
        ),
        None,
    )


def stage(manager, ids, rows, *, enable_thinking=True, generated=""):
    instance = object.__new__(FishThinkerScheduler)
    instance.frontend = SimpleNamespace(
        prepare=lambda body, cancel: (ids, rows),
        enable_thinking=enable_thinking,
        audio_pad_id=17,
        eos=2,
        tokenizer=SimpleNamespace(decode=lambda tokens, skip_special_tokens: generated),
    )
    instance.engine = SimpleNamespace(tokenizer_manager=manager)
    instance.encoder_pool = ThreadPoolExecutor(max_workers=1)
    return instance


@pytest.mark.parametrize(
    "with_audio,enable_thinking,generated,answer",
    [
        (False, True, "hidden</think>answer", "answer"),
        (True, False, "answer", "answer"),
        (True, True, "unfinished reasoning", ""),
    ],
)
def test_engine_injects_only_audio_and_publishes_spoken_answer(
    with_audio: bool, enable_thinking: bool, generated: str, answer: str
) -> None:
    rows = torch.randn(2, 4) if with_audio else None
    ids = [3, 17, 19, 17] if with_audio else [1, 4]

    async def generate(req, request):
        assert req.rid == "turn-1"
        assert req.input_ids == ids
        assert req.sampling_params["max_new_tokens"] == 8
        assert req.sampling_params["temperature"] == 0
        assert req.sampling_params["stop_token_ids"] == [2]
        if with_audio:
            assert req.positional_embed_overrides.positions == [1, 3]
            torch.testing.assert_close(req.positional_embed_overrides.embeds, rows)
        else:
            assert req.positional_embed_overrides is None
        yield {
            "meta_info": {
                "finish_reason": {"type": "stop"},
                "prompt_tokens": len(ids),
                "completion_tokens": 4,
            },
            "output_ids": [4, 3, 7, 2],
        }

    manager = SimpleNamespace(
        model_config=SimpleNamespace(context_len=64), generate_request=generate
    )
    scheduler = stage(
        manager, ids, rows, enable_thinking=enable_thinking, generated=generated
    )
    with scheduler.encoder_pool:
        out = asyncio.run(scheduler.complete(payload())).data
    assert out["text"] == answer
    assert out["finish_reason"] == "stop"
    assert out["usage"]["total_tokens"] == len(ids) + 4


def test_rejects_unsupported_stream_and_misaligned_audio():
    with pytest.raises(ValueError):
        completion_for(payload(stream=True))
    manager = SimpleNamespace(model_config=SimpleNamespace(context_len=64))
    scheduler = stage(manager, [2, 17], torch.randn(2, 4))
    with scheduler.encoder_pool, pytest.raises(ValueError, match="placeholder count"):
        asyncio.run(scheduler.complete(payload()))


def test_cancel_aborts_native_request():
    async def run():
        submitted = asyncio.Event()
        aborted = []

        async def generate(req, request):
            submitted.set()
            await asyncio.Future()
            yield {}

        manager = SimpleNamespace(
            model_config=SimpleNamespace(context_len=64),
            generate_request=generate,
            abort_request=aborted.append,
        )
        scheduler = stage(manager, [7], None)
        with scheduler.encoder_pool:
            task = asyncio.create_task(scheduler.complete(payload()))
            await asyncio.wait_for(submitted.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert aborted == ["turn-1"]

    asyncio.run(run())
