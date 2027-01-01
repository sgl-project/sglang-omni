# SPDX-License-Identifier: Apache-2.0
"""Fish Thinker stage: the checkpoint's audio encoder in this process, native SGLang text decode."""

import asyncio
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import aclosing
from pathlib import Path

from sglang import Engine
from sglang.srt.managers.embed_types import PositionalEmbeds
from sglang.srt.managers.io_struct import GenerateReqInput

from sglang_omni.models.fish_realtime.frontend import Completion, FishFrontend
from sglang_omni.models.fish_realtime.srt_backbone import (
    ACTIVATION_ENV,
    register_backbone,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.native_chat_scheduler import (
    REQUEST_ERROR,
    native_chat_server_kwargs,
    set_sampling_fields,
)
from sglang_omni.scheduling.threaded_simple_scheduler import ThreadedSimpleScheduler
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device

UNSPEAKABLE_MARKERS = (
    "<think",
    "</think",
    "<tool",
    "</tool",
    "<function",
    "</function",
    "<parameter",
    "</parameter",
    "<|",
)
MAX_UNSPEAKABLE_MARKER_LENGTH = max(len(marker) for marker in UNSPEAKABLE_MARKERS)


def streamable_speech_prefix(speech: str) -> tuple[str, bool]:
    """Return the safe spoken prefix to emit now and whether an unspeakable marker appeared."""
    if any(marker in speech.lower() for marker in UNSPEAKABLE_MARKERS):
        return "", True
    else:
        pass
    safe_end = len(speech.rstrip("\ufffd"))
    search_start = max(0, safe_end - MAX_UNSPEAKABLE_MARKER_LENGTH)
    tag_start = speech.rfind("<", search_start, safe_end)
    if tag_start != -1:
        trailing = speech[tag_start:safe_end].lower()
        if any(marker.startswith(trailing) for marker in UNSPEAKABLE_MARKERS):
            safe_end = tag_start
        else:
            pass
    else:
        pass
    return speech[:safe_end].rstrip(), False


class FishThinkerScheduler(ThreadedSimpleScheduler[StagePayload, StagePayload]):
    """Run each request as one coroutine on the native Engine event loop, so SRT owns admission."""

    def __init__(self, engine: Engine, frontend: FishFrontend, gpu_id: int) -> None:
        if engine.loop.is_running():
            raise ValueError("The Fish Thinker stage must own its Engine event loop")
        else:
            pass
        self.engine = engine
        self.frontend = frontend
        self.gpu_id = gpu_id
        self.closed = False
        self.close_lock = threading.Lock()
        self.loop_ready = threading.Event()
        super().__init__(None, max_concurrency=None, dispatch_fn=self.dispatch)
        self.requires_tp_work_fanout = False
        self.loop_thread = threading.Thread(
            target=self.run_engine_loop, name="fish-thinker-tokenizer"
        )
        self.loop_thread.start()
        if not self.loop_ready.wait(timeout=5):
            self.engine.loop.call_soon_threadsafe(self.engine.loop.stop)
            self.loop_thread.join(timeout=5)
            raise RuntimeError("The native tokenizer event loop did not start")
        else:
            pass
        self.encoder_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="fish-encoder"
        )

    def run_engine_loop(self) -> None:
        # note (wenyao): the current device is per thread, and this thread runs every native tokenizer coroutine.
        current_platform.set_device(self.gpu_id)
        asyncio.set_event_loop(self.engine.loop)
        self.engine.loop.call_soon(self.loop_ready.set)
        self.engine.loop.run_forever()

    def dispatch(self, payload: StagePayload) -> Future[StagePayload]:
        with self.close_lock:
            if self.closed:
                cancelled: Future[StagePayload] = Future()
                cancelled.cancel()
                return cancelled
            else:
                return asyncio.run_coroutine_threadsafe(
                    self.complete(payload), self.engine.loop
                )

    def prepare(
        self, payload: StagePayload, cancel: threading.Event
    ) -> GenerateReqInput:
        params = set_sampling_fields(payload.request.params)
        if "max_new_tokens" in params:
            params["max_tokens"] = params.pop("max_new_tokens")
        else:
            pass
        request = Completion.model_validate(
            {**params, "messages": payload.request.inputs}
        )
        token_ids, audio_embeddings = self.frontend.prepare(request, cancel)
        context_length = self.engine.tokenizer_manager.model_config.context_len
        audio_positions = [
            index
            for index, token_id in enumerate(token_ids)
            if token_id == self.frontend.audio_pad_id
        ]
        if len(token_ids) + request.max_tokens > context_length:
            raise ValueError(
                "Fish prompt and requested output exceed the engine context"
            )
        elif len(audio_positions) != (
            0 if audio_embeddings is None else audio_embeddings.shape[0]
        ):
            raise ValueError(
                "Fish audio placeholder count does not match encoder output"
            )
        elif audio_embeddings is None:
            overrides = None
        else:
            overrides = PositionalEmbeds(
                audio_embeddings.cpu().contiguous(), audio_positions
            )
        return GenerateReqInput(
            rid=payload.request_id,
            input_ids=token_ids,
            positional_embed_overrides=overrides,
            sampling_params={
                "max_new_tokens": request.max_tokens,
                "temperature": request.temperature,
                "stop_token_ids": [self.frontend.eos_token_id],
                "skip_special_tokens": False,
            },
            stream=request.stream,
        )

    async def complete(self, payload: StagePayload) -> StagePayload:
        cancel = threading.Event()
        try:
            generate_input = await asyncio.get_running_loop().run_in_executor(
                self.encoder_pool, self.prepare, payload, cancel
            )
        except ValueError as error:
            raise ValueError(f"{REQUEST_ERROR}{error}") from error
        finally:
            cancel.set()
        tokenizer_manager = self.engine.tokenizer_manager
        is_incremental = bool(tokenizer_manager.incremental_streaming_output)
        output_token_ids: list[int] = []
        emitted_characters = 0
        is_stream_blocked = False
        finish_reason: str | None = None
        prompt_tokens = 0
        completion_tokens = 0
        try:
            async with aclosing(
                tokenizer_manager.generate_request(generate_input, None)
            ) as outputs:
                async for output in outputs:
                    chunk_token_ids = output["output_ids"]
                    if generate_input.stream and is_incremental:
                        output_token_ids.extend(chunk_token_ids)
                    else:
                        output_token_ids = list(chunk_token_ids)
                    generation = output["meta_info"]
                    finish_reason_payload = generation.get("finish_reason")
                    if finish_reason_payload is not None:
                        finish_reason = finish_reason_payload["type"]
                    else:
                        pass
                    prompt_tokens = generation["prompt_tokens"]
                    completion_tokens = generation["completion_tokens"]
                    if not generate_input.stream or is_stream_blocked:
                        continue
                    else:
                        pass
                    partial_token_ids = (
                        output_token_ids[:-1]
                        if output_token_ids
                        and output_token_ids[-1] == self.frontend.eos_token_id
                        else output_token_ids
                    )
                    generated = self.frontend.tokenizer.decode(
                        partial_token_ids, skip_special_tokens=False
                    )
                    speech = (
                        generated.partition("</think>")[2]
                        if self.frontend.enable_thinking
                        else generated
                    ).lstrip()
                    safe_prefix, is_stream_blocked = streamable_speech_prefix(speech)
                    if not is_stream_blocked and len(safe_prefix) > emitted_characters:
                        delta = safe_prefix[emitted_characters:]
                        emitted_characters = len(safe_prefix)
                        self.outbox.put(
                            OutgoingMessage(
                                payload.request_id,
                                "stream",
                                {"text": delta, "modality": "text"},
                            )
                        )
                    else:
                        pass
        except BaseException:
            # note (wenyao): a cancelled or failed request must not keep running in native SGLang.
            tokenizer_manager.abort_request(payload.request_id)
            raise
        if finish_reason not in ("length", "stop"):
            raise RuntimeError(f"Fish generation did not complete: {finish_reason}")
        else:
            pass
        if output_token_ids and output_token_ids[-1] == self.frontend.eos_token_id:
            output_token_ids = output_token_ids[:-1]
        else:
            pass
        generated = self.frontend.tokenizer.decode(
            output_token_ids, skip_special_tokens=False
        )
        speech = (
            generated.partition("</think>")[2]
            if self.frontend.enable_thinking
            else generated
        )
        final_text = (
            ""
            if any(marker in speech.lower() for marker in UNSPEAKABLE_MARKERS)
            else speech.strip()
        )
        if (
            generate_input.stream
            and not is_stream_blocked
            and len(final_text) > emitted_characters
            and final_text.startswith(speech.lstrip()[:emitted_characters])
        ):
            self.outbox.put(
                OutgoingMessage(
                    payload.request_id,
                    "stream",
                    {"text": final_text[emitted_characters:], "modality": "text"},
                )
            )
        else:
            pass
        payload.data = {
            "text": final_text,
            "modality": "text",
            "finish_reason": finish_reason,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        return payload

    async def cancel_engine_tasks(self) -> None:
        self.engine.tokenizer_manager.abort_request(abort_all=True)
        tasks = [
            task for task in asyncio.all_tasks() if task is not asyncio.current_task()
        ]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def stop(self) -> None:
        super().stop()
        with self.close_lock:
            if self.closed:
                return
            else:
                self.closed = True
        with self.lock:
            futures = list(self.pending.values())
        for future in futures:
            future.cancel()
        try:
            asyncio.run_coroutine_threadsafe(
                self.cancel_engine_tasks(), self.engine.loop
            ).result(timeout=10)
        finally:
            try:
                self.engine.shutdown()
            finally:
                self.engine.loop.call_soon_threadsafe(self.engine.loop.stop)
                self.loop_thread.join(timeout=5)
                self.encoder_pool.shutdown(wait=True, cancel_futures=True)
                if self.loop_thread.is_alive():
                    raise RuntimeError("The native tokenizer event loop did not stop")
                else:
                    self.engine.loop.close()


def create_scheduler(
    model_path: str,
    *,
    atd_path: str | None = None,
    trust_checkpoint_code: bool,
    enable_thinking: bool = True,
    device: str | None = None,
    gpu_id: int | None = None,
    runtime_gpu_ids: list[int] | None = None,
    server_args_overrides: dict[str, object] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> FishThinkerScheduler:
    concrete_device = resolve_concrete_device(device, gpu_id)
    if not atd_path or trust_checkpoint_code is not True:
        raise ValueError(
            "set thinker.factory.atd_path and thinker.factory.trust_checkpoint_code for trusted local checkpoints"
        )
    elif concrete_device.index is None:
        raise ValueError("The Fish Thinker requires an indexed accelerator")
    else:
        pass
    model_path = resolve_checkpoint(model_path)
    atd_path = resolve_checkpoint(atd_path)
    # note (zhaochenyang20): the variable activates the srt_backbone plugin in the SGLang processes the engine spawns.
    os.environ[ACTIVATION_ENV] = "1"
    register_backbone()
    engine_settings = native_chat_server_kwargs(
        model_path,
        concrete_device.index,
        server_args_overrides,
        runtime_gpu_ids,
        total_gpu_memory_fraction,
    )
    # note (wenyao): SRT sizes its KV pool from the memory left after the encoder loads.
    frontend = FishFrontend(
        Path(model_path),
        atd_path,
        trust_checkpoint_code,
        device=str(concrete_device),
        enable_thinking=enable_thinking,
    )
    engine = Engine(**engine_settings)
    try:
        return FishThinkerScheduler(engine, frontend, concrete_device.index)
    except BaseException:
        engine.shutdown()
        raise
