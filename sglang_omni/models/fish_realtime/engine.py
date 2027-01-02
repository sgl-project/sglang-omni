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

THINK_CLOSE_TAG = "</think>"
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


class IncrementalSpeechStream:
    """Incrementally decode streamed tokens and hold back only bounded tag and whitespace tails."""

    def __init__(self, tokenizer: object, *, enable_thinking: bool) -> None:
        self.tokenizer = tokenizer
        self.in_thinking = enable_thinking
        self.think_tail = ""
        self.leading_whitespace = True
        self.blocked = False
        self.pending_tokens: list[int] = []
        self.pending_whitespace: list[str] = []
        self.pending_tail = ""

    def push_tokens(self, new_token_ids: list[int]) -> str:
        if self.blocked or not new_token_ids:
            return ""
        else:
            pass
        self.pending_tokens.extend(new_token_ids)
        candidate = self.tokenizer.decode(
            self.pending_tokens, skip_special_tokens=False
        )
        # Wait for the next token when a multi-byte UTF-8 sequence is incomplete.
        if candidate.endswith("\ufffd"):
            return ""
        else:
            self.pending_tokens.clear()
            return self.push_text(candidate)

    def push_text(self, piece: str) -> str:
        if self.blocked or not piece:
            return ""
        else:
            pass
        if self.in_thinking:
            window = self.think_tail + piece
            _, separator, after = window.partition(THINK_CLOSE_TAG)
            if not separator:
                self.think_tail = window[-(len(THINK_CLOSE_TAG) - 1) :]
                return ""
            else:
                self.in_thinking = False
                self.think_tail = ""
                piece = after
        else:
            pass
        if self.leading_whitespace:
            piece = piece.lstrip()
            if not piece:
                return ""
            else:
                self.leading_whitespace = False
        else:
            pass
        if not self.pending_tail and piece.isspace():
            self.pending_whitespace.append(piece)
            return ""
        else:
            pass
        tail_and_piece = self.pending_tail + piece
        if any(marker in tail_and_piece.lower() for marker in UNSPEAKABLE_MARKERS):
            self.blocked = True
            self.pending_tokens.clear()
            self.pending_whitespace.clear()
            self.pending_tail = ""
            return ""
        else:
            pass
        safe_end = len(tail_and_piece)
        search_start = max(0, safe_end - MAX_UNSPEAKABLE_MARKER_LENGTH)
        tag_pos = tail_and_piece.find("<", search_start, safe_end)
        while tag_pos != -1:
            trailing = tail_and_piece[tag_pos:safe_end].lower()
            if any(marker.startswith(trailing) for marker in UNSPEAKABLE_MARKERS):
                safe_end = tag_pos
                break
            else:
                tag_pos = tail_and_piece.find("<", tag_pos + 1, safe_end)
        ready = tail_and_piece[:safe_end].rstrip()
        whitespace_tail = tail_and_piece[len(ready) : safe_end]
        self.pending_tail = tail_and_piece[safe_end:]
        if ready:
            delta = "".join(self.pending_whitespace) + ready
            self.pending_whitespace.clear()
            if whitespace_tail:
                self.pending_whitespace.append(whitespace_tail)
            else:
                pass
            return delta
        else:
            if whitespace_tail:
                self.pending_whitespace.append(whitespace_tail)
            else:
                pass
            return ""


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
        tokenizer_manager = self.engine.tokenizer_manager
        audio_positions = [
            index
            for index, token_id in enumerate(token_ids)
            if token_id == self.frontend.audio_pad_id
        ]
        if (
            len(token_ids) > tokenizer_manager.max_req_input_len
            or len(token_ids)
            + tokenizer_manager.num_reserved_tokens
            + request.max_tokens
            > tokenizer_manager.max_req_len
        ):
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
        stream_state = (
            IncrementalSpeechStream(
                self.frontend.tokenizer,
                enable_thinking=self.frontend.enable_thinking,
            )
            if generate_input.stream
            else None
        )
        emitted_chunks: list[str] = []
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
                        new_token_ids = list(chunk_token_ids)
                        output_token_ids.extend(new_token_ids)
                    else:
                        new_token_ids = list(chunk_token_ids[len(output_token_ids) :])
                        output_token_ids = list(chunk_token_ids)
                    generation = output["meta_info"]
                    finish_reason_payload = generation.get("finish_reason")
                    if finish_reason_payload is not None:
                        finish_reason = finish_reason_payload["type"]
                    else:
                        pass
                    prompt_tokens = generation["prompt_tokens"]
                    completion_tokens = generation["completion_tokens"]
                    if stream_state is None or stream_state.blocked:
                        continue
                    else:
                        pass
                    if (
                        new_token_ids
                        and new_token_ids[-1] == self.frontend.eos_token_id
                    ):
                        new_token_ids = new_token_ids[:-1]
                    else:
                        pass
                    delta = stream_state.push_tokens(new_token_ids)
                    if delta:
                        emitted_chunks.append(delta)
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
            generated.partition(THINK_CLOSE_TAG)[2]
            if self.frontend.enable_thinking
            else generated
        )
        final_text = (
            ""
            if any(marker in speech.lower() for marker in UNSPEAKABLE_MARKERS)
            else speech.strip()
        )
        emitted_text = "".join(emitted_chunks)
        if (
            stream_state is not None
            and not stream_state.blocked
            and len(final_text) > len(emitted_text)
            and final_text.startswith(emitted_text)
        ):
            self.outbox.put(
                OutgoingMessage(
                    payload.request_id,
                    "stream",
                    {"text": final_text[len(emitted_text) :], "modality": "text"},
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
