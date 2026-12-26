# SPDX-License-Identifier: Apache-2.0
"""The offline stages of LLaVA-OneVision-2.5: prepare a chat request, encode its frames, generate, decode."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from concurrent.futures import CancelledError
from pathlib import Path

import torch
from sglang.srt.hf_transformers import get_tokenizer
from transformers import PreTrainedTokenizerBase, Qwen2VLImageProcessor

from sglang_omni.models.llava_onevision2_5.answer_text import AnswerTextScheduler
from sglang_omni.models.llava_onevision2_5.chat_requests import ChatRequestReader
from sglang_omni.models.llava_onevision2_5.constants import (
    DECODE_STAGE,
    ResolvedInputLimit,
)
from sglang_omni.models.llava_onevision2_5.device_turn import DeviceTurn, DeviceTurns
from sglang_omni.models.llava_onevision2_5.engine_builder import (
    LlavaOnevision25EngineBuilder,
)
from sglang_omni.models.llava_onevision2_5.hf_config import (
    LlavaOnevision25Config,
    check_special_tokens,
    register_llava_onevision25_hf_config,
)
from sglang_omni.models.llava_onevision2_5.media_sources import RequestMedia
from sglang_omni.models.llava_onevision2_5.payloads import (
    GeneratedAnswer,
    PreparedRequest,
)
from sglang_omni.models.llava_onevision2_5.request_builders import (
    LlavaOnevision25RequestData,
    assemble_request,
    place_embeddings,
)
from sglang_omni.models.llava_onevision2_5.vision_encoder import (
    MAX_PATCHES_PER_TURN,
    encode_visuals,
    load_vision_encoder,
)
from sglang_omni.models.weight_loader import resolve_dtype
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.scheduling.threaded_simple_scheduler import ThreadedSimpleScheduler
from sglang_omni.scheduling.types import RequestOutput
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.cpu import automatic_video_decode_threads
from sglang_omni.utils.device import resolve_concrete_device
from sglang_omni.utils.json import JsonValue


def load_tokenizer(checkpoint_directory: str) -> PreTrainedTokenizerBase:
    """The checkpoint's tokenizer, once its control tokens are known to be the trained ones."""
    register_llava_onevision25_hf_config()
    tokenizer = get_tokenizer(checkpoint_directory, trust_remote_code=False)
    check_special_tokens(tokenizer)
    return tokenizer


def load_vocab_size(checkpoint_directory: str) -> int:
    config = LlavaOnevision25Config.from_pretrained(checkpoint_directory)
    return config.text_config.vocab_size


def create_preprocessing_scheduler(
    model_path: str,
    *,
    max_concurrency: int,
    context_length: int,
    resolved_input_limit: ResolvedInputLimit | None = None,
) -> ThreadedSimpleScheduler[StagePayload, StagePayload]:
    """Turn chat messages into prompt tokens and the patches of every image and video frame."""
    checkpoint_directory = resolve_checkpoint(model_path)
    worker_threads = automatic_video_decode_threads(max_concurrency)
    reader = ChatRequestReader(
        load_tokenizer(checkpoint_directory),
        Qwen2VLImageProcessor.from_pretrained(checkpoint_directory),
        context_length=context_length,
        resolved_input_limit=resolved_input_limit or ResolvedInputLimit(),
        vocab_size=load_vocab_size(checkpoint_directory),
        decode_threads=worker_threads,
    )
    running_media: dict[str, RequestMedia] = {}
    thread_count_lock = threading.Lock()

    def raise_worker_threads() -> None:
        # note (Yanchuan): loading the engine leaves the process on one torch thread, and a worker would prepare its media on that one. A count that is set also becomes the one every later thread takes, the engine's included, so another thread puts back what this worker found, and the lock keeps the next worker from finding it too early.
        with thread_count_lock:
            process_threads = torch.get_num_threads()
            torch.set_num_threads(worker_threads)
            restoring_thread = threading.Thread(
                target=torch.set_num_threads, args=(process_threads,)
            )
            restoring_thread.start()
            restoring_thread.join()

    def prepare_request(payload: StagePayload) -> StagePayload:
        request_media = RequestMedia()
        running_media[payload.request_id] = request_media
        with scheduler.lock:
            # note (Yanchuan): an abort that came before the media were known here found nothing to end.
            is_aborted = (
                scheduler.running and payload.request_id not in scheduler.pending
            )
        try:
            if is_aborted:
                request_media.cancel()
            else:
                pass
            payload.data = reader.prepare(payload.request, request_media).to_dict()
        finally:
            running_media.pop(payload.request_id)
        # note (Yanchuan): the later stages never read the messages or the media beside them, and inline media can be large.
        payload.request.inputs = None
        for field in ("images", "videos"):
            payload.request.metadata.pop(field, None)
        return payload

    def cancel_media(request_id: str) -> None:
        request_media = running_media.get(request_id)
        if request_media is None:
            pass
        else:
            request_media.cancel()

    scheduler = ThreadedSimpleScheduler(
        prepare_request,
        max_concurrency=max_concurrency,
        abort_callback=cancel_media,
        thread_initializer=raise_worker_threads,
    )
    return scheduler


class VisionScheduler(SimpleScheduler[StagePayload, StagePayload]):
    """Encodes the frames of waiting requests together, as many as the encoder takes in one go."""

    device_turn: DeviceTurn | None = None

    def warm_up_serving_thread(self) -> None:
        # note (Yanchuan): all stages of the process are built by now, so it is known whether the engine has joined the turn.
        if self.device_turn is not None and self.device_turn.is_shared:
            self.max_batch_cost = min(self.max_batch_cost, MAX_PATCHES_PER_TURN)
        else:
            pass


def create_vision_scheduler(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str,
    max_batch_size: int,
    device_turns: DeviceTurns | None = None,
) -> VisionScheduler:
    concrete_device = resolve_concrete_device(device, gpu_id)
    if device_turns is None or concrete_device.type == "cpu":
        # note (Yanchuan): the cores of a CPU can serve both stages at once, so nothing has to wait there.
        device_turn = None
    else:
        device_turn = device_turns.join(str(concrete_device))
    encoder_dtype = resolve_dtype(dtype)
    encoder = load_vision_encoder(
        Path(resolve_checkpoint(model_path)),
        device=concrete_device,
        dtype=encoder_dtype,
    )

    def count_patches(payload: StagePayload) -> int:
        visuals = PreparedRequest.from_dict(payload.data).visuals
        return sum(len(visual.patch_positions) for visual in visuals)

    has_stopped = threading.Event()

    def encode_requests(payloads: list[StagePayload]) -> list[StagePayload]:
        def check_progress() -> None:
            if has_stopped.is_set() or all(
                scheduler.is_aborted(payload.request_id) for payload in payloads
            ):
                raise CancelledError("nobody waits for these frames any more")
            else:
                pass

        prepared_requests = [
            PreparedRequest.from_dict(payload.data) for payload in payloads
        ]
        try:
            embeddings_by_request = encode_visuals(
                encoder,
                [prepared.visuals for prepared in prepared_requests],
                device=concrete_device,
                dtype=encoder_dtype,
                device_turn=device_turn,
                check_progress=check_progress,
            )
        except CancelledError:
            # note (Yanchuan): the scheduler holds its last messages while it waits for the next one, which would keep the patches in memory.
            for payload in payloads:
                payload.data = None
            raise
        for payload, prepared, embeddings in zip(
            payloads, prepared_requests, embeddings_by_request, strict=True
        ):
            prepared.replace_patches(embeddings)
            payload.data = prepared.to_dict()
        return payloads

    def encode_batch(
        payloads: list[StagePayload],
    ) -> list[StagePayload | CancelledError]:
        live_payloads: list[StagePayload] = []
        for payload in payloads:
            if scheduler.is_aborted(payload.request_id):
                payload.data = None
            else:
                live_payloads.append(payload)
        try:
            if live_payloads:
                encode_requests(live_payloads)
            else:
                pass
        except CancelledError:
            # note (Yanchuan): this has dropped the data of all of them.
            pass
        # note (Yanchuan): the scheduler drops the result of an aborted request, but would log an error of a whole batch as a failure of the stage. An error that was raised would also keep the tensors of the encoder in its traceback.
        return [
            (
                CancelledError("nobody waits for these frames any more")
                if payload.data is None
                else payload
            )
            for payload in payloads
        ]

    scheduler = VisionScheduler(
        lambda payload: encode_requests([payload])[0],
        batch_compute_fn=encode_batch,
        max_batch_size=max_batch_size,
        request_cost_fn=count_patches,
        max_batch_cost=encoder.max_patches_per_forward,
        shutdown_callback=has_stopped.set,
    )
    scheduler.device_turn = device_turn
    return scheduler


def create_thinker_scheduler(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str,
    server_args_overrides: Mapping[str, JsonValue] | None = None,
    total_gpu_memory_fraction: float | None = None,
    resolved_input_limit: ResolvedInputLimit | None = None,
    device_turns: DeviceTurns | None = None,
) -> OmniScheduler[LlavaOnevision25RequestData]:
    """The language model on SGLang, with one embedding span per frame in each prompt."""
    concrete_device = resolve_concrete_device(device, gpu_id)
    checkpoint_directory = resolve_checkpoint(model_path)
    tokenizer = load_tokenizer(checkpoint_directory)
    vocab_size = load_vocab_size(checkpoint_directory)

    def build_request(payload: StagePayload) -> LlavaOnevision25RequestData:
        prepared = PreparedRequest.from_dict(payload.data)
        request_data = assemble_request(
            request_id=payload.request_id,
            input_ids=prepared.input_ids,
            positions=prepared.positions,
            embedding_spans=place_embeddings(prepared.span_starts, prepared.embeddings),
            sampling_params=prepared.sampling_params,
            vocab_size=vocab_size,
            tokenizer=tokenizer,
        )
        request_data.stage_payload = payload
        return request_data

    def stream_token(
        request_id: str,
        request_data: LlavaOnevision25RequestData,
        output: RequestOutput,
    ) -> list[OutgoingMessage]:
        if output.data is None or not request_data.stage_payload.request.params.get(
            "stream"
        ):
            return []
        else:
            stop_strings = request_data.req.sampling_params.stop_strs
            # note (Yanchuan): the stream transport takes tensors, not integers.
            return [
                OutgoingMessage(
                    request_id=request_id,
                    type="stream",
                    data=torch.tensor([output.data]),
                    target=DECODE_STAGE,
                    metadata={"stop": stop_strings} if stop_strings else None,
                )
            ]

    def finish_request(request_data: LlavaOnevision25RequestData) -> StagePayload:
        payload = request_data.stage_payload
        payload.data = GeneratedAnswer(
            output_ids=request_data.output_ids,
            stop=request_data.req.sampling_params.stop_strs,
            prompt_token_count=len(request_data.input_ids),
            finish_reason=request_data.finish_reason,
        )
        return payload

    return LlavaOnevision25EngineBuilder(
        request_builder=build_request,
        result_adapter=finish_request,
        stream_output_builder=stream_token,
        resolved_input_limit=resolved_input_limit,
        device_turn=(
            None if device_turns is None else device_turns.join(str(concrete_device))
        ),
    ).build(
        checkpoint_directory,
        device=concrete_device.type,
        gpu_id=concrete_device.index,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    )


def create_decode_scheduler(model_path: str) -> AnswerTextScheduler:
    return AnswerTextScheduler(load_tokenizer(resolve_checkpoint(model_path)))
