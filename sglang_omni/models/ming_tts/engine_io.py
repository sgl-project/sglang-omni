# SPDX-License-Identifier: Apache-2.0
"""SGLang engine I/O adapters for Ming-Omni-TTS."""

from __future__ import annotations

import time
from array import array
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import torch

from sglang_omni.models.ming_tts.payload_types import (
    MingTTSState,
    load_ming_tts_state,
    store_ming_tts_state,
)
from sglang_omni.models.ming_tts.tokenizer import MingTTSTokenizerBundle
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.sglang_backend import SGLangARRequestData
from sglang_omni.scheduling.types import RequestOutput

if TYPE_CHECKING:
    from sglang_omni.models.ming_tts.sglang_model import MingTTSSGLangModel
else:
    pass


@dataclass
class MingTTSLatentPatch:
    latent: torch.Tensor
    is_last: bool
    # note (Dayuxiaoshui): Unset once latent is a completed host copy;
    # set while the D2H may still be in flight.
    ready: torch.Event | None = None


@dataclass
class MingTTSSGLangRequestData(SGLangARRequestData):
    """Per-request scheduler state for Ming-Omni-TTS."""

    enforce_request_limits: bool = True
    state: MingTTSState | None = None
    audio_patch_token_id: int = 0
    audio_eos_token_id: int = 0
    engine_start_s: float = 0.0
    generated_latents: torch.Tensor | None = None
    stop_step: int | None = None
    is_streaming: bool = False
    pending_stream_patches: list[MingTTSLatentPatch] = field(default_factory=list)


def make_ming_tts_scheduler_adapters(
    *,
    model: "MingTTSSGLangModel | None",
    tokenizer: MingTTSTokenizerBundle,
    reset_request: Callable[[str], None],
    owns_acoustic_result: bool = True,
):
    """Build StagePayload <-> SGLang request adapters for Ming-Omni-TTS."""

    def request_builder(payload: StagePayload) -> MingTTSSGLangRequestData:
        from sglang.srt.managers.req import Req
        from sglang.srt.sampling.sampling_params import SamplingParams

        state = load_ming_tts_state(payload)
        input_ids_list = [int(token_id) for token_id in (state.input_ids or [])]
        vocab_size = int(model.vocab_size)

        sampling_params = SamplingParams(
            max_new_tokens=int(state.max_decode_steps),
            temperature=0.0,
            stop_token_ids=[int(tokenizer.special.end_of_audio)],
        )
        sampling_params.normalize(None)
        sampling_params.verify(vocab_size)

        requires_projected_prefill = (
            state.spk_emb is not None or state.prompt_latent is not None
        )

        req = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=array("q", input_ids_list),
            sampling_params=sampling_params,
            eos_token_ids={int(tokenizer.special.end_of_audio)},
            vocab_size=vocab_size,
            extra_key=f"ming_tts:{payload.request_id}",
        )
        req.tokenizer = None
        req._input_embeds_are_projected = requires_projected_prefill  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

        input_ids = torch.tensor(input_ids_list, dtype=torch.long)
        data = MingTTSSGLangRequestData(
            input_ids=input_ids,
            max_new_tokens=int(state.max_decode_steps),
            temperature=0.0,
            output_ids=req.output_ids,
            req=req,
            state=state,
            input_embeds_are_projected=requires_projected_prefill,
            audio_patch_token_id=int(tokenizer.special.audio_patch),
            audio_eos_token_id=int(tokenizer.special.end_of_audio),
            engine_start_s=time.perf_counter(),
            is_streaming=bool((payload.request.params or {}).get("stream", False)),
        )
        data.stage_payload = payload
        return data

    def result_adapter(data: MingTTSSGLangRequestData) -> StagePayload:
        request_id = data.stage_payload.request_id
        try:
            if not owns_acoustic_result:
                return data.stage_payload
            else:
                pass
            payload = data.stage_payload
            state = data.state
            generated = data.generated_latents
            if generated is None and not data.is_streaming:
                generated = torch.empty(
                    (0, int(model.patch_size), int(model.latent_dim)),
                    dtype=torch.float32,
                )
            else:
                pass
            completion_tokens = (
                int(data.generation_steps)
                if data.is_streaming
                else int(generated.shape[0])
            )

            raw = data.finish_reason
            if raw is None and data.req is not None:
                finished_reason = getattr(data.req, "finished_reason", None)
                if finished_reason is not None and hasattr(finished_reason, "to_json"):
                    raw = finished_reason.to_json().get("type")
                elif finished_reason is not None:
                    raw = str(finished_reason)
                else:
                    pass
            else:
                pass

            normalized = str(raw).lower() if raw is not None else None
            if data.stop_step is not None:
                finish_reason = "stop"
            elif normalized is not None:
                if "length" in normalized:
                    finish_reason = "length"
                elif "abort" in normalized:
                    finish_reason = "abort"
                elif "error" in normalized:
                    finish_reason = "error"
                else:
                    finish_reason = str(raw)
            elif completion_tokens >= int(data.max_new_tokens):
                finish_reason = "length"
            else:
                finish_reason = "stop"

            state.stop_step = data.stop_step
            state.finish_reason = finish_reason
            state.prompt_tokens = len(data.input_ids)
            state.completion_tokens = completion_tokens
            state.engine_time_s = time.perf_counter() - data.engine_start_s
            state.generated_latents = None if data.is_streaming else generated

            return store_ming_tts_state(payload, state)
        finally:
            reset_request(request_id)

    return request_builder, result_adapter


def build_ming_tts_stream_output(
    request_id: str,
    data: MingTTSSGLangRequestData,
    req_output: RequestOutput,
) -> list[OutgoingMessage]:
    del req_output
    patches = data.pending_stream_patches
    if not data.is_streaming or not patches:
        return []
    elif patches[-1].is_last:
        # note (Dayuxiaoshui): No later step will drain the queue, so the terminal
        # patch flushes everything even if a D2H still has to be waited on.
        ready_count = len(patches)
    else:
        # note (Dayuxiaoshui): Patches stay ordered, so the first in-flight D2H
        # holds back every patch queued behind it.
        ready_count = next(
            (
                index
                for index, patch in enumerate(patches)
                if patch.ready is not None and not patch.ready.query()
            ),
            len(patches),
        )

    messages: list[OutgoingMessage] = []
    for patch in patches[:ready_count]:
        if patch.ready is None:
            pass
        else:
            patch.ready.synchronize()
        messages.append(
            OutgoingMessage(
                request_id=request_id,
                type="stream",
                data=patch.latent.to(dtype=torch.float32).contiguous(),
                target="audio_decode",
                metadata={
                    "modality": "audio_latents",
                    "stream": True,
                    "is_last": bool(patch.is_last),
                },
            )
        )
    data.pending_stream_patches = patches[ready_count:]
    return messages


__all__ = [
    "MingTTSLatentPatch",
    "MingTTSSGLangRequestData",
    "build_ming_tts_stream_output",
    "make_ming_tts_scheduler_adapters",
]
