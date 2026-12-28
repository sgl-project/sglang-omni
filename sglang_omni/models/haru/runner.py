# SPDX-License-Identifier: Apache-2.0
"""Advance Haru one conversation frame over scheduler-owned hybrid state."""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal, Protocol

import torch
from haru.models.loaders import load_tokenizer
from haru.models.vibevoice_codec import open_stream
from haru.prompt import Prompt
from haru.sampling import DryConfig, DryState, StreamDetokenizer, sample_token
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.admission import ContextExhaustedError
from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.haru.config import HaruSampling
from sglang_omni.models.haru.prompt import build_prompt
from sglang_omni.models.haru.sglang_model import HaruSGLangModel
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionAdapter,
    ARSessionPreparation,
)
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.stage_cache import StageOutputCache
from sglang_omni.scheduling.types import SchedulerOutput, SchedulerRequest
from sglang_omni.serve.realtime.types import MS_PER_SECOND

PCM16_SCALE = 32768.0


class CodecStream(Protocol):
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        pass

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        pass

    def reset(self) -> None:
        pass


@dataclass(kw_only=True)
class HaruSessionState:
    sampling: HaruSampling
    prompt: Future[tuple[Prompt, torch.cuda.Event | None]]
    codec: CodecStream
    generator: torch.Generator
    detokenizer: StreamDetokenizer
    dry_state: DryState | None
    positions: int = 0
    frame_index: int = 0
    previous_token: torch.Tensor | None = None
    previous_latent: torch.Tensor | None = None
    tokens: list[int] = field(default_factory=list)
    embeddings: torch.Tensor | None = None
    snapshot_position: int = -1
    mamba_snapshot: tuple[list[torch.Tensor], torch.Tensor] | None = None
    reset_pending: bool = False
    prompt_pending: bool = False


@dataclass(kw_only=True)
class HaruRequestData(SGLangARRequestData):
    state: HaruSessionState
    user_latent: torch.Tensor | None
    retained_positions: int
    new_positions: int
    input_embeddings: torch.Tensor | None = None
    frame: TimedChunk | None = None
    prefill_only: bool = False


class HaruModelRunner(ModelRunner):
    model: HaruSGLangModel

    @property
    def page_size(self) -> int:
        return int(self.tp_worker.model_runner.page_size)

    @staticmethod
    def mamba_indices(haru_request: HaruRequestData) -> torch.Tensor | None:
        req = haru_request.req
        kv = getattr(req, "kv", None)
        indices = getattr(kv, "mamba_pool_idx", None) if kv is not None else None
        return indices.reshape(1) if indices is not None else None

    def restore_mamba_state(self, haru_request: HaruRequestData, position: int) -> None:
        state = haru_request.state
        indices = self.mamba_indices(haru_request)
        if (
            state.mamba_snapshot is None
            or state.snapshot_position != position
            or indices is None
        ):
            raise RuntimeError("Haru lost the recurrent snapshot for its KV prefix")
        else:
            pass
        self.tp_worker.model_runner.req_to_token_pool.mamba_pool.load_cpu_copy(
            state.mamba_snapshot, indices
        )

    def snapshot_mamba_state(self, haru_request: HaruRequestData) -> None:
        state = haru_request.state
        indices = self.mamba_indices(haru_request)
        if indices is None:
            state.mamba_snapshot = None
            state.snapshot_position = -1
        else:
            state.mamba_snapshot = (
                self.tp_worker.model_runner.req_to_token_pool.mamba_pool.get_cpu_copy(
                    indices
                )
            )
            state.snapshot_position = state.positions

    def requested_capture_hidden_mode_prefill(
        self, schedule_batch: ScheduleBatch, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        return CaptureHiddenMode.LAST

    def requested_capture_hidden_mode_decode(
        self, schedule_batch: ScheduleBatch, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        return CaptureHiddenMode.LAST

    def build_forward_batch(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[ForwardBatch | None, ScheduleBatch, bool] | None:
        schedule_batch = scheduler_output.batch_data
        if (
            schedule_batch is None
            or any(new_positions != 1 for new_positions in schedule_batch.extend_lens)
            or 0 in schedule_batch.prefix_lens
        ):
            return super().build_forward_batch(scheduler_output)
        else:
            # Note (Junnan Li): A live frame adds one position to a conversation's cache, which is a decode step, and SGLang replays decode steps from a CUDA graph. A prompt of one position stays an extend, since only an extend clears the recurrent state its conversation starts from.
            schedule_batch.forward_mode = ForwardMode.DECODE
            forward_batch, _, _ = super().build_forward_batch(scheduler_output)
            schedule_batch.forward_mode = ForwardMode.EXTEND
            return forward_batch, schedule_batch, True

    def before_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        haru_requests = [request.data for request in requests]
        assert all(
            isinstance(haru_request, HaruRequestData) for haru_request in haru_requests
        )
        frame_requests = [
            haru_request
            for haru_request in haru_requests
            if haru_request.user_latent is not None
        ]
        page_size = self.page_size
        if frame_requests:
            frame_embeddings = self.model.embed(
                torch.stack(
                    [
                        haru_request.state.previous_token
                        for haru_request in frame_requests
                    ]
                ),
                torch.stack(
                    [
                        haru_request.state.previous_latent
                        for haru_request in frame_requests
                    ]
                ),
                torch.cat(
                    [haru_request.user_latent for haru_request in frame_requests]
                ),
            )
            for haru_request, embeddings in zip(
                frame_requests, frame_embeddings, strict=True
            ):
                if page_size > 1:
                    state = haru_request.state
                    if state.embeddings is None:
                        raise RuntimeError(
                            "Haru input frames are out of sync with the LM cache"
                        )
                    else:
                        pass
                    position = haru_request.retained_positions
                    state.embeddings[position : position + 1] = embeddings
                else:
                    haru_request.input_embeddings = embeddings
        else:
            pass
        prefill_embeddings: list[torch.Tensor] = []
        for haru_request, prefix_len, extend_len in zip(
            haru_requests,
            schedule_batch.prefix_lens,
            schedule_batch.extend_lens,
            strict=True,
        ):
            # Note (wbn): Codec feedback and the recurrent cache must advance together.
            if page_size > 1:
                state = haru_request.state
                retained_positions = haru_request.retained_positions
                end = retained_positions + haru_request.new_positions
                if (
                    prefix_len > retained_positions
                    or prefix_len + extend_len != end
                    or state.embeddings is None
                ):
                    raise RuntimeError(
                        "Haru input frames are out of sync with the LM cache"
                    )
                else:
                    pass
                if prefix_len > 0 and prefix_len < retained_positions:
                    self.restore_mamba_state(haru_request, prefix_len)
                else:
                    pass
                prefill_embeddings.append(state.embeddings[prefix_len:end])
            else:
                if (
                    prefix_len != haru_request.retained_positions
                    or extend_len != haru_request.new_positions
                    or haru_request.input_embeddings is None
                    or extend_len != haru_request.input_embeddings.shape[0]
                ):
                    raise RuntimeError(
                        "Haru input frames are out of sync with the LM cache"
                    )
                else:
                    pass
                prefill_embeddings.append(haru_request.input_embeddings)
        input_embeddings = torch.cat(prefill_embeddings)
        if forward_batch.forward_mode.is_decode():
            self.model.frame_embeddings[: len(requests)] = input_embeddings
        else:
            attach_omni_prefill_inputs(
                forward_batch, OmniPrefillInputs(input_embeds=input_embeddings)
            )

    def post_prefill(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        logits_output = result.logits_output
        assert logits_output is not None
        logits_rows = logits_output.next_token_logits
        hidden_rows = logits_output.hidden_states
        assert logits_rows is not None and hidden_rows is not None
        model = self.model
        config = model.config
        frame_duration_ms = config.frame_samples * MS_PER_SECOND / config.sample_rate
        stream_ids = [config.pad_token_id, config.eop_token_id]
        banned_token_ids = sorted(set(stream_ids) | ({config.eos_token_id} - {None}))
        states = [request.data.state for request in requests]
        page_size = self.page_size
        logits_rows = logits_rows.float()
        stream_logits_rows = hidden_rows.float() @ model.stream_weight.T
        tokens: list[torch.Tensor | None] = [None] * len(states)
        active_indices: list[int] = []
        for index, (request, state) in enumerate(zip(requests, states, strict=True)):
            if request.data.prefill_only:
                # Note: A page-boundary prompt chunk only advances the cache; its
                # sampled token is a placeholder for the next prompt token so the
                # subsequent chunk can append the remaining tokens contiguously.
                tokens[index] = torch.tensor(
                    [state.tokens[state.positions]],
                    dtype=torch.long,
                    device=hidden_rows.device,
                )
            else:
                active_indices.append(index)
        noise = []
        for index in active_indices:
            state = states[index]
            logits = logits_rows[index]
            stream_logits = stream_logits_rows[index]
            sampling = state.sampling
            if state.dry_state is not None:
                state.dry_state.apply(logits)
            else:
                pass
            logits[stream_ids] = stream_logits
            logits[config.eop_token_id] += sampling.eop_bias
            if state.previous_token is None and sampling.speak_first:
                logits[banned_token_ids] = -torch.inf
            else:
                pass
            tokens[index] = sample_token(
                logits.unsqueeze(0),
                sampling.temperature,
                sampling.top_k,
                sampling.top_p,
                state.generator,
            )
            noise.append(
                torch.randn(
                    (1, config.latent_dim),
                    device=hidden_rows.device,
                    dtype=model.dtype,
                    generator=state.generator,
                )
            )
        pcm_by_index: dict[int, bytes] = {}
        latents_by_index: dict[int, torch.Tensor] = {}
        if active_indices:
            active_hidden = hidden_rows[active_indices]
            latents = model.unscale_latents(
                model.head.sample(
                    active_hidden,
                    torch.cat(noise),
                    torch.tensor(
                        [
                            states[index].sampling.guidance_scale
                            for index in active_indices
                        ],
                        device=hidden_rows.device,
                    ),
                )
            )
            active_audio = torch.cat(
                [
                    states[index].codec.decode(latent[None, None])
                    for index, latent in zip(active_indices, latents, strict=True)
                ]
            )
            active_pcm = (
                (active_audio.float().clamp(-1.0, 1.0) * (PCM16_SCALE - 1))
                .round()
                .to(torch.int16)
                .cpu()
                .numpy()
                .astype("<i2", copy=False)
            )
            for index, latent, pcm in zip(
                active_indices, latents, active_pcm, strict=True
            ):
                latents_by_index[index] = latent[None]
                pcm_by_index[index] = pcm.tobytes()
        else:
            pass
        for index, (request, state) in enumerate(zip(requests, states, strict=True)):
            token = tokens[index]
            assert token is not None
            if request.data.prefill_only:
                request.data.frame = None
            else:
                latent = latents_by_index[index]
                state.previous_token = token
                state.previous_latent = latent
                token_id = int(token)
                if page_size > 1:
                    state.tokens.append(token_id)
                else:
                    pass
                if state.dry_state is not None:
                    state.dry_state.update(token_id)
                else:
                    pass
                request.data.frame = TimedChunk(
                    modality="audio",
                    t_start_ms=state.frame_index * frame_duration_ms,
                    duration_ms=frame_duration_ms,
                    seq=state.frame_index,
                    payload={
                        "text": state.detokenizer.push(token_id),
                        "pcm": pcm_by_index[index],
                    },
                )
                state.frame_index += 1
        result.next_token_ids = torch.cat(
            [token for token in tokens if token is not None]
        )
        if page_size > 1:
            for request in requests:
                haru_request = request.data
                if haru_request.state.positions % page_size == 0:
                    self.snapshot_mamba_state(haru_request)
                else:
                    pass
        else:
            pass


class HaruSessionAdapter(ARSessionAdapter):
    def __init__(
        self,
        runner: HaruModelRunner,
        *,
        model_path: str,
        context_length: int,
        codec_backend: Literal["torch", "triton", "auto"],
        max_sessions: int,
        reference_cache_bytes: int,
    ) -> None:
        self.runner = runner
        self.model = runner.model
        self.tokenizer = load_tokenizer(model_path)
        self.context_length = context_length
        self.states: dict[SessionIdentity, HaruSessionState] = {}
        self.reference_cache: StageOutputCache[tuple[torch.Tensor, int | None]] = (
            StageOutputCache(max_bytes=reference_cache_bytes)
        )
        # Note (Junnan Li): A Triton codec stream captures its CUDA graphs on its first frame, and a capture on the scheduler thread holds back the frames of every open conversation.
        self.codec_streams: list[CodecStream] = [
            open_stream(self.model.codec, backend=codec_backend)
            for _ in range(max_sessions)
        ]
        silence = torch.zeros((1, self.model.config.frame_samples))
        # Note (Dayuxiaoshui): The scheduler event loop steps and resets codec streams under DynamicGradMode (torch.no_grad), so codec state tensors must not be allocated as inference tensors under torch.inference_mode.
        with torch.no_grad():
            for codec_stream in self.codec_streams:
                codec_stream.decode(codec_stream.encode(silence))
                codec_stream.reset()
        # Note (Junnan Li): A conversation's prompt is built on this thread from the moment it opens, so the scheduler thread keeps stepping the open conversations meanwhile.
        self.prompt_builder = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="haru-prompt"
        )

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        config = self.model.config
        sampling = HaruSampling.model_validate(
            {
                name: request.params[name]
                for name in HaruSampling.model_fields
                if name in request.params
            }
        )
        instructions = request.params.get("instructions", "")
        reference_wav = request.params.get("reference_audio")
        if not isinstance(instructions, str):
            raise ValueError("Haru instructions must be a string")
        elif reference_wav is not None and not isinstance(reference_wav, bytes):
            raise ValueError("Haru reference audio must be WAV bytes")
        else:
            pass
        generator = torch.Generator(device=self.model.device)
        if sampling.seed is None:
            generator.seed()
        else:
            generator.manual_seed(sampling.seed)
        silent_ids = {config.pad_token_id, config.eop_token_id}
        banned_token_ids = silent_ids | ({config.eos_token_id} - {None})
        device_module = torch.get_device_module(self.model.device)

        @torch.no_grad()
        def prepare_prompt() -> tuple[Prompt, torch.cuda.Event | None]:
            prompt = build_prompt(
                config,
                self.model.codec,
                self.tokenizer,
                instructions,
                reference_wav,
                sampling.speak_first,
                generator,
                self.reference_cache,
            )
            # Note (Junnan Li): This thread only enqueues the work that fills the prompt, and the scheduler's stream waits for this event before it reads the prompt.
            return (
                prompt,
                device_module.current_stream(self.model.device).record_event(),
            )

        self.states[session_identity] = HaruSessionState(
            sampling=sampling,
            prompt=self.prompt_builder.submit(prepare_prompt),
            # Note (Junnan Li): The realtime route admits max_sessions connections and holds a connection's place until this stage has closed its session, so a stream is free for every session that opens.
            codec=self.codec_streams.pop(),
            generator=generator,
            detokenizer=StreamDetokenizer(self.tokenizer, silent_ids),
            dry_state=DryState(DryConfig(), banned_token_ids) if sampling.dry else None,
        )

    def close(self, session_identity: SessionIdentity) -> None:
        state = self.states.pop(session_identity, None)
        if state is not None:
            state.embeddings = None
            state.mamba_snapshot = None
            state.codec.reset()
            self.codec_streams.append(state.codec)
        else:
            pass

    def prepare_unit(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> ARSessionPreparation:
        state = self.states[session_identity]
        page_size = self.runner.page_size
        retained_positions = state.positions
        aligned_positions = (retained_positions // page_size) * page_size
        reset_history = (
            page_size > 1
            and aligned_positions > 0
            and state.snapshot_position != aligned_positions
        )
        state.reset_pending = reset_history
        return ARSessionPreparation(reset_history=reset_history)

    def finish_input(
        self, session_identity: SessionIdentity, payload: StagePayload
    ) -> StagePayload:
        return payload

    @torch.no_grad()
    def build(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> HaruRequestData:
        model = self.model
        config = model.config
        state = self.states[session_identity]
        page_size = self.runner.page_size
        is_open = state.positions == 0
        prefill_only = False
        if is_open:
            if chunk.payload:
                raise ValueError("Haru needs to prefill before the first caller frame")
            else:
                pass
            prompt, prompt_ready = state.prompt.result()
            torch.get_device_module(model.device).current_stream(
                model.device
            ).wait_event(prompt_ready)
            full_input_ids = prompt.tokens.tolist()
            input_embeddings = model.embed(
                prompt.tokens.unsqueeze(0),
                prompt.model_latents.unsqueeze(0),
                prompt.user_latents.unsqueeze(0),
                prompt.model_mask.unsqueeze(0),
                prompt.user_mask.unsqueeze(0),
            )[0]
            user_latent = None
            prompt_length = input_embeddings.shape[0]
            split = (prompt_length // page_size) * page_size
            if page_size > 1 and 0 < split < prompt_length:
                # Note: Prefill the last full page first so its recurrent
                # snapshot lets every following frame reuse a page-aligned KV
                # prefix instead of replaying the whole prompt in a large graph.
                input_ids = full_input_ids[:split]
                new_positions = split
                prefill_only = True
                state.prompt_pending = True
            else:
                input_ids = full_input_ids
                new_positions = prompt_length
                state.prompt_pending = False
            state.reset_pending = False
        elif state.prompt_pending:
            retained_positions = state.positions
            new_positions = len(state.tokens) - retained_positions
            input_ids = state.tokens[retained_positions + 1 :]
            input_embeddings = None
            user_latent = None
            state.prompt_pending = False
            state.reset_pending = False
        else:
            assert (
                state.previous_token is not None and state.previous_latent is not None
            )
            pcm = chunk.payload
            frame_bytes = config.frame_samples * 2
            if not isinstance(pcm, bytes) or len(pcm) != frame_bytes:
                raise ValueError(
                    f"Haru needs an input frame of {frame_bytes} PCM16 bytes"
                )
            else:
                pass
            waveform = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()
            waveform = waveform.unsqueeze(0) / PCM16_SCALE
            user_latent = model.codec.sample(
                state.codec.encode(waveform), state.generator
            ).float()
            input_embeddings = None
            new_positions = 1
            reset_history = state.reset_pending
            state.reset_pending = False
            if reset_history:
                positions = state.positions + new_positions
                if state.embeddings is None or len(state.tokens) < positions:
                    raise RuntimeError("Haru lost its conversation history")
                else:
                    pass
                input_ids = list(state.tokens[:positions])
                state.mamba_snapshot = None
                state.snapshot_position = -1
            else:
                input_ids = []
        retained_positions = state.positions
        positions = retained_positions + new_positions
        if positions + 1 > self.context_length - 1:
            raise ContextExhaustedError(
                f"{ContextExhaustedError.CODE}: Haru reached its context length; start a new session"
            )
        else:
            pass
        if is_open:
            assert input_embeddings is not None
            if page_size > 1:
                state.embeddings = torch.empty(
                    (self.context_length + 1, input_embeddings.shape[1]),
                    dtype=input_embeddings.dtype,
                    device=input_embeddings.device,
                )
                state.embeddings[: input_embeddings.shape[0]] = input_embeddings
                state.tokens = list(full_input_ids)
            else:
                state.embeddings = None
                state.tokens = []
            state.mamba_snapshot = None
            state.snapshot_position = -1
        else:
            pass
        state.positions = positions
        sampling_params = SamplingParams(
            max_new_tokens=1, temperature=0.0, ignore_eos=True
        )
        sampling_params.normalize(tokenizer=None)
        native_request = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=input_ids,
            sampling_params=sampling_params,
            vocab_size=int(config.lm["vocab_size"]),
        )
        return HaruRequestData(
            req=native_request,
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            stage_payload=payload,
            max_new_tokens=1,
            temperature=0.0,
            state=state,
            user_latent=user_latent,
            retained_positions=retained_positions,
            new_positions=new_positions,
            input_embeddings=input_embeddings if page_size == 1 else None,
            prefill_only=prefill_only,
        )

    def result(
        self, session_identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> StagePayload:
        return request_data.stage_payload

    def flush(
        self, session_identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> Iterable[TimedChunk]:
        assert isinstance(request_data, HaruRequestData)
        if request_data.frame is None:
            return ()
        else:
            return (request_data.frame,)
