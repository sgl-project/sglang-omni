# SPDX-License-Identifier: Apache-2.0
"""Advance Haru one conversation frame over scheduler-owned hybrid state."""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal, Protocol

import torch
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from tokenizers import Tokenizer

from sglang_omni.admission import ContextExhaustedError
from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.haru.codec_stream import open_stream, resolve_codec_backend
from sglang_omni.models.haru.config import HaruSampling
from sglang_omni.models.haru.dynamic_codec import DynamicCodec
from sglang_omni.models.haru.prompt import Prompt, build_prompt
from sglang_omni.models.haru.sampling import (
    DryState,
    StreamDetokenizer,
    apply_dry_batch,
    sample_token,
)
from sglang_omni.models.haru.sglang_model import HaruSGLangModel
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import ReplayableGraph, batch_capture
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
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
    codec: CodecStream | None
    codec_slot: int
    generator: torch.Generator
    detokenizer: StreamDetokenizer
    dry_state: DryState | None
    positions: int = 0
    frame_index: int = 0
    previous_token: torch.Tensor | None = None
    previous_latent: torch.Tensor | None = None


@dataclass(kw_only=True)
class HaruRequestData(SGLangARRequestData):
    state: HaruSessionState
    input_embeddings: torch.Tensor | None
    user_latent: torch.Tensor | None
    retained_positions: int
    input_waveform: torch.Tensor | None = None
    frame: TimedChunk | None = None


def sample_text(logits: torch.Tensor, states: list[HaruSessionState]) -> torch.Tensor:
    first = states[0].sampling
    k = first.top_k
    if len(states) > 1 and all(state.sampling.temperature == 0 for state in states):
        return logits.argmax(dim=-1)
    elif (
        len(states) > 1
        and 0 < k < logits.shape[-1]
        and first.temperature > 0
        and all(
            state.sampling.temperature == first.temperature
            and state.sampling.top_k == k
            and state.sampling.top_p == 1.0
            for state in states
        )
    ):
        values, indices = torch.topk(logits / first.temperature, k, dim=-1)
        probabilities = torch.softmax(values, dim=-1)
        # Note (BBuf): Keep the same multinomial draw on each conversation's generator before drawing its audio noise.
        choices = torch.stack(
            [
                torch.multinomial(row, 1, generator=state.generator)
                for row, state in zip(probabilities, states, strict=True)
            ]
        )
        return indices.gather(-1, choices)[:, 0]
    else:
        return torch.cat(
            [
                sample_token(
                    row[None],
                    state.sampling.temperature,
                    state.sampling.top_k,
                    state.sampling.top_p,
                    state.generator,
                )
                for row, state in zip(logits, states, strict=True)
            ]
        )


@dataclass
class AudioHeadGraph:
    graph: ReplayableGraph
    hidden: torch.Tensor
    noise: torch.Tensor
    guidance: torch.Tensor
    latents: torch.Tensor

    def replay(
        self, hidden: torch.Tensor, noise: torch.Tensor, guidance: torch.Tensor
    ) -> torch.Tensor:
        self.hidden.copy_(hidden)
        self.noise.copy_(noise)
        self.guidance.copy_(guidance)
        self.graph.replay()
        # Note (BBuf): Each conversation keeps its latent until its own next frame.
        return self.latents.clone()


class HaruModelRunner(ModelRunner):
    model: HaruSGLangModel
    audio_head_graphs: dict[int, AudioHeadGraph] | None = None
    dynamic_codec: DynamicCodec | None = None

    @torch.no_grad()
    def capture_audio_head(self, max_sessions: int) -> None:
        model = self.model
        device = model.device
        backend = current_platform.get_device_graph_backend(device)
        if device.type != "cuda" or backend is None:
            return
        else:
            pass
        graphs = {}
        # Note (BBuf): The synchronous scheduler replays one batch at a time. Use exact sizes so a different GEMM shape cannot change the feedback latents.
        hidden = torch.zeros(
            (max_sessions, model.config.lm.hidden_size),
            device=device,
            dtype=model.dtype,
        )
        noise = torch.zeros(
            (max_sessions, model.config.latent_dim), device=device, dtype=model.dtype
        )
        guidance = torch.ones(max_sessions, device=device, dtype=torch.float32)
        with batch_capture(backend, device=device) as capture:
            for size in range(max_sessions, 0, -1):
                inputs = hidden[:size], noise[:size], guidance[:size]
                model.head.sample(*inputs)
                with capture.capture() as graph:
                    latents = model.unscale_latents(model.head.sample(*inputs))
                graphs[size] = AudioHeadGraph(graph, *inputs, latents)
        self.audio_head_graphs = graphs

    def sample_audio(
        self, hidden: torch.Tensor, noise: torch.Tensor, guidance: torch.Tensor
    ) -> torch.Tensor:
        if self.audio_head_graphs and hidden.shape[0] in self.audio_head_graphs:
            return self.audio_head_graphs[hidden.shape[0]].replay(
                hidden, noise, guidance
            )
        else:
            return self.model.unscale_latents(
                self.model.head.sample(hidden, noise, guidance)
            )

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
        for haru_request, retained_positions, new_positions in zip(
            haru_requests,
            schedule_batch.prefix_lens,
            schedule_batch.extend_lens,
            strict=True,
        ):
            if haru_request.input_embeddings is not None:
                expected_positions = haru_request.input_embeddings.shape[0]
            elif (
                haru_request.input_waveform is not None
                or haru_request.user_latent is not None
            ):
                expected_positions = 1
            else:
                raise RuntimeError("Haru request has no model input")
            if (
                retained_positions != haru_request.retained_positions
                or new_positions != expected_positions
                or (
                    haru_request.input_waveform is not None
                    and haru_request.state.positions != retained_positions
                )
            ):
                raise RuntimeError(
                    "Haru input frames are out of sync with the LM cache"
                )
            else:
                pass
        pending_requests = [
            haru_request
            for haru_request in haru_requests
            if haru_request.input_waveform is not None
        ]
        if pending_requests:
            assert self.dynamic_codec is not None
            means = self.dynamic_codec.encoder.step(
                [haru_request.state.codec_slot for haru_request in pending_requests],
                torch.cat(
                    [haru_request.input_waveform for haru_request in pending_requests]
                ),
            )
            for haru_request, mean in zip(pending_requests, means, strict=True):
                haru_request.user_latent = self.model.codec.sample(
                    mean.unsqueeze(0), haru_request.state.generator
                ).float()
                haru_request.input_waveform = None
                haru_request.state.positions = haru_request.retained_positions + 1
        else:
            pass
        frame_requests = [
            haru_request
            for haru_request in haru_requests
            if haru_request.user_latent is not None
        ]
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
                haru_request.input_embeddings = embeddings
        else:
            pass
        input_embeddings = torch.cat(
            [haru_request.input_embeddings for haru_request in haru_requests]
        )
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
        banned_token_ids = sorted(set(stream_ids) | ({config.lm.eos_token_id} - {None}))
        states = [request.data.state for request in requests]
        logits_rows = logits_rows.float()
        stream_logits = hidden_rows.float() @ model.stream_weight.T
        logits_rows[:, config.pad_token_id] = stream_logits[:, 0]
        logits_rows[:, config.eop_token_id] = stream_logits[:, 1]
        apply_dry_batch(logits_rows, [state.dry_state for state in states])
        for state, logits in zip(states, logits_rows, strict=True):
            sampling = state.sampling
            if sampling.eop_bias:
                logits[config.eop_token_id] += sampling.eop_bias
            else:
                pass
            if state.previous_token is None and sampling.speak_first:
                logits[banned_token_ids] = -torch.inf
            else:
                pass
        tokens = sample_text(logits_rows, states)
        noise = [
            torch.randn(
                (1, config.latent_dim),
                device=hidden_rows.device,
                dtype=model.dtype,
                generator=state.generator,
            )
            for state in states
        ]
        latents = self.sample_audio(
            hidden_rows,
            torch.cat(noise),
            torch.tensor(
                [state.sampling.guidance_scale for state in states],
                device=hidden_rows.device,
            ),
        )
        if self.dynamic_codec is None:
            audio_chunks = []
            for state, latent in zip(states, latents, strict=True):
                assert state.codec is not None
                audio_chunks.append(state.codec.decode(latent[None, None]))
            audio = torch.cat(audio_chunks)
        else:
            audio = self.dynamic_codec.decoder.step(
                [state.codec_slot for state in states], latents.unsqueeze(1)
            )
        pcm_rows = (
            (audio.float().clamp(-1.0, 1.0) * (PCM16_SCALE - 1))
            .round()
            .to(torch.int16)
            .cpu()
            .numpy()
            .astype("<i2", copy=False)
        )
        for request, state, token, token_id, latent, pcm in zip(
            requests,
            states,
            tokens.split(1),
            tokens.tolist(),
            latents,
            pcm_rows,
            strict=True,
        ):
            state.previous_token = token
            state.previous_latent = latent[None]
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
                    "pcm": pcm.tobytes(),
                },
            )
            state.frame_index += 1
        result.next_token_ids = tokens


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
        self.tokenizer = Tokenizer.from_file(f"{model_path}/tokenizer.json")
        self.context_length = context_length
        self.states: dict[SessionIdentity, HaruSessionState] = {}
        self.reference_cache: StageOutputCache[tuple[torch.Tensor, int | None]] = (
            StageOutputCache(max_bytes=reference_cache_bytes)
        )
        self.codec_slots = list(range(max_sessions))
        self.codec_streams: list[CodecStream] = []
        self.runner.dynamic_codec = None
        # Note (Dayuxiaoshui): The scheduler event loop steps and resets codec streams under DynamicGradMode (torch.no_grad), so codec state tensors must not be allocated as inference tensors under torch.inference_mode.
        with torch.no_grad():
            if resolve_codec_backend(self.model.codec, codec_backend) == "triton":
                self.runner.dynamic_codec = DynamicCodec(self.model.codec, max_sessions)
            else:
                self.codec_streams = [
                    open_stream(self.model.codec, backend="torch")
                    for _ in range(max_sessions)
                ]
                silence = torch.zeros((1, self.model.config.frame_samples))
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
        banned_token_ids = silent_ids | ({config.lm.eos_token_id} - {None})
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

        prompt = self.prompt_builder.submit(prepare_prompt)
        codec_slot = self.codec_slots.pop()
        self.states[session_identity] = HaruSessionState(
            sampling=sampling,
            prompt=prompt,
            codec=self.codec_streams[codec_slot] if self.codec_streams else None,
            codec_slot=codec_slot,
            generator=generator,
            detokenizer=StreamDetokenizer(self.tokenizer, silent_ids),
            dry_state=DryState(banned_token_ids) if sampling.dry else None,
        )

    def close(self, session_identity: SessionIdentity) -> None:
        state = self.states.pop(session_identity, None)
        if state is not None:
            if state.codec is None:
                assert self.runner.dynamic_codec is not None
                self.runner.dynamic_codec.reset(state.codec_slot)
            else:
                state.codec.reset()
            self.codec_slots.append(state.codec_slot)
        else:
            pass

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
        input_waveform = None
        if state.positions == 0:
            if chunk.payload:
                raise ValueError("Haru needs to prefill before the first caller frame")
            else:
                pass
            prompt, prompt_ready = state.prompt.result()
            torch.get_device_module(model.device).current_stream(
                model.device
            ).wait_event(prompt_ready)
            input_ids = prompt.tokens.tolist()
            input_embeddings = model.embed(
                prompt.tokens.unsqueeze(0),
                prompt.model_latents.unsqueeze(0),
                prompt.user_latents.unsqueeze(0),
                prompt.model_mask.unsqueeze(0),
                prompt.user_mask.unsqueeze(0),
            )[0]
            user_latent = None
            new_positions = input_embeddings.shape[0]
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
            if state.codec is None:
                input_waveform = waveform
                user_latent = None
            else:
                user_latent = model.codec.sample(
                    state.codec.encode(waveform), state.generator
                ).float()
            input_ids = []
            input_embeddings = None
            new_positions = 1
        retained_positions = state.positions
        positions = retained_positions + new_positions
        if positions + 1 > self.context_length - 1:
            raise ContextExhaustedError(
                f"{ContextExhaustedError.CODE}: Haru reached its context length; start a new session"
            )
        else:
            pass
        if input_waveform is None:
            state.positions = positions
        else:
            pass
        sampling_params = SamplingParams(
            max_new_tokens=1, temperature=0.0, ignore_eos=True
        )
        sampling_params.normalize(tokenizer=None)
        native_request = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=array("q", input_ids),
            sampling_params=sampling_params,
            vocab_size=config.lm.vocab_size,
        )
        return HaruRequestData(
            req=native_request,
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            stage_payload=payload,
            max_new_tokens=1,
            temperature=0.0,
            state=state,
            input_embeddings=input_embeddings,
            user_latent=user_latent,
            retained_positions=retained_positions,
            input_waveform=input_waveform,
        )

    def result(
        self, session_identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> StagePayload:
        return request_data.stage_payload

    def flush(
        self, session_identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> Iterable[TimedChunk]:
        assert isinstance(request_data, HaruRequestData)
        assert request_data.frame is not None
        return (request_data.frame,)
