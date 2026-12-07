# SPDX-License-Identifier: Apache-2.0
"""Advance Haru one conversation frame over scheduler-owned hybrid state."""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal, Protocol

import torch
from haru.audio import decode_audio, prepare_reference
from haru.config import HaruConfig
from haru.models.loaders import load_tokenizer
from haru.models.vibevoice_codec import open_stream
from haru.prompt import Prompt, build_prompt
from haru.sampling import DryConfig, DryState, StreamDetokenizer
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
from sglang_omni.models.haru.sglang_model import HaruSGLangModel
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.types import SchedulerOutput, SchedulerRequest
from sglang_omni.serve.realtime.types import MS_PER_SECOND

PCM16_SCALE = 32768.0


def pcm16_waveform(chunk: TimedChunk, config: HaruConfig) -> torch.Tensor:
    pcm = chunk.payload
    frame_bytes = config.frame_samples * 2
    if not isinstance(pcm, bytes) or len(pcm) != frame_bytes:
        raise ValueError(f"Haru needs an input frame of {frame_bytes} PCM16 bytes")
    else:
        waveform = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()
        return waveform.unsqueeze(0) / PCM16_SCALE


def sample_top_k(
    logits: torch.Tensor,
    samplings: list[HaruSampling],
    top_k: int,
    uniforms: torch.Tensor,
) -> torch.Tensor:
    def sampling_column(name: str) -> torch.Tensor:
        return torch.tensor(
            [[getattr(sampling, name)] for sampling in samplings],
            device=logits.device,
            dtype=logits.dtype,
        )

    top_ps = sampling_column("top_p")
    values, candidates = torch.topk(
        logits / sampling_column("temperature"), top_k, dim=-1
    )
    probabilities = torch.softmax(values, dim=-1)
    probabilities = torch.where(
        (top_ps < 1) & (probabilities.cumsum(dim=-1) - probabilities >= top_ps),
        0,
        probabilities,
    )
    # Note (Junnan Li): torch.multinomial validates its input with a synchronization per call. Each conversation's generator gives one uniform number instead, and the step picks every token by inverse CDF in one pass, with no synchronization.
    cumulative = probabilities.cumsum(dim=-1)
    choices = (
        (cumulative < uniforms * cumulative[:, -1:])
        .sum(dim=-1, keepdim=True)
        .clamp(max=top_k - 1)
    )
    return candidates.gather(-1, choices)[:, 0]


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
    # Note (Junnan Li): None when the codec encoder and vocoder stages hold the conversation's codec streams.
    codec: CodecStream | None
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
    user_latent_mean: torch.Tensor | None
    retained_positions: int
    frame: TimedChunk | None = None


class HaruModelRunner(ModelRunner):
    model: HaruSGLangModel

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
            if haru_request.user_latent_mean is not None
        ]
        if frame_requests:
            # Note (Junnan Li): The codec's sample(), over the step: the latent means go to the GPU in one copy, and each conversation's generator still gives its own noise scale and noise.
            codec = self.model.codec
            latent_means = torch.cat(
                [haru_request.user_latent_mean for haru_request in frame_requests]
            ).to(self.model.device, codec.dtype)
            noise_scales = []
            noise = []
            for haru_request in frame_requests:
                for draws, width in (
                    (noise_scales, 1),
                    (noise, latent_means.shape[-1]),
                ):
                    draws.append(
                        torch.randn(
                            (1, 1, width),
                            device=latent_means.device,
                            dtype=latent_means.dtype,
                            generator=haru_request.state.generator,
                        )
                    )
            user_latents = (
                latent_means
                + torch.cat(noise_scales)
                * (codec.config.latent_std / 0.8)
                * torch.cat(noise)
            ).float()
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
                user_latents,
            )
            for haru_request, embeddings in zip(
                frame_requests, frame_embeddings, strict=True
            ):
                haru_request.input_embeddings = embeddings
        else:
            pass
        for haru_request, retained_positions, new_positions in zip(
            haru_requests,
            schedule_batch.prefix_lens,
            schedule_batch.extend_lens,
            strict=True,
        ):
            # Note (wbn): Codec feedback and the recurrent cache must advance together.
            if (
                retained_positions != haru_request.retained_positions
                or new_positions != haru_request.input_embeddings.shape[0]
            ):
                raise RuntimeError(
                    "Haru input frames are out of sync with the LM cache"
                )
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
        banned_token_ids = sorted(set(stream_ids) | ({config.eos_token_id} - {None}))
        states = [request.data.state for request in requests]
        # Note (Junnan Li): Conversations that share a top_k take their text tokens from one top-k, and greedy conversations from one argmax; the draws stay per conversation, each from its own generator in the order token, then noise.
        device = hidden_rows.device
        logits_rows = logits_rows.float()
        penalty_rows = [
            (row, token_id, penalty)
            for row, state in enumerate(states)
            if state.dry_state is not None
            for token_id, penalty in state.dry_state.penalties.items()
        ]
        if penalty_rows:
            rows, token_ids, penalties = zip(*penalty_rows, strict=True)
            logits_rows[list(rows), list(token_ids)] -= torch.tensor(
                penalties, device=device, dtype=logits_rows.dtype
            )
        else:
            pass
        logits_rows[:, stream_ids] = model.stream_logits(hidden_rows)
        logits_rows[:, config.eop_token_id] += torch.tensor(
            [state.sampling.eop_bias for state in states],
            device=device,
            dtype=logits_rows.dtype,
        )
        for state, logits in zip(states, logits_rows, strict=True):
            if state.previous_token is None and state.sampling.speak_first:
                logits[banned_token_ids] = -torch.inf
            else:
                pass

        uniforms = {}
        noise = []
        top_k_rows: dict[int | None, list[int]] = {}
        for row, state in enumerate(states):
            if state.sampling.temperature > 0:
                uniforms[row] = torch.rand(
                    (1, 1), device=device, generator=state.generator
                )
                top_k = min(state.sampling.top_k, logits_rows.shape[-1])
            else:
                top_k = None
            top_k_rows.setdefault(top_k, []).append(row)
            noise.append(
                torch.randn(
                    (1, config.latent_dim),
                    device=device,
                    dtype=model.dtype,
                    generator=state.generator,
                )
            )
        next_token_ids = torch.empty(len(states), dtype=torch.long, device=device)
        for top_k, rows in top_k_rows.items():
            index = slice(None) if len(rows) == len(states) else rows
            if top_k is None:
                next_token_ids[index] = logits_rows[index].argmax(dim=-1)
            else:
                next_token_ids[index] = sample_top_k(
                    logits_rows[index],
                    [states[row].sampling for row in rows],
                    top_k,
                    torch.cat([uniforms[row] for row in rows]),
                )
        tokens = next_token_ids.split(1)
        latents = model.unscale_latents(
            model.head.sample(
                hidden_rows,
                torch.cat(noise),
                torch.tensor(
                    [state.sampling.guidance_scale for state in states],
                    device=hidden_rows.device,
                ),
            )
        )
        if states[0].codec is None:
            # Note (Junnan Li): The vocoder stage decodes the frames, on a GPU the backbone does not wait for.
            pcm_rows = [None] * len(states)
            latent_rows = latents.float().cpu().numpy()
        else:
            audio = torch.cat(
                [
                    state.codec.decode(latent[None, None])
                    for state, latent in zip(states, latents, strict=True)
                ]
            )
            pcm_rows = (
                (audio.float().clamp(-1.0, 1.0) * (PCM16_SCALE - 1))
                .round()
                .to(torch.int16)
                .cpu()
                .numpy()
                .astype("<i2", copy=False)
            )
            latent_rows = [None] * len(states)
        for request, state, token, token_id, latent, pcm, latent_row in zip(
            requests,
            states,
            tokens,
            next_token_ids.tolist(),
            latents,
            pcm_rows,
            latent_rows,
            strict=True,
        ):
            state.previous_token = token
            state.previous_latent = latent[None]
            if state.dry_state is not None:
                state.dry_state.update(token_id)
            else:
                pass
            text = state.detokenizer.push(token_id)
            if pcm is None:
                request.data.stage_payload.data = {
                    "text": text,
                    "latent": latent_row.tobytes(),
                }
            else:
                request.data.frame = TimedChunk(
                    modality="audio",
                    t_start_ms=state.frame_index * frame_duration_ms,
                    duration_ms=frame_duration_ms,
                    seq=state.frame_index,
                    payload={"text": text, "pcm": pcm.tobytes()},
                )
            state.frame_index += 1
        result.next_token_ids = next_token_ids


class HaruSessionAdapter(ARSessionAdapter):
    def __init__(
        self,
        runner: HaruModelRunner,
        *,
        model_path: str,
        context_length: int,
        codec_backend: Literal["torch", "triton", "auto"],
        max_sessions: int,
        streams_codec: bool = True,
    ) -> None:
        self.model = runner.model
        self.tokenizer = load_tokenizer(model_path)
        self.context_length = context_length
        self.states: dict[SessionIdentity, HaruSessionState] = {}
        self.streams_codec = streams_codec
        # Note (Junnan Li): A Triton codec stream captures its CUDA graphs on its first frame, and a capture on the scheduler thread holds back the frames of every open conversation.
        self.codec_streams: list[CodecStream] = [
            open_stream(self.model.codec, backend=codec_backend)
            for _ in range(max_sessions if streams_codec else 0)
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
            reference = (
                torch.from_numpy(
                    prepare_reference(
                        decode_audio(reference_wav, config.sample_rate),
                        sample_rate=config.sample_rate,
                    )
                )
                if reference_wav is not None
                else None
            )
            prompt = build_prompt(
                config,
                self.model.codec,
                self.tokenizer,
                instructions,
                reference,
                sampling.speak_first,
                generator,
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
            codec=self.codec_streams.pop() if self.streams_codec else None,
            generator=generator,
            detokenizer=StreamDetokenizer(self.tokenizer, silent_ids),
            dry_state=DryState(DryConfig(), banned_token_ids) if sampling.dry else None,
        )

    def close(self, session_identity: SessionIdentity) -> None:
        state = self.states.pop(session_identity, None)
        if state is not None and state.codec is not None:
            state.codec.reset()
            self.codec_streams.append(state.codec)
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
            user_latent_mean = None
            new_positions = input_embeddings.shape[0]
        else:
            assert (
                state.previous_token is not None and state.previous_latent is not None
            )
            if state.codec is None:
                # Note (Junnan Li): The codec encoder stage encoded the frame; the noise around its mean is still drawn here, from the conversation's generator on every rank.
                user_latent_mean = torch.frombuffer(
                    bytearray(payload.data["user_latent_mean"]), dtype=torch.float32
                ).view(1, 1, -1)
            else:
                user_latent_mean = state.codec.encode(pcm16_waveform(chunk, config))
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
            input_embeddings=input_embeddings,
            user_latent_mean=user_latent_mean,
            retained_positions=retained_positions,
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
