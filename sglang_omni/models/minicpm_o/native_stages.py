# SPDX-License-Identifier: Apache-2.0
"""Model computations executed by the shared session stage scheduler."""

import logging
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from pydantic import JsonValue
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
from transformers import AutoProcessor, AutoTokenizer, PreTrainedTokenizerBase

from sglang_omni.audio.vad import load_silero_stream
from sglang_omni.models.minicpm_o.bootstrap import check_engine_dtype
from sglang_omni.models.minicpm_o.components.audio_encoder import (
    AudioBatchKey,
    MiniCPMOAudioEncoder,
    StreamingAudioChunk,
)
from sglang_omni.models.minicpm_o.components.code2wav import (
    OUTPUT_SAMPLE_RATE,
    MiniCPMOCode2Wav,
    default_reference_audio,
)
from sglang_omni.models.minicpm_o.components.image_encoder import MiniCPMOImageEncoder
from sglang_omni.models.minicpm_o.components.streaming_perception import (
    SAMPLE_RATE,
    UNIT_SAMPLES,
    LogMelFilterBank,
    MiniCPMOPerceptionState,
    PerceptionStepPlan,
    PreparedImageFeatures,
    StreamingAudioProcessor,
    audio_feature_batch,
    decode_frame,
)
from sglang_omni.models.minicpm_o.components.tts_runtime import (
    CHUNK_GRAPH_MAX_STREAMS,
    MiniCPMOVocoderRuntime,
    SynthesisRequest,
)
from sglang_omni.models.minicpm_o.config import CODE2WAV_DECODE_STREAM_PRIORITY
from sglang_omni.models.minicpm_o.engine_builder import MiniCPMOThinkerEngineBuilder
from sglang_omni.models.minicpm_o.hf_config import (
    is_qwen3_5_moe_backbone,
    load_checkpoint_config,
    register_minicpm_o_hf_config,
)
from sglang_omni.models.minicpm_o.native_config import (
    DEFAULT_MAX_SESSIONS,
    DEFAULT_SPEECH_SETTINGS,
    DEFAULT_SPEECH_STATE_BYTES_PER_SESSION,
    DEFAULT_WINDOW_SETTINGS,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.weight_loader import resolve_model_path
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.npu import validate_npu_graph_environment
from sglang_omni.preprocessing.audio import AudioMediaIO
from sglang_omni.preprocessing.cache_key import hash_bytes
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import ResourceUsage, SessionIdentity, TimedChunk
from sglang_omni.proto.streams import PCM16_BYTES_PER_SAMPLE
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.session import (
    BatchedSessionHooks,
    SessionAppend,
    SessionScheduler,
)
from sglang_omni.scheduling.stage_cache import StageCacheStats, register_stage_cache
from sglang_omni.scheduling.stage_kv_budget import stage_kv_cache_budget
from sglang_omni.utils.device import resolve_concrete_device
from sglang_omni.utils.gpu_memory import format_bytes_gib, get_gpu_device_info

logger = logging.getLogger(__name__)

# note (Junnan Li): A session's first unit and every later unit differ in mel window and encoder history, so warm-up runs one of each.
WARM_UP_UNITS = 2
# note (0xtoward): these KV formats store per-block scales, so their bytes per token are not one element size.
BLOCK_QUANTIZED_KV_CACHE_DTYPES = (
    "nvfp4",
    "fp4_mx_block16",
    "fp4_e4m3_block16",
    "mxfp8",
)


@dataclass(frozen=True, kw_only=True)
class PendingMelUnit:
    payload: StagePayload
    state: MiniCPMOPerceptionState
    mel_window: np.ndarray
    image_embeds: tuple[torch.Tensor, ...]
    image_slice_tokens: tuple[tuple[int, ...], ...]
    image_tgt_sizes: tuple[torch.Tensor, ...]


@dataclass(frozen=True, kw_only=True)
class PendingAudioUnit:
    payload: StagePayload
    state: MiniCPMOPerceptionState
    audio: StreamingAudioChunk
    image_embeds: tuple[torch.Tensor, ...]
    image_slice_tokens: tuple[tuple[int, ...], ...]
    image_tgt_sizes: tuple[torch.Tensor, ...]


class PerceptionHooks(BatchedSessionHooks):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        processor: StreamingAudioProcessor,
        audio_encoder: MiniCPMOAudioEncoder,
        reference_audio: bytes,
        image_encoder: MiniCPMOImageEncoder,
        mel_filter_bank: LogMelFilterBank,
        reference_cache_capacity: int,
        downsample_mode: Literal["16x", "4x"] = "16x",
        canvas_token_grid: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.processor = processor
        self.audio_encoder = audio_encoder
        self.reference_audio = reference_audio
        self.image_encoder = image_encoder
        self.mel_filter_bank = mel_filter_bank
        self.reference_cache_capacity = reference_cache_capacity
        self.downsample_mode = downsample_mode
        self.canvas_token_grid = canvas_token_grid
        self.reference_embeds_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.reference_cache_lock: threading.Lock = threading.Lock()
        self.states: dict[SessionIdentity, MiniCPMOPerceptionState] = {}
        self.silence_unit_plan: PerceptionStepPlan | None = None
        register_stage_cache(self, "reference_embeds_cache")

    def clear(self) -> None:
        """Drop cached reference embeddings. Open sessions retain their embeddings."""
        with self.reference_cache_lock:
            self.reference_embeds_cache.clear()

    def cache_stats(self) -> StageCacheStats:
        with self.reference_cache_lock:
            return {
                "hits": None,
                "misses": None,
                "merged": None,
                "evictions": None,
                "entries": len(self.reference_embeds_cache),
                "bytes": None,
            }

    def reference_embeds(self, reference_audio: bytes) -> torch.Tensor:
        """The thinker embeddings of one reference audio, encoded once per distinct reference."""
        reference_key = hash_bytes(reference_audio)
        with self.reference_cache_lock:
            cached_embeds = self.reference_embeds_cache.get(reference_key)
            if cached_embeds is not None:
                self.reference_embeds_cache.move_to_end(reference_key)
                return cached_embeds
            else:
                pass
        waveform, _ = AudioMediaIO(target_sr=SAMPLE_RATE).load_bytes(reference_audio)
        batch = audio_feature_batch(
            self.processor.process_audio(
                np.asarray(waveform, dtype=np.float32).reshape(-1),
                sampling_rate=SAMPLE_RATE,
            )
        )
        reference_embeds = self.audio_encoder(
            audio_features=batch.audio_features,
            audio_feature_lens=batch.audio_feature_lens,
        )["audio_embeds"]
        with self.reference_cache_lock:
            self.reference_embeds_cache[reference_key] = reference_embeds
            if len(self.reference_embeds_cache) > self.reference_cache_capacity:
                self.reference_embeds_cache.popitem(last=False)
            else:
                pass
        return reference_embeds

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        fc_mode = request.params.get("duplex_protocol") == "fc"
        self.states[session_identity] = MiniCPMOPerceptionState.open(
            tokenizer=self.tokenizer,
            processor=self.processor,
            audio_encoder=self.audio_encoder,
            prompt=request.params["instructions"],
            reference_embeds=self.reference_embeds(
                request.params.get("reference_audio") or self.reference_audio
            ),
            image_encoder=self.image_encoder,
            max_slice_nums=request.params["max_slice_nums"],
            stack_frames=request.params["stack_frames"],
            mel_filter_bank=self.mel_filter_bank,
            post_audio_prompt=(
                request.params.get("post_audio_instructions") or "" if fc_mode else None
            ),
            fc_mode=fc_mode,
            downsample_mode=self.downsample_mode,
            canvas_token_grid=self.canvas_token_grid,
        )

    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        """Batch ready canvas frames by shape and audio chunks by compatible history."""
        pending_mel_units: list[PendingMelUnit] = []
        ready_frames: dict[torch.Size, list[tuple[int, PreparedImageFeatures]]] = (
            defaultdict(list)
        )
        for append in appends:
            chunk, payload = append.chunk, append.payload
            if chunk.eos and chunk.duration_ms == 0:
                payload.data = None
            else:
                state = self.states[append.context.session_identity]
                if isinstance(chunk.payload, dict):
                    pcm, encoded_images = chunk.payload["pcm"], chunk.payload["images"]
                else:
                    pcm, encoded_images = chunk.payload, ()
                # note (Junnan Li): Frames are acked before decoding, so a bad frame is dropped, not fatal.
                frames: list[Image.Image] = []
                for encoded_image in encoded_images:
                    try:
                        frames.append(decode_frame(encoded_image))
                    except (OSError, ValueError, Image.DecompressionBombError) as exc:
                        logger.warning(
                            f"Dropping undecodable frame of unit {chunk.seq}: {exc}"
                        )
                prepared_image_features: list[PreparedImageFeatures] = []
                for image, max_slice_nums in state.unit_images(frames):
                    try:
                        prepared_image_features.append(
                            state.prepare_image(image, max_slice_nums)
                        )
                    except ValueError as exc:
                        logger.warning(
                            f"Dropping unprocessable image of unit {chunk.seq}: {exc}"
                        )
                if (
                    self.canvas_token_grid
                    and len(appends) > 1
                    and len(prepared_image_features) == 1
                    and len(prepared_image_features[0].pixel_values) == 1
                ):
                    frame = prepared_image_features[0]
                    ready_frames[frame.pixel_values[0].shape].append(
                        (len(pending_mel_units), frame)
                    )
                    image_embeds, image_slice_tokens = (), (frame.slice_tokens,)
                else:
                    image_embeds, image_slice_tokens = state.encode_images(
                        tuple(prepared_image_features)
                    )
                waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
                pending_mel_units.append(
                    PendingMelUnit(
                        payload=payload,
                        state=state,
                        mel_window=state.prepare_audio(waveform),
                        image_embeds=image_embeds,
                        image_slice_tokens=image_slice_tokens,
                        image_tgt_sizes=tuple(
                            prepared.tgt_sizes for prepared in prepared_image_features
                        ),
                    )
                )
        # The encoder pads before it chunks the tower. Group equal shapes and
        # bound the input allocation as well as the number of slices per call.
        for group in ready_frames.values():
            limit = self.image_encoder.vision_batch_size
            for start in range(0, len(group), limit):
                indices, frames = zip(*group[start : start + limit], strict=True)
                # encode_images uses only the shared encoder and splits by frame.
                state = pending_mel_units[indices[0]].state
                rows, _ = state.encode_images(frames)
                for index, embeds in zip(indices, rows, strict=True):
                    pending_mel_units[index] = replace(
                        pending_mel_units[index], image_embeds=(embeds,)
                    )
        windows: dict[int, list[PendingMelUnit]] = defaultdict(list)
        for unit in pending_mel_units:
            windows[unit.mel_window.size].append(unit)
        pending_units: list[PendingAudioUnit] = []
        for window_units in windows.values():
            log_mel = self.mel_filter_bank.log_mel(
                torch.from_numpy(np.stack([unit.mel_window for unit in window_units]))
            )
            for unit, window_log_mel in zip(window_units, log_mel, strict=True):
                pending_units.append(
                    PendingAudioUnit(
                        payload=unit.payload,
                        state=unit.state,
                        audio=unit.state.mel_chunk(window_log_mel),
                        image_embeds=unit.image_embeds,
                        image_slice_tokens=unit.image_slice_tokens,
                        image_tgt_sizes=unit.image_tgt_sizes,
                    )
                )
        groups: dict[AudioBatchKey, list[PendingAudioUnit]] = defaultdict(list)
        for unit in pending_units:
            groups[unit.audio.batch_key()].append(unit)
        for group in groups.values():
            encoded = self.audio_encoder.forward_streaming_batch(
                [unit.audio for unit in group]
            )
            for unit, (audio_embeds, audio_encoder_state) in zip(
                group, encoded, strict=True
            ):
                unit.state.finish_audio(audio_encoder_state)
                unit.payload.data = unit.state.build_step_plan(
                    audio_embeds,
                    unit.image_embeds,
                    unit.image_slice_tokens,
                    unit.image_tgt_sizes,
                )
                if unit.state.audio_chunk_index == 1:
                    unit.payload.data["silence_unit_plan"] = self.silence_unit_plan
                else:
                    pass
        return [append.payload for append in appends]

    def warm_up(self, max_batch_size: int) -> None:
        """Run the unit path at every batch size up to max_batch_size, so first-call work happens before serving.

        Covers a first unit, a later unit, and a later unit after the position reset; keeps no session state.
        """
        self.reference_embeds(self.reference_audio)
        silence = np.zeros(UNIT_SAMPLES, dtype=np.float32)
        for batch_size in range(1, max_batch_size + 1):
            states = [
                MiniCPMOPerceptionState(
                    tokenizer=self.tokenizer,
                    processor=self.processor,
                    audio_encoder=self.audio_encoder,
                    image_encoder=self.image_encoder,
                    max_slice_nums=1,
                    stack_frames=1,
                    mel_filter_bank=self.mel_filter_bank,
                    downsample_mode=self.downsample_mode,
                    canvas_token_grid=self.canvas_token_grid,
                )
                for _ in range(batch_size)
            ]
            for _ in range(WARM_UP_UNITS):
                log_mel = self.mel_filter_bank.log_mel(
                    torch.from_numpy(
                        np.stack([state.prepare_audio(silence) for state in states])
                    )
                )
                chunks = [
                    state.mel_chunk(window_log_mel)
                    for state, window_log_mel in zip(states, log_mel, strict=True)
                ]
                for state, (audio_embeds, audio_encoder_state) in zip(
                    states,
                    self.audio_encoder.forward_streaming_batch(chunks),
                    strict=True,
                ):
                    state.finish_audio(audio_encoder_state)
                    # note (bianyutong): Every session drafts on this one unit of silence; its encoder history only moves acceptance, since the draft is verified.
                    self.silence_unit_plan = state.build_step_plan(audio_embeds)
            # note (Junnan Li): The forward took the histories, so the same chunks now run without one.
            self.audio_encoder.forward_streaming_batch(chunks)

    def close(self, session_identity: SessionIdentity) -> None:
        self.states.pop(session_identity).close()

    def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
        return self.states[session_identity].held()


@dataclass
class SpeechState:
    session_id: str
    clock_ms: float = 0
    turn: int = 0


def vocoder_runs_unit(payload: StagePayload, chunk: TimedChunk) -> bool:
    """A listening unit carries no codec tokens unless it speaks a turn the model ended; only a turn or input end flushes the vocoder."""
    talker_result = payload.data
    return bool(
        talker_result["end_of_turn"]
        or chunk.eos
        or talker_result["codec_tokens"]
        or (not talker_result["is_listen"] and talker_result["talker_conditions"])
    )


class SpeechHooks(BatchedSessionHooks):
    def __init__(
        self,
        runtime: MiniCPMOVocoderRuntime,
        reference_audio: bytes,
        *,
        gather_window_ms: float,
        stream_decode_chunks: bool = False,
    ) -> None:
        self.runtime, self.reference_audio = runtime, reference_audio
        self.gather_window_ms = gather_window_ms
        self.stream_decode_chunks = stream_decode_chunks
        self.states: dict[SessionIdentity, SpeechState] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.runtime.open_session(
            session_identity.id,
            reference_audio=request.params.get("tts_reference_audio")
            or request.params.get("reference_audio")
            or self.reference_audio,
            fc_mode=request.params.get("duplex_protocol") == "fc",
        )
        self.states[session_identity] = SpeechState(session_identity.id)

    def warm_up_serving_thread(self) -> None:
        self.runtime.warm_up_vocoder()

    def gathers_peers(self, payload: StagePayload, chunk: TimedChunk) -> bool:
        return vocoder_runs_unit(payload, chunk)

    def emit_voice(
        self,
        append: SessionAppend,
        waveform: np.ndarray | bytes | None,
        *,
        text: str,
        delegates: list[str],
        end_of_turn: bool,
        is_speech_cut: bool,
        eos: bool,
        is_partial_unit: bool = False,
        tool_calls: Sequence[dict[str, object]] = (),
    ) -> None:
        chunk, context = append.chunk, append.context
        state = self.states[context.session_identity]
        talker_result = append.payload.data
        pcm = b""
        if isinstance(waveform, bytes):
            pcm = waveform
        elif waveform is not None:
            samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
            pcm = np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()
        else:
            pass
        duration_ms = (len(pcm) // PCM16_BYTES_PER_SAMPLE) * 1000 / OUTPUT_SAMPLE_RATE
        voice_payload = dict(
            text=text,
            pcm=pcm,
            end_of_turn=end_of_turn,
            is_listen=(
                None
                if chunk.eos and chunk.duration_ms == 0
                else talker_result["is_listen"]
            ),
            model_end_of_turn=end_of_turn,
            is_speech_cut=is_speech_cut,
            is_partial_unit=is_partial_unit,
            delegates=delegates,
            tool_calls=list(tool_calls),
        )
        if talker_result.get("speak_probability") is not None:
            # note (MayDomine): Forward the thinker's P(speak) for offline threshold sweeps; absent on the legacy path.
            voice_payload["speak_probability"] = talker_result["speak_probability"]
        else:
            pass
        context.emit(
            TimedChunk(
                "voice",
                state.clock_ms,
                duration_ms,
                chunk.seq,
                voice_payload,
                eos=eos,
                turn=state.turn,
            )
        )
        state.clock_ms += duration_ms
        if end_of_turn:
            state.turn += 1
        else:
            pass

    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        for append in appends:
            if append.payload.data["ends_previous_turn"]:
                ((_, waveform),) = self.runtime.synthesize_batch(
                    [
                        SynthesisRequest(
                            session_id=self.states[
                                append.context.session_identity
                            ].session_id,
                            codec_token_ids=[],
                            is_turn_start=False,
                            end_of_turn=True,
                        )
                    ]
                )
                self.emit_voice(
                    append,
                    waveform,
                    text="",
                    delegates=[],
                    end_of_turn=True,
                    is_speech_cut=True,
                    eos=False,
                )
            else:
                pass
        is_turn_end = [
            append.payload.data["end_of_turn"] or append.chunk.eos for append in appends
        ]
        speaking_indices = [
            index
            for index, append in enumerate(appends)
            if vocoder_runs_unit(append.payload, append.chunk)
        ]

        text_sent: set[int] = set()

        def emit_audio_chunk(position: int, pcm: bytes) -> None:
            index = speaking_indices[position]
            append = appends[index]
            self.emit_voice(
                append,
                pcm,
                text="" if index in text_sent else append.payload.data["text"],
                delegates=[],
                end_of_turn=False,
                is_speech_cut=False,
                eos=False,
                is_partial_unit=True,
            )
            text_sent.add(index)

        def emit(index: int, waveform: np.ndarray | None) -> None:
            talker_result = appends[index].payload.data
            self.emit_voice(
                appends[index],
                waveform,
                text="" if index in text_sent else talker_result["text"],
                delegates=talker_result["delegates"],
                end_of_turn=is_turn_end[index],
                is_speech_cut=talker_result["is_speech_cut"],
                eos=appends[index].chunk.eos,
                tool_calls=talker_result.get("tool_calls") or [],
            )
            appends[index].payload.data = None

        speaking = set(speaking_indices)
        for index in range(len(appends)):
            if index not in speaking:
                emit(index, None)
            else:
                pass
        for position, waveform in self.runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id=self.states[
                        appends[index].context.session_identity
                    ].session_id,
                    codec_token_ids=appends[index].payload.data["codec_tokens"],
                    is_turn_start=appends[index].payload.data["speech_turn_start"],
                    end_of_turn=is_turn_end[index],
                    has_chunk_eos=appends[index].payload.data.get(
                        "has_chunk_eos", False
                    ),
                )
                for index in speaking_indices
            ],
            emit_audio_chunk=emit_audio_chunk if self.stream_decode_chunks else None,
        ):
            emit(speaking_indices[position], waveform)
        return [append.payload for append in appends]

    def close(self, session_identity: SessionIdentity) -> None:
        state = self.states.pop(session_identity)
        self.runtime.close_session(state.session_id)

    def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
        return self.runtime.held(self.states[session_identity].session_id)


def create_perception_scheduler(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    reference_audio: str | None = None,
    max_open_sessions: int = DEFAULT_MAX_SESSIONS,
    batch_sessions: bool,
    downsample_mode: Literal["16x", "4x"] = "16x",
) -> SessionScheduler:
    if downsample_mode not in ("16x", "4x"):
        raise ValueError(
            f"downsample_mode must be '16x' or '4x', got {downsample_mode!r}"
        )
    else:
        pass
    register_minicpm_o_hf_config()
    device = str(resolve_concrete_device(device, gpu_id))
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    encoder = MiniCPMOAudioEncoder(model_path, device=device, dtype=dtype)
    image_encoder = MiniCPMOImageEncoder(
        model_path, device=device, dtype=dtype, downsample_mode=downsample_mode
    )
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    resolved_reference_audio = (
        reference_audio
        if reference_audio is not None
        else default_reference_audio(str(resolve_model_path(model_path)))
    )
    if resolved_reference_audio is None:
        raise FileNotFoundError(
            "MiniCPM-o duplex speech needs reference audio: set reference_audio in the "
            "config or add assets/HT_ref_audio.wav or assets/ref_audio_en.wav to the checkpoint"
        )
    else:
        pass
    hooks = PerceptionHooks(
        tokenizer,
        processor,
        encoder,
        reference_audio=Path(resolved_reference_audio).read_bytes(),
        image_encoder=image_encoder,
        mel_filter_bank=LogMelFilterBank.from_feature_extractor(
            processor.audio_processor
        ),
        reference_cache_capacity=max_open_sessions,
        downsample_mode=downsample_mode,
        canvas_token_grid=bool(getattr(image_encoder, "emits_canvas_grid", False)),
    )
    # note (Junnan Li): The scheduler hands one call every ready session, so batches go up to the session limit.
    hooks.warm_up(max_open_sessions)
    return SessionScheduler(
        hooks,
        max_open_sessions=max_open_sessions,
        batch_sessions=batch_sessions,
    )


def load_speech_detector() -> None:
    """Import silero-vad before the engine starts: the import leaves PyTorch one thread, which the first session would impose on a CPU engine."""
    threads = torch.get_num_threads()
    load_silero_stream()
    torch.set_num_threads(threads)


def create_thinker_scheduler(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    dtype: str = "bfloat16",
    server_args_overrides: dict[str, JsonValue] | None = None,
    total_gpu_memory_fraction: float | None = None,
    kv_cache_tokens: int | None = None,
    sliding_window_mode: Literal[
        "off", "basic"
    ] = DEFAULT_WINDOW_SETTINGS.sliding_window_mode,
    basic_window_high_tokens: int = DEFAULT_WINDOW_SETTINGS.basic_window_high_tokens,
    basic_window_low_tokens: int = DEFAULT_WINDOW_SETTINGS.basic_window_low_tokens,
    cut_strategy: Literal["kv_only", "replay"] = DEFAULT_WINDOW_SETTINGS.cut_strategy,
) -> OmniScheduler:
    check_engine_dtype("thinker", (server_args_overrides or {}).get("dtype", dtype))
    if current_platform.is_cpu():
        load_speech_detector()
    else:
        pass
    builder = MiniCPMOThinkerEngineBuilder(
        window=MiniCPMODuplexWindow(
            sliding_window_mode=sliding_window_mode,
            basic_window_high_tokens=basic_window_high_tokens,
            basic_window_low_tokens=basic_window_low_tokens,
            cut_strategy=cut_strategy,
        ),
        tp_rank=tp_rank,
        tp_size=tp_size,
        nccl_port=nccl_port,
    )
    if kv_cache_tokens is None:
        return builder.build(
            model_path,
            device=device,
            gpu_id=gpu_id,
            dtype=dtype,
            server_args_overrides=server_args_overrides,
            total_gpu_memory_fraction=total_gpu_memory_fraction,
        )
    else:
        register_minicpm_o_hf_config()
        checkpoint_config = load_checkpoint_config(model_path)
        if is_qwen3_5_moe_backbone(checkpoint_config):
            # note (0xtoward): SGLang's hybrid allocator sizes recurrent state and
            # attention KV from mem_fraction_static; an explicit dense byte budget
            # is rejected by the engine. Keep the fraction-based sizing.
            logger.info(
                "MiniCPM-o hybrid thinker sizes KV and recurrent state from "
                f"total_gpu_memory_fraction={total_gpu_memory_fraction}; "
                f"ignoring dense kv_cache_tokens={kv_cache_tokens}"
            )
            return builder.build(
                model_path,
                device=device,
                gpu_id=gpu_id,
                dtype=dtype,
                server_args_overrides=server_args_overrides,
                total_gpu_memory_fraction=total_gpu_memory_fraction,
            )
        else:
            pass
        text_config = checkpoint_config.get_text_config()
        overrides = server_args_overrides or {}
        # note (0xtoward): SGLang's ModelConfig resolves the engine dtype and its aliases (auto, half, float), so the budget sizes the same elements the engine allocates.
        model_dtype = ModelConfig(model_path, dtype=overrides.get("dtype", dtype)).dtype
        cache_format = overrides.get("kv_cache_dtype", "auto")
        if cache_format in BLOCK_QUANTIZED_KV_CACHE_DTYPES:
            raise ValueError(
                "Set thinker.engine.kv_cache_bytes for block-quantized KV caches"
            )
        else:
            pass
        _, cache_dtype = configure_kv_cache_dtype(
            server_args_kv_cache_dtype=cache_format,
            quant_config=None,
            model_dtype=model_dtype,
            is_draft_worker=False,
            is_dflash=False,
            speculative_draft_attention_backend=None,
        )
        kv_heads_per_rank = max(1, text_config.num_key_value_heads // tp_size)
        kv_bytes_per_token = (
            2
            * text_config.num_hidden_layers
            * kv_heads_per_rank
            * text_config.head_dim
            * cache_dtype.itemsize
        )
        kv_cache_bytes = kv_cache_tokens * kv_bytes_per_token
        logger.info(
            f"MiniCPM-o thinker KV pool sized from max_sessions: "
            f"kv_cache_tokens={kv_cache_tokens} "
            f"tp_size={tp_size} kv_heads_per_rank={kv_heads_per_rank} "
            f"kv_bytes_per_token={kv_bytes_per_token} "
            f"kv_cache_bytes={kv_cache_bytes} "
            f"total_gpu_memory_fraction={total_gpu_memory_fraction}"
        )
        total_memory_bytes = get_gpu_device_info(
            resolve_concrete_device(device, gpu_id).index or 0
        ).total_memory_bytes
        if (
            total_memory_bytes is not None
            and total_gpu_memory_fraction is not None
            and kv_cache_bytes > total_gpu_memory_fraction * total_memory_bytes
        ):
            raise ValueError(
                f"max_sessions needs {format_bytes_gib(kv_cache_bytes)} of thinker KV, "
                f"more than gpu_memory_fraction={total_gpu_memory_fraction} of the card; "
                "lower max_sessions or set the thinker's engine.kv_cache_bytes"
            )
        else:
            pass
        with stage_kv_cache_budget("thinker", kv_cache_bytes):
            return builder.build(
                model_path,
                device=device,
                gpu_id=gpu_id,
                dtype=dtype,
                server_args_overrides=server_args_overrides,
                total_gpu_memory_fraction=total_gpu_memory_fraction,
            )


def create_speech_scheduler(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    reference_audio: str | None = None,
    max_open_sessions: int = DEFAULT_MAX_SESSIONS,
    batch_sessions: bool,
    max_state_bytes_per_session: int = DEFAULT_SPEECH_STATE_BYTES_PER_SESSION,
    dtype: Literal["float32", "float16", "bfloat16"] = DEFAULT_SPEECH_SETTINGS.dtype,
    enable_dit_torch_compile: bool = DEFAULT_SPEECH_SETTINGS.enable_dit_torch_compile,
    enable_hift_torch_compile: bool = DEFAULT_SPEECH_SETTINGS.enable_hift_torch_compile,
    n_timesteps: int = DEFAULT_SPEECH_SETTINGS.n_timesteps,
    enable_chunk_cuda_graph: bool = DEFAULT_SPEECH_SETTINGS.enable_chunk_cuda_graph,
    enable_chunk_npu_graph: bool = DEFAULT_SPEECH_SETTINGS.enable_chunk_npu_graph,
    chunk_npu_graph_max_streams: int = DEFAULT_SPEECH_SETTINGS.chunk_npu_graph_max_streams,
    enable_fused_qkv: bool = DEFAULT_SPEECH_SETTINGS.enable_fused_qkv,
    gather_window_ms: float = DEFAULT_SPEECH_SETTINGS.gather_window_ms,
    stream_decode_chunks: bool = DEFAULT_SPEECH_SETTINGS.stream_decode_chunks,
) -> SessionScheduler:
    resolved_device = resolve_concrete_device(device, gpu_id)
    device = str(resolved_device)
    if enable_chunk_npu_graph:
        if resolved_device.type != "npu" or dtype != "float32":
            raise ValueError("Speech Flow NPU graphs require an NPU and float32")
        else:
            pass
        validate_npu_graph_environment("MiniCPM-o Speech Flow")
        # note (ratish): device init runs the queued internal-format switch, so this write lands last.
        torch.npu.init()
        # note (GitWJW): NPU graph capture rejects weights loaded in internal format.
        torch.npu.config.allow_internal_format = False
    else:
        pass
    # note (Junnan Li): Sessions stream one reference each, so the batched-offline options stay off.
    codec = MiniCPMOCode2Wav(
        model_path,
        device=device,
        dtype=dtype,
        n_timesteps=n_timesteps,
        prompt_wav=reference_audio,
        enable_dit_torch_compile=enable_dit_torch_compile,
        enable_hift_torch_compile=enable_hift_torch_compile,
        enable_flow_variable_length=False,
        enable_flow_cuda_graph=False,
        flow_cuda_graph_capture_shapes=(),
        packed_dit_cuda_graph_capture_shapes=(),
        reference_workers=1,
        prompt_cache_capacity=max_open_sessions,
        decode_stream_priority=CODE2WAV_DECODE_STREAM_PRIORITY,
        enable_flow_block_compile=False,
    )
    if enable_fused_qkv:
        for block in codec.token2wav.flow.decoder.estimator.blocks:
            block.attn.enable_fused_qkv()
    else:
        pass
    runtime = MiniCPMOVocoderRuntime(
        codec,
        max_state_bytes_per_session=max_state_bytes_per_session,
        max_open_sessions=max_open_sessions,
    )
    reference_audio_bytes = Path(codec.default_prompt_wav).read_bytes()
    # note (Junnan Li): Code2Wav warms only the offline flow, so the streaming chunk graphs and compiled forms are built here.
    if resolved_device.type == "npu":
        # note (GitWJW): The widest captured batch sets the size of the shared attention window.
        chunk_graph_max_streams = (
            chunk_npu_graph_max_streams if enable_chunk_npu_graph else 0
        )
    else:
        chunk_graph_max_streams = (
            CHUNK_GRAPH_MAX_STREAMS if enable_chunk_cuda_graph else 0
        )
    runtime.warm_up(
        reference_audio_bytes, chunk_graph_max_streams=chunk_graph_max_streams
    )
    return SessionScheduler(
        SpeechHooks(
            runtime,
            reference_audio_bytes,
            gather_window_ms=gather_window_ms,
            stream_decode_chunks=stream_decode_chunks,
        ),
        max_open_sessions=max_open_sessions,
        max_state_bytes_per_session=max_state_bytes_per_session,
        batch_sessions=batch_sessions,
    )
