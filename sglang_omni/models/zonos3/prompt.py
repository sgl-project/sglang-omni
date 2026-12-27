# SPDX-License-Identifier: Apache-2.0
"""Lower a /v1/audio/speech request into Zonos3 prompt frame rows."""

from __future__ import annotations

import bisect
import math
import threading
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from tokenizers import Tokenizer

from sglang_omni.models.zonos3.components.codec import (
    EXTERNAL_SAMPLES_PER_FRAME,
    SAMPLE_RATE_HZ,
)
from sglang_omni.models.zonos3.components.codec_encoder import (
    ReferenceLane,
    Zonos3CodecEncoder,
    stitch_lane_codes,
)
from sglang_omni.models.zonos3.components.codec_layers import sinc_resample
from sglang_omni.models.zonos3.hf_config import Zonos3Config
from sglang_omni.models.zonos3.request_builders import (
    REQUEST_ERROR_PREFIX,
    Zonos3GenerationInput,
)
from sglang_omni.models.zonos3.wave_encoder import WaveEncoder
from sglang_omni.preprocessing.cache_key import hash_bytes
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.reference_encoder import (
    ReferenceEncodeService,
    TensorReferenceEncodeHook,
)
from sglang_omni.utils.audio import (
    cached_resample,
    decode_audio,
    resample_kernel,
    resample_kernel_elements,
    resample_kernel_half_width,
)
from sglang_omni.utils.audio_payload import audio_data_uri_from_reference

# Sampling defaults of the model's reference server.
DEFAULT_TEMPERATURE = 0.75
DEFAULT_TOP_K = 80
DEFAULT_TOP_P = 0.69
DEFAULT_REPETITION_PENALTY = 2.4
MIN_REFERENCE_SECONDS = 0.5
REFERENCE_AUDIO_FIELDS = ("audio_path", "ref_audio", "audio")
REFERENCE_CODE_CACHE_MAX_ITEMS = 256
# note (XXXXRT666): the usual rates need at most 290k kernel elements (64 kHz), but an upload can claim one nearly coprime with 44.1 kHz, such as 10007 Hz, whose kernel holds 442M: 1.65 GiB on the device and on the host for as long as it is cached.
MAX_DEVICE_KERNEL_ELEMENTS = 1 << 20


def build_prompt_rows(
    text_token_ids: list[int],
    reference_codes: torch.Tensor | None,
    config: Zonos3Config,
) -> tuple[torch.Tensor, int]:
    """Prompt rows [rows, frame_width] and the index of the first condition row.

    Voice cloning prepends the reference codes [codebooks, frames] sheared so codebook c lags c rows, with the tail flushed by audio padding; one all-pad row per condition table follows, then the text rows.
    """
    condition_rows = torch.full(
        (len(config.condition_bucket_counts), config.frame_width), config.audio_pad_id
    )
    condition_rows[:, -1] = config.text_pad_id
    text_rows = torch.full(
        (len(text_token_ids), config.frame_width), config.audio_pad_id
    )
    text_rows[:, -1] = torch.tensor(text_token_ids)
    if reference_codes is None:
        reference_rows = torch.empty((0, config.frame_width), dtype=torch.int64)
    else:
        frame_count = reference_codes.shape[1]
        reference_rows = torch.full(
            (frame_count + config.codebook_count - 1, config.frame_width),
            config.audio_pad_id,
        )
        reference_rows[:, -1] = config.text_pad_id
        for codebook_index in range(config.codebook_count):
            reference_rows[
                codebook_index : codebook_index + frame_count, codebook_index
            ] = reference_codes[codebook_index]
    return (
        torch.cat([reference_rows, condition_rows, text_rows]),
        reference_rows.shape[0],
    )


def resolve_condition_buckets(
    config: Zonos3Config,
    buckets: Mapping[str, object] | None,
    values: Mapping[str, object] | None,
) -> tuple[int, ...]:
    """One bucket id per condition table: an explicit id wins, a raw value maps through the edges, else unknown."""
    for mapping, field_name in (
        (buckets, "condition_buckets"),
        (values, "condition_values"),
    ):
        if mapping is None:
            continue
        else:
            pass
        unknown_names = sorted(set(mapping) - set(config.condition_names))
        if unknown_names:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} {field_name} names {unknown_names}; "
                f"the conditions are {config.condition_names}"
            )
        else:
            pass
    resolved: list[int] = []
    for name, bucket_count in zip(
        config.condition_names, config.condition_bucket_counts, strict=True
    ):
        bucket = None if buckets is None else buckets.get(name)
        value = None if values is None else values.get(name)
        if bucket is not None:
            if isinstance(bucket, bool) or not isinstance(bucket, int):
                raise ValueError(
                    f"{REQUEST_ERROR_PREFIX} condition_buckets[{name}] must be an integer"
                )
            elif not 0 <= bucket <= bucket_count:
                raise ValueError(
                    f"{REQUEST_ERROR_PREFIX} condition_buckets[{name}] must be in "
                    f"[0, {bucket_count - 1}] or {bucket_count} (unknown)"
                )
            else:
                resolved.append(bucket)
        elif value is not None:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(
                    f"{REQUEST_ERROR_PREFIX} condition_values[{name}] must be a number"
                )
            elif not math.isfinite(value):
                raise ValueError(
                    f"{REQUEST_ERROR_PREFIX} condition_values[{name}] must be finite"
                )
            elif name not in config.condition_edges:
                raise ValueError(
                    f"{REQUEST_ERROR_PREFIX} the checkpoint has no edges for {name}; "
                    f"send condition_buckets[{name}]"
                )
            else:
                resolved.append(
                    bisect.bisect_right(config.condition_edges[name], float(value))
                )
        else:
            resolved.append(bucket_count)
    return tuple(resolved)


@dataclass(frozen=True)
class ReferenceAudio:
    """A reference clip as decoded: mono float32 samples [samples] on the CPU at their own rate, and how many leading 44.1 kHz samples to encode."""

    samples: torch.Tensor
    sample_rate: int
    kept_samples: int


def external_waveform(reference: ReferenceAudio, device: torch.device) -> torch.Tensor:
    """The (1, samples) 44.1 kHz waveform of the clip's kept samples on device, resampled there from only the input those samples read, or on the host, without caching the kernel, for a rate whose kernel exceeds MAX_DEVICE_KERNEL_ELEMENTS."""
    if reference.sample_rate == SAMPLE_RATE_HZ:
        return reference.samples[None, : reference.kept_samples].to(device)
    else:
        divisor = math.gcd(reference.sample_rate, SAMPLE_RATE_HZ)
        input_ratio = reference.sample_rate // divisor
        output_ratio = SAMPLE_RATE_HZ // divisor
        kernel_half_width = resample_kernel_half_width(
            reference.sample_rate, SAMPLE_RATE_HZ
        )
        read_samples = (
            math.ceil(reference.kept_samples / output_ratio) * input_ratio
            + kernel_half_width
        )
        samples = reference.samples[None, :read_samples]
        kernel_elements = resample_kernel_elements(
            reference.sample_rate, SAMPLE_RATE_HZ
        )
        if kernel_elements <= MAX_DEVICE_KERNEL_ELEMENTS:
            kernel, _ = resample_kernel(
                reference.sample_rate,
                SAMPLE_RATE_HZ,
                divisor,
                (),
                torch.device("cpu"),
                torch.float32,
            )
            waveform = sinc_resample(
                samples.to(device), kernel, input_ratio, output_ratio
            )
        else:
            waveform = cached_resample(
                samples, reference.sample_rate, SAMPLE_RATE_HZ, None
            )
        return waveform[:, : reference.kept_samples].to(device)


class Zonos3ReferenceHook(TensorReferenceEncodeHook[ReferenceAudio, ReferenceAudio]):
    """Cache each decoded clip by content and serialize CUDA work on an encoder-specific stream."""

    model_id = "zonos3"
    model_revision = ""
    encoder_config_hash = f"sr{SAMPLE_RATE_HZ}"

    def __init__(self) -> None:
        self.encode_stream: torch.cuda.Stream | None = None
        self.encode_lock: threading.Lock = threading.Lock()

    def input_key(self, reference: ReferenceAudio) -> str:
        return hash_bytes(reference.samples.contiguous().numpy().tobytes())

    def options_key(self, reference: ReferenceAudio) -> str:
        return f"{reference.sample_rate}:{reference.kept_samples}"

    @contextmanager
    def encoding_stream(self, device: torch.device) -> Iterator[None]:
        if device.type != "cuda":
            yield
        else:
            with self.encode_lock:
                if self.encode_stream is None:
                    self.encode_stream = torch.cuda.Stream(device=device)
                    self.encode_stream.wait_stream(torch.cuda.current_stream(device))
                else:
                    pass
                with torch.cuda.stream(self.encode_stream):
                    yield


class WorkerLaneStream(threading.local):
    """The CUDA stream on which one preprocessing worker prepares its clips' lanes; None until its first clip."""

    def __init__(self) -> None:
        self.stream: torch.cuda.Stream | None = None


@dataclass(kw_only=True, eq=False)
class PendingReferenceEncode:
    """One reference's lanes, prepared on lane_stream, waiting for a batched encode; host codes or an error once is_done."""

    lanes: list[ReferenceLane]
    lane_stream: torch.cuda.Stream
    codes: torch.Tensor | None = None
    error: Exception | None = None
    is_done: bool = False

    @property
    def longest_lane_samples(self) -> int:
        return max(lane.internal_waveform.shape[1] for lane in self.lanes)


class Zonos3ReferenceCodeHook(Zonos3ReferenceHook):
    """Encode codec lanes for audio spans and legacy voice references."""

    encoder_id = "zonos3_dual_codec"
    artifact_kind = "reference_codes"
    storage_dtype = torch.int16
    output_dtype = torch.int64

    def __init__(self, encoder: Zonos3CodecEncoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.worker_lane_stream = WorkerLaneStream()
        self.encode_condition: threading.Condition = threading.Condition()
        self.pending_encodes: deque[PendingReferenceEncode] = deque()
        self.is_encoding: bool = False

    def reference_lanes(
        self, reference: ReferenceAudio, device: torch.device
    ) -> list[ReferenceLane]:
        """The clip's lanes prepared on device, scaled down to a peak of 1 if louder."""
        waveform = external_waveform(reference, device)
        # Dividing by a peak clamped to 1 leaves a quieter clip as it is without reading the peak on the host.
        return self.encoder.reference_lanes(
            waveform / waveform.abs().amax().clamp(min=1.0)
        )

    def encode_one(self, reference: ReferenceAudio) -> torch.Tensor:
        """Host codes. On CUDA the lanes are prepared on the worker's stream and encoded on the encoder's own, neither of which is the engine's stream, which is never synchronized. Other devices prepare them on the host.

        On CUDA the references whose workers wait while one batch encodes form the next one: whichever waiting worker finds the encoder idle encodes the oldest queued reference with the nearest in length that fit, so a lone reference encodes at once.
        """
        device = self.encoder.input_conv.weight.device
        if device.type != "cuda":
            lanes = self.reference_lanes(reference, torch.device("cpu"))
            return self.encoder.encode_lanes(lanes).cpu()
        else:
            pass
        # note (XXXXRT666): the CPU resampling (to 44.1 kHz, then each 20 s lane to the teacher's 16 kHz) took about a fifth of the four preprocessing workers' time at concurrency 64 on one H200; on the GPU it is a few float32 matmuls, kept out of the serial encode: inside it they took SeedTTS EN concurrency 64 from 87 to 73 requests/s.
        worker_stream = self.worker_lane_stream.stream
        if worker_stream is None:
            worker_stream = torch.cuda.Stream(device=device)
            worker_stream.wait_stream(torch.cuda.current_stream(device))
            self.worker_lane_stream.stream = worker_stream
        else:
            pass
        with torch.cuda.stream(worker_stream):
            lanes = self.reference_lanes(reference, device)
        pending = PendingReferenceEncode(lanes=lanes, lane_stream=worker_stream)
        with self.encode_condition:
            self.pending_encodes.append(pending)
        while True:
            with self.encode_condition:
                self.encode_condition.wait_for(
                    lambda: pending.is_done or not self.is_encoding
                )
                if pending.is_done:
                    break
                else:
                    self.is_encoding = True
                    batch = self.next_batch()
            try:
                self.encode_batch_on_device(batch, device)
            finally:
                with self.encode_condition:
                    for encoded in batch:
                        encoded.is_done = True
                    self.is_encoding = False
                    self.encode_condition.notify_all()
        if pending.codes is None:
            raise RuntimeError("batched reference encode failed") from pending.error
        else:
            return pending.codes

    def next_batch(self) -> list[PendingReferenceEncode]:
        """Take the oldest queued reference and the queued ones nearest it in length whose lanes fit the same replay, which pads every lane to the longest."""
        batch = [self.pending_encodes.popleft()]
        lane_count = len(batch[0].lanes)
        for pending in sorted(
            self.pending_encodes,
            key=lambda pending: abs(
                pending.longest_lane_samples - batch[0].longest_lane_samples
            ),
        ):
            if lane_count + len(pending.lanes) <= self.encoder.max_encode_batch:
                batch.append(pending)
                lane_count += len(pending.lanes)
                self.pending_encodes.remove(pending)
            else:
                pass
        return batch

    def encode_batch_on_device(
        self, batch: list[PendingReferenceEncode], device: torch.device
    ) -> None:
        """Encode the batch's lanes in replays of at most max_encode_batch and give each reference its host codes, or every reference the error."""
        lanes = [lane for pending in batch for lane in pending.lanes]
        try:
            with self.encoding_stream(device):
                encode_stream = torch.cuda.current_stream(device)
                for pending in batch:
                    encode_stream.wait_stream(pending.lane_stream)
                # Each host copy waits for its replay, so the lanes outlive every read of them.
                lane_codes = [
                    codes
                    for start in range(0, len(lanes), self.encoder.max_encode_batch)
                    for codes in self.encoder.encode_lane_batch(
                        lanes[start : start + self.encoder.max_encode_batch]
                    ).cpu()
                ]
        except Exception as error:
            for pending in batch:
                pending.error = error
            return
        for pending in batch:
            pending.codes = stitch_lane_codes(
                pending.lanes, lane_codes[: len(pending.lanes)]
            )
            del lane_codes[: len(pending.lanes)]


class Zonos3ReferenceLatentHook(Zonos3ReferenceHook):
    """Encode whole context clips at their original amplitude."""

    encoder_id = "zonos3_wave_encoder"
    artifact_kind = "reference_latents"
    storage_dtype = torch.float32
    output_dtype = torch.float32

    def __init__(self, encoder: WaveEncoder) -> None:
        super().__init__()
        self.encoder = encoder

    def encode_one(self, reference: ReferenceAudio) -> torch.Tensor:
        waveform = external_waveform(reference, torch.device("cpu"))
        with self.encoding_stream(self.encoder.to_internal.kernel.device):
            return self.encoder.encode(waveform).t().contiguous()


def encode_clip(
    reference: Mapping[str, object],
    *,
    config: Zonos3Config,
    reference_service: ReferenceEncodeService[
        ReferenceAudio, torch.Tensor, torch.Tensor, ReferenceAudio
    ],
    max_frames: int,
) -> torch.Tensor:
    """Return channel-major codec codes or wave latents, with time on the last axis."""
    reads_latents = isinstance(reference_service.hook, Zonos3ReferenceLatentHook)
    vq_codes = reference.get("vq_codes")
    if vq_codes is not None and reads_latents:
        raise ValueError(
            f"{REQUEST_ERROR_PREFIX} the wave encoder requires audio for context clips. Supply audio instead of vq_codes."
        )
    elif vq_codes is not None:
        codes = torch.tensor(vq_codes, dtype=torch.int64)
        if codes.dim() != 2 or codes.shape[0] != config.codebook_count:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} vq_codes must be "
                f"[{config.codebook_count}, frames]"
            )
        else:
            return codes.clamp(0, config.codebook_size - 1)
    else:
        pass
    audio_sources = [
        reference[field_name]
        for field_name in REFERENCE_AUDIO_FIELDS
        if reference.get(field_name) is not None
    ]
    data_uri = audio_data_uri_from_reference(reference)
    if data_uri is not None:
        audio_sources.append(data_uri)
    else:
        pass
    if not audio_sources:
        required = "audio" if reads_latents else "audio or vq_codes"
        raise ValueError(f"{REQUEST_ERROR_PREFIX} a reference needs {required}")
    else:
        pass
    samples, sample_rate = decode_audio(audio_sources[0])
    if samples.shape[0] < MIN_REFERENCE_SECONDS * sample_rate:
        raise ValueError(
            f"{REQUEST_ERROR_PREFIX} reference audio is shorter than "
            f"{MIN_REFERENCE_SECONDS:g} s"
        )
    else:
        pass
    # Longer clips keep their first whole frames up to the limit.
    return reference_service.get_or_encode(
        ReferenceAudio(
            samples=samples,
            sample_rate=sample_rate,
            kept_samples=max_frames * EXTERNAL_SAMPLES_PER_FRAME,
        )
    )


def number_parameter(
    request_params: Mapping[str, object], field_name: str, default: float
) -> float:
    """The number request_params holds under field_name, or default when it is absent."""
    value = request_params.get(field_name)
    if value is None:
        return default
    elif isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{REQUEST_ERROR_PREFIX} {field_name} must be a number")
    else:
        return float(value)


def mapping_parameter(
    tts_params: Mapping[str, object], field_name: str
) -> Mapping[str, object] | None:
    """The object tts_params holds under field_name, or None when it is absent."""
    value = tts_params.get(field_name)
    if value is None:
        return None
    elif not isinstance(value, Mapping):
        raise ValueError(f"{REQUEST_ERROR_PREFIX} {field_name} must be an object")
    else:
        return value


class Zonos3SpeechPreprocessor:
    """Turns a speech payload into one carrying Zonos3GenerationInput."""

    def __init__(
        self,
        *,
        tokenizer: Tokenizer,
        text_token_offset: int,
        begin_of_text_id: int,
        end_of_text_id: int,
        config: Zonos3Config,
        reference_encoder: Zonos3CodecEncoder,
        silence_frame: torch.Tensor,
        silence_prefill_frames: int,
        max_new_tokens: int,
        max_reference_seconds: float,
    ) -> None:
        self.tokenizer = tokenizer
        self.text_token_offset = text_token_offset
        self.begin_of_text_id = begin_of_text_id
        self.end_of_text_id = end_of_text_id
        self.config = config
        self.reference_service = ReferenceEncodeService(
            Zonos3ReferenceCodeHook(reference_encoder),
            max_items=REFERENCE_CODE_CACHE_MAX_ITEMS,
            log_prefix="Zonos3 reference code cache",
        )
        self.silence_frame = silence_frame
        self.silence_prefill_frames = silence_prefill_frames
        self.max_new_tokens = max_new_tokens
        self.max_reference_frames = math.floor(
            max_reference_seconds * SAMPLE_RATE_HZ / EXTERNAL_SAMPLES_PER_FRAME
        )

    def reference_codes(self, reference: Mapping[str, object]) -> torch.Tensor:
        """Codes [codebooks, frames] of a reference: given vq_codes, or its audio encoded."""
        return encode_clip(
            reference,
            config=self.config,
            reference_service=self.reference_service,
            max_frames=self.max_reference_frames,
        )

    def __call__(self, payload: StagePayload) -> StagePayload:
        request = payload.request
        inputs = request.inputs
        if isinstance(inputs, str):
            text, references = inputs, []
        elif isinstance(inputs, Mapping) and isinstance(inputs.get("text"), str):
            text, references = inputs["text"], list(inputs.get("references") or [])
        else:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} the speech input must be text or an object "
                f"with text and references"
            )
        request_params = request.params
        tts_params = request.metadata.get("tts_params")
        if tts_params is None:
            tts_params = {}
        elif not isinstance(tts_params, Mapping):
            raise ValueError(f"{REQUEST_ERROR_PREFIX} tts_params must be an object")
        else:
            pass
        seed = request_params.get("seed")
        prepend_silence = tts_params.get("prepend_silence")
        if len(references) > 1:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} at most one reference is supported"
            )
        elif references and not isinstance(references[0], Mapping):
            raise ValueError(f"{REQUEST_ERROR_PREFIX} a reference must be an object")
        elif seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError(f"{REQUEST_ERROR_PREFIX} seed must be an integer")
        elif prepend_silence is not None and not isinstance(prepend_silence, bool):
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} prepend_silence must be a boolean"
            )
        else:
            pass
        reference_codes = self.reference_codes(references[0]) if references else None
        text_token_ids = (
            [self.begin_of_text_id]
            + [
                token_id + self.text_token_offset
                for token_id in self.tokenizer.encode(
                    text, add_special_tokens=False
                ).ids
            ]
            + [self.end_of_text_id]
        )
        prompt_rows, condition_row_index = build_prompt_rows(
            text_token_ids, reference_codes, self.config
        )
        # The prompt ends with the first rows of a codec-silence stream, sheared like generated rows; the output never contains them.
        silence_rows = torch.full(
            (
                0 if prepend_silence is False else self.silence_prefill_frames,
                self.config.frame_width,
            ),
            self.config.audio_pad_id,
        )
        silence_rows[:, -1] = self.config.text_pad_id
        for codebook_index in range(self.config.codebook_count):
            silence_rows[codebook_index:, codebook_index] = self.silence_frame[
                codebook_index
            ]
        return StagePayload(
            request_id=payload.request_id,
            request=request,
            data=Zonos3GenerationInput(
                prompt_rows=torch.cat([prompt_rows, silence_rows]),
                condition_row_index=condition_row_index,
                condition_buckets=resolve_condition_buckets(
                    self.config,
                    mapping_parameter(tts_params, "condition_buckets"),
                    mapping_parameter(tts_params, "condition_values"),
                ),
                max_new_tokens=int(
                    number_parameter(
                        request_params, "max_new_tokens", self.max_new_tokens
                    )
                ),
                temperature=number_parameter(
                    request_params, "temperature", DEFAULT_TEMPERATURE
                ),
                top_k=int(number_parameter(request_params, "top_k", DEFAULT_TOP_K)),
                top_p=number_parameter(request_params, "top_p", DEFAULT_TOP_P),
                repetition_penalty=number_parameter(
                    request_params, "repetition_penalty", DEFAULT_REPETITION_PENALTY
                ),
                seed=seed,
            ),
        )
