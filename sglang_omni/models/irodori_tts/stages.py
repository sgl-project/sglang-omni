# SPDX-License-Identifier: Apache-2.0
"""Speech preprocessing and full-utterance generation."""

import base64
import binascii
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from urllib.parse import unquote, urlparse

import av
import numpy as np
import soundfile
import torch
from pydantic import ValidationError

from sglang_omni.models.irodori_tts.checkpoint import SAMPLE_RATE_HZ, read_header
from sglang_omni.models.irodori_tts.codec import SpeechCodec, require_codec_dependencies
from sglang_omni.models.irodori_tts.config import (
    MAX_SEED_EXCLUSIVE,
    SamplingOptions,
    StageOptions,
)
from sglang_omni.models.irodori_tts.model import IrodoriModel
from sglang_omni.models.irodori_tts.sampling import sample, target_length
from sglang_omni.models.irodori_tts.text import SpeechTokenizer
from sglang_omni.preprocessing.audio import (
    LIBSNDFILE_UNKNOWN_FRAMES,
    AudioTooLongError,
    decode_audio_bytes,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.audio import (
    AudioDecodeError,
    decode_audio_data_uri,
    load_with_torchaudio,
)
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import device_guard, resolve_concrete_device


# note (goldenfox2025): libsndfile SF_ERR_SYSTEM reports an OS/I/O fault rather than malformed audio.
LIBSNDFILE_SYSTEM_ERROR = 2


@dataclass(frozen=True, kw_only=True)
class PreparedSpeechInput:
    text_token_ids: list[int]
    caption_token_ids: list[int]
    sampling_options: SamplingOptions
    seed: int | None


def load_reference_audio(
    audio_source: bytes | str,
    *,
    max_reference_seconds: float | None,
    remaining_seconds: Fraction | None,
) -> tuple[torch.Tensor, int]:
    if remaining_seconds is None:
        return load_with_torchaudio(audio_source, source_name="reference")
    else:
        pass
    assert max_reference_seconds is not None
    if remaining_seconds <= 0:
        raise ValueError(
            f"Irodori-TTS request: reference audio exceeds the "
            f"{max_reference_seconds:g}s limit"
        )
    else:
        pass
    if isinstance(audio_source, str):
        try:
            with soundfile.SoundFile(audio_source) as sound_file:
                if 0 < sound_file.frames < LIBSNDFILE_UNKNOWN_FRAMES:
                    if sound_file.frames > remaining_seconds * sound_file.samplerate:
                        raise AudioTooLongError(
                            f"audio is longer than {float(remaining_seconds):.1f}s"
                        )
                    else:
                        pass
                    audio = sound_file.read(dtype="float32", always_2d=True).mean(
                        axis=1
                    )
                    sample_rate = int(sound_file.samplerate)
                    return (
                        torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0),
                        sample_rate,
                    )
                else:
                    pass
        except AudioTooLongError as exc:
            raise ValueError(
                f"Irodori-TTS request: reference audio exceeds the "
                f"{max_reference_seconds:g}s limit"
            ) from exc
        except soundfile.LibsndfileError as exc:
            if exc.code == LIBSNDFILE_SYSTEM_ERROR:
                raise
            else:
                pass
        audio_bytes = Path(audio_source).read_bytes()
    else:
        audio_bytes = audio_source
    try:
        audio, sample_rate = decode_audio_bytes(
            audio_bytes, max_seconds=remaining_seconds
        )
    except AudioTooLongError as exc:
        raise ValueError(
            f"Irodori-TTS request: reference audio exceeds the "
            f"{max_reference_seconds:g}s limit"
        ) from exc
    except soundfile.LibsndfileError as exc:
        if exc.code == LIBSNDFILE_SYSTEM_ERROR:
            raise
        else:
            raise AudioDecodeError("Could not decode reference audio input") from exc
    except (
        av.error.DecoderNotFoundError,
        av.error.DemuxerNotFoundError,
        av.error.ExperimentalError,
        av.error.PatchWelcomeError,
        ValueError,
        EOFError,
    ) as exc:
        raise AudioDecodeError("Could not decode reference audio input") from exc
    return torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0), sample_rate


def reference_waveforms(
    inputs: object,
    *,
    max_reference_seconds: float | None = None,
) -> list[tuple[torch.Tensor, int]]:
    if not isinstance(inputs, Mapping) or inputs.get("references") is None:
        return []
    elif not isinstance(inputs["references"], list):
        raise ValueError("Irodori-TTS request: references must be a list")
    else:
        references = inputs["references"]
    remaining_seconds = (
        Fraction(str(max_reference_seconds))
        if max_reference_seconds is not None
        else None
    )
    waveforms: list[tuple[torch.Tensor, int]] = []
    for reference in references:
        if not isinstance(reference, Mapping):
            raise ValueError("Irodori-TTS request: reference entry must be a mapping")
        else:
            pass
        encoded_audio = reference.get("data")
        audio_path = reference.get("audio_path")
        if isinstance(encoded_audio, str) and encoded_audio:
            try:
                audio_source: bytes | str = base64.b64decode(
                    encoded_audio, validate=True
                )
            except (binascii.Error, ValueError) as exc:
                raise ValueError(
                    "Irodori-TTS request: invalid base64 reference audio"
                ) from exc
        elif isinstance(audio_path, str) and audio_path:
            try:
                decoded_uri = decode_audio_data_uri(audio_path)
            except AudioDecodeError as exc:
                raise ValueError(f"Irodori-TTS request: {exc}") from exc
            if decoded_uri is not None:
                audio_source = decoded_uri
            elif audio_path.startswith("file://"):
                audio_source = unquote(urlparse(audio_path).path)
            else:
                audio_source = audio_path
            if isinstance(audio_source, str) and not Path(audio_source).is_file():
                raise ValueError(
                    "Irodori-TTS request: reference audio file does not exist"
                )
            else:
                pass
        else:
            raise ValueError("Irodori-TTS request: expected a resolved audio reference")
        waveform, sample_rate = load_reference_audio(
            audio_source,
            max_reference_seconds=max_reference_seconds,
            remaining_seconds=remaining_seconds,
        )
        if not waveform.numel() or not torch.isfinite(waveform).all():
            raise ValueError(
                "Irodori-TTS request: reference must contain finite audio samples"
            )
        else:
            if remaining_seconds is not None:
                remaining_seconds -= Fraction(waveform.shape[-1], sample_rate)
            else:
                pass
            waveforms.append((waveform, sample_rate))
    return waveforms


def preprocessing(model_path: str) -> SimpleScheduler[StagePayload, StagePayload]:
    require_codec_dependencies()
    directory = Path(resolve_checkpoint(model_path))
    model_config, _ = read_header(directory)
    tokenizer = SpeechTokenizer(
        directory / "tokenizer",
        model_config.max_text_len,
        model_config.max_caption_len,
    )

    def prepare(payload: StagePayload) -> StagePayload:
        request = payload.request
        raw_inputs = request.inputs
        if isinstance(raw_inputs, str):
            prompt: Mapping[str, object] = {"text": raw_inputs}
        elif isinstance(raw_inputs, Mapping):
            prompt = raw_inputs
        else:
            raise ValueError("Irodori-TTS request: expected text or a prompt mapping")
        text = prompt.get("text")
        if not isinstance(text, str):
            raise ValueError("Irodori-TTS request: text must be a string")
        else:
            pass
        raw_tts_params = request.metadata.get("tts_params")
        if raw_tts_params is None:
            tts_params: Mapping[str, object] = {}
        elif isinstance(raw_tts_params, Mapping):
            tts_params = raw_tts_params
        else:
            raise ValueError("Irodori-TTS request: tts_params must be a mapping")
        raw_instructions = tts_params.get("instructions")
        if raw_instructions is None:
            instructions = ""
        elif isinstance(raw_instructions, str):
            instructions = raw_instructions
        else:
            raise ValueError("Irodori-TTS request: instructions must be a string")
        if "seed" in request.params and request.params["seed"] is not None:
            raw_seed: object = request.params["seed"]
        else:
            raw_seed = tts_params.get("seed")
        if raw_seed is None:
            seed: int | None = None
        elif isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise ValueError("Irodori-TTS request: seed must be an integer")
        elif not 0 <= raw_seed < MAX_SEED_EXCLUSIVE:
            raise ValueError(
                "Irodori-TTS request: seed must be an unsigned 64-bit integer"
            )
        else:
            seed = raw_seed
        text_token_ids, caption_token_ids = tokenizer.encode(text, instructions)
        raw_stage_params = request.params.get("stage_params")
        if raw_stage_params is None:
            sampling_options = SamplingOptions()
        elif isinstance(raw_stage_params, Mapping):
            try:
                sampling_options = StageOptions.model_validate(
                    raw_stage_params
                ).generation
            except ValidationError as exc:
                error_message = exc.errors()[0]["msg"]
                raise ValueError(
                    f"Irodori-TTS request: invalid stage_params: {error_message}"
                ) from exc
        else:
            raise ValueError("Irodori-TTS request: stage_params must be a mapping")
        payload.data = PreparedSpeechInput(
            text_token_ids=text_token_ids,
            caption_token_ids=caption_token_ids,
            sampling_options=sampling_options,
            seed=seed,
        )
        return payload

    return SimpleScheduler(prepare)


@contextmanager
def exact_float32_math(device: torch.device) -> Iterator[None]:
    """Disable TF32 while running Irodori-TTS on CUDA and restore caller settings on exit."""
    if device.type != "cuda":
        yield
        return
    else:
        pass
    previous_matmul_precision = torch.get_float32_matmul_precision()
    previous_cudnn_allow_tf32 = bool(torch.backends.cudnn.allow_tf32)
    # note (goldenfox2025): Disable TF32 to preserve float32 reference precision on CUDA.
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(previous_matmul_precision)
        torch.backends.cudnn.allow_tf32 = previous_cudnn_allow_tf32


def generation(
    model_path: str,
    device: str | None = None,
    gpu_id: int | None = None,
    *,
    codec_path: str,
    min_seconds: float,
    max_seconds: float,
    max_num_steps: int,
    max_reference_seconds: float,
) -> SimpleScheduler[StagePayload, StagePayload]:
    placement = resolve_concrete_device(device, gpu_id)
    require_codec_dependencies()
    with device_guard(placement), exact_float32_math(placement):
        model = IrodoriModel.load(Path(resolve_checkpoint(model_path)), placement)
        speech_codec = SpeechCodec(
            Path(resolve_checkpoint(codec_path)),
            placement,
            model.model_config.latent_dim,
        )

    @torch.inference_mode()
    def generate(payload: StagePayload) -> StagePayload:
        prepared = payload.data
        assert isinstance(prepared, PreparedSpeechInput)
        prepared.sampling_options.validate_step_budget(max_num_steps)
        with device_guard(placement), exact_float32_math(placement):
            reference_latents = speech_codec.encode(
                reference_waveforms(
                    payload.request.inputs,
                    max_reference_seconds=max_reference_seconds,
                ),
                model.model_config.ref_max_seconds,
                max_reference_seconds=max_reference_seconds,
            )
            condition_states = model.encode(
                prepared.text_token_ids,
                prepared.caption_token_ids,
                reference_latents,
            )
            frame_count, sample_count = target_length(
                prepared.sampling_options,
                model,
                condition_states,
                min_seconds,
                max_seconds,
            )
            latent = sample(
                model,
                condition_states,
                frame_count,
                prepared.sampling_options,
                prepared.seed,
                max_num_steps=max_num_steps,
            )
            if not torch.isfinite(latent).all():
                raise RuntimeError("Irodori-TTS generated non-finite latents")
            else:
                pass
            waveform = speech_codec.decode(
                latent, sample_count, prepared.sampling_options.trim_tail
            )
            if not torch.isfinite(waveform).all():
                raise RuntimeError("Irodori-TTS decoded non-finite audio")
            else:
                pass
        payload.data = audio_waveform_payload(
            waveform, sample_rate=SAMPLE_RATE_HZ, modality="audio"
        )
        return payload

    return SimpleScheduler(generate)
