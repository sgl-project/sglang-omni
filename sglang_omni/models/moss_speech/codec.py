# SPDX-License-Identifier: Apache-2.0
"""Load codec weights once and condition decoding on each request's reference audio."""

from __future__ import annotations

import random
import re
from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from typing import Protocol, TypedDict
from urllib.parse import urlparse

import numpy as np
import onnxruntime
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import DynamicCache, EncoderDecoderCache, WhisperFeatureExtractor
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from sglang_omni.models.moss_speech.hf_config import MAX_CONTEXT_TOKENS
from sglang_omni.models.moss_speech.request_builders import (
    MossSpeechState,
    RequestValidationError,
    reply_usage,
)
from sglang_omni.preprocessing.base import MediaIO
from sglang_omni.preprocessing.resource_connector import get_global_resource_connector
from sglang_omni.proto.request import StagePayload
from sglang_omni.serve.speech_limits import MAX_REFERENCE_AUDIO_BYTES
from sglang_omni.utils.audio import (
    audio_request_timeout,
    decode_audio,
    decode_audio_data_uri,
    resample_kernel_elements,
)
from sglang_omni.utils.audio_payload import audio_waveform_payload

DEFAULT_CODEC = (
    "OpenMOSS-Team/MOSS-Speech-Codec@eeec733e4e1dea7da444d332d8e1621ef257414c"
)
HUB_CODEC_PATTERN = re.compile(
    r"(?P<repo_id>[\w.-]+/[\w.-]+)@(?P<revision>[0-9a-f]{40})"
)
SAMPLE_RATE_HZ = 24000
TOKEN_SAMPLE_RATE_HZ = 16000
MAX_REFERENCE_SECONDS = 30
# note (BraveBeter): Even short clips can require a large sinc filter. Cap each float32 kernel at 4 MiB.
MAX_RESAMPLE_KERNEL_ELEMENTS = 1 << 20


def validate_resample_kernel(sample_rate: int, target_sample_rate: int) -> None:
    if sample_rate <= 0:
        raise RequestValidationError("Audio sample rate must be positive")
    elif (
        resample_kernel_elements(sample_rate, target_sample_rate)
        > MAX_RESAMPLE_KERNEL_ELEMENTS
    ):
        raise RequestValidationError(
            f"Resampling from {sample_rate} Hz to {target_sample_rate} Hz exceeds the filter size limit"
        )
    else:
        pass


def resolve_codec_directory(codec_path: str) -> str:
    """Accept a local directory or <repo_id>@<40-hex commit>.

    The codec runs Python code from its repository, so a mistyped path or a moving branch must not reach the Hub.
    """
    hub_codec = HUB_CODEC_PATTERN.fullmatch(codec_path)
    if Path(codec_path).is_dir():
        return codec_path
    elif hub_codec is not None:
        return snapshot_download(hub_codec["repo_id"], revision=hub_codec["revision"])
    else:
        raise ValueError(
            f"codec_path {codec_path!r} is neither a local directory nor <repo_id>@<40-hex commit>"
        )


class MossSpeechAudioBytes(MediaIO[bytes]):
    """Read authorized media without changing HF audio decoding or resampling."""

    def load_bytes(self, data: bytes) -> bytes:
        return data

    def load_base64(self, media_type: str, data: str) -> bytes:
        encoded = decode_audio_data_uri(f"data:{media_type};base64,{data}")
        assert encoded is not None
        return encoded

    def load_file(self, filepath: Path) -> bytes:
        try:
            return filepath.read_bytes()
        except (FileNotFoundError, IsADirectoryError, PermissionError) as error:
            raise ValueError(f"Could not read speech input: {filepath}") from error


class VoiceConditioning(TypedDict):
    prompt_token: torch.Tensor
    prompt_feat: torch.Tensor
    embedding: torch.Tensor


class AudioEncoderOutput(Protocol):
    quantized_token_ids: torch.Tensor


class AudioEncoder(Protocol):
    def __call__(
        self,
        *,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor,
        return_dict: bool,
        past_key_values: EncoderDecoderCache,
    ) -> AudioEncoderOutput: ...


class MelExtractor(Protocol):
    def __call__(self, waveform: torch.Tensor) -> torch.Tensor: ...


class AudioDecoder(Protocol):
    feat_extractor: MelExtractor
    campplus_session: onnxruntime.InferenceSession

    def token2wav(
        self,
        token: torch.Tensor,
        uuid: str,
        *,
        prompt_token: torch.Tensor,
        prompt_feat: torch.Tensor,
        embedding: torch.Tensor,
        finalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


@contextmanager
def codec_rng(
    device: torch.device, *, initializing_decoder: bool = False
) -> Iterator[None]:
    if initializing_decoder:
        # note (BraveBeter): The Flow constructor reseeds all visible CUDA generators.
        devices = range(torch.cuda.device_count())
    else:
        devices = [device] if device.type == "cuda" else []
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class MossSpeechCodec:
    def __init__(
        self, codec_path: str, device: torch.device, *, load_decoder: bool
    ) -> None:
        self.device: torch.device = device
        codec_directory = Path(codec_path)
        self.encoder: AudioEncoder | None = None
        self.decoder: AudioDecoder | None = None
        with codec_rng(device, initializing_decoder=load_decoder):
            if load_decoder:
                decoder_class = get_class_from_dynamic_module(
                    "modeling_moss_speech_codec.AudioDecoder",
                    codec_path,
                    local_files_only=True,
                )
                self.decoder = decoder_class(
                    config_path=codec_directory / "flow/config.yaml",
                    flow_ckpt_path=codec_directory / "flow/flow.pt",
                    hift_ckpt_path=codec_directory / "flow/hift.pt",
                    campplus_model=codec_directory / "flow/campplus.onnx",
                    device=device,
                ).eval()
                return
            else:
                encoder_class = get_class_from_dynamic_module(
                    "modeling_whisper.WhisperVQEncoder",
                    codec_path,
                    local_files_only=True,
                )
            configuration = encoder_class.config_class.from_pretrained(codec_path)
            encoder = encoder_class(configuration).to(device, torch.float32).eval()
            checkpoint = load_file(str(codec_directory / "model.safetensors"))
            missing, unexpected = encoder.load_state_dict(
                {
                    name.removeprefix("encoder."): tensor
                    for name, tensor in checkpoint.items()
                    if name.startswith("encoder.")
                    and name not in {"encoder.ema_count", "encoder.ema_weight"}
                },
                strict=False,
            )
            if [
                name for name in missing if "masked_spec_embed" not in name
            ] or unexpected:
                raise RuntimeError(
                    f"Codec encoder weights do not match: {missing}, {unexpected}"
                )
            else:
                pass
            self.encoder = encoder
            self.feature_frames_per_token: int = (
                encoder.conv1.stride[0]
                * encoder.conv2.stride[0]
                * configuration.pooling_kernel_size
            )
            self.feature_extractor: WhisperFeatureExtractor = (
                WhisperFeatureExtractor.from_pretrained(codec_path)
            )

    @torch.inference_mode()
    def encode_tokens(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        assert self.encoder is not None
        validate_resample_kernel(sample_rate, TOKEN_SAMPLE_RATE_HZ)
        samples_per_token = (
            self.feature_frames_per_token * self.feature_extractor.hop_length
        )
        max_samples = MAX_CONTEXT_TOKENS * samples_per_token
        if waveform.shape[-1] * TOKEN_SAMPLE_RATE_HZ > max_samples * sample_rate:
            raise RequestValidationError(
                "Speech input exceeds the model context length"
            )
        elif waveform.numel() == 0 or not torch.isfinite(waveform).all():
            raise RequestValidationError(
                "Speech input must contain finite, nonempty audio"
            )
        else:
            pass
        token_waveform = torchaudio.transforms.Resample(
            sample_rate, TOKEN_SAMPLE_RATE_HZ
        ).to(self.device)(waveform.to(self.device))
        tokens: list[torch.Tensor] = []
        for segment in token_waveform[0].split(
            MAX_REFERENCE_SECONDS * TOKEN_SAMPLE_RATE_HZ
        ):
            features = self.feature_extractor(
                [segment.cpu().numpy()],
                sampling_rate=TOKEN_SAMPLE_RATE_HZ,
                return_attention_mask=True,
                return_tensors="pt",
                device=self.device,
                padding="longest",
                pad_to_multiple_of=samples_per_token,
            ).to(self.device)
            encoded = self.encoder(
                input_features=features.input_features,
                attention_mask=features.attention_mask,
                return_dict=True,
                past_key_values=EncoderDecoderCache(DynamicCache(), DynamicCache()),
            )
            tokens.append(
                encoded.quantized_token_ids[0][
                    features.attention_mask[0, :: self.feature_frames_per_token].bool()
                ]
            )
        return torch.cat(tokens)

    @staticmethod
    def load_speech_audio(source: str) -> tuple[torch.Tensor, int]:
        """Load caller audio as one mono row at its own sample rate."""
        connector = copy(get_global_resource_connector())
        connector.reject_unsafe_remote_addresses = True
        scheme = urlparse(source).scheme
        if scheme in ("http", "https"):
            connector.assert_url_allowed(source)
        elif scheme not in ("", "file", "data"):
            raise ValueError(f"Unsupported audio URL scheme: {scheme}")
        elif scheme == "file" and connector.allowed_local_media_path is None:
            raise ValueError("Local file loading is disabled.")
        else:
            pass
        media_io = MossSpeechAudioBytes()
        encoded = (
            connector.load_resource(
                source,
                media_io,
                timeout=audio_request_timeout(),
                max_bytes=MAX_REFERENCE_AUDIO_BYTES,
            )
            if scheme
            else connector.load_local_path(source, media_io)
        )
        waveform, sample_rate = decode_audio(encoded, source_name="speech")
        return waveform.unsqueeze(0), sample_rate

    def encode_audio(self, source: str) -> list[int]:
        return self.encode_tokens(*self.load_speech_audio(source)).cpu().tolist()

    @torch.inference_mode()
    def encode_reference(
        self, reference_audio: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        reference_waveform, reference_sample_rate = self.load_speech_audio(
            reference_audio
        )
        validate_resample_kernel(reference_sample_rate, SAMPLE_RATE_HZ)
        validate_resample_kernel(reference_sample_rate, TOKEN_SAMPLE_RATE_HZ)
        if reference_waveform.shape[-1] > MAX_REFERENCE_SECONDS * reference_sample_rate:
            raise RequestValidationError(
                f"Reference audio must be at most {MAX_REFERENCE_SECONDS} seconds"
            )
        else:
            pass
        waveform = torchaudio.transforms.Resample(
            reference_sample_rate, SAMPLE_RATE_HZ
        )(reference_waveform)
        minimum_reference_samples = (
            self.feature_frames_per_token
            * self.feature_extractor.hop_length
            * SAMPLE_RATE_HZ
            // self.feature_extractor.sampling_rate
        )
        if waveform.shape[-1] < minimum_reference_samples:
            raise RequestValidationError(
                "Reference audio is too short for codec conditioning"
            )
        elif not torch.isfinite(waveform).all():
            raise RequestValidationError("Reference audio must contain finite samples")
        else:
            pass
        prompt_tokens = self.encode_tokens(reference_waveform, reference_sample_rate)
        return waveform, prompt_tokens.cpu()

    def voice_conditioning(
        self, waveform: torch.Tensor, prompt_tokens: torch.Tensor
    ) -> VoiceConditioning:
        assert self.decoder is not None
        prompt_mel = (
            self.decoder.feat_extractor(waveform)
            .squeeze(0)
            .transpose(0, 1)
            .unsqueeze(0)
        )
        prompt_code_count = min(prompt_mel.shape[1] // 4, prompt_tokens.numel())
        if prompt_code_count == 0:
            raise RequestValidationError(
                "Reference audio is too short for codec conditioning"
            )
        else:
            pass
        waveform_16khz = torchaudio.transforms.Resample(SAMPLE_RATE_HZ, 16000)(waveform)
        speaker_mel = kaldi.fbank(
            waveform_16khz, num_mel_bins=80, dither=0, sample_frequency=16000
        )
        speaker_mel -= speaker_mel.mean(dim=0, keepdim=True)
        speaker_encoder = self.decoder.campplus_session
        embedding = speaker_encoder.run(
            None,
            {speaker_encoder.get_inputs()[0].name: speaker_mel.unsqueeze(0).numpy()},
        )[0]
        return VoiceConditioning(
            prompt_token=prompt_tokens[:prompt_code_count]
            .unsqueeze(0)
            .to(self.device, torch.int32),
            prompt_feat=prompt_mel[:, : 4 * prompt_code_count, :].to(self.device),
            embedding=torch.from_numpy(np.asarray(embedding).flatten())
            .float()
            .unsqueeze(0)
            .to(self.device),
        )

    @torch.inference_mode()
    def decode(self, payload: StagePayload) -> StagePayload:
        state = MossSpeechState.from_dict(payload.data)
        if not state.audio_codes:
            raise RequestValidationError(
                "Generation ended before producing audio; increase max_new_tokens or retry"
            )
        else:
            pass
        assert self.decoder is not None
        with (
            codec_rng(self.device),
            torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=False,
                deterministic=True,
                allow_tf32=torch.backends.cudnn.allow_tf32,
            ),
        ):
            assert (
                state.reference_waveform is not None
                and state.reference_tokens is not None
            )
            voice = self.voice_conditioning(
                state.reference_waveform, state.reference_tokens
            )
            random.seed(state.effective_seed)
            np.random.seed(state.effective_seed % (1 << 32))
            torch.default_generator.manual_seed(state.effective_seed)
            if self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    torch.cuda.manual_seed(state.effective_seed)
            else:
                pass
            waveform, _ = self.decoder.token2wav(
                torch.tensor([state.audio_codes], dtype=torch.long, device=self.device),
                uuid=payload.request_id,
                **voice,
                finalize=True,
            )
            waveform = waveform.detach().cpu().reshape(-1)
        assert waveform.numel() and torch.isfinite(waveform).all()
        return StagePayload(
            payload.request_id,
            payload.request,
            {
                **audio_waveform_payload(
                    waveform, sample_rate=SAMPLE_RATE_HZ, modality="audio"
                ),
                "finish_reason": state.finish_reason,
                "usage": reply_usage(state),
            },
        )

    def close(self) -> None:
        self.decoder = None
        self.encoder = None
