# SPDX-License-Identifier: Apache-2.0
"""Load codec weights once and condition decoding on each request's reference audio."""

from __future__ import annotations

import random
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
from safetensors.torch import load_file
from transformers import (
    DynamicCache,
    EncoderDecoderCache,
    PreTrainedTokenizerBase,
    WhisperFeatureExtractor,
)
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from sglang_omni.models.moss_speech.request_builders import (
    MossSpeechState,
    RequestValidationError,
)
from sglang_omni.preprocessing.base import MediaIO
from sglang_omni.preprocessing.resource_connector import get_global_resource_connector
from sglang_omni.proto.request import StagePayload
from sglang_omni.serve.speech_limits import MAX_REFERENCE_AUDIO_BYTES
from sglang_omni.utils.audio import (
    audio_request_timeout,
    decode_audio,
    decode_audio_data_uri,
)

SAMPLE_RATE_HZ = 24000
MAX_REFERENCE_SECONDS = 30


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
        if waveform.numel() == 0 or not torch.isfinite(waveform).all():
            raise RequestValidationError(
                "Speech input must contain finite, nonempty audio"
            )
        else:
            pass
        token_waveform = torchaudio.transforms.Resample(sample_rate, 16000).to(
            self.device
        )(waveform.to(self.device))
        tokens: list[torch.Tensor] = []
        for segment in token_waveform[0].split(MAX_REFERENCE_SECONDS * 16000):
            features = self.feature_extractor(
                [segment.cpu().numpy()],
                sampling_rate=16000,
                return_attention_mask=True,
                return_tensors="pt",
                device=self.device,
                padding="longest",
                pad_to_multiple_of=self.feature_frames_per_token
                * self.feature_extractor.hop_length,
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
    def load_speech_audio(source: str, *, reference: bool) -> tuple[torch.Tensor, int]:
        connector = get_global_resource_connector()
        scheme = urlparse(source).scheme
        if scheme in ("http", "https"):
            if reference:
                connector = copy(connector)
                connector.reject_unsafe_remote_addresses = True
            else:
                pass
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
                max_bytes=MAX_REFERENCE_AUDIO_BYTES if reference else None,
            )
            if scheme
            else connector.load_local_path(source, media_io)
        )
        waveform, sample_rate = decode_audio(
            encoded,
            source_name="reference audio" if reference else "speech input",
            mono=False,
        )
        if reference and waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        else:
            pass
        return waveform, sample_rate

    def encode_audio(self, source: str) -> list[int]:
        waveform, sample_rate = self.load_speech_audio(source, reference=False)
        return self.encode_tokens(waveform[:1], sample_rate).cpu().tolist()

    @torch.inference_mode()
    def encode_reference(
        self, reference_audio: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        reference_waveform, reference_sample_rate = self.load_speech_audio(
            reference_audio, reference=True
        )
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
        elif (
            waveform.shape[-1] > MAX_REFERENCE_SECONDS * SAMPLE_RATE_HZ
            or not torch.isfinite(waveform).all()
        ):
            raise RequestValidationError(
                f"Reference audio must contain finite audio of at most {MAX_REFERENCE_SECONDS} seconds"
            )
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
    def decode(
        self, payload: StagePayload, *, tokenizer: PreTrainedTokenizerBase | None = None
    ) -> StagePayload:
        state = MossSpeechState.from_dict(payload.data)
        usage = {
            "prompt_tokens": state.prompt_token_count,
            "completion_tokens": state.completion_token_count,
            "total_tokens": state.prompt_token_count + state.completion_token_count,
        }
        if state.output_modality == "text":
            assert tokenizer is not None
            return StagePayload(
                payload.request_id,
                payload.request,
                {
                    "text": tokenizer.decode(
                        state.output_text_token_ids, skip_special_tokens=True
                    )
                    .replace("<|empty|>", ".")
                    .replace("<|end_empty|>", ":"),
                    "finish_reason": state.finish_reason,
                    "usage": usage,
                },
            )
        elif not state.audio_codes:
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
                "audio_data": waveform.tolist(),
                "sample_rate": SAMPLE_RATE_HZ,
                "finish_reason": state.finish_reason,
                "usage": usage,
            },
        )

    def close(self) -> None:
        self.decoder = None
        self.encoder = None
