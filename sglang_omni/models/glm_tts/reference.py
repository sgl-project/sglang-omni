# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The OpenAI Authors and The HuggingFace Inc. team. All rights reserved.
# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
# Copyright (c) 2025 Zhipu AI Inc (authors: CogAudio Group Members)
"""GLM-TTS reference speech conditioning for the language and acoustic models."""

import hashlib
from pathlib import Path

import onnxruntime
import torch
import torch.nn.functional as F
import torchaudio
from huggingface_hub import hf_hub_download
from librosa.filters import mel
from safetensors import safe_open
from torch import nn
from transformers import WhisperConfig, WhisperFeatureExtractor
from transformers.models.whisper.modeling_whisper import WhisperEncoderLayer

from sglang_omni.scheduling.reference_encoder import (
    KeyedReferenceEncodeHook,
    ReferenceEncodeService,
)
from sglang_omni.utils.audio import cached_resample, resample_kernel_elements

MAX_RESAMPLE_KERNEL_ELEMENTS = 1 << 20
# note (Haoyang Ping): CAM++ needs three filterbank frames for finite statistics, one 25 ms window and two 10 ms shifts.
MIN_REFERENCE_MS = 45


class WhisperVQEncoder(nn.Module):
    """Encode a single variable-length prompt up to the Whisper quantization layer."""

    def __init__(self, directory: Path, device: torch.device) -> None:
        super().__init__()
        config = WhisperConfig.from_pretrained(directory, attn_implementation="sdpa")
        self.block_frames: int = config.quantize_causal_block_size
        self.pool_frames: int = config.pooling_kernel_size
        with torch.device("meta"):
            self.conv1: nn.Conv1d = nn.Conv1d(
                config.num_mel_bins, config.d_model, 3, padding=1
            )
            self.conv2: nn.Conv1d = nn.Conv1d(
                config.d_model, config.d_model, 3, stride=2, padding=1
            )
            self.embed_positions: nn.Embedding = nn.Embedding(
                config.max_source_positions, config.d_model
            )
            self.layers: nn.ModuleList = nn.ModuleList(
                WhisperEncoderLayer(config) for _ in range(config.quantize_position)
            )
            self.codebook: nn.Embedding = nn.Embedding(
                config.quantize_vocab_size, config.d_model
            )
        with safe_open(directory / "model.safetensors", framework="pt") as checkpoint:
            weights = {
                name: checkpoint.get_tensor(f"model.encoder.{name}")
                for name in self.state_dict()
            }
            self.load_state_dict(weights, assign=True)
        self.requires_grad_(False).eval().to(device=device, dtype=torch.float32)
        self.register_buffer(
            "codebook_squared_norm",
            self.codebook.weight.square().sum(1),
            persistent=False,
        )

    def forward(
        self, input_features: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = F.gelu(self.conv1(input_features))
        hidden_states = F.gelu(self.conv2(hidden_states)).transpose(1, 2)
        frame_count = hidden_states.shape[1]
        hidden_states = hidden_states + self.embed_positions.weight[:frame_count]

        # note (Haoyang Ping): Each frame can see its entire block and earlier blocks, excluding padded keys.
        blocks = (
            torch.arange(frame_count, device=hidden_states.device) // self.block_frames
        )
        visible = (blocks[:, None] >= blocks[None, :]) & attention_mask[:, ::2].bool()
        mask = hidden_states.new_zeros(frame_count, frame_count)
        mask.masked_fill_(~visible, torch.finfo(mask.dtype).min)
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask=mask[None, None])

        pooled = F.avg_pool1d(hidden_states.transpose(1, 2), self.pool_frames)[0].T
        distances = torch.addmm(
            self.codebook_squared_norm + pooled.square().sum(1, keepdim=True),
            pooled,
            self.codebook.weight.T,
            alpha=-2.0,
        )
        return distances.argmin(dim=1)


ReferenceInput = tuple[torch.Tensor, int]
ReferenceFeatures = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def resolve_speaker_checkpoint(model_dir: str) -> Path:
    local = Path(model_dir) / "frontend" / "campplus.onnx"
    if local.is_file():
        return local
    else:
        checkpoint = Path(
            hf_hub_download(
                repo_id="FunAudioLLM/CosyVoice2-0.5B",
                filename="campplus.onnx",
                revision="eec1ae6c79877dbd9379285cf8789c9e0879293d",
            )
        )
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73":
        raise ValueError("Unexpected SHA-256 for downloaded campplus.onnx")
    else:
        return checkpoint


class GlmTtsReference(
    KeyedReferenceEncodeHook[ReferenceInput, ReferenceFeatures, ReferenceFeatures]
):
    """Extract speech tokens, 24 kHz prompt mel frames and a raw CAM++ speaker embedding."""

    def __init__(self, model_dir: str, device: torch.device) -> None:
        speaker_checkpoint = resolve_speaker_checkpoint(model_dir)
        self.model_id = model_dir
        self.model_revision = ""
        self.encoder_id = "glm_tts_whisper_vq_campplus"
        self.encoder_config_hash = "v1"
        self.artifact_kind = "prompt_codes_mel_speaker"
        self.service = ReferenceEncodeService(self)
        self.device: torch.device = device
        tokenizer_dir = Path(model_dir) / "speech_tokenizer"
        self.encoder: WhisperVQEncoder = WhisperVQEncoder(tokenizer_dir, device)
        self.extractor: WhisperFeatureExtractor = (
            WhisperFeatureExtractor.from_pretrained(tokenizer_dir)
        )
        self.mel_filters: torch.Tensor = torch.from_numpy(
            mel(sr=24000, n_fft=1920, n_mels=80, fmax=8000)
        ).to(device)
        self.window: torch.Tensor = torch.hann_window(1920, dtype=torch.float32).to(
            device
        )
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        self.speaker: onnxruntime.InferenceSession = onnxruntime.InferenceSession(
            str(speaker_checkpoint),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    @torch.inference_mode()
    def encode(
        self, waveform: torch.Tensor, sample_rate: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.ndim != 2 or waveform.shape[0] == 0:
            raise ValueError(
                "GLM-TTS request: expected reference audio with shape [samples] or [channels, samples]"
            )
        else:
            pass
        if sample_rate <= 0:
            raise ValueError(
                "GLM-TTS request: reference audio must have a positive sample rate"
            )
        elif (
            waveform.shape[1] * 1000 < sample_rate * MIN_REFERENCE_MS
            or waveform.shape[1] > 30 * sample_rate
        ):
            raise ValueError(
                f"GLM-TTS request: expected {MIN_REFERENCE_MS} ms to 30 s of reference audio"
            )
        elif any(
            resample_kernel_elements(sample_rate, target_rate)
            > MAX_RESAMPLE_KERNEL_ELEMENTS
            for target_rate in (16000, 24000)
        ):
            raise ValueError(
                f"GLM-TTS request: reference audio at {sample_rate} Hz requires an oversized resampling kernel"
            )
        elif not torch.isfinite(waveform).all():
            raise ValueError(
                "GLM-TTS request: reference audio must contain only finite samples"
            )
        else:
            pass
        return self.service.get_or_encode(
            (waveform.to("cpu", torch.float32).contiguous(), sample_rate)
        )

    def input_key(self, item: ReferenceInput) -> str:
        waveform, rate = item
        digest = hashlib.sha256(waveform.numpy()).hexdigest()
        return f"{rate}:{waveform.size(0)}:{digest}"

    def store_artifact(self, artifact: ReferenceFeatures) -> ReferenceFeatures:
        codes, frames, speaker = artifact
        return codes.cpu(), frames.cpu(), speaker.cpu()

    def load_artifact(self, stored: ReferenceFeatures) -> ReferenceFeatures:
        codes, frames, speaker = stored
        return codes.clone(), frames.clone(), speaker.clone()

    @torch.inference_mode()
    def encode_one(self, item: ReferenceInput) -> ReferenceFeatures:
        waveform, sample_rate = item
        waveform = waveform.to(self.device)
        # note (Haoyang Ping): Whisper uses the first channel, while the acoustic model and speaker encoder use the channel mean.
        speech_16khz = cached_resample(waveform[0], sample_rate, 16000, None)
        features = self.extractor(
            speech_16khz.cpu().numpy(),
            sampling_rate=16000,
            device=str(self.device),
            padding="longest",
            pad_to_multiple_of=self.extractor.hop_length * 2 * self.encoder.pool_frames,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(self.device)
        speech_tokens = self.encoder(features.input_features, features.attention_mask)

        if waveform.shape[0] == 1:
            mono = waveform[0]
            speaker_16khz = speech_16khz
        else:
            mono = waveform.mean(dim=0)
            speaker_16khz = cached_resample(mono, sample_rate, 16000, None)
        audio_24khz = cached_resample(mono, sample_rate, 24000, None)
        spectrum = torch.stft(
            F.pad(audio_24khz[None], (720, 720), mode="reflect"),
            n_fft=1920,
            hop_length=480,
            window=self.window,
            center=False,
            return_complex=True,
        )
        magnitudes = (torch.view_as_real(spectrum).square().sum(-1) + 1e-9).sqrt()
        prompt_mel = (self.mel_filters @ magnitudes[0]).clamp_min(1e-5).log().T

        filterbank = torchaudio.compliance.kaldi.fbank(
            speaker_16khz[None], num_mel_bins=80, dither=0, sample_frequency=16000
        )
        filterbank -= filterbank.mean(dim=0, keepdim=True)
        speaker_embedding = self.speaker.run(
            None, {self.speaker.get_inputs()[0].name: filterbank[None].cpu().numpy()}
        )[0]
        speaker = torch.from_numpy(speaker_embedding.reshape(-1))
        if not torch.isfinite(speaker).all() or not torch.isfinite(prompt_mel).all():
            raise ValueError("GLM-TTS request: nonfinite reference features")
        else:
            return speech_tokens, prompt_mel.contiguous(), speaker
