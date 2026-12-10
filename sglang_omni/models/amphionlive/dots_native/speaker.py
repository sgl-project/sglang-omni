# SPDX-License-Identifier: Apache-2.0
"""Self-contained CAM++ speaker encoder, voice cloning cache, lead trimmer, and number normalizer."""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.compliance.kaldi as kaldi
import torchaudio.functional as audio_functional
from safetensors.torch import load_file

from sglang_omni.models.amphionlive.dots_native.config import (
    DEFAULT_SPEAKER_SCALE,
    DOTS_SAMPLE_RATE_HZ,
    SPEAKER_SAMPLE_RATE_HZ,
)

SPEAKER_FBANK_N_MELS = 80
VOICE_CLONE_MIN_SECONDS = 1.5
VOICE_CLONE_MAX_SECONDS = 12.0
VOICE_CLONE_MIN_RMS = 0.005
LEAD_SILENCE_THRESHOLD = 0.002
LEAD_PREROLL_DIVISOR = 50
PCM16_INPUT_SCALE = 32768.0

CJK_PATTERN = re.compile(r"[\u3400-\u9fff]")
NUMBER_PATTERN = re.compile(
    r"(?P<cur>[$\u20ac\u00a3\u00a5])?(?P<num>\d+(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<scale> (?:thousand|million|billion|trillion)\b)?"
    r"(?:(?P<time>:\d{2})|(?P<ord>st|nd|rd|th)\b|(?P<pct>\s?%)|(?P<deg>\s?\u00b0\s?[CF])\b)?"
)
RANGE_PATTERN = re.compile(r"\s?[-\u2013~]\s?(?=[$\u20ac\u00a3\u00a5]?\d)")
GROWING_TAIL_PATTERN = re.compile(
    r"(?:[$\u20ac\u00a3\u00a5]?\d[\d,.:]*(?:\s?[-\u2013~]\s?[$\u20ac\u00a3\u00a5]?[\d,.:]*)?(?:\s?\u00b0\s?[CF]?)?|[$\u20ac\u00a3\u00a5])$"
)
SCALE_TAIL_PATTERN = re.compile(r"[$\u20ac\u00a3\u00a5]?\d[\d,.]* ([a-z]{0,9})$")
SCALE_WORDS = ("thousand", "million", "billion", "trillion")

EN_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
EN_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
EN_SCALES = (
    (10**12, "trillion"),
    (10**9, "billion"),
    (10**6, "million"),
    (1000, "thousand"),
)
EN_ORDINALS = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}
EN_CURRENCIES = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "\u20ac": ("euro", "euros", "cent", "cents"),
    "\u00a3": ("pound", "pounds", "penny", "pence"),
    "\u00a5": ("yuan", "yuan", "fen", "fen"),
}
ZH_DIGITS = "\u96f6\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d"
ZH_CURRENCIES = {
    "$": "\u7f8e\u5143",
    "\u20ac": "\u6b27\u5143",
    "\u00a3": "\u82f1\u9551",
    "\u00a5": "\u5143",
}
ZH_TWO_CLASSIFIERS = "\u4e2a\u53ea\u4ef6\u4f4d\u6761\u6b21\u5929\u5e74\u6708\u5c81\u672c\u53f0\u5f20\u8f86"


def high_quality_resample(
    waveform: torch.Tensor, orig_sample_rate: int, target_sample_rate: int
) -> torch.Tensor:
    if orig_sample_rate == target_sample_rate:
        return waveform
    else:
        return audio_functional.resample(
            waveform,
            orig_freq=orig_sample_rate,
            new_freq=target_sample_rate,
            lowpass_filter_width=64,
            rolloff=0.95,
            resampling_method="sinc_interp_kaiser",
        )


def extract_speaker_fbank(
    waveform: torch.Tensor, sample_rate: int = SPEAKER_SAMPLE_RATE_HZ
) -> torch.Tensor:
    resampled = high_quality_resample(waveform, sample_rate, SPEAKER_SAMPLE_RATE_HZ)
    if resampled.ndim == 1:
        mono_batch = resampled.unsqueeze(0)
    elif resampled.ndim == 2:
        mono_batch = resampled if resampled.size(0) == 1 else resampled[0:1, :]
    else:
        raise ValueError(
            f"Speaker fbank expects 1D or 2D waveform, got {tuple(resampled.shape)}"
        )
    features = kaldi.fbank(
        mono_batch,
        num_mel_bins=SPEAKER_FBANK_N_MELS,
        sample_frequency=SPEAKER_SAMPLE_RATE_HZ,
        dither=0.0,
    )
    return features - features.mean(dim=0, keepdim=True)


def build_campplus_nonlinear(config_spec: str, channels: int) -> nn.Sequential:
    nonlinear = nn.Sequential()
    for token in config_spec.split("-"):
        if token == "relu":
            nonlinear.add_module("relu", nn.ReLU(inplace=True))
        elif token == "prelu":
            nonlinear.add_module("prelu", nn.PReLU(channels))
        elif token == "batchnorm":
            nonlinear.add_module("batchnorm", nn.BatchNorm1d(channels))
        elif token == "batchnorm_":
            nonlinear.add_module("batchnorm", nn.BatchNorm1d(channels, affine=False))
        else:
            raise ValueError(f"Unexpected CAM++ nonlinear spec token: {token}")
    return nonlinear


class StatsPool(nn.Module):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        mean = features.mean(dim=-1)
        std = features.std(dim=-1, unbiased=True)
        return torch.cat([mean, std], dim=-1)


class TdnnLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = -1,
        dilation: int = 1,
        bias: bool = False,
        config_spec: str = "batchnorm-relu",
    ) -> None:
        super().__init__()
        if padding < 0:
            assert kernel_size % 2 == 1
            padding = (kernel_size - 1) // 2 * dilation
        else:
            pass
        self.linear = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
        )
        self.nonlinear = build_campplus_nonlinear(config_spec, out_channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.nonlinear(self.linear(features))


class CamLayer(nn.Module):
    def __init__(
        self,
        bn_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
        dilation: int,
        bias: bool,
        reduction: int = 2,
    ) -> None:
        super().__init__()
        self.linear_local = nn.Conv1d(
            bn_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
        )
        self.linear1 = nn.Conv1d(bn_channels, bn_channels // reduction, 1)
        self.relu = nn.ReLU(inplace=True)
        self.linear2 = nn.Conv1d(bn_channels // reduction, out_channels, 1)
        self.sigmoid = nn.Sigmoid()

    def segment_pooling(
        self, features: torch.Tensor, segment_length: int = 100
    ) -> torch.Tensor:
        pooled = F.avg_pool1d(
            features,
            kernel_size=segment_length,
            stride=segment_length,
            ceil_mode=True,
        )
        shape = pooled.shape
        expanded = (
            pooled.unsqueeze(-1).expand(*shape, segment_length).reshape(*shape[:-1], -1)
        )
        return expanded[..., : features.shape[-1]]

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        local = self.linear_local(features)
        context = features.mean(-1, keepdim=True) + self.segment_pooling(features)
        gate = self.sigmoid(self.linear2(self.relu(self.linear1(context))))
        return local * gate


class CamDenseTdnnLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bn_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = False,
        config_spec: str = "batchnorm-relu",
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1
        padding = (kernel_size - 1) // 2 * dilation
        self.nonlinear1 = build_campplus_nonlinear(config_spec, in_channels)
        self.linear1 = nn.Conv1d(in_channels, bn_channels, 1, bias=False)
        self.nonlinear2 = build_campplus_nonlinear(config_spec, bn_channels)
        self.cam_layer = CamLayer(
            bn_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        bottleneck = self.linear1(self.nonlinear1(features))
        return self.cam_layer(self.nonlinear2(bottleneck))


class CamDenseTdnnBlock(nn.ModuleList):
    def __init__(
        self,
        num_layers: int,
        in_channels: int,
        out_channels: int,
        bn_channels: int,
        kernel_size: int,
        dilation: int = 1,
        config_spec: str = "batchnorm-relu",
    ) -> None:
        super().__init__()
        for layer_index in range(num_layers):
            layer = CamDenseTdnnLayer(
                in_channels=in_channels + layer_index * out_channels,
                out_channels=out_channels,
                bn_channels=bn_channels,
                kernel_size=kernel_size,
                dilation=dilation,
                config_spec=config_spec,
            )
            self.add_module(f"tdnnd{layer_index + 1}", layer)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = features
        for layer in self:
            hidden = torch.cat([hidden, layer(hidden)], dim=1)
        return hidden


class TransitLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bias: bool = False,
        config_spec: str = "batchnorm-relu",
    ) -> None:
        super().__init__()
        self.nonlinear = build_campplus_nonlinear(config_spec, in_channels)
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(self.nonlinear(features))


class DenseLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bias: bool = False,
        config_spec: str = "batchnorm_",
    ) -> None:
        super().__init__()
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=bias)
        self.nonlinear = build_campplus_nonlinear(config_spec, out_channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 2:
            projected = self.linear(features.unsqueeze(-1)).squeeze(-1)
        else:
            projected = self.linear(features)
        return self.nonlinear(projected)


class BasicResBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=(stride, 1), padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=(stride, 1),
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )
        else:
            self.shortcut = nn.Sequential()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.bn1(self.conv1(features)))
        hidden = self.bn2(self.conv2(hidden))
        return F.relu(hidden + self.shortcut(features))


class FcmFrontend(nn.Module):
    def __init__(
        self,
        num_blocks: tuple[int, int] = (2, 2),
        channels: int = 32,
        feature_dim: int = SPEAKER_FBANK_N_MELS,
    ) -> None:
        super().__init__()
        self.in_planes = channels
        self.conv1 = nn.Conv2d(
            1, channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.layer1 = self.build_stage(channels, num_blocks[0], stride=2)
        self.layer2 = self.build_stage(channels, num_blocks[1], stride=2)
        self.conv2 = nn.Conv2d(
            channels, channels, kernel_size=3, stride=(2, 1), padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(channels)
        self.out_channels = channels * (feature_dim // 8)

    def build_stage(self, planes: int, block_count: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (block_count - 1)
        blocks: list[nn.Module] = []
        for block_stride in strides:
            blocks.append(BasicResBlock(self.in_planes, planes, block_stride))
            self.in_planes = planes * BasicResBlock.expansion
        return nn.Sequential(*blocks)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.bn1(self.conv1(features.unsqueeze(1))))
        hidden = self.layer2(self.layer1(hidden))
        hidden = F.relu(self.bn2(self.conv2(hidden)))
        return hidden.reshape(
            hidden.shape[0], hidden.shape[1] * hidden.shape[2], hidden.shape[3]
        )


class CamPlusModel(nn.Module):
    """3D-Speaker CAM++ embedding model matching speaker_encoder.safetensors under model.*."""

    TDNN_KERNEL_SIZE = 5
    TDNN_STRIDE = 2
    TDNN_PADDING = 2

    def __init__(
        self,
        feature_dim: int = SPEAKER_FBANK_N_MELS,
        embedding_size: int = 512,
        growth_rate: int = 32,
        bn_size: int = 4,
        init_channels: int = 128,
        config_spec: str = "batchnorm-relu",
    ) -> None:
        super().__init__()
        self.head = FcmFrontend(feature_dim=feature_dim)
        channels = self.head.out_channels
        self.xvector = nn.Sequential(
            OrderedDict(
                [
                    (
                        "tdnn",
                        TdnnLayer(
                            channels,
                            init_channels,
                            self.TDNN_KERNEL_SIZE,
                            stride=self.TDNN_STRIDE,
                            dilation=1,
                            padding=-1,
                            config_spec=config_spec,
                        ),
                    )
                ]
            )
        )
        channels = init_channels
        for block_index, (num_layers, kernel_size, dilation) in enumerate(
            zip((12, 24, 16), (3, 3, 3), (1, 2, 2), strict=True)
        ):
            block = CamDenseTdnnBlock(
                num_layers=num_layers,
                in_channels=channels,
                out_channels=growth_rate,
                bn_channels=bn_size * growth_rate,
                kernel_size=kernel_size,
                dilation=dilation,
                config_spec=config_spec,
            )
            self.xvector.add_module(f"block{block_index + 1}", block)
            channels = channels + num_layers * growth_rate
            self.xvector.add_module(
                f"transit{block_index + 1}",
                TransitLayer(
                    channels, channels // 2, bias=False, config_spec=config_spec
                ),
            )
            channels //= 2
        self.xvector.add_module(
            "out_nonlinear", build_campplus_nonlinear(config_spec, channels)
        )
        self.xvector.add_module("stats", StatsPool())
        self.xvector.add_module(
            "dense", DenseLayer(channels * 2, embedding_size, config_spec="batchnorm_")
        )

    def masked_stats_pooling(
        self, features: torch.Tensor, lengths: torch.Tensor, eps: float = 1e-2
    ) -> torch.Tensor:
        max_len = features.size(-1)
        clamped = lengths.to(device=features.device, dtype=torch.long).clamp(
            min=1, max=max_len
        )
        mask = (
            (
                torch.arange(max_len, device=features.device).unsqueeze(0)
                < clamped.unsqueeze(1)
            )
            .unsqueeze(1)
            .to(dtype=features.dtype)
        )
        denom = clamped.to(dtype=features.dtype).view(-1, 1).clamp_min(1.0)
        mean = (features * mask).sum(dim=-1) / denom
        centered = (features - mean.unsqueeze(-1)) * mask
        var_denom = (clamped - 1).clamp_min(1).to(dtype=features.dtype).view(-1, 1)
        variance = centered.pow(2).sum(dim=-1) / var_denom
        std = torch.sqrt(variance.clamp_min(eps))
        return torch.cat([mean, std], dim=1)

    def forward(
        self, fbank: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        hidden = self.head(fbank.permute(0, 2, 1))
        if lengths is not None:
            lengths = lengths.to(device=hidden.device, dtype=torch.long).clamp(min=1)
        else:
            pass
        for name, module in self.xvector.named_children():
            if name == "stats":
                if lengths is not None:
                    hidden = self.masked_stats_pooling(hidden, lengths)
                else:
                    hidden = module(hidden)
            else:
                hidden = module(hidden)
                if name == "tdnn" and lengths is not None:
                    lengths = (
                        torch.div(
                            lengths
                            + 2 * self.TDNN_PADDING
                            - (self.TDNN_KERNEL_SIZE - 1)
                            - 1,
                            self.TDNN_STRIDE,
                            rounding_mode="floor",
                        )
                        + 1
                    )
                else:
                    pass
        return hidden


class CamPlusSpeakerEncoder(nn.Module):
    """Speaker embedding extractor matching speaker_encoder.safetensors keys."""

    def __init__(
        self,
        sample_rate: int = DOTS_SAMPLE_RATE_HZ,
        embedding_size: int = 512,
        max_audio_seconds: float = 10.0,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.max_audio_seconds = float(max_audio_seconds)
        self.model = CamPlusModel(
            feature_dim=SPEAKER_FBANK_N_MELS, embedding_size=embedding_size
        )
        if sample_rate != SPEAKER_SAMPLE_RATE_HZ:
            self.resample: torchaudio.transforms.Resample | None = (
                torchaudio.transforms.Resample(
                    orig_freq=sample_rate, new_freq=SPEAKER_SAMPLE_RATE_HZ
                )
            )
        else:
            self.resample = None

    @torch.inference_mode()
    @torch.autocast(enabled=False, device_type="cuda")
    def forward(self, audio_waveform: torch.Tensor) -> torch.Tensor:
        """Extract 512-dim speaker embedding from [batch, samples] mono audio at self.sample_rate."""
        self.model.eval()
        waveform = audio_waveform.float()
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.ndim == 3:
            waveform = waveform[:, 0]
        else:
            pass
        if self.max_audio_seconds > 0.0:
            max_samples = round(self.sample_rate * self.max_audio_seconds)
            if waveform.size(-1) > max_samples:
                waveform = waveform[:, :max_samples]
            else:
                pass
        else:
            pass
        if self.resample is not None:
            waveform = self.resample(waveform)
        else:
            pass
        waveform_cpu = waveform.detach().cpu()
        features = [
            extract_speaker_fbank(
                waveform_cpu[index], sample_rate=SPEAKER_SAMPLE_RATE_HZ
            )
            for index in range(waveform_cpu.size(0))
        ]
        lengths = torch.tensor(
            [feature.size(0) for feature in features],
            device=waveform.device,
            dtype=torch.long,
        )
        fbank = nn.utils.rnn.pad_sequence(
            features, batch_first=True, padding_value=0.0
        ).to(device=waveform.device, dtype=torch.float32)
        return self.model(fbank, lengths=lengths)


def load_speaker_encoder(
    speaker_weights_path: Path,
    *,
    sample_rate: int = DOTS_SAMPLE_RATE_HZ,
    embedding_size: int = 512,
    max_audio_seconds: float = 10.0,
    device: torch.device,
) -> CamPlusSpeakerEncoder:
    encoder = CamPlusSpeakerEncoder(
        sample_rate=sample_rate,
        embedding_size=embedding_size,
        max_audio_seconds=max_audio_seconds,
    )
    state_dict = load_file(str(speaker_weights_path), device="cpu")
    encoder.load_state_dict(state_dict, strict=True)
    return encoder.to(device=device, dtype=torch.float32).eval()


def load_reference_waveform_16k(audio_path: Path) -> torch.Tensor:
    audio_array, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    mono = torch.from_numpy(audio_array.mean(axis=1)).contiguous()
    return high_quality_resample(
        mono.unsqueeze(0), int(sample_rate), SPEAKER_SAMPLE_RATE_HZ
    )[0]


def decode_voice_clone_pcm16(
    voice_sample: bytes | str,
) -> tuple[torch.Tensor, str]:
    """Validate raw or base64 16 kHz mono PCM16 voice clone sample and return (waveform_16k, sha256)."""
    if isinstance(voice_sample, str):
        try:
            raw_bytes = base64.b64decode(voice_sample, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("voice_sample is not valid base64") from exc
    else:
        raw_bytes = voice_sample
    if len(raw_bytes) == 0 or len(raw_bytes) % 2 != 0:
        raise ValueError("voice_sample must contain complete 16-bit PCM samples")
    else:
        pass
    pcm = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / PCM16_INPUT_SCALE
    duration_seconds = len(pcm) / SPEAKER_SAMPLE_RATE_HZ
    if not VOICE_CLONE_MIN_SECONDS <= duration_seconds <= VOICE_CLONE_MAX_SECONDS:
        raise ValueError(
            f"Voice sample duration {duration_seconds:.2f}s outside "
            f"[{VOICE_CLONE_MIN_SECONDS}, {VOICE_CLONE_MAX_SECONDS}]s"
        )
    else:
        pass
    rms = float(np.sqrt(np.mean(pcm**2)))
    if rms < VOICE_CLONE_MIN_RMS:
        raise ValueError(f"Voice sample is too quiet (rms={rms:.5f})")
    else:
        pass
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return torch.from_numpy(pcm.copy()), digest


class VoiceConditioningCache:
    """Caches 1024-dim speaker conditioning tensors for named voices, WAV paths, and PCM16 clones."""

    def __init__(
        self,
        speaker_encoder: CamPlusSpeakerEncoder,
        xvec_proj: nn.Module,
        *,
        voices_dir: Path | None,
        device: torch.device,
        dtype: torch.dtype,
        speaker_scale: float = DEFAULT_SPEAKER_SCALE,
    ) -> None:
        self.speaker_encoder = speaker_encoder
        self.xvec_proj = xvec_proj
        self.voices_dir = voices_dir
        self.device = device
        self.dtype = dtype
        self.speaker_scale = float(speaker_scale)
        self.entries: dict[str, torch.Tensor] = {}

    def resolve_voice_path(self, voice_name_or_path: str) -> Path:
        direct_path = Path(voice_name_or_path)
        if direct_path.is_file():
            return direct_path
        else:
            pass
        if self.voices_dir is None or not self.voices_dir.is_dir():
            raise FileNotFoundError(
                f"Voice {voice_name_or_path!r} not found and no voices_dir configured"
            )
        else:
            pass
        normalized = voice_name_or_path.strip().lower()
        candidates = (
            self.voices_dir / f"{normalized}_en_ref_16k.wav",
            self.voices_dir / f"{normalized}_ref_16k.wav",
            self.voices_dir / f"{normalized}.wav",
            self.voices_dir / voice_name_or_path,
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
            else:
                pass
        raise FileNotFoundError(
            f"Unknown voice {voice_name_or_path!r} in {self.voices_dir}"
        )

    @torch.inference_mode()
    def condition_from_waveform_16k(self, waveform_16k: torch.Tensor) -> torch.Tensor:
        waveform_48k = high_quality_resample(
            waveform_16k.unsqueeze(0).float(),
            SPEAKER_SAMPLE_RATE_HZ,
            DOTS_SAMPLE_RATE_HZ,
        ).to(self.device)
        speaker_embedding = self.speaker_encoder(waveform_48k)
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.dtype,
            enabled=self.device.type == "cuda",
        ):
            projected = self.xvec_proj(speaker_embedding * self.speaker_scale)
        return projected.to(device=self.device, dtype=self.dtype).detach()

    def get_voice_conditioning(
        self,
        voice: str,
        voice_sample_pcm16: bytes | str | None = None,
    ) -> torch.Tensor:
        if voice_sample_pcm16 is not None:
            waveform_16k, digest = decode_voice_clone_pcm16(voice_sample_pcm16)
            reference_key = f"clone:{digest}"
            cached = self.entries.get(reference_key)
            if cached is not None:
                return cached
            else:
                conditioning = self.condition_from_waveform_16k(waveform_16k)
                self.entries[reference_key] = conditioning
                return conditioning
        else:
            resolved_path = self.resolve_voice_path(voice)
            reference_key = f"file:{resolved_path.resolve()}"
            cached = self.entries.get(reference_key)
            if cached is not None:
                return cached
            else:
                waveform_16k = load_reference_waveform_16k(resolved_path)
                conditioning = self.condition_from_waveform_16k(waveform_16k)
                self.entries[reference_key] = conditioning
                return conditioning


@dataclass(kw_only=True)
class LeadSilenceTrimmer:
    """Drops up to budget_samples of near-silence before a reply's first voiced sample."""

    budget_samples: int
    sample_rate_hz: int = DOTS_SAMPLE_RATE_HZ
    trimmed_samples: int = 0
    is_voiced: bool = False

    def trim(self, waveform: torch.Tensor) -> torch.Tensor | None:
        if self.budget_samples <= 0 or self.is_voiced:
            return waveform
        else:
            pass
        remaining_budget = self.budget_samples - self.trimmed_samples
        loud_indices = (waveform.abs() > LEAD_SILENCE_THRESHOLD).nonzero(as_tuple=False)
        if loud_indices.numel() == 0 and waveform.numel() <= remaining_budget:
            self.trimmed_samples += waveform.numel()
            return None
        else:
            pass
        if loud_indices.numel() > 0:
            first_loud = int(loud_indices[0, 0].item())
            preroll = self.sample_rate_hz // LEAD_PREROLL_DIVISOR
            cut_samples = max(0, min(first_loud - preroll, remaining_budget))
        else:
            cut_samples = 0
        self.trimmed_samples += cut_samples
        self.is_voiced = True
        return waveform[cut_samples:]


def english_int_to_words(number: int) -> str:
    if number < 20:
        return EN_ONES[number]
    elif number < 100:
        remainder = number % 10
        if remainder == 0:
            return EN_TENS[number // 10]
        else:
            return f"{EN_TENS[number // 10]}-{EN_ONES[remainder]}"
    elif number < 1000:
        remainder = number % 100
        if remainder == 0:
            return f"{EN_ONES[number // 100]} hundred"
        else:
            return f"{EN_ONES[number // 100]} hundred {english_int_to_words(remainder)}"
    else:
        for scale_value, scale_name in EN_SCALES:
            if number >= scale_value:
                remainder = number % scale_value
                prefix = f"{english_int_to_words(number // scale_value)} {scale_name}"
                if remainder == 0:
                    return prefix
                else:
                    return f"{prefix} {english_int_to_words(remainder)}"
            else:
                pass
        raise ValueError(f"Unsupported integer magnitude: {number}")


def english_year_to_words(year: int) -> str:
    if 2000 <= year <= 2009:
        if year == 2000:
            return "two thousand"
        else:
            return f"two thousand {EN_ONES[year - 2000]}"
    else:
        high_pair, low_pair = divmod(year, 100)
        high_words = english_int_to_words(high_pair)
        if low_pair == 0:
            return f"{high_words} hundred"
        elif low_pair < 10:
            return f"{high_words} oh {EN_ONES[low_pair]}"
        else:
            return f"{high_words} {english_int_to_words(low_pair)}"


def english_ordinal_to_words(number: int) -> str:
    words = english_int_to_words(number)
    head, _, last = words.rpartition(" ")
    last_head, dash, last_tail = last.rpartition("-")
    base_word = last_tail if dash else last
    irregular = EN_ORDINALS.get(base_word)
    if irregular is not None:
        ordinal_word = irregular
    elif base_word.endswith("y"):
        ordinal_word = f"{base_word[:-1]}ieth"
    else:
        ordinal_word = f"{base_word}th"
    final_last = f"{last_head}-{ordinal_word}" if dash else ordinal_word
    if head:
        return f"{head} {final_last}"
    else:
        return final_last


def english_digits_to_words(digits: str) -> str:
    return " ".join(EN_ONES[int(char)] for char in digits)


def english_number_to_words(raw_number: str, *, allow_year: bool) -> str:
    whole, _, fraction = raw_number.replace(",", "").partition(".")
    if len(whole) > 15:
        return english_digits_to_words(whole)
    else:
        pass
    if (
        allow_year
        and not fraction
        and "," not in raw_number
        and len(whole) == 4
        and 1100 <= int(whole) <= 2099
    ):
        words = english_year_to_words(int(whole))
    else:
        words = english_int_to_words(int(whole))
    if fraction:
        return f"{words} point {english_digits_to_words(fraction)}"
    else:
        return words


def chinese_chunk_below_10k(chunk: int) -> str:
    units = ("", "\u5341", "\u767e", "\u5343")
    output = ""
    pending_zero = False
    for power in range(3, -1, -1):
        digit = (chunk // (10**power)) % 10
        if digit != 0:
            if pending_zero and output:
                output += "\u96f6"
            else:
                pass
            output += ZH_DIGITS[digit] + units[power]
            pending_zero = False
        else:
            pending_zero = True
    return output


def chinese_int_to_words(number: int) -> str:
    if number == 0:
        return "\u96f6"
    else:
        pass
    parts: list[str] = []
    big_units = ("", "\u4e07", "\u4ebf", "\u4e07\u4ebf")
    unit_index = 0
    remaining = number
    while remaining > 0:
        remaining, chunk = divmod(remaining, 10000)
        if chunk != 0:
            chunk_text = chinese_chunk_below_10k(chunk)
            if parts and chunk < 1000:
                chunk_text = "\u96f6" + chunk_text
            else:
                pass
            parts.append(chunk_text + big_units[unit_index])
        elif parts and not parts[-1].startswith("\u96f6"):
            parts.append("\u96f6")
        else:
            pass
        unit_index += 1
    text = "".join(reversed(parts)).rstrip("\u96f6")
    if text.startswith("\u4e00\u5341"):
        return text[1:]
    else:
        return text


def chinese_number_to_words(raw_number: str, following_text: str) -> str:
    whole, _, fraction = raw_number.replace(",", "").partition(".")
    if following_text.startswith("\u5e74") and len(whole) == 4 and not fraction:
        return "".join(ZH_DIGITS[int(char)] for char in whole)
    else:
        pass
    if len(whole) > 12 or (
        len(whole) >= 7
        and whole.startswith("1")
        and not fraction
        and "," not in raw_number
    ):
        return "".join(ZH_DIGITS[int(char)] for char in whole)
    else:
        pass
    if len(whole) < 16:
        words = chinese_int_to_words(int(whole))
    else:
        words = "".join(ZH_DIGITS[int(char)] for char in whole)
    if whole == "2" and not fraction and following_text[:1] in ZH_TWO_CLASSIFIERS:
        words = "\u4e24"
    else:
        pass
    if fraction:
        frac_words = "".join(ZH_DIGITS[int(char)] for char in fraction)
        return f"{words}\u70b9{frac_words}"
    else:
        return words


def format_matched_number(
    match: re.Match[str], full_text: str, is_chinese: bool
) -> str:
    currency = match.group("cur")
    raw_number = match.group("num")
    following_text = full_text[match.end() : match.end() + 2]
    if is_chinese:
        words = chinese_number_to_words(raw_number, following_text)
        if match.group("pct"):
            return f"\u767e\u5206\u4e4b{words}"
        elif match.group("time"):
            minutes = int(match.group("time")[1:])
            if minutes == 0:
                return f"{words}\u70b9"
            elif minutes < 10:
                return f"{words}\u70b9\u96f6{chinese_int_to_words(minutes)}\u5206"
            else:
                return f"{words}\u70b9{chinese_int_to_words(minutes)}\u5206"
        elif match.group("deg"):
            unit = (
                "\u6444\u6c0f\u5ea6"
                if match.group("deg").strip().endswith("C")
                else "\u534e\u6c0f\u5ea6"
            )
            return f"{words}{unit}"
        else:
            suffix = ZH_CURRENCIES[currency] if currency else ""
            return f"{words}{suffix}"
    else:
        if match.group("time"):
            hours = int(raw_number.replace(",", "").split(".")[0])
            minutes = int(match.group("time")[1:])
            hour_words = english_int_to_words(hours)
            if minutes == 0:
                return hour_words
            elif minutes < 10:
                return f"{hour_words} oh {EN_ONES[minutes]}"
            else:
                return f"{hour_words} {english_int_to_words(minutes)}"
        elif match.group("ord"):
            return english_ordinal_to_words(int(raw_number.replace(",", "")))
        else:
            pass
        scale = match.group("scale") or ""
        if currency and scale:
            num_words = english_number_to_words(raw_number, allow_year=False)
            return f"{num_words}{scale} {EN_CURRENCIES[currency][1]}"
        elif currency:
            one_unit, many_unit, sub_one, sub_many = EN_CURRENCIES[currency]
            whole, _, fraction = raw_number.replace(",", "").partition(".")
            unit = one_unit if whole == "1" else many_unit
            words = f"{english_int_to_words(int(whole))} {unit}"
            if fraction and len(fraction) == 2 and int(fraction) != 0:
                sub_unit = sub_one if fraction == "01" else sub_many
                words = f"{words} and {english_int_to_words(int(fraction))} {sub_unit}"
            else:
                pass
            return words
        else:
            allow_year = not match.group("pct") and not match.group("deg") and not scale
            words = english_number_to_words(raw_number, allow_year=allow_year) + scale
            if match.group("pct"):
                return f"{words} percent"
            elif match.group("deg"):
                unit = (
                    "Celsius"
                    if match.group("deg").strip().endswith("C")
                    else "Fahrenheit"
                )
                return f"{words} degrees {unit}"
            else:
                return words


def spoken_number_words(text: str) -> tuple[str, list[int]]:
    """Convert numbers to spoken words and map each output character to its source end offset."""
    is_chinese = bool(CJK_PATTERN.search(text))
    output_chars: list[str] = []
    source_ends: list[int] = []
    cursor = 0
    matches = list(NUMBER_PATTERN.finditer(text))
    for match_index, match in enumerate(matches):
        if match.start() < cursor:
            continue
        else:
            pass
        glued_left = (
            match.start() > 0 and text[match.start() - 1].isalpha() and not is_chinese
        )
        glued_right = (
            match.end() < len(text)
            and text[match.end()].isalpha()
            and not is_chinese
            and not match.group("ord")
        )
        if glued_left or glued_right:
            continue
        else:
            pass
        for char_index in range(cursor, match.start()):
            output_chars.append(text[char_index])
            source_ends.append(char_index + 1)
        words = format_matched_number(match, text, is_chinese)
        span_end = match.end()
        next_match = (
            matches[match_index + 1] if match_index + 1 < len(matches) else None
        )
        range_gap = RANGE_PATTERN.match(text, span_end)
        if (
            next_match is not None
            and range_gap is not None
            and range_gap.end() == next_match.start()
        ):
            connector = "\u5230" if is_chinese else " to "
            words = f"{words}{connector}{format_matched_number(next_match, text, is_chinese)}"
            span_end = next_match.end()
        else:
            pass
        if not is_chinese and output_chars and output_chars[-1].isdigit():
            words = f" {words}"
        else:
            pass
        output_chars.extend(words)
        source_ends.extend([span_end] * len(words))
        cursor = span_end
    for char_index in range(cursor, len(text)):
        output_chars.append(text[char_index])
        source_ends.append(char_index + 1)
    return "".join(output_chars), source_ends


def stable_text_length(text: str, finished: bool = False) -> int:
    """Return the prefix length of streaming text safe to normalize without trailing-number ambiguity."""
    if finished:
        return len(text)
    else:
        pass
    grow_match = GROWING_TAIL_PATTERN.search(text)
    if grow_match is not None:
        return grow_match.start()
    else:
        pass
    scale_match = SCALE_TAIL_PATTERN.search(text)
    if scale_match is not None and any(
        word.startswith(scale_match.group(1)) for word in SCALE_WORDS
    ):
        return scale_match.start()
    else:
        return len(text)
