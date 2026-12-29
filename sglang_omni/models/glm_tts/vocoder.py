# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Kai Hu)
# Copyright (c) 2025 Zhipu AI Inc (authors: CogAudio Group Members)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""HiFT generator adapted for 24 kHz GLM-TTS synthesis."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from sglang_omni.models.glm_tts.constants import SAMPLE_RATE

# note (Haoyang Ping): Parameters used by the released GLM-TTS HiFT checkpoint.
SAMPLES_PER_FRAME = 480
HARMONIC_COUNT = 9
VOICED_THRESHOLD_HZ = 10
SINE_AMPLITUDE = 0.1
VOICED_NOISE = 0.003
FFT_SIZE = 16
HOP_LENGTH = 4
SPECTRUM_CHANNELS = FFT_SIZE + 2
MAGNITUDE_LIMIT = 100
AUDIO_LIMIT = 0.99
RESIDUAL_KERNELS = (3, 7, 11)


class Snake(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha: nn.Parameter = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha[:, None]
        return x + (1.0 / (alpha + 1e-9)) * (x * alpha).sin().square()


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.convs1: nn.ModuleList = nn.ModuleList()
        self.convs2: nn.ModuleList = nn.ModuleList()
        self.activations1: nn.ModuleList = nn.ModuleList()
        self.activations2: nn.ModuleList = nn.ModuleList()
        for dilation in (1, 3, 5):
            self.convs1.append(
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        dilation=dilation,
                        padding="same",
                    )
                )
            )
            self.convs2.append(
                weight_norm(nn.Conv1d(channels, channels, kernel_size, padding="same"))
            )
            self.activations1.append(Snake(channels))
            self.activations2.append(Snake(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(len(self.convs1)):
            features = self.convs1[i](self.activations1[i](x))
            x = self.convs2[i](self.activations2[i](features)) + x
        return x


class PitchPredictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.condnet: nn.Sequential = nn.Sequential()
        for channels in (80, 512, 512, 512, 512):
            self.condnet.append(weight_norm(nn.Conv1d(channels, 512, 3, padding=1)))
            self.condnet.append(nn.ELU())
        self.classifier: nn.Linear = nn.Linear(512, 1)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.condnet(mel).transpose(1, 2)).abs()


class HarmonicSource(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l_linear: nn.Linear = nn.Linear(HARMONIC_COUNT, 1)
        self.register_buffer(
            "harmonics",
            torch.arange(1, HARMONIC_COUNT + 1, device="cpu").float(),
            persistent=False,
        )

    def forward(self, pitch: torch.Tensor) -> torch.Tensor:
        pitch = pitch.repeat_interleave(SAMPLES_PER_FRAME, dim=1)
        cycles = (pitch * self.harmonics / SAMPLE_RATE) % 1
        initial_phase = torch.rand_like(cycles[:, 0])
        initial_phase[:, 0] = 0
        cycles[:, 0] += initial_phase
        # note (Haoyang Ping): Integrating the pitch at mel rate avoids accumulating phase error at waveform length.
        cycles = F.interpolate(
            cycles.transpose(1, 2), scale_factor=1 / SAMPLES_PER_FRAME, mode="linear"
        ).transpose(1, 2)
        phase = cycles.cumsum(dim=1) * 2 * torch.pi
        phase = F.interpolate(
            phase.transpose(1, 2) * SAMPLES_PER_FRAME,
            scale_factor=SAMPLES_PER_FRAME,
            mode="linear",
        ).transpose(1, 2)
        waves = phase.sin() * SINE_AMPLITUDE
        voiced = (pitch > VOICED_THRESHOLD_HZ).float()
        noise_amplitude = voiced * VOICED_NOISE + (1 - voiced) * SINE_AMPLITUDE / 3
        waves = waves * voiced + noise_amplitude * torch.randn_like(waves)
        return self.l_linear(waves).tanh().squeeze(-1)


class HiFTVocoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.f0_predictor: PitchPredictor = PitchPredictor()
        self.m_source: HarmonicSource = HarmonicSource()
        self.conv_pre: nn.Conv1d = weight_norm(nn.Conv1d(80, 512, 7, padding=3))
        self.ups: nn.ModuleList = nn.ModuleList()
        self.source_downs: nn.ModuleList = nn.ModuleList()
        self.source_resblocks: nn.ModuleList = nn.ModuleList()
        self.resblocks: nn.ModuleList = nn.ModuleList()
        channels = 512
        for stride, kernel, downsample, source_kernel in (
            (8, 16, 15, 7),
            (5, 11, 3, 7),
            (3, 7, 1, 11),
        ):
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        channels,
                        channels // 2,
                        kernel,
                        stride,
                        padding=(kernel - stride) // 2,
                    )
                )
            )
            channels //= 2
            self.source_downs.append(
                nn.Conv1d(
                    SPECTRUM_CHANNELS,
                    channels,
                    2 * downsample if downsample > 1 else 1,
                    stride=downsample,
                    padding=downsample // 2,
                )
            )
            self.source_resblocks.append(ResidualBlock(channels, source_kernel))
            self.resblocks.extend(
                ResidualBlock(channels, kernel_size) for kernel_size in RESIDUAL_KERNELS
            )
        self.conv_post: nn.Conv1d = weight_norm(
            nn.Conv1d(channels, SPECTRUM_CHANNELS, 7, padding=3)
        )
        window = torch.hann_window(FFT_SIZE, dtype=torch.float64, device="cpu").float()
        self.register_buffer("window", window, persistent=False)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        source = self.m_source(self.f0_predictor(mel))
        spectrum = torch.stft(
            source, FFT_SIZE, HOP_LENGTH, window=self.window, return_complex=True
        )
        source_features = torch.cat((spectrum.real, spectrum.imag), dim=1)
        x = self.conv_pre(mel)
        kernel_count = len(RESIDUAL_KERNELS)
        for i, upsample in enumerate(self.ups):
            x = upsample(F.leaky_relu(x, 0.1))
            # note (Haoyang Ping): The last upsample needs the extra frame introduced by centered STFT.
            if i == len(self.ups) - 1:
                x = F.pad(x, (1, 0), mode="reflect")
            else:
                pass
            x = x + self.source_resblocks[i](self.source_downs[i](source_features))
            x = (
                sum(
                    self.resblocks[i * kernel_count + j](x) for j in range(kernel_count)
                )
                / kernel_count
            )

        log_magnitude, phase = self.conv_post(F.leaky_relu(x)).chunk(2, dim=1)
        magnitude = log_magnitude.exp().clamp_max(MAGNITUDE_LIMIT)
        phase = phase.sin()
        spectrum = torch.complex(magnitude * phase.cos(), magnitude * phase.sin())
        waveform = torch.istft(spectrum, FFT_SIZE, HOP_LENGTH, window=self.window)
        return waveform.clamp(-AUDIO_LIMIT, AUDIO_LIMIT)
