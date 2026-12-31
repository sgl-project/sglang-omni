# SPDX-License-Identifier: Apache-2.0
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

"""Non-streaming flow matching adapted for the GLM-TTS speech pipeline."""

from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations

from sglang_omni.models.glm_tts.constants import SPEECH_TOKEN_COUNT
from sglang_omni.models.glm_tts.dit import MEL_BINS, SPEAKER_SIZE, DiffusionTransformer
from sglang_omni.modules.hift.generator import HiFTGenerator

# note (Haoyang Ping): GLM-TTS uses these rates and a ten-step cosine Euler schedule at inference.
TOKEN_RATE = 25
MEL_RATE = 50
FRAMES_PER_TOKEN = MEL_RATE // TOKEN_RATE
FLOW_STEPS = 10
GUIDANCE = 0.7
FLOW_NOISE_SEED = 42


class FlowInput(NamedTuple):
    speech_tokens: torch.Tensor
    prompt_tokens: torch.Tensor
    prompt_mel: torch.Tensor
    speaker_embedding: torch.Tensor


class GlmTtsFlow:
    def __init__(self, model_dir: str, device: torch.device) -> None:
        self.device: torch.device = device
        with torch.device("meta"):
            self.estimator: DiffusionTransformer = DiffusionTransformer()
            self.vocoder: HiFTGenerator = HiFTGenerator()

        # note (Haoyang Ping): Acoustic noise must not advance the colocated Llama sampler's RNG.
        self.noise_generator = torch.Generator(device=device).manual_seed(
            FLOW_NOISE_SEED
        )
        self.vocoder.noise_generator = self.noise_generator
        checkpoint = torch.load(
            Path(model_dir) / "flow" / "flow.pt", map_location="cpu", weights_only=True
        )
        self.estimator.load_state_dict(
            {
                name.removeprefix("estimator."): weight
                for name, weight in checkpoint["model"].items()
            },
            assign=True,
        )
        self.estimator.requires_grad_(False).to(
            device=device, dtype=torch.float32
        ).eval()

        weights = torch.load(
            Path(model_dir) / "hift" / "hift.pt", map_location="cpu", weights_only=True
        )
        self.vocoder.load_state_dict(weights, assign=True)
        self.vocoder.to(device=device, dtype=torch.float32).eval()
        # note (Haoyang Ping): Materialize normalized weights once to keep normalization out of every synthesis request.
        for layer in list(self.vocoder.modules()):
            if is_parametrized(layer, "weight"):
                remove_parametrizations(layer, "weight")
            else:
                pass
        self.vocoder.requires_grad_(False)

    @torch.inference_mode()
    def predict_mel(
        self,
        speech_tokens: torch.Tensor,
        prompt_tokens: torch.Tensor,
        prompt_mel: torch.Tensor,
        speaker_embedding: torch.Tensor,
    ) -> torch.Tensor:
        return self.predict_batch(
            [FlowInput(speech_tokens, prompt_tokens, prompt_mel, speaker_embedding)]
        )[0]

    def prepare_tokens(self, item: FlowInput) -> torch.Tensor:
        speech_tokens, prompt_tokens, prompt_mel, speaker_embedding = item
        if (
            speech_tokens.ndim != 1
            or speech_tokens.numel() == 0
            or prompt_tokens.ndim != 1
        ):
            raise ValueError(
                "Expected 1D token sequences and at least one generated token"
            )
        elif speech_tokens.dtype != torch.long or prompt_tokens.dtype != torch.long:
            raise ValueError("GLM-TTS speech and prompt tokens must be torch.long")
        elif speaker_embedding.shape != (SPEAKER_SIZE,):
            raise ValueError(f"Expected a speaker embedding of size {SPEAKER_SIZE}")
        elif prompt_mel.ndim != 2 or prompt_mel.size(1) != MEL_BINS:
            raise ValueError(f"Expected prompt mel with shape [frames, {MEL_BINS}]")
        else:
            tokens = torch.cat(
                (prompt_tokens.to(self.device), speech_tokens.to(self.device))
            )

        # note (Haoyang Ping): Whisper rounds up to whole speech tokens while the mel frontend rounds down.
        prompt_frames = prompt_mel.size(0)
        frame_gap = FRAMES_PER_TOKEN * prompt_tokens.numel() - prompt_frames
        if not 0 <= frame_gap <= FRAMES_PER_TOKEN:
            raise ValueError(
                "Prompt mel length is inconsistent with GLM-TTS prompt tokens"
            )
        elif ((tokens < 0) | (tokens >= SPEECH_TOKEN_COUNT)).any():
            raise ValueError("GLM-TTS requires relative speech token IDs")
        else:
            return tokens

    @torch.inference_mode()
    def predict_batch(self, items: list[FlowInput]) -> list[torch.Tensor]:
        tokens = [self.prepare_tokens(item) for item in items]
        # note (Haoyang Ping): Preserve the original truncation for each utterance before padding (29 tokens yield 57 frames).
        lengths = [int(row.numel() / TOKEN_RATE * MEL_RATE) for row in tokens]
        width = max(lengths)
        x = torch.zeros(
            len(items), width, MEL_BINS, device=self.device, dtype=torch.float32
        )
        mel = torch.zeros_like(x)
        features = []
        for i, (item, row, length) in enumerate(
            zip(items, tokens, lengths, strict=True)
        ):
            x[i, :length].normal_(generator=self.noise_generator)
            mel[i, : item.prompt_mel.size(0)] = item.prompt_mel
            # note (Haoyang Ping): Token interpolation and ConvNeXt response normalization depend on the unpadded length.
            features.append(
                self.estimator.text_emb_layer(row.unsqueeze(0), length).squeeze(0)
            )
        text = torch.nn.utils.rnn.pad_sequence(features, batch_first=True)
        speaker = F.normalize(
            torch.stack([item.speaker_embedding.to(x) for item in items]), dim=1
        )
        speakers = torch.cat((speaker, torch.zeros_like(speaker)))
        conditioning = torch.cat(
            (torch.cat((mel, torch.zeros_like(mel))), text.repeat(2, 1, 1)), dim=-1
        )
        valid = None
        if min(lengths) != width:
            sizes = torch.tensor(lengths, device=self.device)
            valid = torch.arange(width, device=self.device)[None, :] < sizes[:, None]
            valid = valid.repeat(2, 1)
        else:
            pass
        cosine, sine = self.estimator.rotary_embed(width)
        times = torch.linspace(0, 1, FLOW_STEPS + 1, device=self.device, dtype=x.dtype)
        times = 1 - torch.cos(times * 0.5 * torch.pi)
        for timestep, dt in zip(times[:-1], times.diff()):
            conditioned, unconditioned = self.estimator(
                torch.cat((torch.cat((x, x)), conditioning), dim=-1),
                timestep.expand(speakers.size(0)),
                speakers,
                cosine,
                sine,
                valid,
            ).chunk(2)
            x = x + dt * ((1 + GUIDANCE) * conditioned - GUIDANCE * unconditioned)
        return [
            x[i : i + 1, item.prompt_mel.size(0) : length].transpose(1, 2)
            for i, (item, length) in enumerate(zip(items, lengths, strict=True))
        ]

    @torch.inference_mode()
    def synthesize(
        self,
        speech_tokens: torch.Tensor,
        prompt_tokens: torch.Tensor,
        prompt_mel: torch.Tensor,
        speaker_embedding: torch.Tensor,
    ) -> torch.Tensor:
        mel = self.predict_mel(
            speech_tokens, prompt_tokens, prompt_mel, speaker_embedding
        )
        waveform, _ = self.vocoder(mel)
        return waveform.squeeze(0)
