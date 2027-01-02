# SPDX-License-Identifier: Apache-2.0
"""Run Step-Audio-2-mini on chat and transcription requests without executing checkpoint code."""

import json
import re
from pathlib import Path
from typing import Protocol

import torch
from safetensors import safe_open
from torch import Tensor
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from sglang_omni.models.step_audio2.config import StepAudio2PipelineConfig
from sglang_omni.models.step_audio2.encoder import (
    CHUNK_SAMPLES,
    AudioConfig,
    AudioTower,
    MelFrontend,
)
from sglang_omni.preprocessing.text import split_content_parts
from sglang_omni.preprocessing.transcription import police_request_audio, prepare_audio
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.audio import load_audio
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device

TRANSCRIBE = "请记录下你所听到的语音内容。"
TEXT_TOKEN_LIMIT = 151688


class WaveformDecoder(Protocol):
    sample_rate: int

    def __call__(self, token_ids: list[int]) -> Tensor: ...


def load_audio_tower(
    directory: Path, config: AudioConfig, device: torch.device
) -> AudioTower:
    with torch.device("meta"):
        tower = AudioTower(config)
    weights: dict[str, Tensor] = {}
    for shard in sorted(directory.glob("model*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                if name.startswith(("encoder.", "adapter.")):
                    weights[name] = tensors.get_tensor(name)
                else:
                    pass
    tower.load_state_dict(weights, strict=True, assign=True)
    return tower.to(device=device, dtype=torch.bfloat16).eval()


class StepAudio2Executor:
    def __init__(
        self,
        directory: Path,
        device: torch.device,
        speech: WaveformDecoder | None = None,
    ) -> None:
        checkpoint = json.loads((directory / "config.json").read_text())
        audio_config = AudioConfig(**checkpoint["audio_encoder_config"])
        text_config = Qwen2Config(**checkpoint["text_config"])
        self.frontend = MelFrontend(audio_config.n_mels)
        self.tower = load_audio_tower(directory, audio_config, device)
        self.decoder = Qwen2ForCausalLM.from_pretrained(
            directory,
            config=text_config,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
            device_map={"": str(device)},
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            directory,
            local_files_only=True,
            trust_remote_code=False,
            config=text_config,
        )
        self.device = device
        self.speech = speech
        self.stop_ids = [
            self.tokenizer.convert_tokens_to_ids("<|EOT|>"),
            text_config.eos_token_id,
        ]

    def text_embeddings(self, text: str) -> Tensor:
        token_ids = self.tokenizer.encode(
            text, add_special_tokens=False, return_tensors="pt"
        )
        return self.decoder.get_input_embeddings()(token_ids.to(self.device))

    def audio_embeddings(self, waveform: Tensor) -> Tensor:
        if not waveform.isfinite().all():
            raise ValueError("Step-Audio-2-mini request: expected finite audio samples")
        else:
            pass
        segments: list[Tensor] = []
        for chunk in waveform.split(CHUNK_SAMPLES):
            features = self.frontend(chunk).to(self.device, dtype=torch.bfloat16)
            projected = self.tower(features)
            if projected.shape[1]:
                segments.extend(
                    (
                        self.text_embeddings("<audio_start>"),
                        projected,
                        self.text_embeddings("<audio_end>"),
                    )
                )
            else:
                pass
        if not segments:
            raise ValueError("Step-Audio-2-mini request: recording too short to encode")
        else:
            pass
        return torch.cat(segments, dim=1)

    def chat_prompt(self, inputs: object, speak: bool) -> Tensor:
        messages, media = split_content_parts(inputs)
        if (
            not messages
            or messages[-1]["role"] != "user"
            or media.images
            or media.videos
        ):
            raise ValueError(
                "Step-Audio-2-mini request: expected text and audio ending in a user message"
            )
        else:
            pass
        segments: list[Tensor] = []
        audios = iter(media.audios)
        remaining_samples = 60 * 16000
        for message in messages:
            role = message["role"]
            if role not in ("user", "assistant", "system"):
                raise ValueError(f"Step-Audio-2-mini request: unsupported role: {role}")
            else:
                pass
            if role == "user":
                role = "human"
            else:
                pass
            segments.append(self.text_embeddings(f"<|BOT|>{role}\n"))
            content = message["content"]
            if isinstance(content, str):
                segments.append(self.text_embeddings(content))
            else:
                for part in content:
                    if part["type"] == "audio":
                        source = police_request_audio(next(audios))
                        waveform = torch.from_numpy(load_audio(source))
                        remaining_samples -= waveform.numel()
                        if remaining_samples < 0:
                            raise ValueError(
                                "Step-Audio-2-mini request: at most 60 seconds of audio allowed"
                            )
                        else:
                            pass
                        segments.append(self.audio_embeddings(waveform))
                    elif part["type"] == "text":
                        segments.append(self.text_embeddings(part["text"]))
                    else:
                        pass
            segments.append(self.text_embeddings("<|EOT|>"))
        suffix = "<|BOT|>assistant\n" + ("<tts_start>" if speak else "")
        segments.append(self.text_embeddings(suffix))
        return torch.cat(segments, dim=1)

    @torch.inference_mode()
    def __call__(self, payload: StagePayload) -> StagePayload:
        parameters = payload.request.params
        inputs = payload.request.inputs
        transcribe = isinstance(inputs, dict) and "audio_bytes" in inputs
        speak = "audio" in payload.request.metadata.get("output_modalities", [])
        if speak and parameters.get("stream"):
            raise ValueError("Step-Audio-2-mini request: speech output does not stream")
        else:
            pass
        if speak and self.speech is None:
            raise ValueError(
                "Step-Audio-2-mini request: speech output requires a server voice reference"
            )
        else:
            pass
        if parameters.get("task", "transcribe") != "transcribe":
            raise ValueError(
                "Step-Audio-2-mini request: chat and transcription requests only"
            )
        else:
            pass
        if parameters.get("temperature") not in (None, 0):
            raise ValueError("Step-Audio-2-mini request: expected temperature=0")
        else:
            pass
        repetition_penalty = parameters.get("repetition_penalty")
        if repetition_penalty is None:
            repetition_penalty = 1.05 if speak else 1.0
        elif (
            type(repetition_penalty) not in (float, int)
            or not 0 < repetition_penalty <= 2
        ):
            raise ValueError("repetition_penalty must be in (0, 2]")
        else:
            pass
        max_new_tokens = parameters.get("max_new_tokens")
        if max_new_tokens is None:
            max_new_tokens = 1024
        elif type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 4096:
            raise ValueError("max_new_tokens must be an integer between 1 and 4096")
        else:
            pass
        if transcribe:
            if parameters.get("keyterms") or parameters.get("return_word_timestamps"):
                raise ValueError(
                    "Step-Audio-2-mini request: keyterms and word timestamps are unsupported"
                )
            else:
                pass
            if parameters.get("prompt") or parameters.get("language"):
                raise ValueError(
                    "Step-Audio-2-mini request: language and prompt overrides are unsupported"
                )
            else:
                pass
            recording = prepare_audio(
                payload,
                source_name="Step-Audio-2-mini",
                max_duration_s=StepAudio2PipelineConfig.max_native_clip_s,
            )
            prompt = torch.cat(
                [
                    self.text_embeddings(
                        f"<|BOT|>system\n{TRANSCRIBE}<|EOT|><|BOT|>human\n"
                    ),
                    self.audio_embeddings(torch.from_numpy(recording.waveform)),
                    self.text_embeddings("<|EOT|><|BOT|>assistant\n"),
                ],
                dim=1,
            )
        else:
            prompt = self.chat_prompt(inputs, speak)
        if (
            prompt.shape[1] + max_new_tokens
            > self.decoder.config.max_position_embeddings
        ):
            raise ValueError("Step-Audio-2-mini request: model context window exceeded")
        else:
            pass
        output = self.decoder.generate(
            inputs_embeds=prompt,
            attention_mask=torch.ones(
                prompt.shape[:2], device=self.device, dtype=torch.long
            ),
            max_new_tokens=max_new_tokens,
            eos_token_id=self.stop_ids,
            repetition_penalty=float(repetition_penalty),
            do_sample=False,
            use_cache=True,
        )[0].tolist()
        stopped = bool(output and output[-1] in self.stop_ids)
        text_ids = [
            token
            for token in output
            if token < TEXT_TOKEN_LIMIT and token not in self.stop_ids
        ]
        text = self.tokenizer.decode(text_ids, skip_special_tokens=True)
        if transcribe:
            text = re.sub(r"^<[\u4e00-\u9fff]{1,10}语>|^<中文>", "", text, count=1)
        else:
            pass
        payload.data = {
            "text": text,
            "finish_reason": "stop" if stopped else "length",
            "usage": {
                "prompt_tokens": prompt.shape[1],
                "completion_tokens": len(output),
                "total_tokens": prompt.shape[1] + len(output),
            },
        }
        if speak and self.speech is not None:
            payload.data.update(
                audio_waveform_payload(
                    self.speech(output), sample_rate=self.speech.sample_rate
                )
            )
        else:
            pass
        return payload


def create_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SimpleScheduler[StagePayload, StagePayload]:
    directory = Path(resolve_checkpoint(model_path))
    executor = StepAudio2Executor(directory, resolve_concrete_device(device, gpu_id))
    return SimpleScheduler(executor)
