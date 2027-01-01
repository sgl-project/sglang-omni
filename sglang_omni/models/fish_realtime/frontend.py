# SPDX-License-Identifier: Apache-2.0
"""Chat template and audio encoder that turn a Fish Thinker request into prompt tokens and audio embeddings."""

import asyncio
import base64
import binascii
import hashlib
import io
import json
import threading
import wave
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from pydantic import BaseModel, ConfigDict, Field
from safetensors import safe_open
from torch import nn
from transformers import AutoTokenizer

from sglang_omni.models.fish_realtime.checkpoint import atd_module, atd_package
from sglang_omni.models.fish_realtime.srt_backbone import (
    AUDIO_ENCODER_PREFIX,
    LANGUAGE_MODEL_PREFIX,
    MTP_PREFIX,
)
from sglang_omni.proto.streams import PCM16_BYTES_PER_SAMPLE

MODEL = "fishaudio/realtime1-mini-thinker"
AUDIO_PAD = "<|audio_pad|>"
SAMPLE_RATE_HZ = 16000
AUDIO_BLOCK_SAMPLES = 640
AUDIO_TOKENS_PER_BLOCK = 13
MAX_UTTERANCE_SAMPLES = SAMPLE_RATE_HZ * 120
MAX_HISTORY_SAMPLES = SAMPLE_RATE_HZ * 600
MAX_CONTEXT_TOKENS = 16384
MAX_TEXT_CHARACTERS = 65536
# note (zhaochenyang20): about 140 s of 16 kHz PCM16 WAV in base64, above MAX_UTTERANCE_SAMPLES so decode_pcm reports an overlong utterance.
MAX_AUDIO_BASE64_CHARACTERS = 6_000_000
MAX_AUDIO_CACHE_BYTES = 256 * 1024 * 1024
PCM16_FULL_SCALE = 32768
EXPECTED_AUDIO_FRONTEND = {
    "schema": 1,
    "sample_rate": SAMPLE_RATE_HZ,
    "n_fft": 400,
    "win_length": 400,
    "hop_length": 160,
    "n_mels": 128,
    "pad_multiple": AUDIO_BLOCK_SAMPLES,
    "mel_center": False,
}


class InputAudio(BaseModel):
    format: Literal["wav"]
    data: str = Field(min_length=1, max_length=MAX_AUDIO_BASE64_CHARACTERS)


class AudioPart(BaseModel):
    type: Literal["input_audio"]
    input_audio: InputAudio


class TextPart(BaseModel):
    type: Literal["text"]
    text: str = Field(max_length=MAX_TEXT_CHARACTERS)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[AudioPart | TextPart]


class Completion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = MODEL
    messages: list[Message] = Field(min_length=1, max_length=40)
    stream: bool = False
    max_tokens: int = Field(default=512, gt=0, le=2048)
    temperature: float = Field(default=0.6, ge=0, le=2)


def decode_pcm(audio: InputAudio) -> torch.Tensor:
    try:
        container = base64.b64decode(audio.data, validate=True)
        with wave.open(io.BytesIO(container)) as source:
            frame_count = source.getnframes()
            if (
                source.getframerate(),
                source.getsampwidth(),
                source.getnchannels(),
            ) != (
                SAMPLE_RATE_HZ,
                PCM16_BYTES_PER_SAMPLE,
                1,
            ) or not 0 < frame_count <= MAX_UTTERANCE_SAMPLES:
                raise ValueError("expected up to 120 seconds of 16 kHz mono PCM16 WAV")
            else:
                pass
            pcm = source.readframes(frame_count)
            if len(pcm) != frame_count * PCM16_BYTES_PER_SAMPLE:
                raise ValueError("incomplete WAV")
            else:
                pass
    except (wave.Error, EOFError, binascii.Error) as error:
        raise ValueError("invalid base64 PCM16 WAV") from error
    return torch.from_numpy(
        np.frombuffer(pcm, dtype="<i2").astype("float32") / PCM16_FULL_SCALE
    )


def load_audio_encoder(path: Path, module: nn.Module, device: str) -> None:
    """Validate every shard header, then materialize only the audio encoder parameters."""
    missing = set(module.state_dict())
    weight_map = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    shards = set(weight_map.values())
    if any(
        Path(shard).name != shard or not shard.endswith(".safetensors")
        for shard in shards
    ):
        raise ValueError("invalid shard path in Fish checkpoint index")
    else:
        pass
    seen = set()
    for shard in sorted(shards):
        with safe_open(path / shard, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                if weight_map.get(name) != shard or name in seen:
                    raise ValueError(f"unindexed or duplicate Fish tensor: {name}")
                else:
                    pass
                seen.add(name)
                if name.startswith(MTP_PREFIX):
                    continue
                elif not (
                    name.startswith((AUDIO_ENCODER_PREFIX, LANGUAGE_MODEL_PREFIX))
                    or name == "lm_head.weight"
                ):
                    raise ValueError(f"unrecognized Fish tensor: {name}")
                else:
                    pass
                header = tensors.get_slice(name)
                if header.get_dtype() != "BF16":
                    raise ValueError(f"unexpected Fish tensor dtype: {name}")
                elif not name.startswith(AUDIO_ENCODER_PREFIX):
                    continue
                else:
                    pass
                parameter_name = name.removeprefix(AUDIO_ENCODER_PREFIX)
                if (
                    parameter_name not in missing
                    or tuple(header.get_shape())
                    != module.get_parameter(parameter_name).shape
                ):
                    raise ValueError(f"unexpected Fish tensor shape or key: {name}")
                else:
                    pass
                parent, _, leaf = parameter_name.rpartition(".")
                value = tensors.get_tensor(name).to(device=device)
                setattr(
                    module.get_submodule(parent),
                    leaf,
                    nn.Parameter(value, requires_grad=False),
                )
                missing.remove(parameter_name)
    if missing or seen != weight_map.keys():
        raise ValueError(f"incomplete Fish checkpoint: {missing}")
    else:
        pass
    module.to(device).eval()


@dataclass(kw_only=True)
class CachedAudioEmbeddings:
    embeddings: torch.Tensor
    sample_count: int
    embedding_bytes: int


class FishFrontend:
    """Fish chat template and audio encoder; the text model is served by native SGLang."""

    def __init__(
        self,
        path: Path,
        atd_path: str,
        trust_checkpoint_code: bool,
        *,
        device: str,
        enable_thinking: bool,
        max_audio_cache_bytes: int = MAX_AUDIO_CACHE_BYTES,
    ) -> None:
        if max_audio_cache_bytes < 0:
            raise ValueError("max_audio_cache_bytes must be nonnegative")
        else:
            pass
        self.max_audio_cache_bytes = max_audio_cache_bytes
        self.audio_cache: OrderedDict[bytes, CachedAudioEmbeddings] = OrderedDict()
        self.audio_cache_bytes = 0
        self.audio_cache_lock = threading.Lock()
        checkpoint_config = json.loads((path / "config.json").read_text())
        if (
            checkpoint_config.get("audio_decoder_config") is not None
            or checkpoint_config.get("audio_encoder_config", {}).get("model_type")
            != "fish_qwen3_audio_encoder"
        ):
            raise ValueError(
                "expected Fish Realtime1 Thinker, not a Fish TTS checkpoint"
            )
        elif checkpoint_config["fish_audio_frontend"] != EXPECTED_AUDIO_FRONTEND:
            raise ValueError("unsupported Fish audio frontend")
        else:
            pass
        self.enable_thinking = enable_thinking
        package = atd_package(atd_path, trust_checkpoint_code)
        audio_module = atd_module(package, "audio_encoder_fish_atd")
        mel_module = atd_module(package, "audio_mel")
        self.log_mel: nn.Module = mel_module.LogMelSpectrogram(
            mel_module.MelCalibration.load(Path(atd_path) / "mel_calibration.json")
        )
        encoder_kwargs = dict(checkpoint_config["audio_encoder_config"])
        encoder_kwargs.pop("model_type")
        encoder_kwargs["conv_block_limit"] = encoder_kwargs.pop("conv_chunksize")
        encoder_config = audio_module.FishAtdAudioEncoderConfig(**encoder_kwargs)
        text_config = checkpoint_config["text_config"]
        self.context_limit = min(
            MAX_CONTEXT_TOKENS, text_config["max_position_embeddings"]
        )
        if encoder_config.output_dim != text_config["hidden_size"]:
            raise ValueError("Fish audio projection does not match text embedding size")
        else:
            pass
        with init_empty_weights(include_buffers=False):
            self.audio_encoder: nn.Module = audio_module.FishAtdAudioEncoder(
                encoder_config
            )
        self.eos_token_id: int = checkpoint_config["eos_token_id"]
        self.audio_pad_id = checkpoint_config["audio_pad_token_id"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False
        )
        if self.tokenizer.convert_tokens_to_ids(AUDIO_PAD) != self.audio_pad_id:
            raise ValueError("Fish audio placeholder ID does not match tokenizer")
        else:
            pass
        load_audio_encoder(path, self.audio_encoder, device)

    @torch.inference_mode()
    def prepare(
        self, request: Completion, cancel: threading.Event
    ) -> tuple[list[int], torch.Tensor | None]:
        """Return prompt token IDs and one audio embedding row per audio placeholder."""
        if not any(message.role == "user" for message in request.messages) or any(
            message.role == "system" for message in request.messages[1:]
        ):
            raise ValueError(
                "expected a user query and at most one leading system message"
            )
        else:
            pass
        messages = []
        audio_embedding_blocks = []
        total_samples = 0
        for message in request.messages:
            if cancel.is_set():
                raise asyncio.CancelledError
            elif isinstance(message.content, str):
                content = message.content
                if "<|" in content or len(content) > MAX_TEXT_CHARACTERS:
                    raise ValueError(
                        "unsupported reserved token or oversized chat message"
                    )
                else:
                    pass
            elif not message.content:
                raise ValueError("message content parts are empty")
            else:
                spans = []
                for part in message.content:
                    if cancel.is_set():
                        raise asyncio.CancelledError
                    elif isinstance(part, TextPart):
                        if "<|" in part.text:
                            raise ValueError("unsupported reserved token in text part")
                        else:
                            spans.append(part.text)
                        continue
                    elif message.role != "user":
                        raise ValueError("only user messages accept audio")
                    else:
                        pass
                    audio_digest = hashlib.sha256(
                        part.input_audio.data.encode("utf-8")
                    ).digest()
                    with self.audio_cache_lock:
                        cached_entry = self.audio_cache.get(audio_digest)
                        if cached_entry is not None:
                            self.audio_cache.move_to_end(audio_digest)
                        else:
                            pass
                    if cached_entry is not None:
                        embeddings = cached_entry.embeddings
                        total_samples += cached_entry.sample_count
                        if total_samples > MAX_HISTORY_SAMPLES:
                            raise ValueError("audio history exceeds 10 minutes")
                        else:
                            pass
                    else:
                        pcm = decode_pcm(part.input_audio)
                        sample_count = pcm.numel()
                        total_samples += sample_count
                        if total_samples > MAX_HISTORY_SAMPLES:
                            raise ValueError("audio history exceeds 10 minutes")
                        else:
                            pass
                        pcm = F.pad(pcm, (0, (-pcm.numel()) % AUDIO_BLOCK_SAMPLES))
                        mel = self.log_mel(pcm)
                        embeddings = (
                            self.audio_encoder(mel, torch.tensor([mel.shape[-1]]))
                            .hidden_states.detach()
                            .cpu()
                            .contiguous()
                        )
                        embedding_bytes = embeddings.numel() * embeddings.element_size()
                        if (
                            self.max_audio_cache_bytes > 0
                            and embedding_bytes <= self.max_audio_cache_bytes
                        ):
                            entry = CachedAudioEmbeddings(
                                embeddings=embeddings,
                                sample_count=sample_count,
                                embedding_bytes=embedding_bytes,
                            )
                            with self.audio_cache_lock:
                                existing_entry = self.audio_cache.pop(
                                    audio_digest, None
                                )
                                if existing_entry is not None:
                                    self.audio_cache_bytes -= (
                                        existing_entry.embedding_bytes
                                    )
                                else:
                                    pass
                                while (
                                    self.audio_cache_bytes + embedding_bytes
                                    > self.max_audio_cache_bytes
                                ):
                                    _, evicted_entry = self.audio_cache.popitem(
                                        last=False
                                    )
                                    self.audio_cache_bytes -= (
                                        evicted_entry.embedding_bytes
                                    )
                                self.audio_cache[audio_digest] = entry
                                self.audio_cache_bytes += embedding_bytes
                        else:
                            pass
                    audio_embedding_blocks.append(embeddings)
                    spans.extend(
                        "<|audio_start|>" + AUDIO_PAD * block.shape[0] + "<|audio_end|>"
                        for block in embeddings.split(AUDIO_TOKENS_PER_BLOCK)
                    )
                content = "".join(spans)
            messages.append({"role": message.role, "content": content})
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        if not self.enable_thinking and not prompt.rstrip().endswith("</think>"):
            raise ValueError("Fish chat template did not close the reasoning block")
        else:
            pass
        token_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        if len(token_ids) + request.max_tokens > self.context_limit:
            raise ValueError("prompt exceeds the Fish Thinker context budget")
        else:
            pass
        if audio_embedding_blocks:
            audio_embeddings = torch.cat(audio_embedding_blocks).contiguous()
        else:
            audio_embeddings = None
        if cancel.is_set():
            raise asyncio.CancelledError
        else:
            return token_ids, audio_embeddings
