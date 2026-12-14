# SPDX-License-Identifier: Apache-2.0
"""Single-GPU, whole-utterance reference service for the Fish Realtime Thinker."""

import argparse
import asyncio
import base64
import binascii
import io
import json
import threading
import wave
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from accelerate import init_empty_weights
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from safetensors import safe_open
from torch import nn
from transformers import AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from sglang_omni.models.fish_realtime.checkpoint import atd_module, atd_package

MODEL = "fishaudio/realtime1-mini-thinker"
AUDIO_PAD = "<|audio_pad|>"


class InputAudio(BaseModel):
    format: Literal["wav"]
    data: str = Field(min_length=1, max_length=6_000_000)


class AudioPart(BaseModel):
    type: Literal["input_audio"]
    input_audio: InputAudio


class TextPart(BaseModel):
    type: Literal["text"]
    text: str = Field(max_length=65536)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[AudioPart | TextPart]


class Completion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = MODEL
    messages: list[Message] = Field(min_length=1, max_length=40)
    stream: Literal[False] = False
    max_tokens: int = Field(default=512, gt=0, le=2048)
    temperature: float = Field(default=0.6, ge=0, le=2)


def decode_pcm(audio: InputAudio) -> torch.Tensor:
    try:
        container = base64.b64decode(audio.data, validate=True)
        with wave.open(io.BytesIO(container)) as source:
            count = source.getnframes()
            if (
                source.getframerate(),
                source.getsampwidth(),
                source.getnchannels(),
            ) != (16000, 2, 1) or not 0 < count <= 16000 * 120:
                raise ValueError("expected up to 120 seconds of 16 kHz mono PCM16 WAV")
            else:
                pass
            pcm = source.readframes(count)
            if len(pcm) != count * 2:
                raise ValueError("incomplete WAV")
            else:
                pass
    except (wave.Error, EOFError, binascii.Error) as error:
        raise ValueError("invalid base64 PCM16 WAV") from error
    return torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768)


class Cancelled(StoppingCriteria):
    def __init__(self, event: threading.Event) -> None:
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return self.event.is_set()


def load_weights(path: Path, group: str, module: nn.Module, device: str) -> None:
    """Validate shard headers; materialize only this component's parameters."""
    missing = set(module.state_dict())
    weights = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    shards = set(weights.values())
    if any(Path(s).name != s or not s.endswith(".safetensors") for s in shards):
        raise ValueError("invalid shard path in Fish checkpoint index")
    else:
        pass
    seen = set()
    for shard in sorted(shards):
        with safe_open(path / shard, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                if weights.get(name) != shard or name in seen:
                    raise ValueError(f"unindexed or duplicate Fish tensor: {name}")
                else:
                    pass
                seen.add(name)
                if name.startswith("mtp."):
                    continue
                else:
                    pass
                if name.startswith("audio_encoder."):
                    owner, key = "audio_encoder", name.removeprefix("audio_encoder.")
                elif name.startswith("model.language_model."):
                    owner, key = (
                        "text",
                        "model." + name.removeprefix("model.language_model."),
                    )
                elif name == "lm_head.weight":
                    owner, key = "text", name
                else:
                    raise ValueError(f"unrecognized Fish tensor: {name}")
                header = tensors.get_slice(name)
                if header.get_dtype() != "BF16":
                    raise ValueError(f"unexpected Fish tensor dtype: {name}")
                else:
                    pass
                if owner != group:
                    continue
                else:
                    pass
                if (
                    key not in missing
                    or tuple(header.get_shape()) != module.get_parameter(key).shape
                ):
                    raise ValueError(f"unexpected Fish tensor shape or key: {name}")
                else:
                    pass
                parent, _, leaf = key.rpartition(".")
                value = tensors.get_tensor(name).to(device=device)
                setattr(
                    module.get_submodule(parent),
                    leaf,
                    nn.Parameter(value, requires_grad=False),
                )
                missing.remove(key)
    if missing or seen != weights.keys():
        raise ValueError(f"incomplete Fish checkpoint: {missing}")
    else:
        pass
    module.to(device).eval()


class FishFrontend:
    """Fish chat template and encoder; does not construct a text model."""

    def __init__(
        self,
        path: Path,
        companion: str,
        trust_checkpoint_code: bool,
        *,
        device: str,
        enable_thinking: bool,
    ) -> None:
        raw = json.loads((path / "config.json").read_text())
        if (
            raw.get("audio_decoder_config") is not None
            or raw.get("audio_encoder_config", {}).get("model_type")
            != "fish_qwen3_audio_encoder"
        ):
            raise ValueError(
                "expected Fish Realtime1 Thinker, not a Fish TTS checkpoint"
            )
        else:
            pass
        self.enable_thinking = enable_thinking
        package = atd_package(companion, trust_checkpoint_code)
        audio_module = atd_module(package, "audio_encoder_fish_atd")
        frontend = atd_module(package, "audio_mel")
        frontend_config = raw["fish_audio_frontend"]
        if frontend_config != {
            "schema": 1,
            "sample_rate": 16000,
            "n_fft": 400,
            "win_length": 400,
            "hop_length": 160,
            "n_mels": 128,
            "pad_multiple": 640,
            "mel_center": False,
        }:
            raise ValueError("unsupported Fish audio frontend")
        else:
            pass
        self.transform = frontend.LogMelSpectrogram(
            frontend.MelCalibration.load(Path(companion) / "mel_calibration.json")
        )
        audio_kwargs = dict(raw["audio_encoder_config"])
        audio_kwargs.pop("model_type")
        audio_kwargs["conv_block_limit"] = audio_kwargs.pop("conv_chunksize")
        audio_config = audio_module.FishAtdAudioEncoderConfig(**audio_kwargs)
        text_config = raw["text_config"]
        self.context_limit = min(16384, text_config["max_position_embeddings"])
        if audio_config.output_dim != text_config["hidden_size"]:
            raise ValueError("Fish audio projection does not match text embedding size")
        else:
            pass
        with init_empty_weights(include_buffers=False):
            self.audio = audio_module.FishAtdAudioEncoder(audio_config)
        self.eos = raw["eos_token_id"]
        self.audio_pad_id = raw["audio_pad_token_id"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False
        )
        if self.tokenizer.convert_tokens_to_ids(AUDIO_PAD) != self.audio_pad_id:
            raise ValueError("Fish audio placeholder ID does not match tokenizer")
        else:
            pass
        load_weights(path, "audio_encoder", self.audio, device)

    @torch.inference_mode()
    def prepare(
        self, request: Completion, cancel: threading.Event
    ) -> tuple[list[int], torch.Tensor | None]:
        if cancel.is_set():
            raise asyncio.CancelledError
        else:
            pass
        messages = []
        audio_rows = []
        total_samples = 0
        if not any(message.role == "user" for message in request.messages) or any(
            message.role == "system" for message in request.messages[1:]
        ):
            raise ValueError(
                "expected a user query and at most one leading system message"
            )
        else:
            pass
        for message in request.messages:
            if cancel.is_set():
                raise asyncio.CancelledError
            else:
                pass
            if isinstance(message.content, str):
                content = message.content
                if "<|" in content or len(content) > 65536:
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
                    else:
                        pass
                    if isinstance(part, TextPart):
                        if "<|" in part.text:
                            raise ValueError("unsupported reserved token in text part")
                        else:
                            pass
                        spans.append(part.text)
                        continue
                    else:
                        pass
                    if message.role != "user":
                        raise ValueError("only user messages accept audio")
                    else:
                        pass
                    pcm = decode_pcm(part.input_audio)
                    total_samples += pcm.numel()
                    if total_samples > 16_000 * 600:
                        raise ValueError("audio history exceeds 10 minutes")
                    else:
                        pass
                    pcm = F.pad(pcm, (0, (-pcm.numel()) % 640))
                    features = self.transform(pcm)
                    rows = self.audio(
                        features, torch.tensor([features.shape[-1]])
                    ).hidden_states
                    audio_rows.append(rows)
                    spans.extend(
                        "<|audio_start|>" + AUDIO_PAD * block.shape[0] + "<|audio_end|>"
                        for block in rows.split(13)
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
        ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        if len(ids) + request.max_tokens > self.context_limit:
            raise ValueError("prompt exceeds reference service context budget")
        else:
            pass
        rows = torch.cat(audio_rows).contiguous() if audio_rows else None
        if ids.count(self.audio_pad_id) != (rows.shape[0] if rows is not None else 0):
            raise ValueError("audio placeholder count does not match encoder output")
        else:
            pass
        if cancel.is_set():
            raise asyncio.CancelledError
        else:
            pass
        return ids, rows


class FishThinker(FishFrontend):
    def __init__(self, path: Path, companion: str, trust_checkpoint_code: bool) -> None:
        from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

        from sglang_omni.models.fishaudio_drama3.text_config import fish_text_kwargs

        super().__init__(
            path, companion, trust_checkpoint_code, device="cuda", enable_thinking=True
        )
        raw = json.loads((path / "config.json").read_text())
        text_config = Qwen3_5MoeTextConfig(**fish_text_kwargs(raw["text_config"]))
        with init_empty_weights(include_buffers=False):
            self.text = Qwen3_5MoeForCausalLM(text_config)
        load_weights(path, "text", self.text, "cuda")

    @torch.inference_mode()
    def reply(self, request: Completion, cancel: threading.Event) -> tuple[str, str]:
        try:
            prompt_ids, rows = self.prepare(request, cancel)
        except asyncio.CancelledError:
            return "", "stop"
        token_embedding = self.text.get_input_embeddings()
        ids = torch.tensor([prompt_ids], device=token_embedding.weight.device)
        embeddings = token_embedding(ids)
        if rows is not None:
            embeddings[ids == self.audio_pad_id] = rows.to(embeddings.dtype)
        else:
            pass
        if cancel.is_set():
            return "", "stop"
        else:
            pass
        output = self.text.generate(
            input_ids=ids,
            inputs_embeds=embeddings,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=request.max_tokens,
            do_sample=request.temperature > 0,
            **({"temperature": request.temperature} if request.temperature else {}),
            eos_token_id=self.eos,
            pad_token_id=self.tokenizer.pad_token_id,
            stopping_criteria=StoppingCriteriaList([Cancelled(cancel)]),
        )
        tail = output[0, ids.shape[1] :].tolist()
        reason = "stop" if tail and tail[-1] == self.eos else "length"
        if tail and tail[-1] == self.eos:
            tail.pop()
        else:
            pass
        generated = self.tokenizer.decode(tail, skip_special_tokens=False)
        return speakable_text(generated), reason


def speakable_text(generated: str, *, enable_thinking: bool = True) -> str:
    speech = generated.partition("</think>")[2] if enable_thinking else generated
    if any(
        marker in speech.lower()
        for marker in (
            "<think",
            "</think",
            "<tool",
            "</tool",
            "<function",
            "</function",
            "<parameter",
            "</parameter",
            "<|",
        )
    ):
        return ""
    else:
        pass
    return speech.strip()


def serve(model: FishThinker) -> FastAPI:
    app = FastAPI()
    lock = asyncio.Lock()

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{"object": "model", "id": MODEL, "owned_by": "local"}],
        }

    @app.post("/v1/chat/completions")
    async def complete(body: Completion, request: Request):
        if body.model != MODEL:
            raise HTTPException(404, "unknown model")
        else:
            pass
        async with lock:
            if await request.is_disconnected():
                raise HTTPException(499, "client closed request")
            else:
                pass
            cancel = threading.Event()
            task = asyncio.create_task(asyncio.to_thread(model.reply, body, cancel))
            try:
                while not task.done():
                    await asyncio.wait({task}, timeout=0.05)
                    if await request.is_disconnected():
                        cancel.set()
                    else:
                        pass
                text, reason = task.result()
            except ValueError as error:
                raise HTTPException(400, str(error)) from error
            finally:
                cancel.set()
                await asyncio.gather(task, return_exceptions=True)
        return {
            "object": "chat.completion",
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": reason,
                }
            ],
        }

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--atd-path", required=True)
    parser.add_argument("--trust-checkpoint-code", action="store_true")
    parser.add_argument("--port", type=int, default=8003)
    args = parser.parse_args()
    uvicorn.run(
        serve(FishThinker(args.model_path, args.atd_path, args.trust_checkpoint_code)),
        host="127.0.0.1",
        port=args.port,
    )
else:
    pass
