# SPDX-License-Identifier: Apache-2.0
"""LLaVA-OneVision-2.5 without its weights: a byte tokenizer, a small encoder, media, and chat requests for one stage."""

from __future__ import annotations

import base64
import io
import math
import threading
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from sglang.srt.hf_transformers import attach_additional_stop_token_ids
from tokenizers import Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast

from sglang_omni.client.client import Client
from sglang_omni.models.llava_onevision2_5.hf_config import OnevisionEncoderConfig
from sglang_omni.models.llava_onevision2_5.vision_encoder import OnevisionEncoder
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import (
    IncomingMessage,
    OutgoingMessage,
    StageScheduler,
)
from sglang_omni.serve.openai_api import build_chat_generate_request
from sglang_omni.serve.protocol import ChatCompletionRequest
from sglang_omni.utils.json import JsonValue

SPECIAL_TOKEN_IDS = {
    "<|endoftext|>": 248044,
    "<|im_start|>": 248045,
    "<|im_end|>": 248046,
    "<|vision_start|>": 248053,
    "<|vision_end|>": 248054,
    "<|image_pad|>": 248056,
    "<|video_pad|>": 248057,
}
CONTROL_TOKEN_IDS = {"<silence>": 248077, "<response>": 248078}
CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message.role }}\n"
    "{% if message.content is string %}{{ message.content }}{% else %}"
    "{% for part in message.content %}"
    "{% if part.type == 'text' %}{{ part.text }}"
    "{% else %}<|vision_start|><|{{ part.type }}_pad|><|vision_end|>{% endif %}"
    "{% endfor %}{% endif %}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
# note (Yanchuan): one layer, and another epsilon than the default, so nothing can ignore the config.
SMALL_ENCODER_CONFIG = OnevisionEncoderConfig(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=1,
    num_attention_heads=2,
    out_hidden_size=48,
    layer_norm_eps=1e-3,
)
ContentPart = dict[str, str | dict[str, str]]


def byte_tokenizer() -> PreTrainedTokenizerFast:
    """One token per UTF-8 byte, beside the control tokens under their published ids."""
    byte_ids = {
        character: token_id
        for token_id, character in enumerate(
            sorted(pre_tokenizers.ByteLevel.alphabet())
        )
    }
    tokenizer_core = Tokenizer(
        BPE(byte_ids | SPECIAL_TOKEN_IDS | CONTROL_TOKEN_IDS, merges=[])
    )
    tokenizer_core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer_core.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_core,
        eos_token="<|im_end|>",
        chat_template=CHAT_TEMPLATE,
    )
    tokenizer.add_tokens(list(SPECIAL_TOKEN_IDS), special_tokens=True)
    tokenizer.add_tokens(list(CONTROL_TOKEN_IDS))
    attach_additional_stop_token_ids(tokenizer)
    return tokenizer


def small_encoder(**limits: int) -> OnevisionEncoder:
    torch.manual_seed(0)
    return OnevisionEncoder(SMALL_ENCODER_CONFIG, **limits).eval().requires_grad_(False)


def png(width: int, height: int) -> bytes:
    """A picture of this size that differs everywhere."""
    encoded = io.BytesIO()
    gradient = Image.linear_gradient("L").rotate(30).resize((width, height))
    gradient.convert("RGB").save(encoded, format="PNG")
    return encoded.getvalue()


class StandInVideoReader:
    """Takes the place of decord, which has no build for some machines; every frame has its own noise."""

    frame_count = 2
    frame_size = (320, 320)

    def __init__(self, path: str, num_threads: int = 0) -> None:
        self.path = path

    def __len__(self) -> int:
        return self.frame_count

    def get_avg_fps(self) -> float:
        return 1.0

    def seek(self, frame_number: int) -> None:
        pass

    def get_batch(self, frame_numbers: list[int]) -> SimpleNamespace:
        noise = [
            np.random.default_rng(number).bytes(3 * math.prod(self.frame_size))
            for number in frame_numbers
        ]
        pixels = np.frombuffer(b"".join(noise), np.uint8).copy()
        frames = pixels.reshape(-1, *self.frame_size, 3)
        return SimpleNamespace(asnumpy=lambda: frames)


def text(words: str) -> ContentPart:
    return {"type": "text", "text": words}


def media_part(kind: str, content: bytes) -> ContentPart:
    encoded = base64.b64encode(content).decode("ascii")
    return {"type": f"{kind}_url", f"{kind}_url": {"url": f"data:;base64,{encoded}"}}


def picture(width: int, height: int) -> ContentPart:
    return media_part("image", png(width, height))


def chat_payload(
    content: str | list[ContentPart],
    *,
    request_id: str = "request",
    **fields: JsonValue,
) -> StagePayload:
    """The payload the HTTP server submits for one user message."""
    chat_request = ChatCompletionRequest(
        messages=[{"role": "user", "content": content}], **fields
    )
    request = Client.build_omni_request(build_chat_generate_request(chat_request))
    return StagePayload(request_id=request_id, request=request, data=None)


def run_stage(
    scheduler: StageScheduler, *payloads: StagePayload, output_count: int | None = None
) -> list[OutgoingMessage]:
    """What the stage sends for these requests, one message each unless output_count says otherwise; a stage runs only once."""
    for payload in payloads:
        scheduler.inbox.put(IncomingMessage(payload.request_id, "new_request", payload))
    stage_thread = threading.Thread(target=scheduler.start, daemon=True)
    stage_thread.start()
    try:
        return [
            scheduler.outbox.get(timeout=60)
            for _ in range(len(payloads) if output_count is None else output_count)
        ]
    finally:
        scheduler.stop()
        stage_thread.join(timeout=60)
