# SPDX-License-Identifier: Apache-2.0
"""Thinker requests of Sophon-Realtime (speech in, reply text out) and their results.

A request is either one speech clip with optional instructions (system prompt) and prompt (text before the speech), or a chat conversation in which every input_audio part stands where it was said. A thinker option turn_question asks the turn question instead (turn_question_version 3: the six-option question), assistant_prefix continues words already spoken, and say makes the reply exactly the given text. For a conversation, enable_thinking opens a thought, and assistant_reasoning puts a thought in the reply's think block, closed (the reply goes on after it) or, with reasoning_open, open (the thought goes on).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import time
from array import array
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.mrope_rope_index import get_rope_index
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.qwen3_omni.request_builders import resolve_seed
from sglang_omni.models.sophon_realtime.processing import (
    AUDIO_PLACEHOLDER,
    INPUT_SAMPLE_RATE_HZ,
    DuplexJevAudioProcessor,
)
from sglang_omni.models.sophon_realtime.routing import (
    ChatMessage,
    chat_messages,
    content_parts,
    stream_targets,
    thinker_params,
    wants_speech,
)
from sglang_omni.models.sophon_realtime.turn_question import (
    IDLE,
    SPEAKING,
    action_question,
    answer_probabilities,
    turn_question,
)
from sglang_omni.preprocessing.transcription import (
    police_request_audio,
    prepare_audio,
    resolve_audio_source,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.token_text_streaming import (
    make_token_text_stream_output_builder,
)
from sglang_omni.scheduling.types import StreamOutputBuilder
from sglang_omni.utils.audio import audio_fingerprint, audio_fingerprint_int, load_audio

AUDIO_SOURCE_NAME = "Sophon-Realtime"
MAX_CLIP_SECONDS = 120
MAX_CONVERSATION_SECONDS = 600
CHAT_ROLES = ("system", "user", "assistant", "tool")
DEFAULT_LANGUAGE = "zh"


@dataclass(kw_only=True)
class SophonThinkerRequestData(SGLangARRequestData):
    output_ids: list[int] | None = None
    audio_seconds: float = 0.0
    is_turn_question: bool = False
    option_order: list[int] | None = None
    # (token id, logprob) of the first output position, set by the model runner for a turn question
    turn_top_logprobs: list[tuple[int, float]] | None = None
    # A said text: the model runner allows only these tokens, in order
    forced_token_ids: list[int] | None = None
    # The talker speaks this reply while it is written
    is_spoken: bool = False
    # The v2 speaker's first clause of a reply (an empty assistant prefix)
    opens_reply: bool = False
    engine_start_seconds: float = 0.0


def input_audio_bytes(part: ChatMessage) -> bytes:
    input_audio = part.get("input_audio")
    if not isinstance(input_audio, dict) or not isinstance(
        input_audio.get("data"), str
    ):
        raise ValueError("an input_audio part needs base64 data")
    else:
        return base64.b64decode(input_audio["data"])


def sophon_audio_source(payload: StagePayload) -> object:
    """The one speech clip of a request: an upload, the audios list, or an input_audio content part."""
    inputs = payload.request.inputs
    if isinstance(inputs, dict) and inputs.get("audios"):
        audios = inputs["audios"]
        audios = audios if isinstance(audios, list) else [audios]
        if len(audios) != 1:
            raise ValueError(
                f"Sophon-Realtime takes one audio clip per request, got {len(audios)}"
            )
        else:
            return audios[0]
    else:
        pass
    for message in chat_messages(payload):
        for part in content_parts(message):
            if part.get("type") == "input_audio":
                return input_audio_bytes(part)
            else:
                pass
    return resolve_audio_source(payload)


THINK_OPEN = "<think>\n"
EMPTY_THOUGHT = "<think>\n\n</think>\n\n"


def with_reasoning(prompt: str, reasoning: str, is_closed: bool) -> str:
    """The generation prompt with this thought in its think block: closed, the reply goes on after it (Sophon-Realtime v2's speaker); open, the thought goes on."""
    if prompt.endswith(EMPTY_THOUGHT):
        head = prompt[: -len(EMPTY_THOUGHT)]
    elif prompt.endswith(THINK_OPEN):
        head = prompt[: -len(THINK_OPEN)]
    else:
        head = prompt
    if is_closed:
        return head + THINK_OPEN + reasoning.strip() + "\n</think>\n\n"
    else:
        return head + THINK_OPEN + reasoning


IMAGE_PLACEHOLDER = "<|image|>"
MEDIA_PLACEHOLDER = re.compile(
    "(" + re.escape(AUDIO_PLACEHOLDER) + "|" + re.escape(IMAGE_PLACEHOLDER) + ")"
)
MAX_IMAGES = 4


def image_bytes(part: ChatMessage) -> bytes:
    """An image_url part's image: a data URL (or bare base64), never fetched from the network."""
    image_url = part.get("image_url")
    url = image_url.get("url") if isinstance(image_url, dict) else image_url
    if not isinstance(url, str) or not url:
        raise ValueError("an image_url part needs a data URL")
    elif url.startswith("data:"):
        return base64.b64decode(url.split(",", 1)[1])
    elif url.startswith(("http://", "https://", "file:")):
        raise ValueError("Sophon-Realtime takes images as data URLs")
    else:
        return base64.b64decode(url)


@dataclass(kw_only=True)
class SophonVision:
    """What the request builder needs of the vision tower: its image processor and the tokens around an image."""

    image_processor: object
    image_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int
    spatial_merge_size: int

    def __call__(self, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Pixel patches, their (t, h, w) grid and the number of image tokens."""
        processed = self.image_processor(images=[image], return_tensors="pt")
        grid_thw = processed["image_grid_thw"]
        tokens = int(grid_thw.prod()) // self.spatial_merge_size**2
        return processed["pixel_values"], grid_thw, tokens


@dataclass(kw_only=True)
class RenderedPrompt:
    text: str
    clips: list[np.ndarray]
    is_conversation: bool
    option_order: list[int] | None
    # The clips and images in the order of their placeholders in text
    media: list[np.ndarray | Image.Image] | None = None


@dataclass(kw_only=True)
class SophonThinkerRequestBuilder:
    tokenizer: PreTrainedTokenizerBase
    audio_processor: DuplexJevAudioProcessor
    audio_token_id: int
    max_new_tokens: int
    context_length: int
    stop_token_ids: list[int]
    vision: SophonVision | None = None

    def chat_template(
        self,
        messages: list[dict[str, str]],
        enable_thinking: bool = False,
        tools: list[dict[str, object]] | None = None,
    ) -> str:
        if tools:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
                tools=tools,
            )
        else:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )

    def single_clip_prompt(
        self, payload: StagePayload, params: dict[str, object]
    ) -> RenderedPrompt:
        clip = prepare_audio(
            payload,
            source_name=AUDIO_SOURCE_NAME,
            target_sample_rate=INPUT_SAMPLE_RATE_HZ,
            source_resolver=sophon_audio_source,
            max_duration_s=MAX_CLIP_SECONDS,
        ).waveform
        if params.get("turn_question"):
            if params["turn_question"] in (IDLE, SPEAKING):
                question, option_order = action_question(
                    str(params.get("language") or DEFAULT_LANGUAGE),
                    str(params["turn_question"]),
                    str(params.get("assistant_said") or ""),
                )
            else:
                question, option_order = turn_question(
                    str(params.get("language") or DEFAULT_LANGUAGE),
                    str(params.get("assistant_said") or ""),
                    int(params.get("turn_question_version") or 1),
                )
            return RenderedPrompt(
                text=self.chat_template([{"role": "user", "content": question}]),
                clips=[clip],
                is_conversation=False,
                option_order=option_order,
            )
        else:
            messages = []
            if params.get("instructions"):
                messages.append(
                    {"role": "system", "content": str(params["instructions"])}
                )
            else:
                pass
            # note (BKtensor): a text prompt goes before the speech, the order the thinker was trained on
            prompt = str(params.get("prompt") or "") + AUDIO_PLACEHOLDER
            messages.append({"role": "user", "content": prompt})
            return RenderedPrompt(
                text=self.chat_template(messages),
                clips=[clip],
                is_conversation=False,
                option_order=None,
            )

    def conversation_prompt(
        self,
        messages: list[ChatMessage],
        params: dict[str, object],
        payload: StagePayload,
    ) -> RenderedPrompt:
        """The whole conversation, each input_audio part one audio placeholder where it stands."""
        rendered: list[dict[str, str]] = []
        clips: list[np.ndarray] = []
        media: list[np.ndarray | Image.Image] = []
        for message in messages:
            role = message.get("role")
            if role not in CHAT_ROLES:
                continue
            else:
                pass
            content = ""
            for part in content_parts(message):
                if part.get("type") == "text":
                    content += str(part.get("text") or "")
                elif part.get("type") == "input_audio":
                    clips.append(
                        load_audio(
                            police_request_audio(input_audio_bytes(part)),
                            source_name=AUDIO_SOURCE_NAME,
                            target_sample_rate=INPUT_SAMPLE_RATE_HZ,
                        )
                    )
                    media.append(clips[-1])
                    content += AUDIO_PLACEHOLDER
                elif part.get("type") == "image_url":
                    if self.vision is None:
                        raise ValueError(
                            "this Sophon-Realtime checkpoint has no vision tower"
                        )
                    else:
                        pass
                    media.append(
                        Image.open(io.BytesIO(image_bytes(part))).convert("RGB")
                    )
                    content += IMAGE_PLACEHOLDER
                else:
                    pass
            rendered.append({"role": str(role), "content": content})
        inputs = payload.request.inputs
        if isinstance(inputs, dict) and inputs.get("audios"):
            clip = prepare_audio(
                payload,
                source_name=AUDIO_SOURCE_NAME,
                target_sample_rate=INPUT_SAMPLE_RATE_HZ,
                source_resolver=sophon_audio_source,
                max_duration_s=MAX_CLIP_SECONDS,
            ).waveform
            for rendered_message in reversed(rendered):
                if rendered_message["role"] == "user":
                    rendered_message["content"] += AUDIO_PLACEHOLDER
                    break
            else:
                raise ValueError("top-level audios require a user message")
            clips.append(clip)

        conversation_samples = sum(len(clip) for clip in clips)
        if len(media) - len(clips) > MAX_IMAGES:
            raise ValueError(
                f"Sophon-Realtime takes up to {MAX_IMAGES} images per conversation"
            )
        elif conversation_samples > MAX_CONVERSATION_SECONDS * INPUT_SAMPLE_RATE_HZ:
            raise ValueError(
                f"Sophon-Realtime accepts up to {MAX_CONVERSATION_SECONDS} s of audio per conversation"
            )
        else:
            pass
        if rendered and rendered[0]["role"] != "system" and params.get("instructions"):
            rendered.insert(
                0, {"role": "system", "content": str(params["instructions"])}
            )
        else:
            pass
        tools = params.get("tools")
        text = self.chat_template(
            rendered,
            enable_thinking=bool(params.get("enable_thinking")),
            tools=tools if isinstance(tools, list) else None,
        )
        reasoning = params.get("assistant_reasoning")
        if isinstance(reasoning, str):
            text = with_reasoning(
                text, reasoning, is_closed=not params.get("reasoning_open")
            )
        else:
            pass
        text += str(params.get("assistant_prefix") or "")
        return RenderedPrompt(
            text=text,
            clips=clips,
            is_conversation=True,
            option_order=None,
            media=media,
        )

    def image_item(
        self, image: Image.Image, input_ids: list[int], rope_ids: list[int]
    ) -> tuple[MultimodalDataItem, torch.Tensor]:
        """Appends one image's tokens, vision start, pads and vision end, and returns its item and grid."""
        vision = self.vision
        assert vision is not None
        pixel_values, grid_thw, tokens = vision(image)
        image_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            hash=int.from_bytes(
                hashlib.blake2b(image.tobytes(), digest_size=8).digest(), "big"
            ),
            feature=pixel_values,
            model_specific_data={"image_grid_thw": grid_thw},
        )
        image_item.set_pad_value()
        input_ids.append(vision.vision_start_token_id)
        rope_ids.append(vision.vision_start_token_id)
        image_start = len(input_ids)
        image_item.offsets = [(image_start, image_start + tokens - 1)]
        input_ids.extend([image_item.pad_value] * tokens)
        rope_ids.extend([vision.image_token_id] * tokens)
        input_ids.append(vision.vision_end_token_id)
        rope_ids.append(vision.vision_end_token_id)
        return image_item, grid_thw

    def __call__(self, payload: StagePayload) -> SophonThinkerRequestData:
        params = thinker_params(payload)
        messages = chat_messages(payload)
        if messages and not params.get("turn_question"):
            prompt = self.conversation_prompt(messages, params, payload)
        else:
            prompt = self.single_clip_prompt(payload, params)
        media = prompt.media if prompt.media is not None else list(prompt.clips)
        # The text between placeholders: even indices are text, odd ones the placeholders.
        pieces = MEDIA_PLACEHOLDER.split(prompt.text)
        if len(pieces) != 2 * len(media) + 1:
            raise ValueError(
                f"the prompt holds {len(pieces) // 2} media placeholders for {len(media)} clips and images"
            )
        else:
            pass
        input_ids = self.tokenizer.encode(pieces[0], add_special_tokens=False)
        # The ids the multimodal rotary positions are computed from: image tokens are image_token_id there.
        rope_ids = list(input_ids)
        audio_items: list[MultimodalDataItem] = []
        image_grids: list[torch.Tensor] = []
        fingerprints: list[str] = []
        audio_tokens = 0
        for item, text_after in zip(media, pieces[2::2]):
            if isinstance(item, Image.Image):
                assert self.vision is not None
                image_item, grid_thw = self.image_item(item, input_ids, rope_ids)
                audio_items.append(image_item)
                image_grids.append(grid_thw)
                text_ids = self.tokenizer.encode(text_after, add_special_tokens=False)
                input_ids.extend(text_ids)
                rope_ids.extend(text_ids)
                continue
            else:
                clip = item
            chunks = self.audio_processor(clip)
            fingerprints.append(audio_fingerprint(clip))
            audio_item = MultimodalDataItem(
                modality=Modality.AUDIO,
                hash=audio_fingerprint_int(fingerprints[-1]),
                feature=chunks.features,
                model_specific_data={
                    "mel_lengths": chunks.mel_lengths,
                    "token_lengths": chunks.token_lengths,
                },
            )
            audio_item.set_pad_value()
            audio_start = len(input_ids)
            audio_item.offsets = [(audio_start, audio_start + chunks.num_tokens - 1)]
            input_ids.extend([audio_item.pad_value] * chunks.num_tokens)
            rope_ids.extend([self.audio_token_id] * chunks.num_tokens)
            text_ids = self.tokenizer.encode(text_after, add_special_tokens=False)
            input_ids.extend(text_ids)
            rope_ids.extend(text_ids)
            audio_items.append(audio_item)
            audio_tokens += chunks.num_tokens

        is_turn_question = prompt.option_order is not None
        if is_turn_question:
            max_new_tokens = 1
            forced_token_ids = None
        elif params.get("say"):
            forced_token_ids = self.tokenizer.encode(
                str(params["say"]), add_special_tokens=False
            ) + [self.stop_token_ids[0]]
            max_new_tokens = len(forced_token_ids) + 1
        else:
            max_new_tokens = int(params.get("max_new_tokens") or self.max_new_tokens)
            forced_token_ids = None
        if len(input_ids) + max_new_tokens > self.context_length:
            raise ValueError(
                "Sophon-Realtime input and output exceed the context length"
            )
        else:
            pass
        if audio_items:
            mm_inputs = MultimodalInputs(
                mm_items=audio_items, num_image_tokens=audio_tokens
            )
            mm_inputs.audio_token_id = self.audio_token_id
            # note (BKtensor): the Qwen3.5 backbone of v2 rotates by multimodal positions; speech takes text positions, as in training, images their grid.
            if image_grids:
                assert self.vision is not None
                mm_inputs.im_token_id = self.vision.image_token_id
                positions, delta = get_rope_index(
                    self.vision.spatial_merge_size,
                    self.vision.image_token_id,
                    -1,
                    self.vision.vision_start_token_id,
                    "qwen3_5",
                    input_ids=torch.tensor([rope_ids], dtype=torch.long),
                    image_grid_thw=torch.cat(image_grids),
                )
                mm_inputs.mrope_positions = positions[:, 0, :].to(torch.int64)
                mm_inputs.mrope_position_delta = delta.reshape(1, 1).to(torch.int64)
            else:
                mm_inputs.mrope_positions = (
                    torch.arange(len(input_ids), dtype=torch.int64)
                    .unsqueeze(0)
                    .repeat(3, 1)
                )
                mm_inputs.mrope_position_delta = torch.zeros((1, 1), dtype=torch.int64)
        else:
            mm_inputs = None
        # A turn question is read greedily from its first token and a said text is forced, so only a free reply takes the sampling options.
        is_free_reply = not is_turn_question and forced_token_ids is None
        temperature = float(params.get("temperature") or 0.0) if is_free_reply else 0.0
        sampling = SamplingParams(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=float(params.get("top_p") or 1.0) if is_free_reply else 1.0,
            top_k=int(params.get("top_k") or -1) if is_free_reply else -1,
            repetition_penalty=float(params.get("repetition_penalty", 1.0)),
            stop=params.get("stop") if is_free_reply else None,
            stop_token_ids=[
                *self.stop_token_ids,
                *(params.get("stop_token_ids") or [] if is_free_reply else []),
            ],
            sampling_seed=resolve_seed(params) if is_free_reply else None,
        )
        sampling.normalize(self.tokenizer)
        sampling.verify(len(self.tokenizer))
        scheduler_request = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=array("q", input_ids),
            sampling_params=sampling,
            vocab_size=len(self.tokenizer),
            # A conversation shares its prefix with the next turn's; each clip's pad ids already tell clips apart.
            extra_key=(
                None if prompt.is_conversation or not fingerprints else fingerprints[0]
            ),
        )
        scheduler_request.tokenizer = self.tokenizer
        scheduler_request.multimodal_inputs = mm_inputs
        return SophonThinkerRequestData(
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            req=scheduler_request,
            stage_payload=payload,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            audio_seconds=sum(len(clip) for clip in prompt.clips)
            / INPUT_SAMPLE_RATE_HZ,
            is_turn_question=is_turn_question,
            option_order=prompt.option_order,
            forced_token_ids=forced_token_ids,
            is_spoken=wants_speech(payload),
            opens_reply=params.get("assistant_prefix") == "",
            engine_start_seconds=time.perf_counter(),
        )


@dataclass(kw_only=True)
class SophonThinkerResultAdapter:
    tokenizer: PreTrainedTokenizerBase
    # In the speech pipeline the thinker streams token ids to the talker and decode, not text to the client.
    speech_pipeline: bool

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    def __call__(self, request: SophonThinkerRequestData) -> StagePayload:
        payload = request.stage_payload
        assert payload is not None
        output_ids = list(request.output_ids or [])
        data: dict[str, object] = {
            "text": self.decode(output_ids).strip(),
            "token_ids": output_ids,
            "finish_reason": request.finish_reason,
            "duration_s": request.audio_seconds,
            "usage": {
                "engine_time_s": time.perf_counter() - request.engine_start_seconds,
                "prompt_tokens": len(request.input_ids),
                "completion_tokens": len(output_ids),
            },
            "modality": "text",
        }
        if request.is_turn_question:
            top_logprobs = {
                self.tokenizer.decode([token_id]): logprob
                for token_id, logprob in request.turn_top_logprobs or []
            }
            data["turn_top_logprobs"] = top_logprobs
            data["option_order"] = request.option_order
            # The answer as text, so an HTTP client reads it: the letter and P(option) in option order.
            data["text"] = json.dumps(
                {
                    "answer": data["text"],
                    "probs": turn_probabilities(
                        top_logprobs, request.option_order or []
                    ),
                }
            )
        else:
            pass
        return StagePayload(
            request_id=payload.request_id, request=payload.request, data=data
        )

    def stream_builder(self) -> StreamOutputBuilder[SophonThinkerRequestData]:
        if self.speech_pipeline:
            builder = token_stream_builder
        else:
            builder = make_token_text_stream_output_builder(
                decode_fn=self.decode,
                build_message_data=lambda text: {
                    "text": text,
                    "modality": "text",
                    "stage_name": "thinker",
                },
                build_message_metadata=lambda token_id: {
                    "modality": "text",
                    "token_id": token_id,
                },
                pending_ids_attr="sophon_pending_token_ids",
                last_emit_attr="sophon_last_emit_seconds",
                eos_token_id=None,
                allow_terminal_flush=True,
            )

        def build(
            request_id: str, request: SophonThinkerRequestData, output: OutgoingMessage
        ) -> list[OutgoingMessage]:
            # A turn question answers with its result's JSON (letter and probs), not a streamed letter.
            if request.is_turn_question:
                return []
            else:
                return builder(request_id, request, output)

        return build


def token_stream_builder(
    request_id: str, request: SophonThinkerRequestData, output: OutgoingMessage
) -> list[OutgoingMessage]:
    """One message per reply token to each stream target: the talker needs every id, decode detokenizes for the client."""
    if output.data is None:
        return []
    else:
        token_id = int(output.data)
        return [
            OutgoingMessage(
                request_id=request_id,
                type="stream",
                data=torch.tensor([token_id], dtype=torch.long),
                target=target,
                metadata={"token_id": token_id},
            )
            for target in stream_targets(request.stage_payload)
        ]


def build_decode_result(payload: StagePayload, is_streaming: bool) -> dict[str, object]:
    """The thinker's result, without its text when that text already went out as a stream; a turn question's never does."""
    result = dict(payload.data or {})
    if is_streaming and "option_order" not in result:
        result.pop("text", None)
    else:
        pass
    return result


def turn_probabilities(
    top_logprobs: dict[str, float], option_order: list[int]
) -> list[float] | None:
    """P(finished, not finished, back-channel, hesitating); None when no option letter is among the top tokens."""
    try:
        return answer_probabilities(top_logprobs, option_order)
    except ValueError:
        return None
