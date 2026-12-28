# SPDX-License-Identifier: Apache-2.0
"""Read a LLaVA-OneVision-2.5 chat request: its options, its messages and the media they name."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import groupby

from transformers import PreTrainedTokenizerBase, Qwen2VLImageProcessor

from sglang_omni.models.llava_onevision2_5.constants import (
    ResolvedInputLimit,
    engine_input_limit,
)
from sglang_omni.models.llava_onevision2_5.media_sources import (
    MAX_PICTURE_PIXELS,
    MediaSource,
    RequestMedia,
)
from sglang_omni.models.llava_onevision2_5.payloads import PreparedRequest
from sglang_omni.models.llava_onevision2_5.pictures import (
    CHAT_PICTURE_FORMATS,
    read_picture,
)
from sglang_omni.models.llava_onevision2_5.prompt import (
    check_plain_text,
    expand_visuals,
)
from sglang_omni.models.llava_onevision2_5.request_builders import build_sampling_params
from sglang_omni.models.llava_onevision2_5.request_options import (
    read_sampling_options,
    read_video_sampling,
)
from sglang_omni.models.llava_onevision2_5.rope_positions import (
    prompt_rope_positions,
    visual_span_starts,
)
from sglang_omni.models.llava_onevision2_5.visual_inputs import (
    INVALID_REQUEST_PREFIX,
    PromptBudget,
    VideoSampling,
    VisualInput,
    prepare_image,
    prepare_video,
)
from sglang_omni.preprocessing.text import TemplateMessage, split_content_parts
from sglang_omni.proto.request import OmniRequest
from sglang_omni.utils.json import JsonValue

MESSAGE_ROLES = ("system", "user", "assistant")


def read_messages(
    inputs: JsonValue, tokenizer: PreTrainedTokenizerBase, max_text_characters: int
) -> tuple[list[TemplateMessage], list[MediaSource]]:
    """The checked messages of a request for the chat template, and their media in prompt order."""
    if isinstance(inputs, Mapping):
        messages = inputs.get("messages")
        top_level_parts = [
            {"type": part_type, part_type: location}
            for field, part_type in (
                ("images", "image_url"),
                ("videos", "video_url"),
                ("audios", "audio_url"),
            )
            for location in inputs.get(field) or []
        ]
    else:
        messages = inputs
        top_level_parts = []
    try:
        template_messages, media = split_content_parts(messages)
        if top_level_parts:
            # note (Yanchuan): media outside the messages open the last user turn, as in the recorded prompts, or form one of their own.
            if template_messages and template_messages[-1]["role"] == "user":
                earlier_messages = messages[:-1]
                last_content = messages[-1].get("content") or []
            else:
                earlier_messages = messages
                last_content = []
            if isinstance(last_content, str):
                last_content = [{"type": "text", "text": last_content}]
            else:
                pass
            content = [*top_level_parts, *last_content]
            template_messages, media = split_content_parts(
                [*earlier_messages, {"role": "user", "content": content}]
            )
        else:
            pass
    except ValueError as error:
        raise ValueError(f"{INVALID_REQUEST_PREFIX} {error}") from error
    if media.audios:
        raise ValueError(f"{INVALID_REQUEST_PREFIX} the model takes no audio")
    else:
        locations = {"image": iter(media.images), "video": iter(media.videos)}
    sources: list[MediaSource] = []
    texts: list[str] = []
    for message in template_messages:
        if message["role"] not in MESSAGE_ROLES:
            raise ValueError(
                f"{INVALID_REQUEST_PREFIX} a message role must be one of {MESSAGE_ROLES}"
            )
        elif isinstance(message["content"], str):
            texts.append(message["content"])
        else:
            # note (Yanchuan): the template joins neighbouring texts, so a control token split over them is only visible in the whole run.
            for kind, parts in groupby(
                message["content"], key=lambda part: part["type"]
            ):
                if kind == "text":
                    texts.append("".join(part["text"] for part in parts))
                else:
                    sources.extend(
                        MediaSource(kind=kind, location=next(locations[kind]))
                        for _ in parts
                    )
    character_count = sum(map(len, texts))
    if character_count > max_text_characters:
        raise ValueError(
            f"{INVALID_REQUEST_PREFIX} the text has {character_count} characters, and more than {max_text_characters} are always longer than the model's context length"
        )
    else:
        for text in texts:
            check_plain_text(text, tokenizer)
    return template_messages, sources


class ChatRequestReader:
    """Turns chat requests into prompts for the language model; every worker of the stage uses the same one."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        image_processor: Qwen2VLImageProcessor,
        *,
        context_length: int,
        resolved_input_limit: ResolvedInputLimit,
        vocab_size: int,
        decode_threads: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.configured_input_limit = engine_input_limit(context_length)
        self.resolved_input_limit = resolved_input_limit
        self.vocab_size = vocab_size
        self.decode_threads = decode_threads
        # note (Yanchuan): every character of a vocabulary entry stands for one byte, and the tokenizer composes characters first, which makes a text at most three times shorter. A longer text cannot fit, so it is not even tokenized.
        self.max_token_characters = 3 * max(map(len, tokenizer.get_vocab()))

    @property
    def input_limit(self) -> int:
        token_count = self.resolved_input_limit.token_count
        if token_count is None:
            return self.configured_input_limit
        else:
            return min(self.configured_input_limit, token_count)

    def prepare(
        self, request: OmniRequest, request_media: RequestMedia
    ) -> PreparedRequest:
        """Everything that can be refused without the media is, before any of them is fetched."""
        if request.metadata.get("output_modalities") not in (None, ["text"]):
            raise ValueError(
                f"{INVALID_REQUEST_PREFIX} the only output modality is text"
            )
        else:
            sampling_options = read_sampling_options(
                request.params, vocab_size=self.vocab_size
            )
        sampling_params = build_sampling_params(
            **sampling_options.model_dump(),
            vocab_size=self.vocab_size,
            tokenizer=self.tokenizer,
        )
        video_sampling = read_video_sampling(request.metadata)
        messages, sources = read_messages(
            request.inputs, self.tokenizer, self.max_token_characters * self.input_limit
        )
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        input_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        budget = PromptBudget(input_limit=self.input_limit)
        # note (Yanchuan): each image or video still has one placeholder token here, which its own tokens replace.
        budget.add(len(input_ids) - len(sources))
        visuals = self.load_visuals(sources, video_sampling, budget, request_media)
        if visuals:
            input_ids = self.tokenizer.encode(
                expand_visuals(prompt_text, visuals), add_special_tokens=False
            )
            # note (Yanchuan): the budget lacks only the times of the video frames and the tokens around them.
            budget.add(len(input_ids) - budget.token_count)
        else:
            pass
        frame_grids = [grid for visual in visuals for grid in visual.frame_grids]
        return PreparedRequest(
            input_ids=input_ids,
            positions=prompt_rope_positions(input_ids, frame_grids),
            span_starts=visual_span_starts(
                input_ids, [grid.pad_count for grid in frame_grids]
            ),
            sampling_params=sampling_params,
            visuals=visuals,
            embeddings=[],
        )

    def load_visuals(
        self,
        sources: list[MediaSource],
        video_sampling: VideoSampling,
        budget: PromptBudget,
        request_media: RequestMedia,
    ) -> list[VisualInput]:
        """Fetch, decode and resize the media in prompt order, until one no longer fits in the budget."""
        visuals: list[VisualInput] = []
        for source in sources:
            media = request_media.load(source)
            if source.kind == "image":
                visuals.append(
                    prepare_image(
                        read_picture(
                            media,
                            formats=CHAT_PICTURE_FORMATS,
                            max_pixels=MAX_PICTURE_PIXELS,
                        ),
                        self.image_processor,
                        budget=budget,
                    )
                )
            else:
                visuals.append(
                    prepare_video(
                        media,
                        video_sampling,
                        self.image_processor,
                        budget=budget,
                        decode_threads=self.decode_threads,
                        check_progress=request_media.check,
                    )
                )
        # note (Yanchuan): a request can end while its last medium is processed, and then needs no prompt.
        request_media.check()
        return visuals
