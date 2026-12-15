# SPDX-License-Identifier: Apache-2.0
"""Build native Index-Translate prompts and SGLang prefill requests."""

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.managers.schedule_batch import MultimodalInputs, Req
from sglang.srt.multimodal.mrope_rope_index import get_rope_index
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import AutoConfig, AutoImageProcessor, WhisperFeatureExtractor

from sglang_omni.models.index_translate import AUDIO_LIMIT_SECONDS, IndexRequestError
from sglang_omni.models.index_translate.media import (
    SAMPLE_RATE,
    audio_source,
    decode_clip,
    prepare_asr_audio,
    read_clip,
    recognition_windows,
)
from sglang_omni.models.index_translate.package import OmniPackage
from sglang_omni.models.index_translate.subtitles import (
    SubtitleWindows,
    subtitle_prompt,
)
from sglang_omni.models.qwen3_asr.audio_lengths import qwen3_asr_num_audio_tokens
from sglang_omni.preprocessing.image import ImageMediaIO
from sglang_omni.preprocessing.resource_connector import get_global_resource_connector
from sglang_omni.preprocessing.text import (
    ContentMedia,
    TemplateMessage,
    split_content_parts,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.exact_text_streaming import ExactTextStreamState
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData

AUDIO_PAD = "<|audio_pad|>"
EN_ASR = "<audio>\n请准确转写整段英语语音，所有内容写成一行，只保留英语原文。"
# The 2B and 35B decoders can complete a cut-off sentence or omit later
# sentences. Mentioning truncation makes the 9B decoder emit extra text.
ZH_ASR = "以下录音可能在句中结束，转写为中文，不要添加内容。<audio>"
CHINESE_ASR_PENALTY = {"9B": 1.02, "35B": 1.01}
ASR_PROMPTS = {
    "2B": {
        "zh": ZH_ASR,
        "en": "Transcribe the complete recording in English on one line. Do not add timestamps or translations. <audio>",
    },
    "9B": {
        "zh": "请准确转写以下语音，只输出中文原文：<audio>",
        "en": EN_ASR,
    },
    "35B": {
        "zh": ZH_ASR,
        "en": EN_ASR,
    },
}


class TranslationOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: Literal["zh", "en"] | None = None
    task: Literal["translate", "transcribe"] | None = None
    target_language: str | None = None
    context: list[str] = Field(default_factory=list)
    glossary: list[str] = Field(default_factory=list)

    @classmethod
    def from_payload(cls, payload: StagePayload) -> "TranslationOptions":
        stages = payload.request.params.get("stage_params")
        options = stages.get("translate", {}) if isinstance(stages, dict) else {}
        try:
            return cls.model_validate(options)
        except ValidationError as error:
            issue = error.errors(include_input=False)[0]
            raise IndexRequestError(f"Field {issue['loc']} {issue['msg']}") from error


@dataclass(kw_only=True)
class SpeechTranscript:
    text: str
    target: str
    duration_s: float
    start_time: float
    prompt_tokens: int
    completion_tokens: int
    truncated: bool
    remaining_audio: list[torch.Tensor] = field(default_factory=list)

    def instruction(self) -> str:
        direction = (
            "以下文本翻译为英文" if self.target == "en" else "以下英文文本翻译为中文"
        )
        return f"请将{direction}，直接输出翻译结果，不要进行任何解释。\n\n{self.text}"


@dataclass(kw_only=True)
class TranslationRequest(SGLangARRequestData):
    audio_features: list[torch.Tensor] = field(default_factory=list)
    remaining_audio: list[torch.Tensor] = field(default_factory=list)
    audio_starts: list[int] = field(default_factory=list)
    audio_embeddings: list[torch.Tensor] = field(default_factory=list)
    image_pixels: torch.Tensor | None = None
    image_grid: torch.Tensor | None = None
    image_positions: torch.Tensor | None = None
    duration_s: float = 0.0
    language: str | None = None
    only_translation: bool = False
    stream_state: ExactTextStreamState | None = None
    is_default_asr: bool = False
    timestamp_start_id: int | None = None
    asr_penalty: float | None = None
    asr_factors: torch.Tensor | None = None
    digit_ids: frozenset[int] = frozenset()
    start_time: float = field(default_factory=time.perf_counter)

    @property
    def guard_repetition(self) -> bool:
        return self.is_default_asr or self.only_translation

    @property
    def transcribing_for_translation(self) -> bool:
        return self.is_default_asr and self.only_translation


def chat_inputs(payload: StagePayload) -> tuple[list[TemplateMessage], ContentMedia]:
    source = payload.request.inputs
    if not isinstance(source, dict):
        return split_content_parts(source)
    else:
        messages, media = split_content_parts(source.get("messages", []))
    images = source.get("images", [])
    audios = source.get("audios", [])
    if source.get("videos") or media.videos:
        raise IndexRequestError("Index-Translate accepts audio, images or text")
    elif (media.images and images) or (media.audios and audios):
        raise IndexRequestError(
            "Supply each modality in the messages or at the top level"
        )
    elif images:
        if not messages or messages[-1]["role"] != "user":
            raise IndexRequestError("Images need a user message")
        else:
            content = messages[-1]["content"]
            parts = (
                [{"type": "text", "text": content}]
                if isinstance(content, str)
                else content
            )
            messages[-1]["content"] = [{"type": "image"} for _ in images] + parts
            media.images = images
    else:
        pass
    media.audios = media.audios or audios
    return messages, media


def audio_instruction(messages: list[TemplateMessage]) -> str:
    if len(messages) != 1 or messages[0]["role"] != "user":
        raise IndexRequestError("Audio accepts a single user message")
    else:
        content = messages[0]["content"]
        return (
            content
            if isinstance(content, str)
            else "".join(
                part["text"] if part["type"] == "text" else "<audio>"
                for part in content
            )
        )


class TranslationProcessor:
    audio_limit_seconds = AUDIO_LIMIT_SECONDS
    uses_draft = False

    def __init__(
        self, language_dir: Path, context_length: int, package: OmniPackage | None
    ) -> None:
        # The seven releases specify Qwen2 tokenization. Inferring it from
        # the decoder class changes how combining marks are grouped.
        self.tokenizer = get_tokenizer(
            str(language_dir), trust_remote_code=False, tokenizer_type="qwen2"
        )
        self.context_length = context_length
        self.audio_pad_id = self.tokenizer.convert_tokens_to_ids(AUDIO_PAD)
        self.stop_ids = [
            self.tokenizer.eos_token_id,
            self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
        ]
        self.feature_extractor = WhisperFeatureExtractor(
            feature_size=128,
            sampling_rate=SAMPLE_RATE,
            chunk_length=AUDIO_LIMIT_SECONDS,
        )
        (self.newline_id,) = self.tokenizer.encode("\n", add_special_tokens=False)
        (self.bracket_id,) = self.tokenizer.encode("[", add_special_tokens=False)
        self.digit_ids = frozenset(
            self.tokenizer.encode("0123456789", add_special_tokens=False)
        )
        if package is not None:
            self.scale = package.scale
            self.vision_config = AutoConfig.from_pretrained(package.image_processor)
            self.image_processor = AutoImageProcessor.from_pretrained(
                package.image_processor, min_pixels=65536, max_pixels=1048576
            )
        else:
            config = AutoConfig.from_pretrained(language_dir).get_text_config()
            self.scale = "9B" if config.hidden_size == 4096 else "2B"
            self.vision_config = self.image_processor = None

    def encode_audio(
        self,
        request: TranslationRequest,
        instruction: str,
        audios: Sequence[str | bytes | torch.Tensor],
    ) -> list[int]:
        if instruction.count("<audio>") != len(audios) or AUDIO_PAD in instruction:
            raise IndexRequestError("Supply one audio placeholder per clip")
        else:
            pass
        for audio in audios:
            if isinstance(audio, torch.Tensor):
                waveform = audio.numpy()
            else:
                waveform = decode_clip(read_clip(audio), self.audio_limit_seconds)
            request.duration_s += len(waveform) / SAMPLE_RATE
            if not 0 < len(waveform) <= self.audio_limit_seconds * SAMPLE_RATE:
                raise IndexRequestError(
                    f"Audio clips must be nonempty and at most {self.audio_limit_seconds} seconds"
                )
            elif request.is_default_asr:
                if not isinstance(audio, torch.Tensor):
                    waveform, *rest = recognition_windows(waveform)
                    request.remaining_audio = [torch.from_numpy(clip) for clip in rest]
                else:
                    pass
                waveform = prepare_asr_audio(waveform, self.scale)
            else:
                pass
            # Leave zeros after the final STFT window so the global log-mel maximum is unchanged.
            extractor = self.feature_extractor
            frames = (len(waveform) + extractor.hop_length - 1) // extractor.hop_length
            extracted = extractor(
                waveform,
                max_length=min(extractor.n_samples, len(waveform) + extractor.n_fft),
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
            )
            request.audio_features.append(
                extracted.input_features[0, :, :frames].contiguous()
            )
        instruction = instruction.replace(
            "<audio>", f"<|audio_start|>{AUDIO_PAD}<|audio_end|>"
        )
        prompt = f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        offset = 0
        for features in request.audio_features:
            start = input_ids.index(self.audio_pad_id, offset)
            count = qwen3_asr_num_audio_tokens(features.shape[1])
            input_ids[start : start + 1] = [self.audio_pad_id] * count
            request.audio_starts.append(start)
            offset = start + count
        return input_ids

    def encode_image(
        self, request: TranslationRequest, prompt: str, images: list[str]
    ) -> tuple[list[int], MultimodalInputs]:
        connector = get_global_resource_connector()
        decoded = [connector.load_resource(url, ImageMediaIO()) for url in images]
        processed = self.image_processor(decoded, return_tensors="pt")
        grid = processed.image_grid_thw
        request.image_grid = grid
        request.image_pixels = processed.pixel_values
        config = self.vision_config
        merge_size = config.vision_config.spatial_merge_size
        image_token = self.tokenizer.convert_ids_to_tokens(config.image_token_id)
        sections = prompt.split(image_token)
        if len(sections) != len(images) + 1:
            raise IndexRequestError("Image placeholders do not match image count")
        else:
            prompt = sections[0]
        for shape, section in zip(grid, sections[1:], strict=True):
            prompt += image_token * (int(shape.prod()) // merge_size**2) + section
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        tokens = torch.tensor(ids)
        position_ids, delta = get_rope_index(
            spatial_merge_size=merge_size,
            image_token_id=config.image_token_id,
            video_token_id=config.video_token_id,
            vision_start_token_id=config.vision_start_token_id,
            model_type=config.model_type,
            input_ids=tokens.unsqueeze(0),
            image_grid_thw=grid,
        )
        request.image_positions = torch.where(tokens == config.image_token_id)[0]
        return ids, MultimodalInputs(
            mm_items=[],
            mrope_positions=position_ids[:, 0],
            mrope_position_delta=delta[0],
        )

    def finish(
        self,
        request: TranslationRequest,
        input_ids: list[int],
        sampling: SamplingParams,
        multimodal: MultimodalInputs | None = None,
    ) -> TranslationRequest:
        assert request.stage_payload is not None
        if len(input_ids) + sampling.max_new_tokens > self.context_length:
            raise IndexRequestError(
                "Index-Translate input and output exceed the context length"
            )
        else:
            pass
        sampling.normalize(self.tokenizer)
        sampling.verify(len(self.tokenizer))
        request.req = Req(
            rid=request.stage_payload.request_id,
            origin_input_text="",
            origin_input_ids=input_ids,
            sampling_params=sampling,
            vocab_size=len(self.tokenizer),
        )
        request.req.tokenizer = self.tokenizer
        request.digit_ids = self.digit_ids
        request.req.multimodal_inputs = multimodal
        request.input_ids = torch.tensor(input_ids, dtype=torch.long)
        request.max_new_tokens = sampling.max_new_tokens
        request.temperature = sampling.temperature
        return request

    def omni_audio_prompt(
        self,
        request: TranslationRequest,
        options: TranslationOptions,
        messages: list[TemplateMessage],
    ) -> str:
        assert request.stage_payload is not None
        params = request.stage_payload.request.params
        prompt = audio_instruction(messages) if messages else params.get("prompt") or ""
        target = options.target_language
        language = (
            options.language
            or params.get("language")
            or ("en" if target == "zh" else "zh")
        )
        task = options.task or params.get("task", "transcribe")
        custom = prompt.replace("<audio>", "").strip()
        prompts = ASR_PROMPTS[self.scale]
        if language not in prompts:
            raise IndexRequestError(
                "Index-Translate Omni supports Chinese and English audio"
            )
        elif task == "translate" or target:
            target = target or ("zh" if language == "en" else "en")
            if target not in prompts or target == language:
                raise IndexRequestError(
                    "Audio translation requires opposite zh and en languages"
                )
            else:
                request.language = target
            if not custom:
                # Use the same decoder for recognition and translation. Only
                # the second pass emits user-visible tokens.
                prompt = prompts[language]
                request.is_default_asr = True
                request.only_translation = True
            else:
                pass
        else:
            request.language = language
            prompt = prompt if custom else prompts[language]
            # A global repetition penalty drops repeated words in English ASR.
            request.is_default_asr = not custom
        if request.is_default_asr:
            # A leading bracket cues a timestamp even with the transcription instruction.
            request.timestamp_start_id = self.bracket_id
            # In a translation the user's sampling controls apply to the second pass.
            if language == "zh" and (
                request.only_translation or "repetition_penalty" not in params
            ):
                request.asr_penalty = CHINESE_ASR_PENALTY.get(self.scale)
            else:
                pass
        else:
            pass
        return prompt if "<audio>" in prompt else prompt + "<audio>"

    def __call__(self, payload: StagePayload) -> TranslationRequest:
        params = payload.request.params
        options = TranslationOptions.from_payload(payload)
        request = TranslationRequest(stage_payload=payload)
        multimodal = None
        if isinstance(payload.data, SubtitleWindows):
            windows = payload.data
            source = options.language or params.get("language")
            target = options.target_language or ("zh" if source == "en" else "en")
            if source and source != ("en" if target == "zh" else "zh"):
                raise IndexRequestError(
                    "Subtitles translate Chinese speech, or English speech to Chinese"
                )
            else:
                request.language = target
            prompt = subtitle_prompt(
                target, options.context, options.glossary, windows, self.scale == "9B"
            )
            input_ids = self.encode_audio(request, prompt, [windows.current_clip()])
            default_budget = 2000
        else:
            inputs = payload.request.inputs
            if isinstance(payload.data, SpeechTranscript):
                transcript = payload.data
                media = ContentMedia()
                request.start_time = transcript.start_time
                request.language = transcript.target
                if transcript.remaining_audio:
                    messages = []
                    clips = [transcript.remaining_audio[0]]
                    request.remaining_audio = transcript.remaining_audio[1:]
                else:
                    messages = [{"role": "user", "content": transcript.instruction()}]
                    clips = []
                    request.duration_s = transcript.duration_s
                    request.only_translation = True
            elif isinstance(inputs, dict) and "messages" not in inputs:
                messages, media = [], ContentMedia()
                clips = [audio_source(payload)]
            else:
                messages, media = chat_inputs(payload)
                clips = media.audios
            if media.videos or (clips and media.images):
                raise IndexRequestError("Use separate audio and image requests")
            elif clips:
                prompt = self.omni_audio_prompt(request, options, messages)
                input_ids = self.encode_audio(request, prompt, clips)
                default_budget = 256
            else:
                default_budget = 4096
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                if media.images:
                    input_ids, multimodal = self.encode_image(
                        request, prompt, media.images
                    )
                else:
                    input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        available = self.context_length - len(input_ids)
        budget = int(params.get("max_new_tokens", min(default_budget, available)))
        if (
            request.is_default_asr
            and not request.only_translation
            and isinstance(payload.data, SpeechTranscript)
            and "max_new_tokens" in params
        ):
            budget -= payload.data.completion_tokens
        else:
            pass
        if budget < 1 or available < 1:
            raise IndexRequestError(
                "Index-Translate requires space for at least one output token"
            )
        elif request.transcribing_for_translation:
            # A short target limit must not cut off the source. A longer
            # request can use its full budget in both passes.
            budget = min(available, max(default_budget, budget))
            params = {}
        else:
            pass
        penalty = float(params.get("repetition_penalty", 1.0))
        if self.uses_draft and request.asr_penalty is not None:
            # The shared verify penalty covers the drafts before each row.
            penalty, request.asr_penalty = request.asr_penalty, None
        else:
            pass
        sampling = SamplingParams(
            max_new_tokens=budget,
            temperature=float(params.get("temperature", 0.0)),
            top_p=float(params.get("top_p", 1.0)),
            top_k=int(params.get("top_k", -1)),
            repetition_penalty=penalty,
            # A newline can start a translation. The 35B decoder also
            # uses it between sentences and can stop early when it is blocked.
            logit_bias=(
                {str(self.newline_id): -10000.0}
                if request.is_default_asr and self.scale != "35B"
                else None
            ),
            stop_token_ids=self.stop_ids,
            stop=params.get("stop"),
            stop_regex=(
                payload.data.stop_regex()
                if isinstance(payload.data, SubtitleWindows)
                else None
            ),
        )
        return self.finish(request, input_ids, sampling, multimodal)
