# SPDX-License-Identifier: Apache-2.0
"""Lower a request into a Zonos3 chat-layout conversation: speech, sound generation, transcription, translation, audio chat and plain continuation.

The system turn names the task and holds voice references and instructions; user turns hold text or compressed audio; the model generates the assistant's audio spans or text.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping
from typing import Literal, get_args
from uuid import uuid4

import torch

from sglang_omni.models.zonos3.chat_format import ChatPromptBuilder, ChatVocabulary
from sglang_omni.models.zonos3.chat_requests import (
    GUIDANCE_OPTIONS,
    MAX_GUIDANCE_SCALE,
    GuidanceTwin,
    Zonos3ChatGenerationInput,
)
from sglang_omni.models.zonos3.components.codec import (
    EXTERNAL_SAMPLES_PER_FRAME,
    SAMPLE_RATE_HZ,
)
from sglang_omni.models.zonos3.components.codec_encoder import Zonos3CodecEncoder
from sglang_omni.models.zonos3.hf_config import Zonos3Config
from sglang_omni.models.zonos3.prompt import (
    REFERENCE_AUDIO_FIELDS,
    REFERENCE_CODE_CACHE_MAX_ITEMS,
    Zonos3ReferenceCodeHook,
    Zonos3ReferenceLatentHook,
    clip_codes,
    number_parameter,
)
from sglang_omni.models.zonos3.request_builders import REQUEST_ERROR_PREFIX
from sglang_omni.models.zonos3.wave_encoder import WaveEncoder
from sglang_omni.preprocessing.cache_key import hash_bytes
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.reference_encoder import ReferenceEncodeService
from sglang_omni.scheduling.speaker_cache import (
    SpeakerArtifactCache,
    SpeakerCacheKey,
    get_speaker_artifact_cache,
)

ChatTask = Literal[
    "tts",
    "generate",
    "asr",
    "translate",
    "chat",
    "caption",
    "continue_audio",
    "continue_text",
]
PREPROCESSING_STAGE = "preprocessing"
# A clip's latents are 4 KiB a frame in float32: ten minutes of input audio are 35 MiB.
CLIP_LATENT_CACHE_BYTES = 512 * 1024 * 1024
# Text is read greedily unless the request sets a temperature.
DEFAULT_TEXT_TEMPERATURE = 0.0
# Audio sampling of a chat-layout checkpoint (Gabriel 2026-12-05); the Mini keeps prompt.py's.
DEFAULT_TEMPERATURE = 1.2
DEFAULT_TOP_K = 240
# note (Gabriel Clark): top_p was 0.6. A start that samples a few silence codes makes silence likelier (codebook 0's top code reaches 0.6-0.7 within half a second), and top-p keeps only a code whose preceding mass is at most top_p, so past 0.6 nothing but that silence code can be drawn: no speech onset, no end-of-audio, silence until the budget. Step 25300, 48 SeedTTS EN texts x 2 seeds, silent / runaway / WER (the model's own ASR): default voice 0.6 14/13/0.017, 0.8 4/0/0.023; cloned voice 0.6 10/12/0.049, 0.8 1/2/0.021.
DEFAULT_TOP_P = 0.8
# 1 disables the repetition penalty; a request's repetition_penalty turns it on.
DEFAULT_REPETITION_PENALTY = 1.0
DEFAULT_TEXT_TOP_K = 50
DEFAULT_TEXT_TOP_P = 1.0
# The most alternatives a request may ask for at each generated text token (top_logprobs).
MAX_TOP_LOGPROBS = 100
DEFAULT_TRANSLATION_LANGUAGE = "English"
TRANSLATION_INSTRUCTION = "Translate the speech into {language}."
SPEAKER_LABEL_INSTRUCTION = "Label each speaker turn as [speaker:k]."
# All voice references of a request together: the longest reference budget of training (chat_reference_budget, 4% of draws).
REFERENCE_BUDGET_SECONDS = 240.0


# note (Gabriel Clark): a speech request without a voice can sample silence and never sample end-of-audio (step 23100: 136 s of near-silence for "Hi, how are you doing today?", the server-wide 2048-frame budget; the same request then took 2.3 s). A speech request that sets no max_new_tokens gets a budget from its text instead: about three times the slowest normal speaking rate, plus time for pauses and tags.
SPEECH_BUDGET_SECONDS = 4.0
SPEECH_BUDGET_CHARACTERS_PER_SECOND = 5.0
SPEECH_BUDGET_TAG_SECONDS = 2.0
SPEECH_BUDGET_MAX_PAUSE_SECONDS = 5.0
# A CJK character or other wide character takes about as long to say as three Latin letters.
WIDE_CHARACTER_WEIGHT = 3.0
SPACE_WEIGHT = 0.5
BRACKET_TAG = re.compile(r"\[[^\[\]\n]{1,60}\]")
PAUSE_TAG = re.compile(r"\[pause:(\d+(?:\.\d+)?)s?\]")
# Speaker turns, backchannels and pauses are control tokens that shape the speech; tag guidance leaves them in.
CONTROL_TAG = re.compile(r"\[(?:backchannel:)?speaker:\d+\]|\[pause:\d+(?:\.\d+)?s?\]")


def without_tags(text: str) -> str:
    """text without its expressive bracket tags ([laughs], [whispering], ...), control tags kept, spacing closed up."""
    stripped = BRACKET_TAG.sub(
        lambda match: match.group(0) if CONTROL_TAG.fullmatch(match.group(0)) else " ",
        text,
    )
    return re.sub(r" +([,.!?;:])", r"\1", re.sub(r"[ \t]{2,}", " ", stripped)).strip()


def untagged_options(options: Mapping[str, object]) -> dict[str, object]:
    """Speech options whose chunks (with their previews) and turns lose their expressive tags."""
    chunks = [
        (
            {
                **chunk,
                "text": without_tags(str(chunk.get("text", ""))),
                **(
                    {"ahead": without_tags(str(chunk["ahead"]))}
                    if chunk.get("ahead")
                    else {}
                ),
            }
            if isinstance(chunk, Mapping)
            else without_tags(str(chunk))
        )
        for chunk in list_option(options, "chunks")
    ]
    turns = [
        {**turn, "text": without_tags(str(turn.get("text", "")))}
        for turn in (
            mapping_item(item, "turns") for item in list_option(options, "turns")
        )
    ]
    return {
        **options,
        **({"chunks": chunks} if chunks else {}),
        **({"turns": turns} if turns else {}),
    }


def speech_frame_budget(text: str) -> int:
    """Codec frames a speech of text may take when the request sets no budget."""
    seconds = SPEECH_BUDGET_SECONDS
    seconds += sum(
        min(float(pause), SPEECH_BUDGET_MAX_PAUSE_SECONDS)
        for pause in PAUSE_TAG.findall(text)
    )
    seconds += SPEECH_BUDGET_TAG_SECONDS * len(BRACKET_TAG.findall(text))
    weight = sum(
        (
            WIDE_CHARACTER_WEIGHT
            if unicodedata.east_asian_width(character) in ("W", "F")
            else SPACE_WEIGHT if character.isspace() else 1.0
        )
        for character in BRACKET_TAG.sub(" ", text)
    )
    seconds += weight / SPEECH_BUDGET_CHARACTERS_PER_SECOND
    return math.ceil(seconds * SAMPLE_RATE_HZ / EXTERNAL_SAMPLES_PER_FRAME)


def spoken_text(text: str, options: Mapping[str, object]) -> str:
    """Everything a speech request voices: its chunks, its turns, or its text."""
    chunks = list_option(options, "chunks")
    turns = list_option(options, "turns")
    if chunks:
        return " ".join(
            str(chunk.get("text", "")) if isinstance(chunk, Mapping) else str(chunk)
            for chunk in chunks
        )
    elif turns:
        return " ".join(
            str(mapping_item(turn, "turns").get("text", "")) for turn in turns
        )
    else:
        return text


def text_option(options: Mapping[str, object], name: str) -> str | None:
    value = options.get(name)
    if value is None or isinstance(value, str):
        return value
    else:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} {name} must be a string")


def list_option(options: Mapping[str, object], name: str) -> list[object]:
    value = options.get(name)
    if value is None:
        return []
    elif isinstance(value, list):
        return value
    else:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} {name} must be a list")


def flag_option(options: Mapping[str, object], name: str) -> bool:
    value = options.get(name)
    if value is None or isinstance(value, bool):
        return bool(value)
    else:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} {name} must be a boolean")


def mapping_item(item: object, name: str) -> Mapping[str, object]:
    if isinstance(item, Mapping):
        return item
    else:
        raise ValueError(
            f"{REQUEST_ERROR_PREFIX} each entry of {name} must be an object"
        )


class Zonos3ChatPreprocessor:
    """Turns a request payload into one carrying Zonos3ChatGenerationInput.

    The task and its options come from the preprocessing entry of the request's stage_params; a transcription or translation route request carries its audio bytes as the input. A chat-route request for a task other than chat or caption gives its input as its last message's text and first audio clip, and its voice references as the references option.
    """

    def __init__(
        self,
        *,
        vocabulary: ChatVocabulary,
        config: Zonos3Config,
        reference_encoder: Zonos3CodecEncoder,
        max_new_tokens: int,
        max_reference_seconds: float,
        max_input_seconds: float,
        wave_encoder: WaveEncoder | None = None,
    ) -> None:
        self.vocabulary = vocabulary
        self.config = config
        # Codec codes: the audio spans a request brings (a history turn's speech, audio to continue), and the context clips of a checkpoint without a wave encoder.
        self.code_service = ReferenceEncodeService(
            Zonos3ReferenceCodeHook(reference_encoder),
            max_items=REFERENCE_CODE_CACHE_MAX_ITEMS,
            log_prefix="Zonos3 clip code cache",
        )
        # note (gabrielclark3330): context clips (voice references, transcription and chat input) of a checkpoint trained with its own wave encoder are that encoder's latents.
        if wave_encoder is None:
            self.clip_service = self.code_service
        else:
            self.clip_service = ReferenceEncodeService(
                Zonos3ReferenceLatentHook(wave_encoder),
                max_items=REFERENCE_CODE_CACHE_MAX_ITEMS,
                max_bytes=CLIP_LATENT_CACHE_BYTES,
                log_prefix="Zonos3 clip latent cache",
            )
        # note (zhaochenyang20): The shared speaker cache can outlive an encoder or its reference frame limit.
        self.encoder_instance_id: str = uuid4().hex
        self.speaker_cache: SpeakerArtifactCache = get_speaker_artifact_cache()
        self.max_new_tokens = max_new_tokens
        self.max_reference_frames = math.floor(
            max_reference_seconds * SAMPLE_RATE_HZ / EXTERNAL_SAMPLES_PER_FRAME
        )
        self.max_input_frames = math.floor(
            max_input_seconds * SAMPLE_RATE_HZ / EXTERNAL_SAMPLES_PER_FRAME
        )
        self.reference_budget_frames = math.floor(
            REFERENCE_BUDGET_SECONDS * SAMPLE_RATE_HZ / EXTERNAL_SAMPLES_PER_FRAME
        )

    def clip_frames(
        self, clip: object, *, max_frames: int, is_span: bool = False
    ) -> torch.Tensor:
        """A clip given as an object with audio or vq_codes, or as encoded audio bytes, as the model reads it.

        A context clip is codes [frames, codebooks], or latents [frames, latent] when the checkpoint has a wave encoder. A span (is_span) is always codes: its frames enter the prompt as audio rows.
        """
        if isinstance(clip, bytes | bytearray | memoryview):
            clip = {"audio": bytes(clip)}
        elif not isinstance(clip, Mapping):
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} an audio clip must be an object with audio "
                f"or vq_codes"
            )
        else:
            pass
        return (
            clip_codes(
                clip,
                config=self.config,
                reference_service=self.code_service if is_span else self.clip_service,
                max_frames=max_frames,
            )
            .t()
            .contiguous()
        )

    def __call__(self, payload: StagePayload) -> StagePayload:
        request = payload.request
        params = request.params
        stage_params = params.get("stage_params") or {}
        options = (
            stage_params.get(PREPROCESSING_STAGE) or {}
            if isinstance(stage_params, Mapping)
            else None
        )
        if not isinstance(options, Mapping):
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} stage_params.{PREPROCESSING_STAGE} must be "
                f"an object"
            )
        else:
            pass
        inputs = request.inputs
        tts_params = request.metadata.get("tts_params") or {}
        assert isinstance(tts_params, Mapping)
        references: list[object] = []
        if request.metadata.get("task") == "asr":
            # A transcription or translation route request: the audio is the input.
            assert isinstance(inputs, Mapping)
            task: ChatTask = "translate" if params.get("task") == "translate" else "asr"
            text = text_option(params, "prompt") or ""
            options = {**options, "audio": inputs["audio_bytes"]}
        elif isinstance(inputs, list) and options.get("task", "chat") in (
            "chat",
            "caption",
        ):
            task = options.get("task", "chat")
            text = ""
            options = {**options, "messages": inputs}
        elif isinstance(inputs, list) and inputs:
            # A chat-route request for another task: its last message holds the text and audio input.
            task = options["task"]
            text, clips, _ = message_content(mapping_item(inputs[-1], "messages"))
            references = list_option(options, "references")
            if clips:
                options = {**options, "audio": clips[0]}
            else:
                pass
        elif isinstance(inputs, str):
            task, text = options.get("task", "tts"), inputs
        elif isinstance(inputs, Mapping) and isinstance(inputs.get("text"), str):
            task, text = options.get("task", "tts"), inputs["text"]
            references = list(inputs.get("references") or [])
        else:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} the input must be text, an object with text "
                f"and references, chat messages, or audio to transcribe"
            )
        if task not in get_args(ChatTask):
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} task must be one of {list(get_args(ChatTask))}"
            )
        else:
            pass
        seed = params.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError(f"{REQUEST_ERROR_PREFIX} seed must be an integer")
        else:
            pass
        builder = ChatPromptBuilder(config=self.config)
        vocabulary = self.vocabulary
        scripted_text_ids: list[tuple[int, ...]] = []
        stop_token_ids: set[int] = set()
        starts_in_audio_span = True
        span_prefix_codes = torch.empty(
            (0, self.config.codebook_count), dtype=torch.int64
        )
        scales = {
            condition: number_parameter(options, name, 1.0)
            for condition, name in GUIDANCE_OPTIONS.items()
        }
        if not all(1.0 <= scale <= MAX_GUIDANCE_SCALE for scale in scales.values()):
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} {', '.join(GUIDANCE_OPTIONS.values())} must be "
                f"in [1, {MAX_GUIDANCE_SCALE}] (1 turns guidance off)"
            )
        else:
            pass
        top_logprobs = number_parameter(options, "top_logprobs", 0)
        if (
            top_logprobs != int(top_logprobs)
            or not 0 <= top_logprobs <= MAX_TOP_LOGPROBS
        ):
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} top_logprobs must be an integer in "
                f"[0, {MAX_TOP_LOGPROBS}]"
            )
        else:
            pass
        guidance: tuple[GuidanceTwin, ...] = ()
        if task == "tts":
            scripted_text_ids = self.build_speech(
                builder, text, references, options, tts_params
            )
            guidance = self.guidance_twins(
                text, references, options, tts_params, scales
            )
        elif task == "generate":
            builder.add_text(
                [vocabulary.control("system"), vocabulary.control("generate")]
                + vocabulary.text(" " + text)
                + [vocabulary.control("assistant"), vocabulary.control("audio")]
            )
        elif task == "continue_audio":
            # Plain audio rows after the two boundary ids; the second one opens the span.
            builder.add_text([vocabulary.begin_of_text_id, vocabulary.end_of_text_id])
            clip = options.get("audio")
            if clip is None:
                pass
            elif isinstance(clip, Mapping) and clip.get("vq_codes") is not None:
                span_prefix_codes = self.clip_frames(
                    clip, max_frames=self.max_input_frames, is_span=True
                )
            else:
                # note (Gabriel Clark): an encoded clip's last frame covers the padding after its final sample, which the model reads as the audio ending: end-of-audio probability 0.92-0.999 with that frame and at most 0.004 without it, on clips cut mid-word.
                span_prefix_codes = self.clip_frames(
                    clip, max_frames=self.max_input_frames, is_span=True
                )[:-1]
            builder.add_audio_span_prefix(span_prefix_codes)
        elif task == "continue_text":
            builder.add_text(
                [vocabulary.begin_of_text_id] + vocabulary.plain_text(text)
            )
            starts_in_audio_span = False
            stop_token_ids = {vocabulary.end_of_text_id}
        elif task in ("asr", "translate"):
            self.build_transcription(builder, task, text, options)
            starts_in_audio_span = False
            stop_token_ids = {vocabulary.control("end"), vocabulary.control("more")}
        else:
            self.build_chat(builder, task, text, options)
            starts_in_audio_span = False
            stop_token_ids = {vocabulary.control("end")}
        # note (Gabriel Clark): raw-audio rows were trained as single segments, each closed by end-of-audio, so a continuation of a finished utterance ends within a few frames (step 23100, 3 whole SeedTTS clips x 4 seeds: median 0.07-0.3 s, mostly silence; cut mid-utterance: 0.2-2.2 s that finish the sentence); min_seconds keeps free audio going.
        min_new_frames = (
            math.ceil(
                number_parameter(options, "min_seconds", 0.0)
                * SAMPLE_RATE_HZ
                / EXTERNAL_SAMPLES_PER_FRAME
            )
            if task in ("continue_audio", "generate")
            else 0
        )
        default_max_new_tokens = self.max_new_tokens
        if task == "tts":
            # The speech's frames, each span's codebook flush, and the scripted text rows between spans.
            default_max_new_tokens = min(
                self.max_new_tokens,
                speech_frame_budget(spoken_text(text, options))
                + (len(scripted_text_ids) + 1) * (self.config.codebook_count + 1)
                + sum(len(ids) for ids in scripted_text_ids),
            )
        else:
            pass
        # The request's temperature applies to what it generates, audio or text.
        temperature = number_parameter(
            params,
            "temperature",
            DEFAULT_TEMPERATURE if starts_in_audio_span else DEFAULT_TEXT_TEMPERATURE,
        )
        return StagePayload(
            request_id=payload.request_id,
            request=request,
            data=Zonos3ChatGenerationInput(
                prompt_rows=builder.rows(),
                context_segments=tuple(builder.context_segments),
                starts_in_audio_span=starts_in_audio_span,
                span_prefix_codes=span_prefix_codes,
                scripted_text_ids=tuple(scripted_text_ids),
                stop_token_ids=frozenset(stop_token_ids),
                max_new_tokens=int(
                    number_parameter(params, "max_new_tokens", default_max_new_tokens)
                ),
                temperature=(
                    temperature if starts_in_audio_span else DEFAULT_TEMPERATURE
                ),
                top_k=int(number_parameter(params, "top_k", DEFAULT_TOP_K)),
                top_p=number_parameter(params, "top_p", DEFAULT_TOP_P),
                repetition_penalty=number_parameter(
                    params, "repetition_penalty", DEFAULT_REPETITION_PENALTY
                ),
                text_temperature=(
                    DEFAULT_TEXT_TEMPERATURE if starts_in_audio_span else temperature
                ),
                text_top_k=int(
                    number_parameter(options, "text_top_k", DEFAULT_TEXT_TOP_K)
                ),
                text_top_p=number_parameter(options, "text_top_p", DEFAULT_TEXT_TOP_P),
                seed=seed,
                min_new_frames=min_new_frames,
                guidance_requested=any(scale > 1.0 for scale in scales.values()),
                guidance=guidance,
                top_logprobs=int(top_logprobs),
            ),
        )

    def build_speech(
        self,
        builder: ChatPromptBuilder,
        text: str,
        references: list[object],
        options: Mapping[str, object],
        tts_params: Mapping[str, object],
    ) -> list[tuple[int, ...]]:
        """Adds a synthesis prompt up to the audio token of its first span; returns the scripted text rows that follow each span but the last.

        chunks: text arriving in pieces, each voiced as its own span; a chunk given as an object may carry ahead, a preview of the words that follow it. turns: one exchange per speaker turn. history: earlier turns of the conversation, each with a speaker number and text, audio, or neither; the target then names its speaker too.
        """
        vocabulary = self.vocabulary
        chunks = [
            chunk if isinstance(chunk, Mapping) else {"text": str(chunk)}
            for chunk in list_option(options, "chunks")
        ]
        turns = [mapping_item(turn, "turns") for turn in list_option(options, "turns")]
        history = [
            mapping_item(turn, "history") for turn in list_option(options, "history")
        ]
        if chunks and turns:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} chunks and turns cannot be combined"
            )
        else:
            pass
        system_ids = [vocabulary.control("system"), vocabulary.control("tts")]
        if chunks:
            system_ids.append(vocabulary.control("stream"))
        else:
            pass
        if flag_option(options, "pauses"):
            system_ids.append(vocabulary.control("pauses"))
        else:
            pass
        builder.add_text(system_ids)
        for speaker_number, (transcript, codes) in self.speaker_references(
            references, tts_params
        ).items():
            reference_ids = [vocabulary.speaker(speaker_number)]
            if transcript:
                reference_ids += vocabulary.text(" " + transcript)
            else:
                pass
            builder.add_text(reference_ids + [vocabulary.control("audio")])
            builder.add_context(codes, self.config.speech_reference_frames_per_row)
        descriptions = [str(item) for item in list_option(options, "descriptions")]
        instructions = text_option(tts_params, "instructions")
        if instructions:
            descriptions.insert(0, instructions)
        else:
            pass
        for description in descriptions:
            builder.add_text(vocabulary.text(" " + description))
        if history:
            target_speaker_number = options.get("speaker", 1)
            assert isinstance(target_speaker_number, int)
            target_speaker_ids = [vocabulary.speaker(target_speaker_number)]
        else:
            target_speaker_ids = []
        for turn in history:
            speaker_number = turn.get("speaker", 1)
            assert isinstance(speaker_number, int)
            turn_text = text_option(turn, "text")
            if turn_text is None:
                builder.add_text(
                    [vocabulary.control("skip"), vocabulary.speaker(speaker_number)]
                )
            elif not any(
                turn.get(field_name) is not None
                for field_name in (*REFERENCE_AUDIO_FIELDS, "data", "vq_codes")
            ):
                builder.add_text(
                    [vocabulary.control("user"), vocabulary.speaker(speaker_number)]
                    + vocabulary.text(turn_text)
                )
            else:
                builder.add_text(
                    [vocabulary.control("user"), vocabulary.speaker(speaker_number)]
                    + vocabulary.text(turn_text)
                    + [vocabulary.control("assistant"), vocabulary.control("audio")]
                )
                builder.add_audio_span(
                    self.clip_frames(
                        turn, max_frames=self.max_input_frames, is_span=True
                    )
                )
                builder.add_text([vocabulary.control("end")])
        if chunks:
            separator = text_option(options, "chunk_separator")
            separator = " " if separator is None else separator
            chunk_ids: list[list[int]] = []
            for chunk_index, chunk in enumerate(chunks):
                ids = vocabulary.text(
                    ("" if chunk_index == 0 else separator) + str(chunk["text"])
                )
                ahead = text_option(chunk, "ahead")
                if ahead and chunk_index < len(chunks) - 1:
                    ids += [vocabulary.control("ahead")] + vocabulary.text(
                        separator + ahead
                    )
                elif chunk_index == len(chunks) - 1:
                    ids.append(vocabulary.control("eot"))
                else:
                    pass
                chunk_ids.append(ids)
            builder.add_text(
                [vocabulary.control("user")]
                + target_speaker_ids
                + chunk_ids[0]
                + [vocabulary.control("assistant"), vocabulary.control("audio")]
            )
            return [
                (vocabulary.control("more"), *ids, vocabulary.control("audio"))
                for ids in chunk_ids[1:]
            ]
        elif turns:
            turn_ids = [
                (
                    vocabulary.control("user"),
                    vocabulary.speaker(int(turn.get("speaker", 1))),
                    *vocabulary.text(str(turn.get("text", ""))),
                    vocabulary.control("assistant"),
                    vocabulary.control("audio"),
                )
                for turn in turns
            ]
            builder.add_text(list(turn_ids[0]))
            return [(vocabulary.control("end"), *ids) for ids in turn_ids[1:]]
        else:
            builder.add_text(
                [vocabulary.control("user")]
                + target_speaker_ids
                + vocabulary.text(text)
                + [vocabulary.control("assistant"), vocabulary.control("audio")]
            )
            return []

    def guidance_twins(
        self,
        text: str,
        references: list[object],
        options: Mapping[str, object],
        tts_params: Mapping[str, object],
        scales: Mapping[str, float],
    ) -> tuple[GuidanceTwin, ...]:
        """A twin prompt for each condition the request has and guides above scale 1: without its voice references, without its descriptions and instructions, or with its text's expressive tags removed."""
        spoken = spoken_text(text, options)
        variants = {
            "reference": (text, [], options, tts_params) if references else None,
            "instruction": (
                (
                    text,
                    references,
                    {**options, "descriptions": []},
                    {**tts_params, "instructions": None},
                )
                if list_option(options, "descriptions")
                or text_option(tts_params, "instructions")
                else None
            ),
            "tag": (
                (without_tags(text), references, untagged_options(options), tts_params)
                if any(
                    not CONTROL_TAG.fullmatch(tag)
                    for tag in BRACKET_TAG.findall(spoken)
                )
                else None
            ),
        }
        twins = []
        for condition, variant in variants.items():
            if variant is None or scales[condition] == 1.0:
                continue
            else:
                builder = ChatPromptBuilder(config=self.config)
                self.build_speech(builder, *variant)
                twins.append(
                    GuidanceTwin(
                        condition=condition,
                        scale=scales[condition],
                        prompt_rows=builder.rows(),
                        context_segments=tuple(builder.context_segments),
                    )
                )
        return tuple(twins)

    def speaker_references(
        self, references: list[object], tts_params: Mapping[str, object]
    ) -> dict[int, tuple[str | None, torch.Tensor]]:
        """Each speaker's transcript (or None) and codes [frames, codebooks], speakers in order of first appearance.

        A reference without a speaker number is speaker k for the k-th reference. Clips that share a speaker number become one reference, as training joins the spans of one speaker into one context segment: their codes in order, and their transcripts joined when every clip has one.
        """
        clips_by_speaker: dict[int, list[Mapping[str, object]]] = {}
        for reference_index, reference in enumerate(references, start=1):
            reference = mapping_item(reference, "references")
            speaker_number = reference.get("speaker", reference_index)
            if isinstance(speaker_number, bool) or not isinstance(speaker_number, int):
                raise ValueError(
                    f"{REQUEST_ERROR_PREFIX} a reference's speaker must be an integer"
                )
            else:
                clips_by_speaker.setdefault(speaker_number, []).append(reference)
        speaker_references: dict[int, tuple[str | None, torch.Tensor]] = {}
        voice_name = tts_params.get("uploaded_voice_name")
        voice_version = tts_params.get("uploaded_voice_created_at")
        for speaker_number, clips in clips_by_speaker.items():
            reference_key: SpeakerCacheKey | None = None
            cached_codes: torch.Tensor | None = None
            audio_path = clips[0].get("audio_path")
            # note (zhaochenyang20): Only the speech service resolves a single uploaded voice. Ad hoc references and supplied codes must not reuse that voice's entry.
            if (
                len(references) == 1
                and isinstance(voice_name, str)
                and type(voice_version) is int
                and isinstance(audio_path, str)
                and audio_path.startswith("data:audio/")
                and audio_path == tts_params.get("ref_audio")
                and clips[0].get("vq_codes") is None
            ):
                audio_digest = hash_bytes(audio_path.encode())
                reference_key = SpeakerCacheKey(
                    model_type="zonos3_chat",
                    voice_name=voice_name,
                    voice_version=voice_version,
                    artifact_kind=f"reference_codes:{self.encoder_instance_id}:{audio_digest}",
                )
                artifact = self.speaker_cache.get(reference_key)
                cached_codes = artifact if isinstance(artifact, torch.Tensor) else None
            else:
                pass
            if cached_codes is not None:
                codes = [self.clip_service.hook.load_artifact(cached_codes)]
            else:
                codes = [
                    self.clip_frames(clip, max_frames=self.max_reference_frames)
                    for clip in clips
                ]
                if reference_key is not None:
                    self.speaker_cache.put(
                        reference_key, self.clip_service.hook.store_artifact(codes[0])
                    )
                else:
                    pass
            # note (Gabriel Clark): an encoded clip's last frame covers the padding after its final sample and reads as the audio ending (see continue_audio); training's joined spans are cut from longer recordings, so a clip followed by another loses that frame.
            codes = [clip_codes[:-1] for clip_codes in codes[:-1]] + codes[-1:]
            transcripts = [(text_option(clip, "text") or "").strip() for clip in clips]
            speaker_references[speaker_number] = (
                " ".join(transcripts) if all(transcripts) else None,
                codes[0] if reference_key is not None else torch.cat(codes),
            )
        total_frames = sum(codes.shape[0] for _, codes in speaker_references.values())
        if total_frames > self.reference_budget_frames:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} the voice references hold "
                f"{total_frames * EXTERNAL_SAMPLES_PER_FRAME / SAMPLE_RATE_HZ:.0f} s of "
                f"audio; at most {REFERENCE_BUDGET_SECONDS:.0f} s, all speakers together"
            )
        else:
            return speaker_references

    def build_transcription(
        self,
        builder: ChatPromptBuilder,
        task: ChatTask,
        instruction: str,
        options: Mapping[str, object],
    ) -> None:
        """Adds a transcription or translation prompt up to where the text starts.

        audio_chunks with transcripts: audio arriving in pieces, with the transcripts of the pieces already heard; the text of the last piece is generated. instructions: system-turn instruction pieces used as written, in place of the translation template.
        """
        vocabulary = self.vocabulary
        audio_chunks = list_option(options, "audio_chunks")
        transcripts = [str(item) for item in list_option(options, "transcripts")]
        system_ids = [vocabulary.control("system"), vocabulary.control("asr")]
        if audio_chunks:
            system_ids.append(vocabulary.control("stream"))
        else:
            pass
        if flag_option(options, "pauses"):
            system_ids.append(vocabulary.control("pauses"))
        else:
            pass
        instructions = [str(item) for item in list_option(options, "instructions")]
        if instructions:
            pass
        elif task == "translate":
            language = (
                text_option(options, "target_language") or DEFAULT_TRANSLATION_LANGUAGE
            )
            instructions.append(TRANSLATION_INSTRUCTION.format(language=language))
        elif flag_option(options, "speaker_labels"):
            instructions.append(SPEAKER_LABEL_INSTRUCTION)
        else:
            pass
        if instruction:
            instructions.append(instruction)
        else:
            pass
        for item in instructions:
            system_ids += vocabulary.text(" " + item)
        builder.add_text(system_ids + [vocabulary.control("user")])
        frames_per_row = self.config.input_audio_frames_per_row
        if not audio_chunks:
            builder.add_text([vocabulary.control("audio")])
            builder.add_context(
                self.clip_frames(
                    options.get("audio"), max_frames=self.max_input_frames
                ),
                frames_per_row,
            )
            builder.add_text([vocabulary.control("assistant")])
        elif len(transcripts) != len(audio_chunks) - 1:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} transcripts must cover every audio chunk "
                f"but the last"
            )
        else:
            is_final = flag_option(options, "is_final")
            for chunk_index, chunk in enumerate(audio_chunks):
                is_last = chunk_index == len(audio_chunks) - 1
                builder.add_text([vocabulary.control("audio")])
                builder.add_context(
                    self.clip_frames(chunk, max_frames=self.max_input_frames),
                    frames_per_row,
                )
                following_ids: list[int] = []
                if is_last and is_final:
                    following_ids.append(vocabulary.control("eot"))
                else:
                    pass
                if chunk_index == 0:
                    following_ids.append(vocabulary.control("assistant"))
                else:
                    pass
                if not is_last:
                    transcript = transcripts[chunk_index]
                    if transcript:
                        following_ids += vocabulary.text(
                            transcript if chunk_index == 0 else " " + transcript
                        )
                    else:
                        pass
                    following_ids.append(vocabulary.control("more"))
                else:
                    pass
                if following_ids:
                    builder.add_text(following_ids)
                else:
                    pass

    def build_chat(
        self,
        builder: ChatPromptBuilder,
        task: ChatTask,
        text: str,
        options: Mapping[str, object],
    ) -> None:
        """Adds an audio chat or caption prompt up to the assistant's next answer.

        messages: user turns with text, audio, or both, and the assistant's earlier text answers; without messages the request's own text and audio are the one user turn. A user turn given as content parts keeps their order, so text and clips can alternate (a label before each clip); a turn given as text and audio fields puts its audio first unless it sets question_first.
        """
        vocabulary = self.vocabulary
        messages = [
            mapping_item(message, "messages")
            for message in list_option(options, "messages")
        ]
        if not messages:
            messages = [{"role": "user", "text": text, "audio": options.get("audio")}]
        else:
            pass
        builder.add_text([vocabulary.control("system"), vocabulary.control(task)])
        for message in messages:
            message_text, clips, is_text_first = message_content(message)
            if message.get("role") == "assistant":
                builder.add_text(
                    vocabulary.text(message_text) + [vocabulary.control("end")]
                )
                continue
            elif message.get("role") != "user":
                raise ValueError(
                    f"{REQUEST_ERROR_PREFIX} a message role must be user or assistant"
                )
            else:
                pass
            builder.add_text([vocabulary.control("user")])
            for part in ordered_parts(message, message_text, clips, is_text_first):
                if isinstance(part, str):
                    builder.add_text(vocabulary.text(" " + part))
                else:
                    builder.add_text([vocabulary.control("audio")])
                    builder.add_context(
                        self.clip_frames(part, max_frames=self.max_input_frames),
                        self.config.input_audio_frames_per_row,
                    )
            builder.add_text([vocabulary.control("assistant")])


def ordered_parts(
    message: Mapping[str, object],
    message_text: str,
    clips: list[object],
    is_text_first: bool,
) -> list[object]:
    """A user turn's text pieces (str) and clips in the order they are laid out.

    Content parts keep their own order, each non-empty text piece apart; text and audio fields give the text before or after the one clip.
    """
    content = message.get("content")
    if isinstance(content, list):
        parts: list[object] = []
        clip_iterator = iter(clips)
        for part in content:
            part = mapping_item(part, "content")
            if part.get("type") == "text":
                text = str(part.get("text", ""))
                if text:
                    parts.append(text)
                else:
                    pass
            else:
                parts.append(next(clip_iterator))
        return parts
    elif not message_text:
        return list(clips)
    elif is_text_first:
        return [message_text, *clips]
    else:
        return [*clips, message_text]


def message_content(
    message: Mapping[str, object],
) -> tuple[str, list[object], bool]:
    """Text, audio clips and whether the text comes first, of a chat message given as content parts or as text and audio fields.

    Fields put the audio first, as most training conversations do, unless the message sets question_first.
    """
    content = message.get("content")
    if isinstance(content, str):
        return content, [], True
    elif isinstance(content, list):
        texts: list[str] = []
        clips: list[object] = []
        is_text_first = False
        for part in content:
            part = mapping_item(part, "content")
            part_type = part.get("type")
            if part_type == "text":
                is_text_first = is_text_first or not clips
                texts.append(str(part.get("text", "")))
            elif part_type == "input_audio":
                audio = mapping_item(part.get("input_audio"), "input_audio")
                clips.append(
                    {
                        "data": audio.get("data"),
                        "media_type": f"audio/{audio.get('format') or 'wav'}",
                    }
                )
            elif part_type == "audio_url":
                clips.append(
                    {
                        "audio": mapping_item(part.get("audio_url"), "audio_url").get(
                            "url"
                        )
                    }
                )
            else:
                raise ValueError(
                    f"{REQUEST_ERROR_PREFIX} a content part must be text, input_audio "
                    f"or audio_url"
                )
        return " ".join(texts), clips, is_text_first
    else:
        clip = message.get("audio")
        return (
            str(message.get("text") or ""),
            [] if clip is None else [clip],
            flag_option(message, "question_first"),
        )
