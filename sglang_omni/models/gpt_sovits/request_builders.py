# SPDX-License-Identifier: Apache-2.0
"""GPT-SoVITS request boundary: the speech API validator, request parsing and the preprocessing that builds GPTSoVITSState."""

from __future__ import annotations

import base64
import logging
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import TypedDict

import torch

from sglang_omni.models.gpt_sovits.config import (
    ENCODED_REQUESTS,
    GPTSoVITSPipelineConfig,
)
from sglang_omni.models.gpt_sovits.encoders.bert import ChineseBertEncoder
from sglang_omni.models.gpt_sovits.encoders.bert_graph import host_int64_tensor
from sglang_omni.models.gpt_sovits.encoders.reference import (
    MIN_REFERENCE_SECONDS,
    ReferenceAudio,
    ReferenceEncoder,
    ReferenceFeatures,
    ReferenceFeaturesCacheHook,
    StoredReferenceFeatures,
)
from sglang_omni.models.gpt_sovits.engine_builder import REQUEST_ERROR_PREFIX, SEED_BITS
from sglang_omni.models.gpt_sovits.frontend.text_frontend import (
    FrontendLanguage,
    FrontendResult,
    TextFrontend,
    split_sentences,
)
from sglang_omni.models.gpt_sovits.model_runner import TextToSemanticState
from sglang_omni.models.gpt_sovits.payload_types import GPTSoVITSState, SentenceStream
from sglang_omni.models.gpt_sovits.sovits.config import (
    FLOW_MATCHING_VERSIONS,
    SoVITSVersion,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.reference_encoder import (
    KeyedReferenceEncodeHook,
    ReferenceEncodeService,
)
from sglang_omni.serve.protocol import CreateSpeechRequest
from sglang_omni.serve.server_warmup import warmup_tone_wav_bytes
from sglang_omni.serve.speech_service import (
    SpeechRequestUpdates,
    SpeechRequestValidator,
)
from sglang_omni.utils.audio import decode_audio_data_uri
from sglang_omni.utils.audio_payload import audio_data_uri_from_reference

logger = logging.getLogger(__name__)

# note (XXXXRT666): Chinese mode reads English spans as English and the rest as Chinese; Auto is accepted as the same mode
FRONTEND_LANGUAGES: dict[str, FrontendLanguage] = {
    "Auto": "zh",
    "Chinese": "zh",
    "English": "en",
}
DEFAULT_LANGUAGE = "Chinese"
# note (XXXXRT666): the speech API names no transcript language, so the transcript is read in the default mode
PROMPT_LANGUAGE: FrontendLanguage = FRONTEND_LANGUAGES[DEFAULT_LANGUAGE]
# note (XXXXRT666): the sampling and decode settings the released checkpoints are tuned for
DEFAULT_TOP_K = 15
DEFAULT_TOP_P = 1.0
DEFAULT_TEMPERATURE = 1.0
DEFAULT_REPETITION_PENALTY = 1.35
DEFAULT_SPEED = 1.0
DEFAULT_NOISE_SCALE = 0.5
# note (XXXXRT666): one hour at 25 semantic tokens per second across all sentences.
MAX_REQUEST_SEMANTIC_TOKENS = 90_000
DEFAULT_GUIDANCE_RATES: dict[SoVITSVersion, float] = {"v5dev": 1.3, "v5turbo": 0.0}
# note (XXXXRT666): decode time grows linearly with the flow model's Euler steps
MAX_FLOW_STEPS = 128
FLOW_MATCHING_PARAMETERS = ("sample_steps", "cfg_rate")
REFERENCE_AUDIO_FIELDS = ("audio_path", "ref_audio", "audio")
# note (XXXXRT666): entries live on the stage's GPU; a 10 s v2 reference holds about 2.1 MB (mostly the spectrogram) and a transcript's BERT features about 0.5 MB
REFERENCE_CACHE_MAX_ITEMS = 256
REFERENCE_CACHE_MAX_BYTES = 128 * 1024 * 1024
PROMPT_CACHE_MAX_ITEMS = 256
PROMPT_CACHE_MAX_BYTES = 64 * 1024 * 1024
# note (XXXXRT666): four short sentences share one small decode graph. Serializing the first one added 50 ms to the full response on H200.
SMALL_DOCUMENT_SENTENCES = 4


@dataclass(frozen=True, kw_only=True)
class GPTSoVITSRequest:
    """Validated request fields. V5 leaves omitted flow_steps to the vocoder, which knows the device and precision."""

    text: str
    split_sentences: bool
    language: FrontendLanguage
    prompt_text: str
    reference_audio_source: str
    top_k: int
    top_p: float
    temperature: float
    repetition_penalty: float
    seed: int | None
    max_new_tokens: int
    speed: float
    noise_scale: float | None
    flow_steps: int | None
    guidance_rate: float | None


def number_parameter(
    values: Mapping[str, object], field_name: str, default: float
) -> float:
    """The number values holds under field_name, or default when it is absent; NaN, infinities and integers past the float range are rejected."""
    value = values.get(field_name)
    if value is None:
        return default
    elif (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not -sys.float_info.max <= value <= sys.float_info.max
    ):
        raise ValueError(f"{REQUEST_ERROR_PREFIX} {field_name} must be a finite number")
    else:
        return float(value)


def optional_integer_parameter(
    values: Mapping[str, object], field_name: str
) -> int | None:
    """The integer values holds under field_name, or None when it is absent."""
    value = values.get(field_name)
    if value is None:
        return None
    elif isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{REQUEST_ERROR_PREFIX} {field_name} must be an integer")
    else:
        return value


def integer_parameter(
    values: Mapping[str, object], field_name: str, default: int
) -> int:
    """The integer values holds under field_name, or default when it is absent."""
    value = optional_integer_parameter(values, field_name)
    return default if value is None else value


def mapping_parameter(
    values: Mapping[str, object], field_name: str
) -> Mapping[str, object]:
    """The object values holds under field_name, or an empty one when it is absent."""
    value = values.get(field_name)
    if value is None:
        return {}
    elif not isinstance(value, Mapping):
        raise ValueError(f"{REQUEST_ERROR_PREFIX} {field_name} must be an object")
    else:
        return value


def parse_request(
    request: OmniRequest, sovits_version: SoVITSVersion
) -> GPTSoVITSRequest:
    """Validate a speech request: text, one reference clip with its transcript, language and sampling fields.

    Every number must be finite, and its sampling range is the engine request builder's to check; stage_params.vocoder holds noise_scale for the v2 family and sample_steps and cfg_rate for V5.
    """
    inputs = request.inputs
    if isinstance(inputs, Mapping):
        text = inputs.get("text")
        references = inputs.get("references")
    else:
        text = inputs
        references = None
    if not isinstance(text, str):
        raise ValueError(f"{REQUEST_ERROR_PREFIX} the input text must be a string")
    elif not isinstance(references, list) or len(references) != 1:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} exactly one reference is required")
    elif not isinstance(references[0], Mapping):
        raise ValueError(f"{REQUEST_ERROR_PREFIX} a reference must be an object")
    else:
        pass
    reference = references[0]
    audio_sources = [
        reference[field_name]
        for field_name in REFERENCE_AUDIO_FIELDS
        if isinstance(reference.get(field_name), str)
    ]
    data_uri = audio_data_uri_from_reference(reference)
    if data_uri is not None:
        audio_sources.append(data_uri)
    else:
        pass
    prompt_text = reference.get("text")
    if not audio_sources:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} the reference has no audio")
    elif not isinstance(prompt_text, str) or not prompt_text.strip():
        raise ValueError(
            f"{REQUEST_ERROR_PREFIX} the reference transcript (ref_text) is required"
        )
    else:
        pass
    request_parameters = request.params
    speech_parameters = mapping_parameter(request.metadata, "tts_params")
    language = speech_parameters.get("language")
    if language is None:
        language = DEFAULT_LANGUAGE
    elif language not in FRONTEND_LANGUAGES:
        raise ValueError(
            f"{REQUEST_ERROR_PREFIX} language must be one of "
            f"{', '.join(FRONTEND_LANGUAGES)}; got {language!r}"
        )
    else:
        pass
    speed = number_parameter(speech_parameters, "speed", DEFAULT_SPEED)
    max_new_tokens = integer_parameter(
        request_parameters, "max_new_tokens", MAX_REQUEST_SEMANTIC_TOKENS
    )
    stage_parameters = mapping_parameter(request_parameters, "stage_params")
    preprocessing = mapping_parameter(stage_parameters, "preprocessing")
    should_split = preprocessing.get("split_sentences", True)
    if not 1 <= max_new_tokens <= MAX_REQUEST_SEMANTIC_TOKENS:
        raise ValueError(
            f"{REQUEST_ERROR_PREFIX} max_new_tokens must be in [1, {MAX_REQUEST_SEMANTIC_TOKENS}]"
        )
    elif not isinstance(should_split, bool):
        raise ValueError(f"{REQUEST_ERROR_PREFIX} split_sentences must be a boolean")
    else:
        pass
    vocoder_parameters = mapping_parameter(stage_parameters, "vocoder")
    if sovits_version in FLOW_MATCHING_VERSIONS:
        unused_parameter_names = ["noise_scale"]
        noise_scale = None
        flow_steps = optional_integer_parameter(vocoder_parameters, "sample_steps")
        guidance_rate = number_parameter(
            vocoder_parameters, "cfg_rate", DEFAULT_GUIDANCE_RATES[sovits_version]
        )
    else:
        unused_parameter_names = list(FLOW_MATCHING_PARAMETERS)
        noise_scale = number_parameter(
            vocoder_parameters, "noise_scale", DEFAULT_NOISE_SCALE
        )
        flow_steps = None
        guidance_rate = None
    rejected_parameter_names = [
        name
        for name in unused_parameter_names
        if vocoder_parameters.get(name) is not None
    ]
    if rejected_parameter_names:
        raise ValueError(
            f"{REQUEST_ERROR_PREFIX} {sovits_version} checkpoints do not take stage_params.vocoder {', '.join(rejected_parameter_names)}"
        )
    elif speed <= 0.0:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} speed must be > 0")
    elif noise_scale is not None and noise_scale < 0.0:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} noise_scale must be >= 0")
    elif flow_steps is not None and not 1 <= flow_steps <= MAX_FLOW_STEPS:
        raise ValueError(
            f"{REQUEST_ERROR_PREFIX} sample_steps must be in [1, {MAX_FLOW_STEPS}]"
        )
    elif guidance_rate is not None and guidance_rate < 0.0:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} cfg_rate must be >= 0")
    else:
        pass
    return GPTSoVITSRequest(
        text=text,
        split_sentences=should_split,
        language=FRONTEND_LANGUAGES[language],
        prompt_text=prompt_text,
        reference_audio_source=audio_sources[0],
        top_k=integer_parameter(request_parameters, "top_k", DEFAULT_TOP_K),
        top_p=number_parameter(request_parameters, "top_p", DEFAULT_TOP_P),
        temperature=number_parameter(
            request_parameters, "temperature", DEFAULT_TEMPERATURE
        ),
        repetition_penalty=number_parameter(
            request_parameters, "repetition_penalty", DEFAULT_REPETITION_PENALTY
        ),
        seed=optional_integer_parameter(request_parameters, "seed"),
        max_new_tokens=max_new_tokens,
        speed=speed,
        noise_scale=noise_scale,
        flow_steps=flow_steps,
        guidance_rate=guidance_rate,
    )


@dataclass(frozen=True, kw_only=True)
class PromptFeatures:
    """The reference transcript's phone ids and their features [bert_feature_size, phones] in BERT's dtype."""

    phone_ids: tuple[int, ...]
    bert_features: torch.Tensor


@dataclass(frozen=True, kw_only=True)
class PromptText:
    """One request's reference transcript; encoded holds its features when a batch of transcripts has produced them."""

    text: str
    encoded: PromptFeatures | None = None


@dataclass(frozen=True, kw_only=True)
class EncodedTexts:
    """A request's sentences and their features [bert_feature_size, phones], one sentence after the other, with those of its transcript and clip when they were encoded along with other requests'."""

    request: GPTSoVITSRequest
    targets: list[FrontendResult]
    features: torch.Tensor
    prompt: PromptFeatures | None = None
    reference: ReferenceFeatures | None = None


class StoredPromptFeatures(TypedDict):
    phone_ids: tuple[int, ...]
    bert_features: torch.Tensor


class PromptFeaturesCacheHook(
    KeyedReferenceEncodeHook[
        PromptText, PromptFeatures, StoredPromptFeatures, PromptText
    ]
):
    """Frontend and BERT output for a reference transcript, keyed by its exact text."""

    model_id = "gpt_sovits"
    encoder_id = "text_frontend+chinese_bert"
    artifact_kind = "prompt_features"
    # note (XXXXRT666): each preprocessor owns its caches and reads every transcript in PROMPT_LANGUAGE, so the weights, dtype and mode are fixed and the key carries only the text
    encoder_config_hash = ""

    def __init__(
        self,
        *,
        frontend: TextFrontend,
        bert_encoder: ChineseBertEncoder,
        model_revision: str,
    ) -> None:
        self.frontend = frontend
        self.bert_encoder = bert_encoder
        self.model_revision = model_revision

    def input_key(self, prompt: PromptText) -> str:
        return prompt.text

    def encode_one(self, prompt: PromptText) -> PromptFeatures:
        if prompt.encoded is not None:
            return prompt.encoded
        else:
            return self.encode_batch([prompt])[0]

    def encode_batch(self, prompts: list[PromptText]) -> list[PromptFeatures]:
        texts = [self.frontend.prepare_prompt_text(prompt.text) for prompt in prompts]
        results = self.frontend.process_batch(texts, PROMPT_LANGUAGE)
        segments = [segment for result in results for segment in result.segments]
        features = self.bert_encoder.phone_features(segments).split(
            [len(result.phone_ids) for result in results], dim=1
        )
        return [
            PromptFeatures(
                phone_ids=tuple(result.phone_ids), bert_features=prompt_features
            )
            for result, prompt_features in zip(results, features, strict=True)
        ]

    def store_artifact(self, features: PromptFeatures) -> StoredPromptFeatures:
        return StoredPromptFeatures(
            phone_ids=features.phone_ids, bert_features=features.bert_features
        )

    def load_artifact(self, stored: StoredPromptFeatures) -> PromptFeatures:
        # note (XXXXRT666): the preprocessor only concatenates the cached features into a new tensor, so a hit needs no copy
        return PromptFeatures(
            phone_ids=stored["phone_ids"], bert_features=stored["bert_features"]
        )


class GPTSoVITSPreprocessor:
    """Speech payload to GPTSoVITSState: transcript-then-text phones and BERT features, and the reference clip's features.

    With reference_cache, the transcript's phones and BERT features and the clip's features are reused across requests that send the same transcript or the same audio bytes; concurrent requests for one entry compute it once.
    """

    def __init__(
        self,
        *,
        frontend: TextFrontend,
        bert_encoder: ChineseBertEncoder,
        reference_encoder: ReferenceEncoder,
        sovits_version: SoVITSVersion,
        device: torch.device,
        reference_cache: bool,
    ) -> None:
        self.frontend = frontend
        self.bert_encoder = bert_encoder
        self.sovits_version = sovits_version
        self.device = device
        if device.type == "cuda" and torch.version.hip is None:
            # note (XXXXRT666): the vocoder queues long batches on the default stream, so give the frontend its own stream.
            self.stream = torch.cuda.Stream(device=device)
            self.stream.wait_stream(torch.cuda.current_stream(device))
        else:
            self.stream = None
        self.prompt_hook = PromptFeaturesCacheHook(
            frontend=frontend, bert_encoder=bert_encoder, model_revision=sovits_version
        )
        self.reference_hook = ReferenceFeaturesCacheHook(
            reference_encoder=reference_encoder, model_revision=sovits_version
        )
        self.prompt_cache: (
            ReferenceEncodeService[
                PromptText, PromptFeatures, StoredPromptFeatures, PromptText
            ]
            | None
        )
        self.reference_cache: (
            ReferenceEncodeService[
                ReferenceAudio,
                ReferenceFeatures,
                StoredReferenceFeatures,
                ReferenceAudio,
            ]
            | None
        )
        if reference_cache:
            self.prompt_cache = ReferenceEncodeService(
                self.prompt_hook,
                max_items=PROMPT_CACHE_MAX_ITEMS,
                max_bytes=PROMPT_CACHE_MAX_BYTES,
                log_prefix="GPT-SoVITS prompt text",
            )
            self.reference_cache = ReferenceEncodeService(
                self.reference_hook,
                max_items=REFERENCE_CACHE_MAX_ITEMS,
                max_bytes=REFERENCE_CACHE_MAX_BYTES,
                log_prefix="GPT-SoVITS reference audio",
            )
        else:
            self.prompt_cache = None
            self.reference_cache = None

    def __call__(self, payload: StagePayload) -> StagePayload:
        if self.stream is None:
            return self.prepare(payload)
        else:
            with torch.cuda.stream(self.stream):
                result = self.prepare(payload)
                # note (XXXXRT666): local delivery passes tensors directly to AR on a separate high-priority stream.
                self.stream.synchronize()
                return result

    def target_texts(self, request: GPTSoVITSRequest) -> list[str]:
        if request.split_sentences:
            texts = split_sentences(request.text)
        else:
            texts = [request.text]
        # note (XXXXRT666): reject oversized later sentences before the first audio commits the HTTP response.
        return [
            self.frontend.prepare_target_text(text, request.language) for text in texts
        ]

    def encode_texts(self, request: GPTSoVITSRequest, texts: list[str]) -> EncodedTexts:
        targets = self.frontend.process_batch(texts, request.language)
        segments = [segment for target in targets for segment in target.segments]
        return EncodedTexts(
            request=request,
            targets=targets,
            features=self.bert_encoder.phone_features(segments),
        )

    def encode_waiting_prompts(self, texts: list[str]) -> dict[str, PromptFeatures]:
        """Features of the transcripts that are not cached, from one pass through the BERT models; empty when fewer than two are missing."""
        prompts = [PromptText(text=text) for text in dict.fromkeys(texts)]
        if self.prompt_cache is not None:
            prompts = [
                prompt for prompt in prompts if not self.prompt_cache.is_cached(prompt)
            ]
        else:
            pass
        if len(prompts) < 2:
            return {}
        else:
            features = self.prompt_hook.encode_batch(prompts)
        return {
            prompt.text: encoded
            for prompt, encoded in zip(prompts, features, strict=True)
        }

    def encode_waiting_references(
        self, sources: list[str]
    ) -> dict[str, ReferenceFeatures]:
        """Features of a full batch of new clips from one HuBERT replay. Smaller batches reach the decoder sooner one clip at a time."""
        if (
            len(set(sources)) < ENCODED_REQUESTS
            or not self.reference_hook.reference_encoder.hubert_graphs
        ):
            return {}
        else:
            pass
        try:
            clips = [
                ReferenceAudio(source=source, audio_bytes=decode_audio_data_uri(source))
                for source in sources
            ]
            if self.reference_cache is not None and any(
                map(self.reference_cache.is_cached, clips)
            ):
                return {}
            else:
                features = self.reference_hook.encode_batch(clips)
        except Exception:
            # note (XXXXRT666): a missing file or an unreadable clip must fail only its own request, which prepare_batches encodes again.
            logger.exception(
                f"GPT-SoVITS could not encode {len(sources)} clips together"
            )
            return {}
        return dict(zip(sources, features, strict=True))

    def encode_waiting(self, payloads: list[StagePayload]) -> list[EncodedTexts | None]:
        """Pass the texts, transcripts and clips of waiting requests through the encoders together.

        None leaves a request to prepare_batches: no other request waits in its language, its text or transcript has an error to report, or a long streamed document comes before it.
        """
        encoded: list[EncodedTexts | None] = [None] * len(payloads)
        groups: dict[
            FrontendLanguage, list[tuple[int, GPTSoVITSRequest, list[str]]]
        ] = {}
        for index, payload in enumerate(payloads):
            try:
                request = parse_request(payload.request, self.sovits_version)
                texts = self.target_texts(request)
            except ValueError:
                # note (XXXXRT666): prepare_batches meets the same error and fails only this request.
                continue
            if (
                payload.request.params.get("stream")
                and len(texts) > SMALL_DOCUMENT_SENTENCES
            ):
                # note (XXXXRT666): prepare_batches encodes only the first sentence of a long stream before its audio, and the requests behind it would delay that.
                break
            else:
                groups.setdefault(request.language, []).append((index, request, texts))
        for group in groups.values():
            if len(group) == 1:
                continue
            else:
                pass
            try:
                prompts = self.encode_waiting_prompts(
                    [request.prompt_text for _, request, _ in group]
                )
                together = self.encode_texts(
                    group[0][1], [text for _, _, texts in group for text in texts]
                )
            except ValueError:
                # note (XXXXRT666): one by one, only the request with the bad text fails.
                continue
            references = self.encode_waiting_references(
                [request.reference_audio_source for _, request, _ in group]
            )
            first_target = first_phone = 0
            for index, request, texts in group:
                targets = together.targets[first_target : first_target + len(texts)]
                phones = sum(len(target.phone_ids) for target in targets)
                encoded[index] = EncodedTexts(
                    request=request,
                    targets=targets,
                    features=together.features[:, first_phone : first_phone + phones],
                    prompt=prompts.get(request.prompt_text),
                    reference=references.get(request.reference_audio_source),
                )
                first_target += len(texts)
                first_phone += phones
        return encoded

    def prepare_sentences(
        self,
        encoded: EncodedTexts,
        prompt: PromptFeatures,
        reference: ReferenceFeatures,
        start: int,
    ) -> list[TextToSemanticState]:
        request, targets = encoded.request, encoded.targets
        all_target_features = encoded.features
        prompt_phone_count = len(prompt.phone_ids)
        sentence_phone_lengths = [
            prompt_phone_count + len(target.phone_ids) for target in targets
        ]
        if len(targets) == 1:
            sentence_phone_tensors = (
                torch.tensor(
                    [*prompt.phone_ids, *targets[0].phone_ids],
                    dtype=torch.int64,
                    device="cpu",
                ).to(self.device, non_blocking=True),
            )
            sentence_bert_tensors = (
                torch.cat([prompt.bert_features, all_target_features], dim=1),
            )
        else:
            # note (XXXXRT666): pack phone ids and BERT slices into single batched H2D and GPU gather ops across all sentences.
            flat_phone_ids: list[int] = []
            bert_gather_indices: list[int] = []
            prompt_index_range = range(prompt_phone_count)
            target_offset = prompt_phone_count
            for target in targets:
                flat_phone_ids.extend(prompt.phone_ids)
                flat_phone_ids.extend(target.phone_ids)
                target_phone_count = len(target.phone_ids)
                bert_gather_indices.extend(prompt_index_range)
                bert_gather_indices.extend(
                    range(target_offset, target_offset + target_phone_count)
                )
                target_offset += target_phone_count
            packed_indices = (
                host_int64_tensor(flat_phone_ids + bert_gather_indices)
                .view(2, -1)
                .to(self.device, non_blocking=True)
            )
            all_phone_ids_tensor, bert_gather_tensor = packed_indices.unbind(0)
            sentence_phone_tensors = all_phone_ids_tensor.split(sentence_phone_lengths)
            combined_bert = torch.cat(
                [prompt.bert_features, all_target_features], dim=1
            )
            sentence_bert_tensors = combined_bert.index_select(
                1, bert_gather_tensor
            ).split(sentence_phone_lengths, dim=1)
        sentences = []
        for index in range(len(targets)):
            sentence_index = start + index
            seed = request.seed
            if sentence_index and seed is not None:
                seed = (seed + sentence_index) % (1 << SEED_BITS)
            else:
                pass
            sentences.append(
                TextToSemanticState(
                    phone_ids=sentence_phone_tensors[index],
                    bert_features=sentence_bert_tensors[index],
                    prompt_semantic_ids=reference.prompt_semantic_ids,
                    top_k=request.top_k,
                    top_p=request.top_p,
                    temperature=request.temperature,
                    repetition_penalty=request.repetition_penalty,
                    seed=seed,
                )
            )
        return sentences

    def prepare(self, payload: StagePayload) -> StagePayload:
        return next(self.prepare_batches(payload, stream_first=False))

    def prepare_batches(
        self,
        payload: StagePayload,
        *,
        stream_first: bool,
        encoded: EncodedTexts | None = None,
    ) -> Iterator[StagePayload]:
        if encoded is None:
            request = parse_request(payload.request, self.sovits_version)
        else:
            request = encoded.request
        # note (XXXXRT666): the frontend, BERT, the audio decoder and the reference encoder reject text and clips they cannot use with ValueError
        try:
            prompt_text = PromptText(
                text=request.prompt_text,
                encoded=None if encoded is None else encoded.prompt,
            )
            if self.prompt_cache is None:
                prompt = self.prompt_hook.encode_one(prompt_text)
            else:
                prompt = self.prompt_cache.get_or_encode(prompt_text)
            texts = self.target_texts(request) if encoded is None else []
            reference_audio = ReferenceAudio(
                source=request.reference_audio_source,
                audio_bytes=decode_audio_data_uri(request.reference_audio_source),
                encoded=None if encoded is None else encoded.reference,
            )
            if self.reference_cache is None:
                reference = self.reference_hook.encode_one(reference_audio)
            else:
                reference = self.reference_cache.get_or_encode(reference_audio)
            stream_first = stream_first and len(texts) > SMALL_DOCUMENT_SENTENCES
            if encoded is None:
                encoded = self.encode_texts(
                    request, texts[:1] if stream_first else texts
                )
            else:
                pass
            sentences = self.prepare_sentences(encoded, prompt, reference, 0)
        except ValueError as error:
            raise ValueError(f"{REQUEST_ERROR_PREFIX} {error}") from error
        speech_parameters = mapping_parameter(payload.request.metadata, "tts_params")
        # note (XXXXRT666): the clip is consumed here; later hops keep only the parameters
        consumed_request = OmniRequest(
            inputs=None,
            params=payload.request.params,
            metadata={
                **payload.request.metadata,
                "tts_params": {
                    name: value
                    for name, value in speech_parameters.items()
                    if name != "ref_audio"
                },
            },
        )
        result = StagePayload(
            request_id=payload.request_id,
            request=consumed_request,
            data=GPTSoVITSState(
                sentences=sentences,
                split_sentences=request.split_sentences,
                max_new_tokens=request.max_new_tokens,
                prompt_phone_count=len(prompt.phone_ids),
                reference_spectrogram=reference.reference_spectrogram,
                # note (XXXXRT666): V5 conditions the reference on both the clip and the transcript's phones.
                vocoder_reference_key=(
                    f"{reference.cache_id}:{prompt.phone_ids}"
                    if reference.cache_id is not None
                    else None
                ),
                speaker_embedding=reference.speaker_embedding,
                speed=request.speed,
                noise_scale=request.noise_scale,
                reference_mel=reference.reference_mel,
                flow_steps=request.flow_steps,
                guidance_rate=request.guidance_rate,
            ),
        )
        if stream_first:
            state = result.data
            assert isinstance(state, GPTSoVITSState)
            state.stream = SentenceStream()
            yield replace(result, data=replace(state))
            try:
                state.sentences = sentences + self.prepare_sentences(
                    self.encode_texts(request, texts[1:]), prompt, reference, 1
                )
            except ValueError as error:
                raise ValueError(f"{REQUEST_ERROR_PREFIX} {error}") from error
            state.ready_sentences = 1
        else:
            pass
        yield result


def build_server_warmup_request(
    pipeline_config: GPTSoVITSPipelineConfig,
) -> CreateSpeechRequest:
    """Initialize the audio encoder, semantic decoder and waveform path before readiness."""
    tone = warmup_tone_wav_bytes(duration_seconds=MIN_REFERENCE_SECONDS)
    return CreateSpeechRequest(
        model=pipeline_config.name,
        input="服务正在准备播放声音。",
        language="Chinese",
        ref_audio="data:audio/wav;base64," + base64.b64encode(tone).decode("ascii"),
        ref_text="一段提示音。",
        response_format="pcm",
        # note (XXXXRT666): 8 tokens give V2 16 frames, below the 32-frame cutoff of its waveform graphs, so this also compiles the kernels that short stream tails run without a graph.
        max_new_tokens=8,
        seed=0,
    )


class GPTSoVITSSpeechRequestValidator(SpeechRequestValidator):
    """The speech API validator, except that SoVITS applies speed itself, so the encoder must not stretch the waveform again."""

    def prepare_generation_updates(
        self, request: CreateSpeechRequest
    ) -> SpeechRequestUpdates:
        if (
            request.stream
            and request.stream_format == "audio"
            and "response_format" not in request.model_fields_set
        ):
            request = request.model_copy(update={"response_format": "pcm"})
        else:
            pass
        return super().prepare_generation_updates(request)

    def resolve_encode_speed(self, request: CreateSpeechRequest) -> float:
        """The encoder keeps the waveform's pace; the request is the interface contract."""
        return 1.0
