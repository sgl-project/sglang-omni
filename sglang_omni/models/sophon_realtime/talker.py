# SPDX-License-Identifier: Apache-2.0
"""Flash talker of Sophon-Realtime: Qwen3-TTS fed the thinker's reply while it is written.

The thinker's token ids arrive one by one. What is spoken is the reply without markdown, tool calls and asides, tokenized from where the queued tokens end; while the thinker writes, the last token is held back because it may still change, and speaking starts once LEAD_TOKENS spoken tokens are ready. Prefill uses the Qwen3-TTS streaming prompt layout, the remaining spoken tokens go to the pending-text queue one per codec frame, and tts_eos follows the last one. A row whose queue is empty while the thinker still writes waits out the decode step, codec EOS is masked meanwhile, and a reply running past FRAMES_PER_TEXT_TOKEN frames per text token is ended.

A voice is voices/<name>.pt (an x-vector) or a 1 to 15 s voices/<name>.wav or .flac clip, looked up as <voice>_<language> before <voice>.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from array import array
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile
import torch
from scipy.signal import resample_poly
from sglang.srt.managers.req import Req
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.qwen3_tts.prompt_frontend import Qwen3TTSPromptFrontend
from sglang_omni.models.qwen3_tts.request_builders import (
    Qwen3TTSPreprocessingContext,
    Qwen3TTSSGLangRequestData,
    apply_sglang_qwen3_tts_result,
    build_qwen3_tts_sampling,
    get_qwen3_tts_preprocessing_context,
)
from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker
from sglang_omni.models.sophon_realtime.spoken_text import spoken_text
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.pending_text_queue import PendingTextTensorQueue

logger = logging.getLogger(__name__)

# <|im_start|>assistant\n
ASSISTANT_ROLE_TOKEN_IDS = (151644, 77091, 198)
# <|im_end|>\n<|im_start|>assistant\n
PROMPT_TAIL_TOKEN_IDS = (151645, 198, 151644, 77091, 198)
IM_END = 151645
LANGUAGE_NAMES = {
    "zh": "chinese",
    "en": "english",
    "ja": "japanese",
    "ko": "korean",
    "de": "german",
    "fr": "french",
    "es": "spanish",
    "it": "italian",
    "pt": "portuguese",
    "ru": "russian",
}
DEFAULT_VOICE = "chelsie"
DEFAULT_LANGUAGE = "zh"
VOICE_NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
VOICE_FILE_SUFFIXES = (".pt", ".wav", ".flac")
MIN_REFERENCE_SECONDS = 1.0
MAX_REFERENCE_SECONDS = 15.0
FRAMES_PER_TEXT_TOKEN = 12
RUNAWAY_SLACK_FRAMES = 60
MAX_NEW_FRAMES = 4096
# Spoken tokens ready before the talker starts
LEAD_TOKENS = 3
PROMPT_CACHE_KEY = "sophon_flash_talker:prompt:v1"


def stream_token_id(item: StreamItem) -> int | None:
    token_id = (item.metadata or {}).get("token_id")
    return None if token_id is None else int(token_id)


def reply_token_ids(items: list[StreamItem], im_end: int = IM_END) -> list[int]:
    token_ids = [stream_token_id(item) for item in items]
    return [
        token_id
        for token_id in token_ids
        if token_id is not None and token_id != im_end
    ]


@dataclass(kw_only=True)
class SpokenTokens:
    """The thinker's reply token ids to the token ids the talker speaks: decoded with the thinker's tokenizer, cleaned, re-tokenized with the talker's."""

    tokenizer: PreTrainedTokenizerBase
    # note (BKtensor): Sophon-Realtime v2 writes in the Qwen3.5 vocabulary and speaks with a Qwen3 talker; None = the thinker's tokenizer.
    talker_tokenizer: PreTrainedTokenizerBase | None = None
    # The thinker's <|im_end|>, which ends the reply and is never spoken
    im_end: int = IM_END

    def text(self, reply_ids: list[int], final: bool) -> str:
        return spoken_text(
            self.tokenizer.decode(reply_ids, skip_special_tokens=True), final
        )

    def tokens_from(self, text: str, start: int, final: bool) -> tuple[list[int], int]:
        """Token ids of text[start:] and the end of the text they cover; while the thinker writes, the last token is held back since it may still change."""
        tokenizer = self.talker_tokenizer or self.tokenizer
        encoding = tokenizer(
            text[start:], add_special_tokens=False, return_offsets_mapping=True
        )
        token_ids = list(encoding.input_ids)
        if final:
            return token_ids, len(text)
        elif len(token_ids) < 2:
            return [], start
        else:
            return token_ids[:-1], start + int(encoding.offset_mapping[-2][1])

    def __call__(self, reply_ids: list[int], final: bool) -> list[int]:
        return self.tokens_from(self.text(reply_ids, final), 0, final)[0]


def talker_params(payload: StagePayload) -> dict[str, object]:
    """The talker's stage parameters; of the request's own fields only the voice and seed apply, since its sampling is the reply text's."""
    params: dict[str, object] = {
        name: payload.request.params[name]
        for name in ("voice", "speaker", "seed")
        if name in payload.request.params
    }
    stage_params = payload.request.params.get("stage_params")
    if isinstance(stage_params, dict) and isinstance(stage_params.get("talker"), dict):
        params.update(stage_params["talker"])
    else:
        pass
    return params


@dataclass(kw_only=True)
class SophonFlashTalkerRequestData(Qwen3TTSSGLangRequestData):
    # The thinker's reply so far
    reply_token_ids: list[int] = field(default_factory=list)
    # Spoken tokens queued so far, and the spoken text they cover
    spoken_tokens_queued: int = 0
    spoken_text_queued: str = ""
    force_eos: bool = False


def queue_text_rows(data: SophonFlashTalkerRequestData, rows: torch.Tensor) -> None:
    data.pending_text_queue.append(rows)


def queue_tts_eos(data: SophonFlashTalkerRequestData) -> None:
    data.pending_text_queue.append(data.tts_eos_embed.reshape(1, -1))


def built_in_speaker(
    voice: str, language: str, speakers: Mapping[str, object] | None
) -> str | None:
    """The talker's own speaker for this voice, <voice>_<language> before <voice>; None for a voice from voices/ (a CustomVoice talker such as Sophon-Realtime v2's has its speakers built in)."""
    voice = voice.lower().strip()
    for name in (f"{voice}_{language}", voice):
        if speakers and name in speakers:
            return name
        else:
            pass
    return None


@dataclass(kw_only=True)
class SophonVoices:
    """x-vectors of the checkpoint's voices, loaded on first use and reloaded when the file changes."""

    voice_dir: str
    cache: dict[str, tuple[torch.Tensor, tuple[str, float]]] = field(
        default_factory=dict
    )
    unreadable_files: set[tuple[str, float]] = field(default_factory=set)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def get(
        self, voice: str, language: str, model: Qwen3TTSTalker | Qwen3TTSPromptFrontend
    ) -> torch.Tensor:
        voice = voice.lower().strip()
        # Voice names come from clients, so a name never becomes a path.
        if not VOICE_NAME_PATTERN.fullmatch(voice):
            voice = DEFAULT_VOICE
        else:
            pass
        names = (
            f"{voice}_{language}",
            voice,
            f"{DEFAULT_VOICE}_{language}",
            f"{DEFAULT_VOICE}_{DEFAULT_LANGUAGE}",
        )
        for name in names:
            for suffix in VOICE_FILE_SUFFIXES:
                path = Path(self.voice_dir) / f"{name}{suffix}"
                if not path.is_file():
                    continue
                else:
                    pass
                file_stamp = (str(path), path.stat().st_mtime)
                with self.lock:
                    cached = self.cache.get(name)
                    if cached is not None and cached[1] == file_stamp:
                        return cached[0]
                    elif file_stamp in self.unreadable_files:
                        continue
                    else:
                        pass
                    try:
                        x_vector = self.load(path, model)
                    except (OSError, RuntimeError, ValueError) as error:
                        # A bad voice file falls back to the next name instead of failing the reply.
                        self.unreadable_files.add(file_stamp)
                        logger.error(f"cannot load voice {path}: {error}")
                        continue
                    self.cache[name] = (x_vector, file_stamp)
                    return x_vector
        raise ValueError(f"voice {voice!r} not found in {self.voice_dir}")

    @staticmethod
    def load(
        path: Path, model: Qwen3TTSTalker | Qwen3TTSPromptFrontend
    ) -> torch.Tensor:
        if path.suffix == ".pt":
            x_vector = torch.load(path, map_location="cpu", weights_only=True)
        else:
            samples, sample_rate_hz = soundfile.read(
                path, dtype="float32", always_2d=True
            )
            samples = np.ascontiguousarray(
                samples.mean(1)[: int(sample_rate_hz * MAX_REFERENCE_SECONDS)]
            )
            if len(samples) < sample_rate_hz * MIN_REFERENCE_SECONDS:
                raise ValueError(f"reference clip {path} is shorter than 1 s")
            else:
                pass
            encoder_rate_hz = int(model.speaker_encoder_sample_rate)
            if sample_rate_hz != encoder_rate_hz:
                samples = resample_poly(samples, encoder_rate_hz, sample_rate_hz)
                samples = samples.astype(np.float32)
            else:
                pass
            x_vector = model.extract_speaker_embedding(samples, encoder_rate_hz)
        return x_vector.detach().reshape(-1).float().cpu()


@dataclass(kw_only=True)
class SophonFlashTalkerBuilder:
    """Builds the talker request from the reply's first token ids, then feeds it the rest."""

    voices: SophonVoices
    spoken: SpokenTokens
    default_language: str
    generation_defaults: dict[str, object]

    @property
    def context(self) -> Qwen3TTSPreprocessingContext:
        context = get_qwen3_tts_preprocessing_context()
        if context is None:
            raise RuntimeError("Qwen3-TTS preprocessing context is not initialized")
        else:
            return context

    def text_rows(self, token_ids: list[int]) -> torch.Tensor:
        """Talker input rows for these spoken token ids."""
        model = self.context.model
        token_tensor = torch.tensor([token_ids], dtype=torch.long, device=model.device)
        with torch.no_grad():
            rows = model.text_projection(model.get_text_embeddings()(token_tensor))
        return rows.squeeze(0).to(dtype=model.model.codec_embedding.weight.dtype)

    @staticmethod
    def request_sampling_options(params: dict[str, object]) -> dict[str, object]:
        return {
            name: params[name]
            for name in (
                "temperature",
                "top_k",
                "top_p",
                "repetition_penalty",
                "do_sample",
                "subtalker_dosample",
                "subtalker_temperature",
                "subtalker_top_k",
                "subtalker_top_p",
            )
            if name in params
        }

    def __call__(self, payload: StagePayload) -> SophonFlashTalkerRequestData:
        context = self.context
        model = context.model
        params = talker_params(payload)
        direct_text = params.get("text")
        if isinstance(direct_text, str):
            # A text to say in the voice (Sophon-Realtime v2 writes its replies clause by clause), with no thinker stream.
            reply_ids = []
            is_reply_done = True
            text = spoken_text(direct_text, True)
        else:
            reply_ids = reply_token_ids(
                list(payload.prefetched_chunks or []), self.spoken.im_end
            )
            is_reply_done = bool(payload.prefetched_stream_done)
            text = self.spoken.text(reply_ids, final=is_reply_done)
        spoken_ids, spoken_end = self.spoken.tokens_from(text, 0, final=is_reply_done)
        if not spoken_ids:
            raise ValueError("Sophon-Realtime talker started without spoken text")
        else:
            pass
        language = str(params.get("language") or self.default_language).lower()[:2]
        voice = str(params.get("voice") or params.get("speaker") or DEFAULT_VOICE)
        speaker = built_in_speaker(
            voice, language, context.prompt_constants.custom_voice_speaker_embeds
        )
        prompt_ids = torch.tensor(
            [[*ASSISTANT_ROLE_TOKEN_IDS, *spoken_ids, *PROMPT_TAIL_TOKEN_IDS]],
            dtype=torch.long,
            device=model.device,
        )
        with torch.no_grad():
            if speaker is not None:
                embeddings, attention_mask, trailing_rows, _ = (
                    model.build_custom_voice_inputs(
                        input_id=prompt_ids,
                        voice=speaker,
                        language=LANGUAGE_NAMES.get(language, "english"),
                        non_streaming_mode=False,
                        prompt_constants=context.prompt_constants,
                        instruct_id=None,
                    )
                )
            else:
                x_vector = self.voices.get(voice, language, model)
                embeddings, attention_mask, trailing_rows, _ = (
                    model.build_voice_clone_inputs(
                        input_id=prompt_ids,
                        ref_id=None,
                        voice_clone_prompt={
                            "ref_spk_embedding": [x_vector],
                            "ref_code": [None],
                            "icl_mode": [False],
                        },
                        language=LANGUAGE_NAMES.get(language, "english"),
                        non_streaming_mode=False,
                        prompt_constants=context.prompt_constants,
                        instruct_id=None,
                    )
                )
        codec_weight = model.model.codec_embedding.weight
        prompt_rows = embeddings.squeeze(0).detach()
        prompt_rows = prompt_rows.to(
            device=codec_weight.device, dtype=codec_weight.dtype
        )
        # build_voice_clone_inputs ends the trailing text with tts_eos, which is queued separately.
        trailing_rows = trailing_rows.squeeze(0).detach()[:-1]
        trailing_rows = trailing_rows.to(
            device=codec_weight.device, dtype=codec_weight.dtype
        )
        input_ids = context.prompt_row_cache_keys.key_ids(prompt_rows)

        request_options = self.request_sampling_options(params)
        codec_eos = int(model.config.codec_eos_token_id)
        vocabulary_size = int(model.config.vocab_size)
        sampling = build_qwen3_tts_sampling(
            {**self.generation_defaults, **request_options},
            seed=None if params.get("seed") is None else int(params["seed"]),
            request_generation_kwargs=request_options,
            max_new_tokens=MAX_NEW_FRAMES,
            codec_eos_token_id=codec_eos,
            vocab_size=vocabulary_size,
        )
        scheduler_request = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=array("q", input_ids),
            sampling_params=sampling.params,
            eos_token_ids={codec_eos},
            vocab_size=vocabulary_size,
            extra_key=PROMPT_CACHE_KEY,
        )
        scheduler_request.tokenizer = None
        scheduler_request._input_embeds_are_projected = True  # noqa: leading-underscore
        scheduler_request._omni_prompt_only_radix = True  # noqa: leading-underscore
        scheduler_request._omni_prompt_cache_key = (
            PROMPT_CACHE_KEY  # noqa: leading-underscore
        )
        data = SophonFlashTalkerRequestData(
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            attention_mask=attention_mask.detach(),
            max_new_tokens=MAX_NEW_FRAMES,
            temperature=sampling.temperature,
            output_ids=scheduler_request.output_ids,
            req=scheduler_request,
            speech_input_tokens=len(spoken_ids),
            prompt_input_embeds=prompt_rows,
            prefill_input_embeds=prompt_rows,
            semantic_sampling_seed=sampling.semantic_sampling_seed,
            subtalker_dosample=sampling.subtalker.do_sample,
            subtalker_temperature=sampling.subtalker.temperature,
            subtalker_top_p=sampling.subtalker.top_p,
            subtalker_top_k=sampling.subtalker.top_k,
            subtalker_sampling_seed=sampling.subtalker_sampling_seed,
            stream_codec_output=True,
            suppress_bootstrap_silence=False,
            # An x-vector voice starts cold; a built-in speaker was trained with its voice.
            mask_leading_silence=speaker is None,
            engine_start_s=time.perf_counter(),
            reply_token_ids=reply_ids,
            spoken_tokens_queued=len(spoken_ids),
            spoken_text_queued=text[:spoken_end],
        )
        data.pending_text_queue = PendingTextTensorQueue()
        data.tts_pad_embed = context.prompt_constants.feedback_pad_embed
        data.tts_eos_embed = context.prompt_constants.tts_eos_embed.reshape(-1).to(
            device=codec_weight.device, dtype=codec_weight.dtype
        )
        if trailing_rows.shape[0]:
            queue_text_rows(data, trailing_rows)
        else:
            pass
        if is_reply_done:
            queue_tts_eos(data)
        else:
            pass
        data.thinker_chunks_done = is_reply_done
        data.input_embeds_are_projected = True
        data.stage_payload = payload
        return data

    def queue_ready_tokens(
        self, data: SophonFlashTalkerRequestData, final: bool
    ) -> None:
        """Queue the spoken text not queued yet, tokenized from where the queued tokens end, so every character is spoken once however re-tokenizing the whole text would merge."""
        text = self.spoken.text(data.reply_token_ids, final)
        if not text.startswith(data.spoken_text_queued):
            logger.warning(
                f"spoken text of {data.req.rid} no longer starts with what was queued"
            )
        else:
            pass
        new_ids, end = self.spoken.tokens_from(
            text, len(data.spoken_text_queued), final
        )
        if new_ids:
            queue_text_rows(data, self.text_rows(new_ids))
            data.spoken_tokens_queued += len(new_ids)
            data.spoken_text_queued = text[:end]
        else:
            pass

    def append_text_chunk(
        self, data: SophonFlashTalkerRequestData, item: StreamItem
    ) -> None:
        token_id = stream_token_id(item)
        if (
            data.thinker_chunks_done
            or token_id is None
            or token_id == self.spoken.im_end
        ):
            return
        else:
            data.reply_token_ids.append(token_id)
            self.queue_ready_tokens(data, final=False)

    def mark_thinker_done(self, data: SophonFlashTalkerRequestData) -> None:
        if data.thinker_chunks_done:
            return
        else:
            self.queue_ready_tokens(data, final=True)
            data.thinker_chunks_done = True
            queue_tts_eos(data)

    @staticmethod
    def result(data: SophonFlashTalkerRequestData) -> StagePayload:
        return apply_sglang_qwen3_tts_result(data.stage_payload, data)
