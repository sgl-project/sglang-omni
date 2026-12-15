# SPDX-License-Identifier: Apache-2.0
"""CPU preprocessing stage for Index-Translate-Omni."""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Mapping, Sequence
from io import BytesIO
from urllib.request import urlopen

import torch
from PIL import Image
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem
from sglang.srt.multimodal.mrope_rope_index import get_rope_index
from transformers import AutoProcessor, BatchFeature, PreTrainedTokenizerBase

from sglang_omni.models.index_translate.audio import num_audio_tokens
from sglang_omni.models.index_translate.checkpoint_omni import (
    mapping_field,
    prepare_split_views,
    read_json_object,
)
from sglang_omni.models.index_translate.omni.payload_types import (
    AUDIO_STAGE,
    IMAGE_STAGE,
    IndexOmniPipelineState,
)
from sglang_omni.models.index_translate.omni.prompts import (
    AUDIO_PAD,
    AUDIO_PART_TYPES,
    IMAGE_PART_TYPES,
    MAX_AUDIO_SECONDS,
    SAMPLE_RATE,
    apply_chat_template_text,
    build_feature_extractor,
    has_media_part,
    render_audio_prompt_text,
    resolve_audio_prompt,
)
from sglang_omni.preprocessing.transcription import prepare_audio
from sglang_omni.profiler.event_recorder import emit
from sglang_omni.proto import StagePayload
from sglang_omni.utils.audio import audio_fingerprint, audio_item_identity

DEFAULT_CONTEXT_LENGTH = 4096
IMAGE_CONTENT_TYPES = ("image", "image_url", "input_image")
TEXT_CONTENT_TYPES = ("text", "input_text")


def load_image_source(source: str) -> Image.Image:
    """Decode an image source at its original resolution for the processor."""
    if source.startswith("http://") or source.startswith("https://"):
        with urlopen(source) as response:
            data = response.read()
        with BytesIO(data) as buffer:
            with Image.open(buffer) as image:
                return image.convert("RGB")
    elif source.startswith("file://"):
        with Image.open(source[7:]) as image:
            return image.convert("RGB")
    elif source.startswith("data:image"):
        if "base64," not in source:
            raise ValueError("data image URL must contain base64 data")
        else:
            pass
        _, encoded = source.split("base64,", 1)
        data = base64.b64decode(encoded)
        with BytesIO(data) as buffer:
            with Image.open(buffer) as image:
                return image.convert("RGB")
    else:
        with Image.open(source) as image:
            return image.convert("RGB")


def media_pad_value(modality: Modality, identity: bytes) -> int:
    item = MultimodalDataItem(modality=modality)
    item.set_identity(identity)
    pad_value = item.pad_value
    if not isinstance(pad_value, int):
        raise ValueError("multimodal item has no pad value")
    else:
        pass
    return pad_value


def extract_request_messages(
    inputs: object,
    params: dict[str, object],
) -> list[Mapping[str, object]] | None:
    messages: object | None = None
    if isinstance(inputs, list):
        messages = inputs
    elif isinstance(inputs, dict):
        maybe_messages = inputs.get("messages")
        if isinstance(maybe_messages, list):
            messages = maybe_messages
        else:
            pass
        if not params.get("prompt") and isinstance(inputs.get("prompt"), str):
            params["prompt"] = inputs["prompt"]
        else:
            pass
    else:
        pass
    if messages is None:
        return None
    else:
        pass
    result: list[Mapping[str, object]] = []
    for message in messages:
        if isinstance(message, Mapping):
            result.append(message)
        else:
            raise ValueError("Index-Omni chat messages must be mappings")
    return result


class IndexOmniPreprocessor:
    """Tokenize chat prompts and build CPU media tensors for encoder stages."""

    def __init__(
        self,
        model_path: str,
        *,
        max_seq_len: int | None = None,
        max_new_tokens: int = 256,
        min_pixels: int = 65536,
        max_pixels: int = 1048576,
        max_audio_seconds: float = MAX_AUDIO_SECONDS,
    ) -> None:
        views = prepare_split_views(model_path)
        self.preprocessing_path = views.preprocessing
        self.processor = AutoProcessor.from_pretrained(
            str(self.preprocessing_path),
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        self.tokenizer: PreTrainedTokenizerBase = self.processor.tokenizer
        self.feature_extractor = build_feature_extractor()
        config = read_json_object(self.preprocessing_path / "config.json")
        self.image_config = self.load_image_config(config)
        if max_seq_len is not None:
            self.max_seq_len = int(max_seq_len)
        else:
            text_config = mapping_field(config, "text_config")
            max_positions = (
                text_config.get("max_position_embeddings")
                if text_config is not None
                else None
            )
            if isinstance(max_positions, int) and max_positions > 0:
                self.max_seq_len = max_positions
            else:
                self.max_seq_len = DEFAULT_CONTEXT_LENGTH
        self.max_new_tokens = int(max_new_tokens)
        self.max_audio_seconds = float(max_audio_seconds)
        audio_pad_id = self.tokenizer.convert_tokens_to_ids(AUDIO_PAD)
        if not isinstance(audio_pad_id, int) or audio_pad_id < 0:
            raise ValueError(f"tokenizer has no {AUDIO_PAD} token")
        else:
            pass
        self.audio_pad_id = audio_pad_id

    def load_image_config(self, config: Mapping[str, object]) -> dict[str, object]:
        vision_config = mapping_field(config, "vision_config")
        if vision_config is None:
            raise ValueError("preprocessing view config has no vision_config")
        else:
            pass
        image_config: dict[str, object] = {}
        for key in (
            "image_token_id",
            "video_token_id",
            "vision_start_token_id",
        ):
            value = config.get(key)
            if not isinstance(value, int):
                raise ValueError(f"preprocessing view config has no {key}")
            else:
                pass
            image_config[key] = value
        spatial_merge_size = vision_config.get("spatial_merge_size")
        if not isinstance(spatial_merge_size, int):
            raise ValueError("preprocessing view config has no spatial_merge_size")
        else:
            pass
        image_config["spatial_merge_size"] = spatial_merge_size
        model_type = config.get("model_type")
        if not isinstance(model_type, str):
            raise ValueError("preprocessing view config has no model_type")
        else:
            pass
        image_config["model_type"] = model_type
        return image_config

    def resolve_max_new_tokens(self, params: Mapping[str, object]) -> int:
        raw_value = params.get("max_new_tokens")
        if raw_value:
            return int(raw_value)
        else:
            return self.max_new_tokens

    def validate_context(
        self,
        prompt_tokens: int,
        max_new_tokens: int,
        kind: str,
    ) -> None:
        if prompt_tokens + max_new_tokens > self.max_seq_len:
            raise ValueError(
                f"Index-Omni {kind} prompt ({prompt_tokens} tokens) + "
                f"max_new_tokens ({max_new_tokens}) exceeds context "
                f"{self.max_seq_len}"
            )
        else:
            pass

    def resolve_image_source(self, part: Mapping[str, object]) -> str:
        image_value = part.get("image")
        if isinstance(image_value, str):
            return image_value
        else:
            pass
        image_url = part.get("image_url")
        if isinstance(image_url, dict):
            url_value = image_url.get("url")
            if isinstance(url_value, str):
                return url_value
            else:
                pass
        elif isinstance(image_url, str):
            return image_url
        else:
            pass
        input_image = part.get("input_image")
        if isinstance(input_image, str):
            return input_image
        else:
            pass
        raise ValueError(f"unsupported image content part: {part!r}")

    def processor_messages(
        self,
        messages: Sequence[Mapping[str, object]],
    ) -> list[dict[str, object]]:
        processed: list[dict[str, object]] = []
        for message in messages:
            role = str(message.get("role", "user"))
            content = message.get("content")
            if isinstance(content, str):
                processed.append({"role": role, "content": content})
            else:
                raw_parts = content if isinstance(content, list) else []
                parts: list[dict[str, object]] = []
                for part in raw_parts:
                    if not isinstance(part, Mapping):
                        raise ValueError("Index-Omni content parts must be mappings")
                    else:
                        pass
                    kind = part.get("type")
                    if kind in TEXT_CONTENT_TYPES:
                        text_value = part.get("text")
                        if not isinstance(text_value, str):
                            raise ValueError("text content part has no text")
                        else:
                            pass
                        parts.append({"type": "text", "text": text_value})
                    elif kind in IMAGE_CONTENT_TYPES:
                        source = self.resolve_image_source(part)
                        parts.append(
                            {"type": "image", "image": load_image_source(source)}
                        )
                    else:
                        raise ValueError(f"unsupported message content part {kind!r}")
                processed.append({"role": role, "content": parts})
        return processed

    def apply_image_chat_template(
        self,
        messages: list[dict[str, object]],
    ) -> BatchFeature:
        try:
            return self.processor.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.processor.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
            )

    def build_text_state(
        self,
        messages: Sequence[Mapping[str, object]],
        params: Mapping[str, object],
    ) -> IndexOmniPipelineState:
        prompt_text = apply_chat_template_text(self.tokenizer, messages)
        input_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        max_new_tokens = self.resolve_max_new_tokens(params)
        self.validate_context(len(input_ids), max_new_tokens, "text")
        return IndexOmniPipelineState(
            prompt={
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "prompt_text": prompt_text,
            },
            generation={"max_new_tokens": max_new_tokens, "temperature": 0.0},
            response={
                "target_language": "en",
                "duration_s": 0.0,
                "kind": "text",
            },
        )

    def build_image_state(
        self,
        messages: Sequence[Mapping[str, object]],
        params: Mapping[str, object],
    ) -> IndexOmniPipelineState:
        processed = self.processor_messages(messages)
        inputs = self.apply_image_chat_template(processed)
        input_ids_tensor = inputs["input_ids"]
        pixel_values = inputs["pixel_values"]
        image_grid_thw = inputs["image_grid_thw"]
        image_token_id = int(self.image_config["image_token_id"])
        merge_size = int(self.image_config["spatial_merge_size"])
        image_positions = (
            (input_ids_tensor[0] == image_token_id).nonzero(as_tuple=True)[0].tolist()
        )
        if not image_positions:
            raise ValueError("image request has no image placeholder tokens")
        else:
            pass
        expected = int(
            (image_grid_thw.prod(dim=-1) // (merge_size * merge_size)).sum().item()
        )
        if len(image_positions) != expected:
            raise ValueError(
                f"image tokens {len(image_positions)} != grid token count {expected}"
            )
        else:
            pass
        positions, position_delta = get_rope_index(
            spatial_merge_size=merge_size,
            image_token_id=image_token_id,
            video_token_id=int(self.image_config["video_token_id"]),
            vision_start_token_id=int(self.image_config["vision_start_token_id"]),
            model_type=str(self.image_config["model_type"]),
            input_ids=input_ids_tensor,
            image_grid_thw=image_grid_thw,
        )
        identity = hashlib.sha256(
            pixel_values.contiguous().reshape(-1).numpy().tobytes()
            + image_grid_thw.contiguous().reshape(-1).numpy().tobytes()
        ).digest()
        pad_value = media_pad_value(Modality.IMAGE, identity)
        input_ids = input_ids_tensor[0].tolist()
        input_ids = [
            pad_value if token == image_token_id else token for token in input_ids
        ]
        max_new_tokens = self.resolve_max_new_tokens(params)
        self.validate_context(len(input_ids), max_new_tokens, "image")
        offsets = [(int(image_positions[0]), int(image_positions[-1]))]
        return IndexOmniPipelineState(
            prompt={
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "prompt_text": "",
                "mrope_positions": positions[:, 0, :].clone(),
                "mrope_position_delta": position_delta,
            },
            media={
                "image": {
                    "identity": identity.hex(),
                    "offsets": offsets,
                    "num_tokens": len(image_positions),
                    "token_id": image_token_id,
                    "cache_key": identity.hex(),
                    "modality": "image",
                }
            },
            encoder_inputs={
                IMAGE_STAGE: {
                    "pixel_values": pixel_values,
                    "image_grid_thw": image_grid_thw,
                }
            },
            generation={"max_new_tokens": max_new_tokens, "temperature": 0.0},
            response={
                "target_language": "en",
                "duration_s": 0.0,
                "kind": "image",
            },
        )

    def build_audio_state(
        self,
        payload: StagePayload,
        params: Mapping[str, object],
    ) -> IndexOmniPipelineState:
        user_prompt, target_language = resolve_audio_prompt(params)
        prepared = prepare_audio(
            payload,
            source_name="Index-Omni",
            target_sample_rate=SAMPLE_RATE,
            max_duration_s=self.max_audio_seconds,
        )
        extracted = self.feature_extractor(
            prepared.waveform,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            return_attention_mask=True,
        )
        mask = getattr(extracted, "attention_mask", None)
        features = extracted.input_features
        if mask is None:
            mel_frames = int(features.shape[-1])
            mask = torch.ones((1, mel_frames), dtype=torch.long)
        else:
            mel_frames = int(mask.sum().item())
        mel = features[0, :, :mel_frames].contiguous()
        audio_tokens = int(num_audio_tokens(mel_frames))
        prompt_text = render_audio_prompt_text(user_prompt, audio_tokens)
        input_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        pad_positions = [
            index for index, token in enumerate(input_ids) if token == self.audio_pad_id
        ]
        if len(pad_positions) != audio_tokens:
            raise ValueError(
                f"tokenizer produced {len(pad_positions)} audio pads, expected "
                f"{audio_tokens}"
            )
        else:
            pass
        identity = audio_item_identity(audio_fingerprint(prepared.waveform))
        pad_value = media_pad_value(Modality.AUDIO, identity)
        input_ids = [
            pad_value if token == self.audio_pad_id else token for token in input_ids
        ]
        audio_start = int(pad_positions[0])
        sequence_length = len(input_ids)
        positions = torch.arange(sequence_length, dtype=torch.long)
        mrope_positions = positions.unsqueeze(0).expand(3, -1).clone()
        max_new_tokens = self.resolve_max_new_tokens(params)
        self.validate_context(sequence_length, max_new_tokens, "audio")
        return IndexOmniPipelineState(
            prompt={
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "prompt_text": prompt_text,
                "mrope_positions": mrope_positions,
                "mrope_position_delta": torch.zeros((1, 1), dtype=torch.long),
            },
            media={
                "audio": {
                    "identity": identity.hex(),
                    "offsets": [(audio_start, audio_start + audio_tokens - 1)],
                    "num_tokens": audio_tokens,
                    "token_id": self.audio_pad_id,
                    "cache_key": prepared.fingerprint,
                    "modality": "audio",
                }
            },
            encoder_inputs={
                AUDIO_STAGE: {
                    "input_features": mel,
                    "audio_feature_lengths": torch.tensor(
                        [mel_frames],
                        dtype=torch.long,
                    ),
                }
            },
            generation={"max_new_tokens": max_new_tokens, "temperature": 0.0},
            response={
                "target_language": target_language,
                "duration_s": prepared.duration_s,
                "kind": "audio",
            },
        )

    def finalize_payload(
        self,
        payload: StagePayload,
        state: IndexOmniPipelineState,
    ) -> StagePayload:
        payload.data = state.to_dict()
        payload.request.inputs = None
        for key in ("audios", "images", "videos"):
            payload.request.metadata.pop(key, None)
        return payload

    def process_request(self, payload: StagePayload) -> StagePayload:
        params: dict[str, object] = dict(payload.request.params or {})
        messages = extract_request_messages(payload.request.inputs, params)
        if messages is not None:
            has_image = has_media_part(messages, IMAGE_PART_TYPES)
            has_audio = has_media_part(messages, AUDIO_PART_TYPES)
            if has_image and has_audio:
                raise ValueError(
                    "Index-Omni does not support mixed image and audio in one request"
                )
            elif has_image:
                state = self.build_image_state(messages, params)
            elif has_audio:
                raise ValueError(
                    "Index-Omni audio requests use /v1/audio/translations or "
                    "/v1/audio/transcriptions with a prompt containing <audio>"
                )
            else:
                state = self.build_text_state(messages, params)
        else:
            state = self.build_audio_state(payload, params)
        return self.finalize_payload(payload, state)

    def __call__(self, payload: StagePayload) -> StagePayload:
        emit(
            request_id=payload.request_id,
            stage=None,
            event_name="preprocess_start",
        )
        try:
            return self.process_request(payload)
        finally:
            emit(
                request_id=payload.request_id,
                stage=None,
                event_name="preprocess_end",
            )


__all__ = [
    "IndexOmniPreprocessor",
    "extract_request_messages",
    "load_image_source",
    "media_pad_value",
]
