# SPDX-License-Identifier: Apache-2.0
"""Check Qwen3-Omni chat and transcription preprocessing."""

from __future__ import annotations

import asyncio
import io
import wave
from pathlib import Path
from unittest.mock import Mock

import av
import librosa
import numpy as np
import pytest
import soundfile
import torch
from qwen_vl_utils.vision_process import fetch_video
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.normalizers import NFC
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen2VLVideoProcessor,
    WhisperFeatureExtractor,
)
from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import (
    Qwen3OmniMoeProcessor,
)

from sglang_omni.models.qwen3_omni.components.preprocessor import Qwen3OmniPreprocessor
from sglang_omni.models.qwen3_omni.payload_types import Qwen3OmniPipelineState
from sglang_omni.proto.request import OmniRequest, StagePayload

CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' }}"
    "{% for part in message['content'] %}"
    "{% if part['type'] == 'audio' %}"
    "{{ '<|audio_start|><|audio_pad|><|audio_end|>' }}"
    "{% elif part['type'] in ['image', 'video'] %}"
    "{{ '<|' + part['type'] + '_pad|>' }}"
    "{% else %}{{ part['text'] }}{% endif %}"
    "{% endfor %}{{ '<|im_end|>\n' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


@pytest.fixture
def audio_preprocessor() -> Qwen3OmniPreprocessor:
    template_processor = object.__new__(Qwen3OmniMoeProcessor)
    template_processor.tokenizer = PreTrainedTokenizerBase()
    template_processor.chat_template = CHAT_TEMPLATE
    preprocessor = object.__new__(Qwen3OmniPreprocessor)
    preprocessor.max_seq_len = None
    preprocessor.default_video_fps = None
    preprocessor.default_video_max_frames = None
    preprocessor.default_video_min_pixels = None
    preprocessor.default_video_max_pixels = None
    preprocessor.default_video_total_pixels = None
    preprocessor.video_decode_threads = 16
    preprocessor.processor = Mock(
        spec=Qwen3OmniMoeProcessor,
        return_value={
            "input_ids": torch.tensor([[1, 2]], dtype=torch.long),
            "input_features": torch.zeros(1, 128, 4),
            "feature_attention_mask": torch.ones(1, 4, dtype=torch.long),
        },
    )
    preprocessor.processor.apply_chat_template.side_effect = (
        template_processor.apply_chat_template
    )
    return preprocessor


def test_media_only_chat_renders_user_turn(
    audio_preprocessor: Qwen3OmniPreprocessor,
) -> None:
    """Top-level media with empty messages used to crash chat template rendering."""
    messages = audio_preprocessor.build_multimodal_messages(
        [], num_images=2, num_audios=1, num_videos=1
    )
    prompt = audio_preprocessor.processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    assert prompt == (
        "<|im_start|>user\n"
        "<|image_pad|><|image_pad|><|video_pad|>"
        "<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
        "<|im_start|>assistant\n"
    )


@pytest.mark.parametrize(
    "language,context,expected_language",
    [
        (None, None, None),
        ("en", "SGLang and Qwen3-Omni", "English"),
        ("custom-language", "SGLang and Qwen3-Omni", "custom-language"),
    ],
)
def test_transcription_upload_decodes_audio_and_sets_task(
    audio_preprocessor: Qwen3OmniPreprocessor,
    language: str | None,
    context: str | None,
    expected_language: str | None,
) -> None:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(16000)
        audio_file.writeframes(
            np.array([8192, -8192, 4096, -4096], dtype="<i2").tobytes()
        )
    payload = StagePayload(
        request_id="transcription-upload",
        request=OmniRequest(
            inputs={"audio_bytes": buffer.getvalue()},
            params={"language": language, "prompt": context},
        ),
        data=None,
    )

    result = asyncio.run(audio_preprocessor(payload))

    state = Qwen3OmniPipelineState.from_dict(result.data)
    assert state.prompt is not None
    prompt_text = state.prompt["prompt_text"]
    assert "transcribe" in prompt_text.lower()
    assert "original language" in prompt_text
    assert "only the transcription" in prompt_text
    assert prompt_text.count("<|audio_pad|>") == 1
    if expected_language is not None:
        assert f"The spoken language is {expected_language}." in prompt_text
        assert f"Transcription context: {context}" in prompt_text
    else:
        assert "The spoken language is" not in prompt_text
        assert "Transcription context:" not in prompt_text
    processor_call = audio_preprocessor.processor.call_args
    assert len(processor_call.kwargs["audio"]) == 1
    np.testing.assert_array_equal(
        processor_call.kwargs["audio"][0],
        np.array([0.25, -0.25, 0.125, -0.125], dtype=np.float32),
    )
    assert "input_features" in state.encoder_inputs["audio_encoder"]


def test_invalid_transcription_upload_reports_decode_error(
    audio_preprocessor: Qwen3OmniPreprocessor,
) -> None:
    payload = StagePayload(
        request_id="transcription-invalid",
        request=OmniRequest(inputs={"audio_bytes": b"invalid audio"}),
        data=None,
    )

    with pytest.raises(ValueError, match="could not decode the uploaded audio"):
        asyncio.run(audio_preprocessor(payload))
    audio_preprocessor.processor.assert_not_called()


def test_oversized_transcription_context_is_rejected_before_decoding_audio(
    audio_preprocessor: Qwen3OmniPreprocessor,
) -> None:
    audio_preprocessor.max_seq_len = 64
    audio_preprocessor.max_token_chars = 4
    audio_preprocessor.normalizer = NFC()
    payload = StagePayload(
        request_id="transcription-oversized-context",
        request=OmniRequest(
            inputs={"audio_bytes": b"invalid audio"},
            params={"prompt": "x" * 100_000, "max_new_tokens": 8},
        ),
        data=None,
    )

    with pytest.raises(
        ValueError,
        match=r"is longer than the model's context length \(64 tokens\)",
    ):
        asyncio.run(audio_preprocessor(payload))
    audio_preprocessor.processor.assert_not_called()


@pytest.fixture
def released_processor() -> Qwen3OmniMoeProcessor:
    """The released processor's media settings around a one-word tokenizer."""
    special_tokens = {
        "image_token": "<|image_pad|>",
        "audio_token": "<|audio_pad|>",
        "video_token": "<|video_pad|>",
        "vision_bos_token": "<|vision_start|>",
        "vision_eos_token": "<|vision_end|>",
        "audio_bos_token": "<|audio_start|>",
        "audio_eos_token": "<|audio_end|>",
    }
    vocabulary = ["<unk>", *special_tokens.values()]
    backend = Tokenizer(
        WordLevel({token: index for index, token in enumerate(vocabulary)}, "<unk>")
    )
    backend.normalizer = NFC()
    backend.pre_tokenizer = Whitespace()
    patches = {
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
    }
    return Qwen3OmniMoeProcessor(
        image_processor=Qwen2VLImageProcessor(**patches),
        video_processor=Qwen2VLVideoProcessor(**patches),
        feature_extractor=WhisperFeatureExtractor(feature_size=128),
        tokenizer=PreTrainedTokenizerFast(
            tokenizer_object=backend,
            unk_token="<unk>",
            extra_special_tokens=special_tokens,
        ),
        chat_template=CHAT_TEMPLATE,
    )


def write_media(video_path: Path, audio_path: Path) -> None:
    """Five seconds of noisy 640x360 frames, and a second of a 440 Hz tone."""
    random = np.random.default_rng(0)
    with av.open(str(video_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=4)
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        for _ in range(20):
            pixels = random.integers(0, 256, (360, 640, 3), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    seconds = np.arange(16_000, dtype=np.float32) / 16_000
    soundfile.write(audio_path, 0.2 * np.sin(2 * np.pi * 440 * seconds), 16_000)


def test_media_reach_the_encoders_as_the_released_recipe_prepares_them(
    tmp_path: Path, released_processor: Qwen3OmniMoeProcessor
) -> None:
    """Frames sized by another rule than the released one cost the model right answers."""
    video_path, audio_path = tmp_path / "clip.mp4", tmp_path / "question.wav"
    write_media(video_path, audio_path)
    released_processor.save_pretrained(tmp_path / "checkpoint")
    preprocessor = Qwen3OmniPreprocessor(
        str(tmp_path / "checkpoint"), max_seq_len=65536, video_decode_threads=1
    )
    payload = StagePayload(
        request_id="reference",
        request=OmniRequest(
            inputs={
                "messages": [{"role": "user", "content": ""}],
                "videos": [str(video_path)],
                "audios": [str(audio_path)],
                "video_fps": 2.0,
            }
        ),
        data=None,
    )

    state = Qwen3OmniPipelineState.from_dict(
        asyncio.run(preprocessor.call_impl(payload)).data
    )

    frames, frames_per_second = fetch_video(
        {"video": str(video_path), "fps": 2.0}, return_video_sample_fps=True
    )
    waveform, _ = librosa.load(audio_path, sr=16_000)
    reference = released_processor(
        text=state.prompt["prompt_text"],
        videos=[frames],
        audio=[waveform],
        videos_kwargs={"fps": frames_per_second},
        return_tensors="pt",
    )
    video_inputs = state.encoder_inputs["image_encoder"]
    audio_inputs = state.encoder_inputs["audio_encoder"]
    assert torch.equal(state.prompt["input_ids"], reference["input_ids"][0])
    assert torch.equal(video_inputs["video_grid_thw"], reference["video_grid_thw"])
    assert torch.equal(
        video_inputs["pixel_values_videos"], reference["pixel_values_videos"]
    )
    assert torch.equal(audio_inputs["input_features"], reference["input_features"])
