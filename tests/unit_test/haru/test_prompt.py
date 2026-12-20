# SPDX-License-Identifier: Apache-2.0
"""Reference reuse must preserve prompt tensors and each session's RNG draws."""

import io
import wave
from dataclasses import fields
from unittest.mock import patch

import numpy as np
import pytest
import torch
from haru.audio import decode_audio, prepare_reference
from haru.config import CodecConfig, HaruConfig
from haru.models.vibevoice_codec import VibeVoiceCodec
from haru.prompt import build_prompt as uncached_build_prompt
from pydantic import ValidationError
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from sglang_omni.models.haru.config import HaruPipelineConfig
from sglang_omni.models.haru.prompt import build_prompt
from sglang_omni.scheduling.stage_cache import StageOutputCache


@pytest.fixture(scope="module")
def codec() -> VibeVoiceCodec:
    torch.manual_seed(7)
    codec = VibeVoiceCodec(
        CodecConfig(
            base_channels=2,
            encoder_depths=(1, 1, 1, 1, 1, 1, 1),
            decoder_depths=(1, 1, 1, 1, 1, 1, 1),
        )
    ).eval()
    with torch.no_grad():
        for parameter in codec.parameters():
            parameter.uniform_(-0.1, 0.1)
    return codec


def voice_wav(samples: int, amplitude: int = 8000) -> bytes:
    waveform = np.full(samples, amplitude, dtype="<i2")
    waveform[1::2] *= -1
    output = io.BytesIO()
    with wave.open(output, "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(24000)
        recording.writeframes(waveform.tobytes())
    return output.getvalue()


@pytest.mark.parametrize("instructions", ["", "character card"])
@pytest.mark.parametrize("speak_first", [False, True])
@pytest.mark.parametrize("samples", [None, 640, 8000, 0])
def test_cache_miss_and_hit_preserve_prompt_and_generator(
    codec: VibeVoiceCodec, instructions: str, speak_first: bool, samples: int | None
) -> None:
    config = HaruConfig()
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    reference_wav = None if samples is None else voice_wav(samples)
    reference = (
        None
        if reference_wav is None
        else torch.from_numpy(prepare_reference(decode_audio(reference_wav)))
    )
    cache = StageOutputCache(max_bytes=1024 * 1024)
    for seed in [29, 113, 29]:
        expected_generator = torch.Generator().manual_seed(seed)
        actual_generator = torch.Generator().manual_seed(seed)
        expected = uncached_build_prompt(
            config,
            codec,
            tokenizer,
            instructions,
            reference,
            speak_first,
            expected_generator,
        )
        actual = build_prompt(
            config,
            codec,
            tokenizer,
            instructions,
            reference_wav,
            speak_first,
            actual_generator,
            cache,
        )
        for prompt_field in fields(expected):
            assert torch.equal(
                getattr(actual, prompt_field.name), getattr(expected, prompt_field.name)
            ), prompt_field.name
        assert torch.equal(actual_generator.get_state(), expected_generator.get_state())


def test_repeated_wav_skips_encode_and_prompts_own_their_latents(
    codec: VibeVoiceCodec,
) -> None:
    config = HaruConfig()
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    cache = StageOutputCache(max_bytes=1024 * 1024)
    reference_wav = voice_wav(8000)
    with patch.object(codec, "encode", wraps=codec.encode) as encode:
        first = build_prompt(
            config,
            codec,
            tokenizer,
            "",
            reference_wav,
            False,
            torch.Generator().manual_seed(29),
            cache,
        )
        first.model_latents.zero_()
        second = build_prompt(
            config,
            codec,
            tokenizer,
            "",
            reference_wav,
            False,
            torch.Generator().manual_seed(29),
            cache,
        )
        assert encode.call_count == 1
        assert torch.count_nonzero(second.model_latents) > 0
        third = build_prompt(
            config,
            codec,
            tokenizer,
            "",
            reference_wav,
            False,
            torch.Generator().manual_seed(113),
            cache,
        )
        assert encode.call_count == 1
        assert not torch.equal(second.model_latents, third.model_latents)


@pytest.mark.parametrize("budget_bytes", [0, 1, 33024])
def test_disabled_oversized_and_evicted_references_are_encoded_again(
    codec: VibeVoiceCodec, budget_bytes: int
) -> None:
    config = HaruConfig()
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    cache = StageOutputCache(max_bytes=budget_bytes)
    # 8,000 float32 samples plus three 64-dimensional float32 means = 32,768 bytes.
    with patch.object(codec, "encode", wraps=codec.encode) as encode:
        for amplitude in [8000, 9000, 8000]:
            build_prompt(
                config,
                codec,
                tokenizer,
                "",
                voice_wav(8000, amplitude),
                False,
                torch.Generator().manual_seed(29),
                cache,
            )
            assert cache.current_bytes <= budget_bytes
        assert encode.call_count == 3
    assert len(cache) == (1 if budget_bytes == 33024 else 0)


def test_failed_decode_is_not_retained(codec: VibeVoiceCodec) -> None:
    cache = StageOutputCache(max_bytes=1024)
    with patch(
        "sglang_omni.models.haru.prompt.decode_audio", side_effect=ValueError("bad WAV")
    ):
        with pytest.raises(ValueError, match="bad WAV"):
            build_prompt(
                HaruConfig(),
                codec,
                Tokenizer(WordLevel()),
                "",
                b"bad",
                False,
                torch.Generator(),
                cache,
            )
    assert len(cache) == 0


@pytest.mark.parametrize("budget_bytes", [0, 1024])
def test_pipeline_forwards_reference_budget(budget_bytes: int) -> None:
    pipeline = HaruPipelineConfig(
        model_path="Haru-4B", reference_cache_bytes=budget_bytes
    )
    assert (
        pipeline.stage_factory_kwargs("haru")["reference_cache_bytes"] == budget_bytes
    )


def test_negative_reference_budget_is_rejected() -> None:
    with pytest.raises(ValidationError, match="reference_cache_bytes"):
        HaruPipelineConfig(model_path="Haru-4B", reference_cache_bytes=-1)
