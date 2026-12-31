# SPDX-License-Identifier: Apache-2.0
"""The vocoder stage around SoVITS: which model decodes, with what, how loud and at what rate, and what an empty generation returns."""

from __future__ import annotations

import asyncio
import dataclasses
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile
import torch

from sglang_omni.client.audio import encode_audio
from sglang_omni.client.client import Client
from sglang_omni.client.types import GenerateChunk
from sglang_omni.models.gpt_sovits import stages
from sglang_omni.models.gpt_sovits.config import GPTSoVITSVocoderFactoryArgs, ModelDtype
from sglang_omni.models.gpt_sovits.model_runner import TextToSemanticState
from sglang_omni.models.gpt_sovits.payload_types import GPTSoVITSState, SentenceStream
from sglang_omni.models.gpt_sovits.sovits.config import (
    FLOW_MATCHING_VERSIONS,
    SoVITSConfig,
    SoVITSVersion,
)
from sglang_omni.models.gpt_sovits.sovits.synthesizer import VoiceReference
from sglang_omni.models.gpt_sovits.sovits_v5.block_cache import (
    BlockCacheConfig,
    BlockCacheMode,
)
from sglang_omni.models.gpt_sovits.sovits_v5.synthesizer import (
    SoVITSV5Config,
    SoVITSV5Synthesizer,
)
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage

SAMPLES_PER_SEMANTIC_TOKEN = 1280
PROMPT_PHONE_COUNT = 3
SEED = 1234


class RecordingSynthesizer:
    """Records the phones and reference it decodes and returns half scale."""

    sample_rate: int = 32000

    def __init__(self) -> None:
        self.decoded_phone_ids: list[list[int]] = []
        self.batch_sizes: list[int] = []
        self.speaker_embeddings: list[torch.Tensor | None] = []

    def decode(
        self,
        semantic_ids: list[torch.Tensor],
        phone_ids: list[torch.Tensor],
        references: list[VoiceReference],
        *,
        speed: float,
        noise_scale: float,
        generators: list[torch.Generator | None],
    ) -> list[torch.Tensor]:
        self.batch_sizes.append(len(semantic_ids))
        self.decoded_phone_ids.extend(phones.tolist() for phones in phone_ids)
        self.speaker_embeddings.extend(ref.speaker_embedding for ref in references)
        return [
            torch.full(
                (codes.numel() * SAMPLES_PER_SEMANTIC_TOKEN,), codes[0].item() / 10.0
            )
            for codes in semantic_ids
        ]


class RecordingV5Synthesizer(SoVITSV5Synthesizer):
    """A V5 model without weights; records what each decode receives and its generator's first draw."""

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)
        self.sample_rate = 48000
        self.max_batch_size: int | None = None
        self.cache_front_blocks: int | None = None
        self.block_cache_downsample: int | None = None
        self.decoded_phone_ids: list[list[int]] = []
        self.batch_sizes: list[int] = []
        self.prompt_phone_ids: list[list[int]] = []
        self.prompt_semantic_ids: list[list[int]] = []
        self.reference_mels: list[torch.Tensor] = []
        self.flow_settings: list[tuple[int, float, float]] = []
        self.first_noise_draws: list[torch.Tensor] = []
        self.block_cache_configs: list[BlockCacheConfig] = []

    def decode(
        self,
        semantic_ids: list[torch.Tensor],
        phone_ids: list[torch.Tensor],
        references: list[VoiceReference],
        *,
        speed: float,
        flow_steps: int,
        guidance_rate: float,
        generators: list[torch.Generator | None],
        block_cache_config: BlockCacheConfig,
    ) -> list[torch.Tensor]:
        self.block_cache_configs.append(block_cache_config)
        self.batch_sizes.append(len(semantic_ids))
        self.decoded_phone_ids.extend(phones.tolist() for phones in phone_ids)
        for reference in references:
            assert reference.prompt_phone_ids is not None
            assert reference.prompt_semantic_ids is not None
            assert reference.mel is not None
            self.prompt_phone_ids.append(reference.prompt_phone_ids.tolist())
            self.prompt_semantic_ids.append(reference.prompt_semantic_ids.tolist())
            self.reference_mels.append(reference.mel)
        self.flow_settings.append((flow_steps, guidance_rate, speed))
        self.first_noise_draws.extend(
            torch.randn(
                4,
                device=generator.device if generator is not None else None,
                generator=generator,
            )
            for generator in generators
        )
        return [
            torch.full(
                (codes.numel() * SAMPLES_PER_SEMANTIC_TOKEN,), codes[0].item() / 10.0
            )
            for codes in semantic_ids
        ]


@pytest.mark.accelerator
@pytest.mark.skipif(not current_platform.is_npu(), reason="Ascend seeded V5 decode")
@pytest.mark.parametrize("steps,cfg", [(4, 0.0), (32, 1.3)])
def test_v5_seeded_npu_rows_keep_input_order_and_generators(
    steps: int, cfg: float
) -> None:
    model = RecordingV5Synthesizer()
    references = [
        VoiceReference(
            key=str(i),
            spectrogram=torch.zeros(1, 1025, 8),
            prompt_phone_ids=torch.tensor([i]),
            prompt_semantic_ids=torch.tensor([i + 1]),
            mel=torch.zeros(1, 100, 16),
        )
        for i in range(3)
    ]
    cache = BlockCacheConfig(mode="auto", threshold=0.02, warmup_steps=8, downsample=4)
    # Exercise the real batch dispatch, recording the per-sentence calls.
    result = SoVITSV5Synthesizer.decode(
        model,
        [torch.full((n,), i, device="npu") for i, n in enumerate((2, 5, 3))],
        [torch.tensor([i + 2]) for i in range(3)],
        references,
        speed=1.25,
        flow_steps=steps,
        guidance_rate=cfg,
        generators=[
            None,
            torch.Generator().manual_seed(3),
            torch.Generator().manual_seed(7),
        ],
        block_cache_config=cache,
    )
    assert model.batch_sizes == [1, 1, 1]
    assert model.decoded_phone_ids == [[2], [3], [4]]
    assert model.prompt_phone_ids == [[0], [1], [2]]
    assert model.flow_settings == [(steps, cfg, 1.25)] * 3
    assert model.block_cache_configs == [cache] * 3
    assert [row.numel() for row in result] == [
        n * SAMPLES_PER_SEMANTIC_TOKEN for n in (2, 5, 3)
    ]
    for noise, seed in zip(model.first_noise_draws[1:], (3, 7), strict=True):
        torch.testing.assert_close(
            noise, torch.randn(4, generator=torch.Generator().manual_seed(seed))
        )


def vocoder_payload(semantic_ids: list[int], version: SoVITSVersion) -> StagePayload:
    is_flow_matching = version in FLOW_MATCHING_VERSIONS
    sentence = TextToSemanticState(
        phone_ids=torch.arange(8),
        bert_features=torch.zeros(1024, 8),
        prompt_semantic_ids=torch.arange(5),
        top_k=15,
        top_p=1.0,
        temperature=1.0,
        repetition_penalty=1.35,
        seed=SEED,
        semantic_ids=torch.tensor(semantic_ids, dtype=torch.int64),
        finish_reason="stop",
    )
    state = GPTSoVITSState(
        sentences=[sentence],
        split_sentences=True,
        max_new_tokens=1500,
        prompt_phone_count=PROMPT_PHONE_COUNT,
        reference_spectrogram=torch.zeros(1, 1025, 8),
        speaker_embedding=None if is_flow_matching else torch.zeros(1, 20480),
        speed=1.25,
        noise_scale=None if is_flow_matching else 0.5,
        reference_mel=torch.ones(1, 100, 16) if is_flow_matching else None,
        flow_steps=8 if is_flow_matching else None,
        guidance_rate=0.0 if is_flow_matching else None,
    )
    return StagePayload(request_id="r", request=OmniRequest(inputs=None), data=state)


@pytest.fixture
def synthesizers(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[RecordingSynthesizer, RecordingV5Synthesizer]:
    """Both SoVITS loaders return recording models; the converted sovits/config.json picks one."""
    recording_synthesizer = RecordingSynthesizer()
    recording_v5_synthesizer = RecordingV5Synthesizer()

    def load_synthesizer(
        directory: Path,
        config: SoVITSConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_batch_size: int,
    ) -> RecordingSynthesizer:
        return recording_synthesizer

    def load_v5_synthesizer(
        directory: Path,
        config: SoVITSV5Config,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_batch_size: int,
        cache_front_blocks: int,
        block_cache_downsample: int = 4,
    ) -> RecordingV5Synthesizer:
        recording_v5_synthesizer.cache_front_blocks = cache_front_blocks
        recording_v5_synthesizer.block_cache_downsample = block_cache_downsample
        recording_v5_synthesizer.max_batch_size = max_batch_size
        return recording_v5_synthesizer

    monkeypatch.setattr(stages, "resolve_checkpoint", lambda model_path: model_path)
    monkeypatch.setattr(stages.SoVITSSynthesizer, "from_directory", load_synthesizer)
    monkeypatch.setattr(
        stages.SoVITSV5Synthesizer, "from_directory", load_v5_synthesizer
    )
    return recording_synthesizer, recording_v5_synthesizer


def checkpoint_directory(root: Path, version: SoVITSVersion) -> str:
    """A checkpoint directory holding only sovits/config.json: the stage picks the model from its version, and the recording loaders ignore the placeholder hyperparameters."""
    config_type = SoVITSV5Config if version in FLOW_MATCHING_VERSIONS else SoVITSConfig
    config_values = {field.name: 0 for field in dataclasses.fields(config_type)}
    (root / "sovits").mkdir()
    (root / "sovits" / "config.json").write_text(
        json.dumps({**config_values, "version": version})
    )
    return str(root)


def vocoder_factory_arguments(dtype: ModelDtype) -> dict[str, object]:
    """The vocoder stage's default factory settings with dtype, as the pipeline passes them."""
    return GPTSoVITSVocoderFactoryArgs(dtype=dtype).model_dump(exclude_none=True)


def test_the_v2_family_decodes_the_text_phones_at_32_khz(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer], tmp_path: Path
) -> None:
    synthesizer, v5_synthesizer = synthesizers
    vocode = stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, "v2ProPlus"),
        device="cpu",
        **vocoder_factory_arguments("float32"),
    ).fn

    payload = vocoder_payload([3, 4], "v2ProPlus")

    result = vocode(payload)

    assert synthesizer.decoded_phone_ids == [list(range(PROMPT_PHONE_COUNT, 8))]
    assert synthesizer.speaker_embeddings[0] is payload.data.speaker_embedding
    assert v5_synthesizer.decoded_phone_ids == []
    waveform = np.frombuffer(result.data["audio_waveform"], dtype=np.float32)
    assert waveform.shape == (2 * SAMPLES_PER_SEMANTIC_TOKEN,)
    assert result.data["sample_rate"] == 32000
    assert result.data["usage"] == {
        "prompt_tokens": 13,
        "completion_tokens": 2,
        "total_tokens": 15,
    }


@pytest.mark.parametrize(
    "mode,threshold,front_blocks",
    [
        ("auto", 0.02, 0),
        ("off", 0.02, 0),
        ("f4", 0.0, 0),
        ("f4", 0.02, 4),
        ("f8", 0.02, 8),
        ("f16", 0.02, 16),
    ],
)
def test_eager_vocoder_only_requests_graph_slices_for_explicit_cache_modes(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer],
    tmp_path: Path,
    mode: BlockCacheMode,
    threshold: float,
    front_blocks: int,
) -> None:
    options = vocoder_factory_arguments("float16")
    options.update(block_cache=mode, block_cache_threshold=threshold)
    stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, "v5dev"), device="cpu", **options
    )
    assert synthesizers[1].cache_front_blocks == front_blocks


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="NVIDIA V5 block graphs",
)
@pytest.mark.parametrize(
    "version,dtype,options,mode,threshold,warmup_steps,front_blocks,steps",
    [
        ("v5dev", "float16", {}, "f1", 0.05, 1, 1, 16),
        ("v5dev", "float16", {"block_cache_threshold": 0.02}, "f1", 0.02, 1, 1, 16),
        ("v5dev", "float16", {"block_cache_threshold": 0.0}, "f1", 0.0, 1, 0, 16),
        ("v5dev", "float16", {"block_cache_warmup_steps": 0}, "f1", 0.05, 0, 1, 16),
        ("v5dev", "float16", {"block_cache": "off"}, "off", 0.05, 1, 0, 16),
        (
            "v5dev",
            "float16",
            {"block_cache": "f4", "block_cache_warmup_steps": 8},
            "f4",
            0.05,
            8,
            4,
            16,
        ),
        ("v5dev", "float16", {"block_cache": "f2"}, "f2", 0.05, 1, 2, 16),
        ("v5dev", "float16", {"block_cache": "f8"}, "f8", 0.05, 1, 8, 16),
        ("v5dev", "float32", {}, "auto", 0.02, 8, 0, 32),
        ("v5turbo", "float16", {}, "auto", 0.02, 8, 0, 4),
    ],
)
def test_cuda_v5_uses_the_same_cache_policy_at_capture_and_decode(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer],
    tmp_path: Path,
    version: SoVITSVersion,
    dtype: ModelDtype,
    options: dict[str, object],
    mode: BlockCacheMode,
    threshold: float,
    warmup_steps: int,
    front_blocks: int,
    steps: int,
) -> None:
    settings = GPTSoVITSVocoderFactoryArgs(dtype=dtype, **options)
    vocoder = stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, version),
        device="cuda",
        **settings.model_dump(exclude_none=True),
    )
    payload = vocoder_payload([3, 4], version)
    payload.data.flow_steps = None
    vocoder.fn(payload)
    recorded = synthesizers[1]
    assert recorded.cache_front_blocks == front_blocks
    assert recorded.flow_settings == [(steps, 0.0, 1.25)]
    assert recorded.block_cache_configs == [
        BlockCacheConfig(
            mode=mode, threshold=threshold, warmup_steps=warmup_steps, downsample=4
        )
    ]


def test_v5_decodes_with_the_prompt_and_flow_settings_at_48_khz(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer],
    tmp_path: Path,
) -> None:
    """V5 conditions on the transcript's phones and codes and the reference mel; the request seed fixes the flow noise."""
    synthesizer, v5_synthesizer = synthesizers
    vocode = stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, "v5dev"),
        device="cpu",
        **vocoder_factory_arguments("float16"),
    ).fn
    payload = vocoder_payload([3, 4], "v5dev")

    result = vocode(payload)

    assert synthesizer.decoded_phone_ids == []
    assert v5_synthesizer.decoded_phone_ids == [list(range(PROMPT_PHONE_COUNT, 8))]
    assert v5_synthesizer.prompt_phone_ids == [list(range(PROMPT_PHONE_COUNT))]
    assert v5_synthesizer.prompt_semantic_ids == [list(range(5))]
    assert v5_synthesizer.reference_mels[0] is payload.data.reference_mel
    assert v5_synthesizer.cache_front_blocks == 0
    assert v5_synthesizer.flow_settings == [(8, 0.0, 1.25)]
    assert v5_synthesizer.block_cache_configs == [
        BlockCacheConfig(mode="auto", threshold=0.02, warmup_steps=8, downsample=4)
    ]
    expected_noise = torch.randn(4, generator=torch.Generator().manual_seed(SEED))
    assert torch.equal(v5_synthesizer.first_noise_draws[0], expected_noise)
    waveform = np.frombuffer(result.data["audio_waveform"], dtype=np.float32)
    assert waveform.shape == (2 * SAMPLES_PER_SEMANTIC_TOKEN,)
    assert result.data["sample_rate"] == 48000


@pytest.mark.parametrize(
    "version,sample_rate", [("v2ProPlus", 32000), ("v5turbo", 48000)]
)
def test_a_generation_without_semantic_tokens_returns_empty_audio(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer],
    tmp_path: Path,
    version: SoVITSVersion,
    sample_rate: int,
) -> None:
    """End-of-sequence may be the first draw; that request used to fail with HTTP 500 instead of returning an empty clip that finished with stop, and still did when it asked for a sample_rate."""
    synthesizer, v5_synthesizer = synthesizers
    vocode = stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, version),
        device="cpu",
        **vocoder_factory_arguments("float32"),
    ).fn

    result = vocode(vocoder_payload([], version))

    assert synthesizer.decoded_phone_ids == []
    assert v5_synthesizer.decoded_phone_ids == []
    assert result.data["finish_reason"] == "stop"
    assert result.data["usage"]["completion_tokens"] == 0
    waveform = np.frombuffer(result.data["audio_waveform"], dtype=np.float32)
    assert waveform.shape == (0,)
    requested_sample_rate = 16000
    encoded = encode_audio(
        waveform,
        response_format="wav",
        sample_rate=result.data["sample_rate"],
        output_sample_rate=requested_sample_rate,
    )
    samples, encoded_rate = soundfile.read(io.BytesIO(encoded.audio_bytes))
    assert result.data["sample_rate"] == sample_rate
    assert (len(samples), encoded_rate) == (0, requested_sample_rate)


@pytest.mark.parametrize("version", ["v2ProPlus", "v5turbo"])
@pytest.mark.parametrize("limit,expected_batches", [(4, [4, 1]), (8, [5])])
def test_vocoder_batches_only_active_sentences_and_preserves_order_and_budget(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer],
    tmp_path: Path,
    version: SoVITSVersion,
    limit: int,
    expected_batches: list[int],
) -> None:
    vocode = stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, version),
        device="cpu",
        **(vocoder_factory_arguments("float32") | {"max_batch_size": limit}),
    ).fn
    payload = vocoder_payload([], version)
    payload.data.max_new_tokens = 8
    payload.data.sentences = [
        dataclasses.replace(
            payload.data.sentences[0],
            semantic_ids=torch.tensor(ids, dtype=torch.int64),
            seed=SEED + i,
        )
        for i, ids in enumerate([[1, 1], [], [2], [3], [4, 4, 4], [5, 5], [6]])
    ]
    result = vocode(payload)
    model = synthesizers[1] if version in FLOW_MATCHING_VERSIONS else synthesizers[0]
    assert model.batch_sizes == expected_batches
    if version in FLOW_MATCHING_VERSIONS:
        assert synthesizers[1].max_batch_size == limit
    else:
        pass
    assert result.data["finish_reason"] == "length"
    assert result.data["usage"] == dict(
        prompt_tokens=7 * 13, completion_tokens=8, total_tokens=7 * 13 + 8
    )
    actual = np.frombuffer(result.data["audio_waveform"], dtype=np.float32)
    np.testing.assert_allclose(
        actual,
        np.repeat([0.1, 0.1, 0.2, 0.3, 0.4, 0.4, 0.4, 0.5], SAMPLES_PER_SEMANTIC_TOKEN),
    )


@pytest.mark.parametrize(
    "version,sample_rate", [("v2ProPlus", 32000), ("v5turbo", 48000)]
)
def test_trim_only_the_document_lead(version: SoVITSVersion, sample_rate: int) -> None:
    payload = vocoder_payload([1] * 15, version)
    state = payload.data
    state.sentences.append(dataclasses.replace(state.sentences[0]))
    frame_samples = sample_rate // 100
    sentence = torch.zeros(60 * frame_samples)
    sentence[20 * frame_samples : 21 * frame_samples] = -0.005
    sentence[30 * frame_samples : 40 * frame_samples] = 0.5
    expected = torch.cat([sentence[15 * frame_samples :], sentence]).numpy()
    request = stages.VocoderRequest(payload, torch.device("cpu"))
    for row in request.rows:
        row.waveform = sentence
    result = request.result(sample_rate).data
    assert result["usage"]["completion_tokens"] == 30
    assert result["audio_waveform_shape"] == list(expected.shape)
    np.testing.assert_array_equal(
        np.frombuffer(result["audio_waveform"], dtype=np.float32), expected
    )

    state.stream = SentenceStream(
        emit_chunks=False, consumed_sentences=1, completion_tokens=15
    )
    state.stream.waveforms.append(sentence)
    buffered = stages.VocoderRequest(payload, torch.device("cpu"))
    buffered.rows[0].waveform = sentence
    assert (
        buffered.result(sample_rate).data["audio_waveform"] == result["audio_waveform"]
    )


def test_silent_sentence_does_not_expose_the_next_pause() -> None:
    payload = vocoder_payload([1] * 10, "v2ProPlus")
    payload.data.sentences.append(dataclasses.replace(payload.data.sentences[0]))
    request = stages.VocoderRequest(payload, torch.device("cpu"))
    quiet = torch.zeros(12800)
    voice = torch.cat([quiet[:6400], torch.full((6400,), 0.5)])
    request.rows[0].waveform = quiet
    request.rows[1].waveform = voice
    expected = torch.cat([quiet, voice]).numpy()
    np.testing.assert_array_equal(
        np.frombuffer(request.result(32000).data["audio_waveform"], dtype=np.float32),
        expected,
    )


def test_stream_trims_once_across_vocoder_batches() -> None:
    payload = vocoder_payload([1] * 10, "v2ProPlus")
    payload.data.stream = SentenceStream()
    first = stages.VocoderRequest(payload, torch.device("cpu"))
    assert first.waveform_payload([], 32000)["audio_waveform"] == b""
    sentence = torch.zeros(12800)
    sentence[6400:9600] = 0.5
    chunk = first.waveform_payload([sentence], 32000)
    assert chunk["audio_waveform"] == sentence[4800:].numpy().tobytes()
    later = stages.VocoderRequest(payload, torch.device("cpu"))
    for request in (first, later):
        chunk = request.waveform_payload([sentence, sentence], 32000)
        assert chunk["audio_waveform"] == sentence.numpy().tobytes() * 2


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_leading_silence_protects_soft_speech_and_brief_peaks(
    dtype: type[np.float32] | type[np.int16],
) -> None:
    samples = np.zeros(12800, dtype=dtype)
    full_scale = 32767 if dtype == np.int16 else 1
    samples[3200:3520] = -0.0008 * full_scale
    samples[9600:] = 0.01 * full_scale
    assert stages.leading_silence_samples(samples, 32000) == 1600
    samples[9600:] = 0.9 * full_scale
    samples[3200] = -0.015 * full_scale
    assert stages.leading_silence_samples(samples, 32000) == 1600
    samples[1599] = 0.02 * full_scale
    assert stages.leading_silence_samples(samples, 32000) == 0


@pytest.mark.parametrize(
    "budget,second_count,reason", [(1501, 501, "length"), (90_000, 1000, "stop")]
)
def test_document_budget_can_exceed_one_sentence(
    budget: int, second_count: int, reason: str
) -> None:
    payload = vocoder_payload([1] * 1000, "v2ProPlus")
    payload.data.max_new_tokens = budget
    payload.data.sentences.append(
        dataclasses.replace(
            payload.data.sentences[0], semantic_ids=torch.full((1000,), 2)
        )
    )
    request = stages.VocoderRequest(payload, torch.device("cpu"))
    assert [row.semantic_ids.numel() for row in request.rows] == [1000, second_count]
    assert request.completion_tokens == 1000 + second_count
    assert request.finish_reason == reason


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA waveform transfer",
)
def test_native_pcm_trims_on_the_same_frame_as_float_audio() -> None:
    payload = vocoder_payload([1] * 10, "v5turbo")
    request = stages.VocoderRequest(payload, torch.device("cuda"))
    samples = torch.zeros(19200, device="cuda")
    samples[9600:14400] = torch.linspace(-1.1, 1.1, 4800, device="cuda")
    request.rows[0].waveform = samples
    expected = samples[7200:].cpu().numpy()
    assert request.result(48000).data["audio_waveform"] == expected.tobytes()
    payload.request.metadata["accept_pcm16"] = True
    pcm = request.result(48000).data["audio_data"]
    assert pcm.readonly
    assert (
        pcm.tobytes()
        == encode_audio(expected, response_format="pcm", sample_rate=48000).audio_bytes
    )


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA waveform transfer",
)
def test_one_host_copy_serves_a_mixed_batch_and_keeps_earlier_pcm() -> None:
    requests = []
    for index, accept_pcm16 in enumerate((True, False, True)):
        payload = vocoder_payload([1] * 10, "v2ProPlus")
        payload.request.metadata["accept_pcm16"] = accept_pcm16
        request = stages.VocoderRequest(payload, torch.device("cuda"))
        samples = torch.zeros(12800 + 7 * index, device="cuda", dtype=torch.float16)
        samples[6400 + 320 * index :] = 0.75 - 0.5 * index
        request.rows[0].waveform = samples
        requests.append(request)
    expected = [request.result(32000).data for request in requests]
    host_copy = stages.HostAudioCopy(torch.device("cuda"))
    batched = stages.waveform_payloads(
        requests, [request.take_waveforms() for request in requests], 32000, host_copy
    )
    for request in requests:
        request.rows[0].waveform = torch.ones_like(request.rows[0].waveform)
    stages.waveform_payloads(
        requests, [request.take_waveforms() for request in requests], 32000, host_copy
    )
    for audio, reference in zip(batched, expected, strict=True):
        if "audio_data" in reference:
            assert audio["audio_data"].tobytes() == reference["audio_data"].tobytes()
        else:
            assert audio["audio_waveform"] == reference["audio_waveform"]


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA waveform transfer",
)
@pytest.mark.parametrize("response_format", ["wav", "pcm"])
def test_native_pcm_matches_float_waveform_encoding(response_format: str) -> None:
    """Clipping, half-LSB boundaries and both signs must survive the relay without a second quantization."""
    payload = vocoder_payload([1], "v2ProPlus")
    request = stages.VocoderRequest(payload, torch.device("cuda"))
    samples = torch.arange(-65540, 65541, device="cuda").float() / 65534
    request.rows[0].waveform = samples
    expected = encode_audio(
        samples.cpu().numpy(), response_format=response_format, sample_rate=32000
    )
    assert request.result(32000).data["audio_waveform_dtype"] == "float32"
    payload.request.metadata["accept_pcm16"] = True
    result = request.result(32000)
    assert result.data["audio_data"].readonly
    chunk = GenerateChunk(request_id=payload.request_id)
    Client.set_audio_data(chunk, result.data)
    assert isinstance(chunk.audio_data, bytes)
    assert len(chunk.audio_data) == samples.numel() * 2
    assert (
        encode_audio(
            chunk.audio_data,
            response_format=response_format,
            sample_rate=chunk.sample_rate,
        )
        == expected
    )


def test_vocoder_stream_accounts_for_empty_and_truncated_rows_once(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer],
    tmp_path: Path,
) -> None:
    scheduler = stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, "v2ProPlus"),
        device="cpu",
        **(vocoder_factory_arguments("float32") | {"max_batch_size": 2}),
    )
    payload = vocoder_payload([], "v2ProPlus")
    state = payload.data
    state.stream = SentenceStream()
    state.max_new_tokens = 5
    state.sentences = [
        dataclasses.replace(state.sentences[0], semantic_ids=torch.tensor(codes))
        for codes in ([1, 1], [], [2], [3, 3, 3], [4])
    ]
    chunks = []
    for index, ready in enumerate((1, 3)):
        state.ready_sentences = ready
        item = StreamItem(chunk_id=index, data=payload, from_stage="tts_engine")
        scheduler.inbox.put(IncomingMessage("r", "stream_chunk", item))
        scheduler.next_message()
        chunks.append(scheduler.outbox.get_nowait())
    scheduler.enqueue(IncomingMessage("r", "new_request", payload))
    with asyncio.Runner() as runner:
        scheduler.run_single(scheduler.next_message(), runner.get_loop())
    chunks.append(scheduler.outbox.get_nowait())
    assert all(chunk.type == "stream" for chunk in chunks)
    waveform = np.concatenate(
        [
            np.frombuffer(chunk.data["audio_waveform"], dtype=np.float32)
            for chunk in chunks
        ]
    )
    np.testing.assert_allclose(
        waveform, np.repeat([0.1, 0.1, 0.2, 0.3, 0.3], SAMPLES_PER_SEMANTIC_TOKEN)
    )
    final = scheduler.outbox.get_nowait()
    assert final.type == "result" and scheduler.outbox.empty()
    assert "audio_waveform" not in final.data.data
    assert final.data.data["finish_reason"] == "length"
    assert final.data.data["usage"] == dict(
        prompt_tokens=65, completion_tokens=5, total_tokens=70
    )


def test_ready_requests_keep_independent_budgets_and_seeded_rows(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer],
    tmp_path: Path,
) -> None:
    """Two compatible requests share a decode while references, step counts, completion reasons and empty results stay isolated."""
    scheduler = stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, "v5dev"),
        device="cpu",
        **vocoder_factory_arguments("float16"),
    )
    model = synthesizers[1]
    scheduler.max_batch_size = 4
    for i, codes in enumerate(([1, 1, 1], [2], [3, 3], [4], [])):
        payload = vocoder_payload(list(codes), "v5dev")
        payload.request_id = str(i)
        state = payload.data
        assert isinstance(state, GPTSoVITSState)
        state.vocoder_reference_key = "voice-b" if i == 1 else "voice-a"
        state.flow_steps = (None, 32, 32, 16, 32)[i]
        state.max_new_tokens = 2
        state.sentences[0].seed = SEED + i
        scheduler.enqueue(IncomingMessage(payload.request_id, "new_request", payload))
    results = {}
    with asyncio.Runner() as runner:
        for expected in (["0", "2"], ["1"], ["3"], ["4"]):
            batch = scheduler.collect_batch(scheduler.next_message())
            assert [message.request_id for message in batch] == expected
            scheduler.run_batch(batch, runner.get_loop())
            for request_id in expected:
                response = scheduler.outbox.get_nowait()
                assert response.request_id == request_id and response.type == "result"
                results[int(request_id)] = response.data
            assert scheduler.outbox.empty()
    assert model.batch_sizes == [2, 1, 1]
    assert model.flow_settings == [(32, 0.0, 1.25), (32, 0.0, 1.25), (16, 0.0, 1.25)]
    for i, result in results.items():
        assert result.request_id == str(i)
        count = (2, 1, 2, 1, 0)[i]
        assert result.data["finish_reason"] == ("length" if i == 0 else "stop")
        assert result.data["usage"]["completion_tokens"] == count
        samples = np.frombuffer(result.data["audio_waveform"], dtype=np.float32)
        np.testing.assert_allclose(
            samples, np.full(count * SAMPLES_PER_SEMANTIC_TOKEN, (i + 1) / 10.0)
        )
    for draw, i in zip(model.first_noise_draws, (0, 2, 1, 3), strict=True):
        assert torch.equal(
            draw, torch.randn(4, generator=torch.Generator().manual_seed(SEED + i))
        )


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA sentence batching",
)
@pytest.mark.parametrize(
    "version,limit", [("v2Pro", 16), ("v2ProPlus", 16), ("v5turbo", 8), ("v5dev", 8)]
)
def test_cuda_vocoder_uses_the_model_limit_for_queueing_and_decoding(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer],
    tmp_path: Path,
    version: SoVITSVersion,
    limit: int,
) -> None:
    scheduler = stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, version),
        device="cuda",
        **vocoder_factory_arguments("float16"),
    )
    for index in range(limit + 1):
        payload = vocoder_payload([1], version)
        payload.request_id = str(index)
        payload.data.vocoder_reference_key = "voice"
        scheduler.enqueue(IncomingMessage(payload.request_id, "new_request", payload))
    messages = scheduler.collect_batch(scheduler.next_message())
    assert len(messages) == limit
    assert scheduler.next_message().request_id == str(limit)
    outputs = scheduler.batch_fn([message.data for message in messages])
    assert len(outputs) == limit
    model = synthesizers[1] if version in FLOW_MATCHING_VERSIONS else synthesizers[0]
    assert model.batch_sizes == [limit]


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Only NVIDIA combines queued vocoder requests",
)
def test_mixed_voices_share_only_equal_prompt_boundaries_and_effective_steps(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer],
    tmp_path: Path,
) -> None:
    scheduler = stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, "v5turbo"),
        device="cuda",
        **vocoder_factory_arguments("float16"),
    )
    for i, (frames, steps) in enumerate(((16, None), (15, 4), (16, 8), (16, 4))):
        payload = vocoder_payload([i + 1], "v5turbo")
        payload.request_id = str(i)
        state = payload.data
        state.reference_spectrogram = state.reference_spectrogram.cuda()
        state.reference_mel = torch.full((1, 100, frames), float(i), device="cuda")
        state.flow_steps = steps
        state.vocoder_reference_key = f"voice-{i}"
        scheduler.enqueue(IncomingMessage(str(i), "new_request", payload))
    batch = scheduler.collect_batch(scheduler.next_message())
    assert [m.request_id for m in batch] == ["0", "3"]
    outputs = scheduler.batch_fn([m.data for m in batch])
    assert [result.request_id for result in outputs] == ["0", "3"]
    assert [mel[0, 0, 0].item() for mel in synthesizers[1].reference_mels] == [0.0, 3.0]
    assert [scheduler.next_message().request_id for _ in range(2)] == ["1", "2"]


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Only NVIDIA combines queued vocoder requests",
)
def test_cuda_vocoder_groups_ready_rows_without_waiting_and_sorts_long_requests(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer],
    tmp_path: Path,
) -> None:
    scheduler = stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, "v5turbo"),
        device="cuda",
        **(vocoder_factory_arguments("float16") | {"max_batch_size": 4}),
    )
    assert scheduler.max_batch_wait_s == 0
    for index, lengths in enumerate(((1, 1), (2, 1), (5, 1, 3, 4, 2), (1,))):
        payload = vocoder_payload([], "v5turbo")
        payload.request_id = str(index)
        state = payload.data
        state.vocoder_reference_key = "voice"
        state.sentences = [
            dataclasses.replace(
                state.sentences[0],
                semantic_ids=torch.full((length,), length),
                seed=SEED + length,
            )
            for length in lengths
        ]
        scheduler.enqueue(IncomingMessage(payload.request_id, "new_request", payload))
    assert [
        message.request_id
        for message in scheduler.collect_batch(scheduler.next_message())
    ] == ["0", "1"]
    long_request = scheduler.collect_batch(scheduler.next_message())
    assert [message.request_id for message in long_request] == ["2"]
    assert scheduler.next_message().request_id == "3"
    result = scheduler.fn(long_request[0].data)
    model = synthesizers[1]
    assert model.batch_sizes == [1, 4]
    for length, draw in zip((5, 1, 2, 3, 4), model.first_noise_draws, strict=True):
        assert torch.equal(
            draw,
            torch.randn(
                4,
                device=draw.device,
                generator=torch.Generator(draw.device).manual_seed(SEED + length),
            ),
        )
    lengths = np.array([5, 1, 3, 4, 2])
    np.testing.assert_allclose(
        np.frombuffer(result.data["audio_waveform"], dtype=np.float32),
        np.repeat(lengths / 10, lengths * SAMPLES_PER_SEMANTIC_TOKEN),
    )


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA sentence batching",
)
@pytest.mark.parametrize("abort_document", [False, True])
def test_long_document_yields_to_a_waiting_short_request(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer],
    tmp_path: Path,
    abort_document: bool,
) -> None:
    scheduler = stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, "v2ProPlus"),
        device="cuda",
        **(vocoder_factory_arguments("float16") | {"max_batch_size": 2}),
    )
    document = vocoder_payload([], "v2ProPlus")
    document.data.sentences = [
        dataclasses.replace(document.data.sentences[0], semantic_ids=torch.tensor([i]))
        for i in range(1, 6)
    ]
    short = vocoder_payload([8], "v2ProPlus")
    short.request_id = "short"
    for payload in (document, short):
        payload.data.vocoder_reference_key = "voice"
        scheduler.enqueue(IncomingMessage(payload.request_id, "new_request", payload))

    with asyncio.Runner() as runner:
        for expected in ("r", "short"):
            message = scheduler.next_message()
            assert message.request_id == expected
            scheduler.run_batch(scheduler.collect_batch(message), runner.get_loop())
        assert scheduler.outbox.get_nowait().request_id == "short"
        assert scheduler.outbox.empty()
        assert synthesizers[0].batch_sizes == [1, 1]
        if abort_document:
            scheduler.abort("r")
            assert scheduler.consume_if_aborted(scheduler.next_message().request_id)
        else:
            for _ in range(2):
                message = scheduler.next_message()
                scheduler.run_batch(scheduler.collect_batch(message), runner.get_loop())
            response = scheduler.outbox.get_nowait()
            assert response.request_id == "r"
            waveform = np.frombuffer(
                response.data.data["audio_waveform"], dtype=np.float32
            )
            np.testing.assert_allclose(
                waveform, np.repeat(np.arange(1, 6) / 10, SAMPLES_PER_SEMANTIC_TOKEN)
            )
            assert synthesizers[0].batch_sizes == [1, 1, 2, 2]
    assert scheduler.outbox.empty() and scheduler.inbox.empty()


def test_vocoder_keeps_incompatible_and_uncached_voices_in_arrival_order(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer],
    tmp_path: Path,
) -> None:
    scheduler = stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, "v2ProPlus"),
        device="cpu",
        **vocoder_factory_arguments("float32"),
    )
    scheduler.max_batch_size = 4
    for index, key in enumerate(("a", "b", "a", "a", "b", None, None, "a", "a", "a")):
        payload = vocoder_payload([index], "v2ProPlus")
        payload.request_id = str(index)
        payload.data.vocoder_reference_key = key
        if index == 7:
            payload.data.speed = 0.75
        elif index == 8:
            payload.data.noise_scale = 0.0
        else:
            pass
        scheduler.enqueue(IncomingMessage(payload.request_id, "new_request", payload))
    scheduler.abort("2")
    scheduler.enqueue(IncomingMessage("stop", "stop"))
    for expected in (["0", "3"], ["1", "4"], ["5"], ["6"], ["7"], ["8"], ["9"]):
        batch = scheduler.collect_batch(scheduler.next_message())
        assert [message.request_id for message in batch] == expected
    assert scheduler.next_message().type == "stop"
    assert not scheduler.is_aborted("2")


def test_vocoder_pipelines_non_streaming_batches_into_single_wav_result(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer],
    tmp_path: Path,
) -> None:
    scheduler = stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, "v2ProPlus"),
        device="cpu",
        **(vocoder_factory_arguments("float32") | {"max_batch_size": 2}),
    )
    payload = vocoder_payload([], "v2ProPlus")
    state = payload.data
    state.stream = SentenceStream(emit_chunks=False)
    state.max_new_tokens = 10
    state.sentences = [
        dataclasses.replace(state.sentences[0], semantic_ids=torch.tensor(codes))
        for codes in ([1], [2], [3], [4], [5])
    ]
    for index, ready in enumerate((2, 4)):
        state.ready_sentences = ready
        item = StreamItem(chunk_id=index, data=payload, from_stage="tts_engine")
        scheduler.inbox.put(IncomingMessage("r", "stream_chunk", item))
        scheduler.next_message()
        assert scheduler.outbox.empty()
    state.ready_sentences = 5
    scheduler.enqueue(IncomingMessage("r", "new_request", payload))
    with asyncio.Runner() as runner:
        scheduler.run_single(scheduler.next_message(), runner.get_loop())
    final = scheduler.outbox.get_nowait()
    assert final.type == "result" and scheduler.outbox.empty()
    waveform = np.frombuffer(final.data.data["audio_waveform"], dtype=np.float32)
    np.testing.assert_allclose(
        waveform, np.repeat([0.1, 0.2, 0.3, 0.4, 0.5], SAMPLES_PER_SEMANTIC_TOKEN)
    )
    assert synthesizers[0].batch_sizes == [2, 2, 1]
    assert not state.stream.waveforms


@pytest.mark.parametrize("first_sentence_codes", [[1, 2], []])
def test_vocoder_defers_frontend_resume_until_first_stream_chunk_is_sent(
    synthesizers: tuple[RecordingSynthesizer, RecordingV5Synthesizer],
    tmp_path: Path,
    first_sentence_codes: list[int],
) -> None:
    """When sentence one emits audio, frontend resume moves onto the chunk's on_sent callback; an empty first sentence resumes immediately."""
    scheduler = stages.create_vocoder_executor(
        checkpoint_directory(tmp_path, "v2ProPlus"),
        device="cpu",
        **vocoder_factory_arguments("float32"),
    )
    payload = vocoder_payload(first_sentence_codes, "v2ProPlus")
    state = payload.data
    assert isinstance(state, GPTSoVITSState)
    state.stream = SentenceStream(emit_chunks=True)
    state.ready_sentences = 1
    resumed: list[str] = []
    state.resume_frontend = lambda: resumed.append("resumed")

    item = StreamItem(chunk_id=0, data=payload, from_stage="tts_engine")
    scheduler.inbox.put(IncomingMessage("r", "stream_chunk", item))
    scheduler.next_message()

    assert state.resume_frontend is None
    if first_sentence_codes:
        assert resumed == []
        chunk = scheduler.outbox.get_nowait()
        assert chunk.type == "stream" and chunk.on_sent is not None
        chunk.on_sent()
        assert resumed == ["resumed"]
    else:
        assert scheduler.outbox.empty()
        assert resumed == ["resumed"]
