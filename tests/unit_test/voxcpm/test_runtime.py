# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import threading
import weakref
from array import array
from contextlib import nullcontext
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from typing import Literal
from unittest.mock import MagicMock, Mock

import librosa
import numpy as np
import pytest
import soundfile
import torch
import torchaudio
from sglang.srt.model_executor.forward_context import get_attn_backend
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torch import nn

from sglang_omni import platforms
from sglang_omni.models.voxcpm_common import engine_builder, engine_io
from sglang_omni.models.voxcpm_common.audio_vae import (
    AudioVAEV2,
    CausalConv1d,
    CausalTransposeConv1d,
)
from sglang_omni.models.voxcpm_common.core import VoxCPMCore
from sglang_omni.models.voxcpm_common.engine_io import (
    CJKSplitTokenizer,
    build_prompt_tensors,
    cap_generation_length,
    validate_prompt_length,
)
from sglang_omni.models.voxcpm_common.model_runner import (
    PendingAudioBatch,
    PendingRequestEmit,
    RequestRuntime,
    VoxCPMModelRunner,
)
from sglang_omni.models.voxcpm_common.payload_types import VoxCPMState
from sglang_omni.models.voxcpm_common.state_pool import VoxCPMRequestStatePool
from sglang_omni.models.voxcpm_common.streaming_vae import BatchedStreamingVAEDecoder
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.serve.openai_errors import generation_error_status_code
from sglang_omni.utils.audio import AudioDecodeError


@pytest.fixture
def tokenizer() -> MagicMock:
    tokenizer = MagicMock(eos_token_id=2)
    tokenizer.encode.return_value = [7, 8]
    tokenizer.__len__.return_value = 128
    return tokenizer


@pytest.mark.parametrize("patch_size", [2, 4], ids=["v1", "v15"])
def test_v1_decoder_history_precision(
    tokenizer: MagicMock,
    patch_size: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The initial decoder history used unrounded audio instead of the LM prompt."""
    embedding = nn.Embedding(128, 2, dtype=torch.bfloat16)
    model = nn.Module()
    model.model = SimpleNamespace(patch_size=patch_size, feat_dim=2)
    model.embedding = embedding
    model.get_input_embeddings = Mock(return_value=embedding)
    patches = (
        torch.arange(6 * patch_size, dtype=torch.float32).reshape(3, patch_size, 2) / 13
    )
    monkeypatch.setattr(
        engine_io,
        "encode_reference",
        Mock(return_value=(patches, patches.flatten(0, 1))),
    )
    request_builder, _ = engine_io.make_voxcpm_scheduler_adapters(
        model=model,
        tokenizer=tokenizer,
        vae=None,
        variant="voxcpm",
        reset_request=Mock(),
        reference_cache_max_bytes=1024,
        max_reference_audio_seconds=30.0,
    )
    request = request_builder(
        StagePayload(
            request_id="rolling-history",
            request=OmniRequest(inputs={}),
            data={
                "target_text": "test",
                "reference_audio": "reference.wav",
                "reference_text": "prompt ",
                "reference_mode": "continuation",
                "generation_kwargs": {"streaming_prefix_len": 3, "max_new_tokens": 4},
            },
        )
    )
    expected = patches[-2:].flatten(0, 1).to(embedding.weight.dtype)
    torch.testing.assert_close(request.initial_decode_context, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("variant", "streaming", "low_memory", "prefix_samples", "patches"),
    [
        ("voxcpm2", True, False, 0, 2),
        ("voxcpm2", False, True, 0, 2),
        ("voxcpm2", False, False, 4, 2),
        ("voxcpm", False, False, 8, 2),
        ("voxcpm", False, False, 4, 1),
    ],
)
def test_whole_utterance_preserves_stream_and_trims_history(
    tokenizer: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
    streaming: bool,
    low_memory: bool,
    prefix_samples: int,
    patches: int,
) -> None:
    """Offline output reused streamed samples rather than decoding the complete latent sequence."""
    model = nn.Linear(1, 1)
    model.get_input_embeddings = Mock(
        return_value=nn.Embedding(2, 1, dtype=torch.bfloat16)
    )
    vae = nn.Linear(1, 1)
    vae.out_sample_rate = 48000
    vae.decoder_chunk_size = 2
    decoded_samples = 4 * (patches + 1)
    vae.decode = Mock(return_value=torch.arange(decoded_samples, dtype=torch.float32))
    reset = Mock()
    model.model = SimpleNamespace(patch_size=2, feat_dim=1)
    if low_memory:
        monkeypatch.setenv("SGLANG_VOXCPM_WHOLE_UTTERANCE", "0")
    else:
        monkeypatch.delenv("SGLANG_VOXCPM_WHOLE_UTTERANCE", raising=False)
    builder = engine_builder.VoxCPMEngineBuilder(
        variant=variant,
        reference_cache_max_bytes=1024,
        max_reference_audio_seconds=30.0,
    )
    builder.tokenizer = tokenizer
    builder.vae = vae
    builder.runner = SimpleNamespace(reset_request=reset, flush_audio_queue=Mock())
    build, finish = builder.make_adapters(model)
    history = torch.tensor([[0.1], [0.2]])
    request = build(
        StagePayload(
            request_id="offline",
            request=OmniRequest(inputs={}, params={"stream": streaming}),
            data={
                "target_text": "test",
                "variant": variant,
                "generation_kwargs": {"streaming_prefix_len": 3, "max_new_tokens": 4},
            },
        )
    )
    request.initial_decode_context = history
    request.generated_latents = [
        torch.tensor([[1.0], [2.0]]),
        torch.tensor([[3.0], [4.0]]),
    ][:patches]
    request.generated_audio = [torch.zeros(8)]
    result = finish(request)
    audio = np.frombuffer(result.data["audio_waveform_bytes"], dtype=np.float32)
    if streaming or low_memory:
        vae.decode.assert_not_called()
        np.testing.assert_array_equal(audio, np.zeros(8))
    else:
        expected = torch.tensor([0.1, 0.2, 1, 2, 3, 4]).bfloat16().float()
        assert torch.equal(
            vae.decode.call_args.args[0], expected[: 2 * (patches + 1)].view(1, 1, -1)
        )
        np.testing.assert_array_equal(audio, np.arange(prefix_samples, decoded_samples))
    reset.assert_called_once_with("offline")


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("xpu", marks=pytest.mark.accelerator)]
)
@pytest.mark.parametrize(
    ("variant", "patch_size"), [("voxcpm", 2), ("voxcpm", 4), ("voxcpm2", 4)]
)
def test_one_patch_window_excludes_reference_from_offline_audio(
    tokenizer: MagicMock,
    variant: str,
    patch_size: int,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A zero-length history must not select the entire reference with a negative-zero slice."""
    if device == "xpu" and not torch.xpu.is_available():
        pytest.skip("XPU is required")
    else:
        pass
    model = nn.Linear(1, 1)
    model.model = SimpleNamespace(patch_size=patch_size, feat_dim=1)
    reference = torch.full((3, patch_size, 1), -1.0)
    monkeypatch.setattr(
        engine_io,
        "encode_reference",
        Mock(return_value=(reference, reference.flatten(0, 1))),
    )
    vae = nn.Linear(1, 1, device=device)
    vae.out_sample_rate = 48000
    vae.decoder_chunk_size = 2
    vae.decode = Mock(side_effect=lambda x: x.repeat_interleave(2, dim=-1))
    build, finish = engine_io.make_voxcpm_scheduler_adapters(
        model=model,
        tokenizer=tokenizer,
        vae=vae,
        variant=variant,
        reset_request=Mock(),
        reference_cache_max_bytes=1024,
        max_reference_audio_seconds=30.0,
        decode_whole_utterance=True,
    )
    request = build(
        StagePayload(
            request_id="no-history",
            request=OmniRequest(inputs={}, params={"stream": False}),
            data={
                "target_text": "test",
                "variant": variant,
                "reference_audio": "reference.wav",
                "reference_text": "prompt ",
                "reference_mode": "continuation",
                "generation_kwargs": {"streaming_prefix_len": 1, "max_new_tokens": 4},
            },
        )
    )
    generated = torch.arange(patch_size, dtype=torch.float32)
    request.generated_latents = [generated[:, None]]
    result = finish(request)
    audio = np.frombuffer(result.data["audio_waveform_bytes"], dtype=np.float32)
    np.testing.assert_array_equal(audio, generated.repeat_interleave(2).numpy())


def test_request_admission_honors_checkpoint_context() -> None:
    """Reject prompts that exceed the checkpoint context before scheduling."""
    model = nn.Linear(1, 1)
    model.model = SimpleNamespace(patch_size=2, feat_dim=2)
    model.config = SimpleNamespace(max_position_embeddings=3)
    tokenizer = SimpleNamespace(encode=lambda text: [7, 8], eos_token_id=2)
    request_builder, result_adapter = engine_io.make_voxcpm_scheduler_adapters(
        model=model,
        tokenizer=tokenizer,
        vae=None,
        variant="voxcpm",
        reset_request=lambda request_id: None,
        reference_cache_max_bytes=1024,
        max_reference_audio_seconds=30.0,
    )
    payload = StagePayload(
        request_id="short-context",
        request=OmniRequest(inputs={}),
        data={
            "target_text": "test",
            "generation_kwargs": {"streaming_prefix_len": 3, "max_new_tokens": 4},
        },
    )
    with pytest.raises(ValueError, match="exceeds model context"):
        request_builder(payload)


class StubTokenizer:
    eos_token_id = 2

    def get_vocab(self):
        return {"你好": 7, "你": 8, "好": 9, "x": 10}

    def tokenize(self, text):
        return ["你好"] if text == "你好" else list(text)

    def convert_tokens_to_ids(self, tokens):
        vocab = self.get_vocab()
        return [vocab[token] for token in tokens]

    def __len__(self):
        return 16


@pytest.mark.parametrize(
    ("padding_mode", "expected"),
    [("left", [0.0, 1.0, 2.0, 3.0]), ("right", [1.0, 2.0, 3.0, 0.0])],
)
def test_reference_padding_preserves_mode_boundary(padding_mode, expected, monkeypatch):
    """Reference-only audio must pad on the right, unlike continuation history."""
    observed = []

    def encode(waveform, sample_rate):
        observed.append(waveform.clone())
        return waveform.unsqueeze(1)

    monkeypatch.setattr(
        engine_io,
        "load_with_torchaudio",
        lambda *args, **kwargs: (torch.tensor([[1.0, 2.0, 3.0]]), 16000),
    )
    vae = SimpleNamespace(sample_rate=16000, encoder_chunk_size=2, encode=encode)
    engine_io.encode_reference(
        "reference.wav",
        vae=vae,
        max_reference_audio_seconds=30.0,
        device=torch.device("cpu"),
        patch_size=2,
        feat_dim=1,
        padding_mode=padding_mode,
        variant="voxcpm",
    )
    assert observed[0].tolist() == [expected]


@pytest.mark.parametrize(
    "reference", [{"data": "!!!"}, {"data": "é"}, "data:audio/wav;base64,!!!"]
)
def test_invalid_reference_base64_is_client_error(
    reference: str | dict[str, str],
) -> None:
    """Malformed reference descriptors and data URIs were classified as server errors."""
    vae = Mock()
    with pytest.raises(AudioDecodeError) as failure:
        engine_io.encode_reference(
            reference,
            vae=vae,
            max_reference_audio_seconds=30.0,
            device=torch.device("cpu"),
            patch_size=4,
            feat_dim=64,
        )
    assert generation_error_status_code(failure.value) == 400
    vae.encode.assert_not_called()


@pytest.mark.parametrize("variant", ["voxcpm", "voxcpm2"])
@pytest.mark.parametrize(
    ("samples", "sample_rate"),
    [
        ([], 16000),
        ([0.0, float("nan")], 16000),
        ([float(np.finfo(np.float32).max)] * 1024, 48000),
    ],
    ids=["empty", "nan", "resampling-overflow"],
)
def test_invalid_waveform_rejected_before_encoding(
    tmp_path: Path, variant: str, samples: list[float], sample_rate: int
) -> None:
    """Empty audio or nonfinite samples from decoding or resampling reached the VAE."""
    path = tmp_path / "invalid.wav"
    soundfile.write(
        path, np.asarray(samples, dtype=np.float32), sample_rate, subtype="FLOAT"
    )
    vae = SimpleNamespace(sample_rate=16000, encoder_chunk_size=1, encode=Mock())
    with pytest.raises(
        ValueError, match="Could not decode VoxCPM reference audio input"
    ):
        engine_io.encode_reference(
            path.read_bytes(),
            vae=vae,
            max_reference_audio_seconds=30.0,
            device=torch.device("cpu"),
            patch_size=1,
            feat_dim=1,
            variant=variant,
        )
    vae.encode.assert_not_called()


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize(
    ("codec", "sample_rate", "channels"),
    [("OGG", 44100, 2), ("MP3", 44100, 2), ("MP3", 24000, 1)],
)
def test_v2_compressed_reference_matches_librosa(
    tmp_path: Path, binary: bool, codec: str, sample_rate: int, channels: int
) -> None:
    """Vorbis and MP3 references differed from the expected waveform before VAE encoding."""
    if codec not in soundfile.available_formats():
        pytest.skip(f"libsndfile lacks {codec} support")
    else:
        pass
    path = tmp_path / f"reference.{codec.lower()}"
    frames = 24001 if channels == 1 else 45121
    audio = (
        np.random.default_rng(7).normal(0, 0.12, (frames, channels)).astype(np.float32)
    )
    soundfile.write(
        path, audio, sample_rate, subtype="VORBIS" if codec == "OGG" else None
    )
    expected, _ = librosa.load(path, sr=16000, mono=True)
    vae = SimpleNamespace(
        sample_rate=16000,
        encoder_chunk_size=1,
        encode=lambda samples, sample_rate: samples.unsqueeze(1),
    )
    _, flat = engine_io.encode_reference(
        path.read_bytes() if binary else str(path),
        vae=vae,
        max_reference_audio_seconds=30.0,
        device=torch.device("cpu"),
        patch_size=1,
        feat_dim=1,
        variant="voxcpm2",
    )
    torch.testing.assert_close(
        flat.flatten(), torch.from_numpy(expected), rtol=0, atol=0
    )


@pytest.mark.parametrize("variant", ["voxcpm", "voxcpm2"])
def test_reference_resampling_matches_official_waveform(variant, monkeypatch):
    """Reference resampling must use the same kernel before VAE encoding."""
    waveform = np.sin(np.arange(97, dtype=np.float32) * 0.17)
    monkeypatch.setattr(
        soundfile, "SoundFile", Mock(side_effect=soundfile.LibsndfileError(1))
    )
    monkeypatch.setattr(
        engine_io,
        "load_with_torchaudio",
        lambda *args, **kwargs: (torch.from_numpy(waveform).unsqueeze(0), 24000),
    )
    observed = []

    def encode(samples, sample_rate):
        observed.append(samples)
        return samples.unsqueeze(1)

    vae = SimpleNamespace(sample_rate=16000, encoder_chunk_size=1, encode=encode)
    engine_io.encode_reference(
        "reference.wav",
        vae=vae,
        max_reference_audio_seconds=30.0,
        device=torch.device("cpu"),
        patch_size=1,
        feat_dim=1,
        variant=variant,
    )
    expected = (
        torchaudio.functional.resample(torch.from_numpy(waveform), 24000, 16000).numpy()
        if variant == "voxcpm"
        else librosa.resample(waveform, orig_sr=24000, target_sr=16000)
    )
    torch.testing.assert_close(
        observed[0].flatten(), torch.from_numpy(expected), rtol=0, atol=0
    )


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> VoxCPMModelRunner:
    monkeypatch.delenv("SGLANG_VOXCPM_VAE_DECODE_EVERY", raising=False)
    monkeypatch.setattr(
        platforms.current_platform, "get_device", lambda index: "cpu", raising=False
    )
    worker = MagicMock(gpu_id=0)
    model = worker.model_runner.model.model
    model.vae.decoder_chunk_size = 1
    model.vae.out_sample_rate = 16000
    model.patch_size = 1
    model.state_pool = VoxCPMRequestStatePool(
        4, 4, 1, 1, device=torch.device("cpu"), dtype=torch.float32
    )
    return VoxCPMModelRunner(worker, SGLangOutputProcessor())


def test_custom_prefill_publishes_attention_forward_context(
    runner: VoxCPMModelRunner,
) -> None:
    """Direct prefill must publish the backend consumed by RadixAttention."""
    backend = SimpleNamespace(init_forward_metadata=lambda batch: None)
    runner.tp_worker.model_runner.attn_backend = backend
    expected = torch.ones(1, 4)

    def model_forward(**parameters):
        assert get_attn_backend() is backend
        return parameters["input_embeds"]

    runner.model.side_effect = model_forward
    result = runner.forward_generation(
        SimpleNamespace(
            mrope_positions=None,
            positions=torch.tensor([0]),
            input_ids=torch.tensor([1]),
            moe_num_token_non_padded=None,
            moe_dp_real_rows=None,
        ),
        input_embeds=expected,
        feat=torch.zeros(1, 2, 2),
        feat_mask=torch.tensor([False]),
        row_ids=torch.tensor([0]),
    )
    torch.testing.assert_close(result.logits_output, expected)


def test_prefill_slices_current_request_prefix_and_extend_fields(
    runner: VoxCPMModelRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prompt-only replay must not stack generated latents outside the requested range."""
    embedding = nn.Embedding(8, 4)
    runner.model.get_input_embeddings.return_value = embedding
    runner.request_states = {"request": RequestRuntime(row=0)}
    observed = {}

    def forward(batch, **parameters):
        observed.update(parameters)
        return parameters["input_embeds"]

    runner.forward_generation = forward
    request = SimpleNamespace(
        request_id="request",
        data=SimpleNamespace(
            generated_latents=[torch.ones(2, 2)],
            req=SimpleNamespace(prefix_len=1, extend_len=2),
            input_ids=torch.tensor([1, 2, 3]),
            continue_token_id=0,
            feat=torch.zeros(3, 2, 2),
            feat_mask=torch.zeros(3, dtype=torch.bool),
        ),
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            torch, "stack", Mock(side_effect=AssertionError("stacked unused history"))
        )
        result = runner.custom_prefill_forward(
            SimpleNamespace(input_ids=torch.tensor([2, 3])), None, [request]
        )
    torch.testing.assert_close(result, embedding(torch.tensor([2, 3])))
    assert observed["feat"].shape == (2, 2, 2)
    assert observed["row_ids"].tolist() == [0]


def test_reprefill_replays_generated_latents_with_audio_mask(runner: VoxCPMModelRunner):
    """Retraction must replay generated patches as audio, not placeholder text tokens."""
    embedding = nn.Embedding(8, 4)
    runner.model.get_input_embeddings.return_value = embedding
    generated = [torch.full((2, 2), 3.0), torch.full((2, 2), 7.0)]
    runner.request_states = {"request": RequestRuntime(row=0)}
    captured = {}

    def forward(batch, **parameters):
        captured.update(parameters)
        return parameters["input_embeds"]

    runner.forward_generation = forward
    request = SimpleNamespace(
        request_id="request",
        data=SimpleNamespace(
            generated_latents=generated,
            req=SimpleNamespace(prefix_len=2, extend_len=3),
            input_ids=torch.tensor([1, 2, 3]),
            continue_token_id=0,
            feat=torch.zeros(3, 2, 2),
            feat_mask=torch.zeros(3, dtype=torch.bool),
        ),
    )
    runner.custom_prefill_forward(
        SimpleNamespace(input_ids=torch.tensor([3, 0, 0])), None, [request]
    )
    torch.testing.assert_close(
        captured["feat"], torch.stack([torch.zeros(2, 2), *generated])
    )
    assert captured["feat_mask"].tolist() == [False, True, True]
    torch.testing.assert_close(
        captured["input_embeds"], embedding(torch.tensor([3, 0, 0]))
    )
    request.data.req.prefix_len = 4
    request.data.req.extend_len = 1
    runner.custom_prefill_forward(
        SimpleNamespace(input_ids=torch.tensor([0])), None, [request]
    )
    torch.testing.assert_close(captured["feat"], generated[1].unsqueeze(0))
    assert captured["feat_mask"].tolist() == [True]
    request.data.req.extend_len = 2
    with pytest.raises(RuntimeError, match="exceeds request history"):
        runner.custom_prefill_forward(
            SimpleNamespace(input_ids=torch.tensor([0, 0])), None, [request]
        )


def test_voxcpm2_tokenizer_loads_without_checkpoint_code(tmp_path: Path) -> None:
    """VoxCPM2 failed to start when its custom tokenizer module was unavailable."""
    vocabulary = {"<unk>": 0, "你": 1, "好": 2, "你好": 3}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    backend.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "VoxCPM2Tokenizer",
                "auto_map": {
                    "AutoTokenizer": ["tokenization_voxcpm2.VoxCPM2Tokenizer", None]
                },
            }
        )
    )
    tokenizer = engine_io.load_voxcpm_tokenizer(str(tmp_path))
    assert tokenizer.encode("你好") == [1, 2]


def test_cjk_multichar_tokens_are_split():
    assert CJKSplitTokenizer(StubTokenizer()).encode("你好") == [8, 9]


def test_tokenizer_preserves_tokens_outside_official_chinese_split_set():
    class Tokenizer(StubTokenizer):
        def get_vocab(self):
            return {"▁北京": 1, "かな": 2, "한글": 3, "你好": 4, "你": 5, "好": 6}

        def tokenize(self, text):
            return ["▁北京", "かな", "한글", "▁你好"]

    assert CJKSplitTokenizer(Tokenizer()).encode(" 北京かな한글 你好") == [
        1,
        2,
        3,
        5,
        6,
    ]


@pytest.mark.parametrize("mode", ["isolated", "continuation"])
def test_v2_reference_alignment_uses_encoder_stride(mode: str, tmp_path: Path) -> None:
    """Reference alignment and playback use different sample counts per latent frame."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        vae = AudioVAEV2(
            encoder_dim=32,
            encoder_rates=[2],
            latent_dim=4,
            decoder_dim=32,
            decoder_rates=[2, 2],
        ).eval()
    reference_path = tmp_path / "reference.wav"
    samples = torch.linspace(-0.5, 0.5, 19)
    soundfile.write(reference_path, samples.numpy(), 16000, subtype="FLOAT")
    padding = (0, 5) if mode == "isolated" else (5, 0)
    padded = torch.nn.functional.pad(samples, padding)
    expected = vae.encode(padded.unsqueeze(0), 16000).view(4, 3, 4).permute(1, 2, 0)
    patches, _ = engine_io.encode_reference(
        reference_path.read_bytes(),
        vae=vae,
        max_reference_audio_seconds=30.0,
        device=torch.device("cpu"),
        patch_size=4,
        feat_dim=4,
        padding_mode="right" if mode == "isolated" else "left",
        variant="voxcpm2",
    )
    torch.testing.assert_close(patches, expected, rtol=0, atol=0)


def test_voxcpm2_dual_reference_preserves_both_encodings() -> None:
    """The isolated prefix must not replace continuation history or its transcript."""
    isolated = torch.ones(2, 4, 3)
    continuation = torch.full((3, 4, 3), 2.0)
    ids, features, mask, context = build_prompt_tensors(
        variant="voxcpm2",
        tokenizer=CJKSplitTokenizer(StubTokenizer()),
        target_text="x",
        reference_text="你",
        reference_mode="ref_continuation",
        isolated_latents=isolated,
        reference_latents=continuation,
        patch_size=4,
        feat_dim=3,
    )
    assert ids.tolist() == [103, 0, 0, 104, 8, 10, 101, 0, 0, 0]
    assert mask.nonzero().flatten().tolist() == [1, 2, 7, 8, 9]
    assert torch.equal(features[mask], torch.cat((isolated, continuation)))
    assert torch.equal(context, continuation.flatten(0, 1))


def test_voxcpm2_isolated_reference_prompt_layout():
    ids, features, mask, context = build_prompt_tensors(
        variant="voxcpm2",
        tokenizer=CJKSplitTokenizer(StubTokenizer()),
        target_text="x",
        reference_text=None,
        reference_mode="isolated",
        reference_latents=torch.ones(2, 4, 3),
        patch_size=4,
        feat_dim=3,
    )
    assert ids.tolist() == [103, 0, 0, 104, 10, 101]
    assert mask.tolist() == [False, True, True, False, False, False]
    assert features.shape == (6, 4, 3)
    assert context is None


@pytest.mark.parametrize(
    ("variant", "patch_size", "prefix_patches"),
    [
        ("voxcpm", 2, 3),
        ("voxcpm", 4, 3),
        ("voxcpm2", 4, 4),
        ("voxcpm2", 4, 1),
        ("voxcpm2", 4, None),
    ],
)
def test_continuation_context_counts_patches_not_fixed_frames(
    variant, patch_size, prefix_patches
):
    """V1.5 context must retain two full patches rather than the V1.0 frame count."""
    latents = torch.arange(4 * patch_size * 3, dtype=torch.float32).reshape(
        4, patch_size, 3
    )
    ids, _, mask, context = build_prompt_tensors(
        variant=variant,
        tokenizer=CJKSplitTokenizer(StubTokenizer()),
        target_text="x",
        reference_text="x",
        reference_mode="continuation",
        reference_latents=latents,
        patch_size=patch_size,
        feat_dim=3,
        streaming_prefix_len=prefix_patches,
    )
    assert len(ids) == len(mask) == 7
    if prefix_patches is None:
        assert context.shape == (12, 3)
        torch.testing.assert_close(context, latents.reshape(-1, 3)[-12:])
    elif prefix_patches == 1:
        assert context is None
    else:
        torch.testing.assert_close(
            context, latents[-(prefix_patches - 1) :].reshape(-1, 3)
        )


def test_prompt_length_checks_prompt_and_generation_budget():
    validate_prompt_length(8, 4, 12)
    with pytest.raises(ValueError, match="prompt is too long"):
        validate_prompt_length(13, 1, 12)
    with pytest.raises(ValueError, match="max_new_tokens"):
        validate_prompt_length(9, 4, 12)


def test_generation_length_uses_official_text_relative_bound():
    assert cap_generation_length(20, 2048) == 130
    assert cap_generation_length(20, 64) == 64
    with pytest.raises(ValueError, match="target_token_count"):
        cap_generation_length(0, 64)


@pytest.mark.parametrize(
    ("seed", "peer_seed"),
    [
        (7, 7),
        (7, 23),
        (2**64 - 1, 2**64 - 1),
        (-1, -1),
        (-(2**63), -(2**63)),
        (None, None),
    ],
)
def test_request_noise_matches_continuous_seed_stream_across_batch_changes(
    runner: VoxCPMModelRunner,
    seed: int | None,
    peer_seed: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsigned seeds overflowed and omitted seeds shared a batch-dependent noise stream."""
    draw_seed = Mock(side_effect=[17, 23])
    monkeypatch.setattr("secrets.randbits", draw_seed)
    runner.request_states = {
        "first": RequestRuntime(row=0),
        "second": RequestRuntime(row=1),
    }
    pool = VoxCPMRequestStatePool(
        2, 4, 2, 2, device=torch.device("cpu"), dtype=torch.float32
    )
    runner.model = SimpleNamespace(
        model=SimpleNamespace(
            state_pool=pool,
            feat_dim=2,
            patch_size=2,
        )
    )
    captured = []

    def generate(**parameters):
        captured.append(parameters["noise"].clone())
        return {"stop_flag": torch.zeros(len(parameters["requests"]), dtype=torch.long)}

    runner.generate_grouped = generate
    requests = [
        SimpleNamespace(
            request_id=name,
            data=SimpleNamespace(
                noise_generator=None,
                generation_steps=0,
                state=SimpleNamespace(
                    generation_kwargs={
                        "seed": seed,
                        "temperature": 1.0,
                        "cfg_value": 2.0,
                        "min_len": 2,
                        "max_new_tokens": 10,
                    }
                ),
                stop_token_id=2,
                continue_token_id=101,
            ),
        )
        for name in ["first", "second"]
    ]
    result = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=torch.ones(2, 4))
    )
    requests[1].data.state.generation_kwargs["seed"] = peer_seed
    runner.before_prefill(Mock(), Mock(), requests)
    runner.generate_step(result, requests)
    runner.generate_step(result, requests[:1])
    generator = torch.Generator().manual_seed(17 if seed is None else seed)
    expected_first = torch.randn(2, 2, generator=generator)
    expected_second = torch.randn(2, 2, generator=generator)
    peer_generator = torch.Generator().manual_seed(
        23 if peer_seed is None else peer_seed
    )
    expected_peer = torch.randn(2, 2, generator=peer_generator)
    assert [request.data.state.generation_kwargs["seed"] for request in requests] == [
        17 if seed is None else seed,
        23 if peer_seed is None else peer_seed,
    ]
    if seed is None:
        assert draw_seed.call_count == 2
    else:
        draw_seed.assert_not_called()
    torch.testing.assert_close(captured[0][0], expected_first, rtol=0, atol=0)
    torch.testing.assert_close(captured[0][1], expected_peer, rtol=0, atol=0)
    torch.testing.assert_close(captured[1][0], expected_second, rtol=0, atol=0)
    runner.generate_step(result, requests[::-1])
    expected_reordered = torch.stack(
        [
            torch.randn(2, 2, generator=peer_generator),
            torch.randn(2, 2, generator=generator),
        ]
    )
    torch.testing.assert_close(captured[2], expected_reordered, rtol=0, atol=0)


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        conv = CausalConv1d(1, 1, 3, padding=1, bias=False)
        nn.init.constant_(conv.weight, 1.0)
        self.decoder = nn.Sequential(conv)

    def decode(self, latents):
        return self.decoder(latents)


@pytest.mark.parametrize("policy", ["window", "zero_context"])
def test_direct_decoder_releases_recycled_rows(policy: str) -> None:
    """Direct decoding lacked window metadata and retained audio from recycled rows."""
    model = VoxCPMCore.__new__(VoxCPMCore)
    nn.Module.__init__(model)
    model.patch_size = 2
    model.state_pool = VoxCPMRequestStatePool(
        1, 1, 2, 1, device=torch.device("cpu"), dtype=torch.float32
    )
    vae = TinyDecoder()
    vae.decoder_chunk_size = 1
    model.vae = vae
    decoder = BatchedStreamingVAEDecoder(vae, CausalConv1d, CausalTransposeConv1d)
    decoder.decode_policy = policy
    model.vae_streaming_decoder = decoder
    rows = torch.tensor([model.acquire("first")])
    latents = torch.ones(1, 2, 1)
    first = model.decode_vae_chunks(latents, rows)
    second = model.decode_vae_chunks(latents, rows)
    assert torch.equal(second.flatten(), torch.tensor([3.0, 3.0]))
    model.reset("first")
    recycled = torch.tensor([model.acquire("second")])
    assert torch.equal(model.decode_vae_chunks(latents, recycled), first)


@pytest.mark.parametrize(
    ("variant", "patch_size"), [("voxcpm", 2), ("voxcpm", 4), ("voxcpm2", 4)]
)
def test_streaming_decoder_respects_prompt_history(
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
    patch_size: int,
) -> None:
    """Streaming leaked prompt audio outside the V1 window and into V2 decoder state."""
    builder = engine_builder.VoxCPMEngineBuilder(
        variant=variant,
        reference_cache_max_bytes=1024,
        max_reference_audio_seconds=30.0,
    )
    vae = TinyDecoder()
    vae.out_sample_rate = 48000 if variant == "voxcpm2" else 44100
    decoder = BatchedStreamingVAEDecoder(vae, CausalConv1d, CausalTransposeConv1d)
    monkeypatch.setattr(engine_builder, "load_voxcpm_tokenizer", Mock())
    vae_class = "AudioVAEV2" if variant == "voxcpm2" else "AudioVAE"
    monkeypatch.setattr(engine_builder, vae_class, Mock(return_value=vae))
    worker = Mock()
    model = worker.model_runner.model.model
    model.modules.return_value = []
    model.patch_size = patch_size
    if patch_size == 2:
        vae.out_sample_rate = 16000
    else:
        pass
    model.vae_streaming_decoder = decoder
    builder.setup_model(
        model_worker=worker,
        checkpoint_dir="unused",
        device="cpu",
        gpu_id=0,
        server_args=Mock(),
    )
    waveform = decoder.decode_chunks(
        torch.ones(1, 1, 4),
        ["continuation"],
        [torch.full((1, 1, 4), 2.0)],
        patch_size=patch_size,
        prefix_lengths=[4 if variant == "voxcpm2" else 1],
        audio_samples_per_latent=1,
    )
    if patch_size == 2:
        expected = [1.0, 2.0, 1.0, 2.0]
    else:
        expected = [1.0, 2.0, 3.0, 3.0]
    assert torch.equal(waveform.flatten(), torch.tensor(expected))


@pytest.mark.parametrize("prefix_length", [1, 2, 4])
def test_window_decoder_matches_patchwise_requests_and_release(
    prefix_length: int,
) -> None:
    """Chunk regrouping must preserve finite-window audio and reused stream initialization."""
    vae = TinyDecoder()
    decoder = BatchedStreamingVAEDecoder(vae, CausalConv1d, CausalTransposeConv1d)
    decoder.decode_policy = "window"
    patches = torch.tensor([[[1.0, 2.0, 3.0]]])
    context = torch.tensor([[[4.0, 5.0]]])
    expected = []
    history = context
    for patch in patches.split(1, dim=-1):
        retained = prefix_length - 1
        history = history[..., -retained:] if retained else history[..., :0]
        window = torch.cat((history, patch), dim=-1)
        expected.append(vae.decode(window)[..., -1:])
        history = window
    actual = decoder.decode_chunks(
        patches,
        ["request"],
        [context],
        patch_size=1,
        prefix_lengths=[prefix_length],
        audio_samples_per_latent=1,
    )
    assert torch.equal(actual, torch.cat(expected, dim=-1))
    assert decoder.window_history["request"].shape[-1] <= prefix_length - 1
    decoder.release("request")
    assert "request" not in decoder.window_history
    restarted = decoder.decode_chunks(
        patches[..., :1],
        ["request"],
        patch_size=1,
        prefix_lengths=[prefix_length],
        audio_samples_per_latent=1,
    )
    assert torch.equal(restarted, vae.decode(patches[..., :1]))
    decoder.clear()
    assert not decoder.window_history


def test_missing_context_row_does_not_initialize_stream() -> None:
    """An empty context list silently initialized the stream without reference history."""
    decoder = BatchedStreamingVAEDecoder(
        TinyDecoder(), CausalConv1d, CausalTransposeConv1d
    )
    patch = torch.ones(1, 1, 1)
    with pytest.raises(ValueError, match="initial_contexts must match"):
        decoder.decode_chunks(patch, ["speech"], [])
    context = torch.full((1, 1, 2), 3.0)
    assert decoder.decode_chunks(patch, ["speech"], [context]).item() == 7.0


def test_zero_context_decoder_ignores_vae_warmup_only() -> None:
    """Zero-context decoding must start from silence even when reference context is supplied."""
    decoder = BatchedStreamingVAEDecoder(
        TinyDecoder(), CausalConv1d, CausalTransposeConv1d
    )
    decoder.decode_policy = "zero_context"
    actual = decoder.decode_chunks(
        torch.ones(1, 1, 1), ["request"], [torch.full((1, 1, 3), 9.0)]
    )
    assert actual.item() == 1.0
    decoder.release("request")
    assert not decoder.initialized_stream_ids


@pytest.mark.parametrize("frames", [0, 3, 5])
def test_zero_context_rejects_incomplete_patches_before_decode(frames: int) -> None:
    """A partial first patch could advance the stream before valid audio arrived."""
    decoder = BatchedStreamingVAEDecoder(
        TinyDecoder(), CausalConv1d, CausalTransposeConv1d
    )
    decoder.decode_policy = "zero_context"
    with pytest.raises(ValueError, match="whole patches"):
        decoder.decode_chunks(torch.ones(1, 1, frames), ["speech"], patch_size=4)
    assert not decoder.initialized_stream_ids
    actual = decoder.decode_chunks(torch.ones(1, 1, 4), ["speech"], patch_size=4)
    assert actual.flatten().tolist() == [1.0, 2.0, 3.0, 3.0]


def test_window_decoder_rolls_back_prior_rows_after_failure(monkeypatch) -> None:
    """A later window decode failure must restore all earlier bounded histories."""
    vae = TinyDecoder()
    decoder = BatchedStreamingVAEDecoder(vae, CausalConv1d, CausalTransposeConv1d)
    decoder.decode_policy = "window"
    metadata = {"patch_size": 1, "prefix_lengths": [2], "audio_samples_per_latent": 1}
    decoder.decode_chunks(torch.ones(1, 1, 1), ["old"], **metadata)
    before = decoder.window_history["old"].clone()
    original = vae.decode

    def fail_late(latents):
        if bool((latents == 9).any()):
            raise RuntimeError("later window failed")
        else:
            return original(latents)

    monkeypatch.setattr(vae, "decode", fail_late)
    with pytest.raises(RuntimeError, match="later window"):
        decoder.decode_chunks(
            torch.tensor([[[2.0]], [[9.0]]]),
            ["old", "new"],
            patch_size=1,
            prefix_lengths=[2, 2],
            audio_samples_per_latent=1,
        )
    assert torch.equal(decoder.window_history["old"], before)
    assert "new" not in decoder.window_history
    assert decoder.initialized_stream_ids == {"old"}
    assert decoder.active_stream_ids is None


@pytest.mark.parametrize(("kernel_size", "dilation"), [(5, 1), (3, 2)])
def test_streaming_transpose_preserves_overlap(kernel_size: int, dilation: int) -> None:
    """Short chunks must retain every earlier input that overlaps the next output."""
    vae = TinyDecoder()
    transpose = CausalTransposeConv1d(
        1,
        1,
        kernel_size,
        stride=2,
        padding=2,
        output_padding=1,
        dilation=dilation,
        bias=False,
    )
    nn.init.ones_(transpose.weight)
    vae.decoder = nn.Sequential(transpose)
    signal = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
    expected = vae.decode(signal)
    decoder = BatchedStreamingVAEDecoder(vae, CausalConv1d, CausalTransposeConv1d)
    actual = torch.cat(
        [decoder.decode_chunks(chunk, ["a"]) for chunk in signal.split(1, -1)], -1
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_streaming_history_releases_batch_storage() -> None:
    """A surviving stream must not pin the entire batch through its history views."""
    vae = TinyDecoder()
    vae.decoder.append(CausalTransposeConv1d(1, 1, 4, stride=2, padding=1))
    decoder = BatchedStreamingVAEDecoder(vae, CausalConv1d, CausalTransposeConv1d)
    decoder.decode_chunks(torch.ones(2, 1, 4096), ["finished", "active"])
    decoder.release("finished")
    for states in decoder.layer_states.values():
        history = states["active"]
        assert history.untyped_storage().nbytes() == history.nbytes


def test_streaming_vae_keeps_request_state_isolated():
    vae = TinyDecoder()
    decoder = BatchedStreamingVAEDecoder(vae, CausalConv1d, CausalTransposeConv1d)
    first = decoder.decode_chunks(torch.ones(2, 1, 2), ["a", "b"])
    second = decoder.decode_chunks(torch.tensor([[[2.0]], [[3.0]]]), ["a", "b"])
    assert first.shape == (2, 1, 2)
    assert second.shape == (2, 1, 1)
    assert second[0].item() != second[1].item()
    decoder.release("a")
    restarted = decoder.decode_chunks(torch.ones(1, 1, 1), ["a"])
    assert restarted.shape == (1, 1, 1)


@pytest.mark.parametrize("decode_policy", ["stateful", "window"])
def test_streaming_vae_history_survives_reused_input_and_batch_reordering(
    decode_policy: str,
) -> None:
    """Overwriting caller buffers must not alter either stream's causal history."""
    vae = TinyDecoder()
    transpose = CausalTransposeConv1d(1, 1, 4, stride=2, padding=1, bias=False)
    nn.init.constant_(transpose.weight, 1.0)
    vae.decoder.append(transpose)
    decoder = BatchedStreamingVAEDecoder(vae, CausalConv1d, CausalTransposeConv1d)
    decoder.decode_policy = decode_policy
    control_vae = TinyDecoder()
    control_transpose = CausalTransposeConv1d(1, 1, 4, stride=2, padding=1, bias=False)
    nn.init.constant_(control_transpose.weight, 1.0)
    control_vae.decoder.append(control_transpose)
    control = BatchedStreamingVAEDecoder(
        control_vae, CausalConv1d, CausalTransposeConv1d
    )
    control.decode_policy = decode_policy
    metadata = {
        "patch_size": 1,
        "prefix_lengths": [4, 4],
        "audio_samples_per_latent": 2,
    }
    reusable = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
    first = decoder.decode_chunks(reusable, ["a", "b"], **metadata)
    expected_first = control.decode_chunks(reusable.clone(), ["a", "b"], **metadata)
    assert torch.equal(first, expected_first)
    reusable.fill_(-100)
    with torch.inference_mode():
        first.fill_(-200)
    continuation = torch.tensor([[[5.0]], [[6.0]]])
    actual = decoder.decode_chunks(continuation, ["b", "a"], **metadata)
    expected = control.decode_chunks(continuation.clone(), ["b", "a"], **metadata)
    assert torch.equal(actual, expected)
    assert torch.isfinite(expected_first).all()
    decoder.release("a")
    control.release("a")
    restarted = torch.tensor([[[7.0]]])
    single_metadata = {**metadata, "prefix_lengths": [4]}
    assert torch.equal(
        decoder.decode_chunks(restarted, ["a"], **single_metadata),
        control.decode_chunks(restarted.clone(), ["a"], **single_metadata),
    )


def test_v2_stream_history_survives_reordering_and_offline_decode() -> None:
    """Causal history must follow each request across reordered batches and offline decoding."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        vae = AudioVAEV2(
            encoder_dim=32,
            encoder_rates=[2],
            latent_dim=4,
            decoder_dim=32,
            decoder_rates=[2, 2],
            cond_type="scale_bias_init",
        ).eval()
        latents = torch.randn(2, 4, 12)
    expected = vae.decode(latents)
    decoder = vae.streaming_decoder()
    decoder.decode_policy = "zero_context"
    first = decoder.decode_chunks(latents[..., :4], ["a", "b"], patch_size=4)
    torch.testing.assert_close(vae.decode(latents), expected)
    remaining = decoder.decode_chunks(
        latents.flip(0)[..., 4:], ["b", "a"], patch_size=4
    )
    actual = torch.cat((first, remaining.flip(0)), dim=-1)
    torch.testing.assert_close(actual, expected)


def test_streaming_vae_chunks_match_full_causal_decode():
    vae = TinyDecoder()
    decoder = BatchedStreamingVAEDecoder(vae, CausalConv1d, CausalTransposeConv1d)
    latents = torch.arange(1, 6, dtype=torch.float32).reshape(1, 1, 5)
    expected = vae.decode(latents)
    actual = torch.cat(
        (
            decoder.decode_chunks(latents[..., :2], ["request"]),
            decoder.decode_chunks(latents[..., 2:], ["request"]),
        ),
        -1,
    )
    torch.testing.assert_close(actual, expected)


def test_streaming_vae_failed_batch_preserves_existing_request_history():
    """Invalid initial context must not commit another request's warmup state."""
    vae = TinyDecoder()
    decoder = BatchedStreamingVAEDecoder(vae, CausalConv1d, CausalTransposeConv1d)
    control_vae = TinyDecoder()
    control = BatchedStreamingVAEDecoder(
        control_vae, CausalConv1d, CausalTransposeConv1d
    )
    prefix = torch.tensor([[[1.0, 2.0]]])
    decoder.decode_chunks(prefix, ["existing"])
    control.decode_chunks(prefix, ["existing"])

    with pytest.raises(ValueError, match="initial VAE context"):
        decoder.decode_chunks(
            torch.ones(3, 1, 1),
            ["existing", "new", "invalid"],
            [None, torch.ones(1, 1, 2), torch.ones(1, 2)],
        )

    continuation = torch.tensor([[[3.0]]])
    torch.testing.assert_close(
        decoder.decode_chunks(continuation, ["existing"]),
        control.decode_chunks(continuation, ["existing"]),
    )
    torch.testing.assert_close(
        decoder.decode_chunks(continuation, ["new"]),
        control.decode_chunks(continuation, ["new"]),
    )


def test_vae_rolls_back_all_rows_after_batch_failure(monkeypatch) -> None:
    """A later stream failure must undo earlier stream and reference-context progress."""
    vae = TinyDecoder()
    decoder = BatchedStreamingVAEDecoder(vae, CausalConv1d, CausalTransposeConv1d)
    control = BatchedStreamingVAEDecoder(
        TinyDecoder(), CausalConv1d, CausalTransposeConv1d
    )
    prefix = torch.tensor([[[1.0, 2.0]]])
    decoder.decode_chunks(prefix, ["existing"])
    control.decode_chunks(prefix, ["existing"])
    original_forward = vae.decoder.forward

    def fail_after_state_update(latents: torch.Tensor) -> torch.Tensor:
        output = original_forward(latents)
        if torch.all(latents[-1] == 9):
            raise RuntimeError("injected second-stream decode failure")
        else:
            return output

    monkeypatch.setattr(vae.decoder, "forward", fail_after_state_update)
    with pytest.raises(RuntimeError, match="second-stream"):
        decoder.decode_chunks(
            torch.tensor([[[3.0]], [[9.0]]]),
            ["existing", "new"],
            [None, torch.tensor([[[4.0, 5.0]]])],
        )
    assert decoder.active_stream_ids is None
    assert decoder.initialized_stream_ids == {"existing"}
    monkeypatch.setattr(vae.decoder, "forward", original_forward)
    chunks = torch.tensor([[[3.0]], [[6.0]]])
    contexts = [None, torch.tensor([[[4.0, 5.0]]])]
    assert torch.equal(
        decoder.decode_chunks(chunks, ["existing", "new"], contexts),
        control.decode_chunks(chunks, ["existing", "new"], contexts),
    )


def test_runner_reset_releases_request_and_decoder_state(runner: VoxCPMModelRunner):
    released = []
    model_resets = []
    runtime = RequestRuntime(row=0, pending_vae_latents=[torch.ones(4)])
    retained_latent = weakref.ref(runtime.pending_vae_latents[0])
    runner.request_states = {"request": runtime}
    del runtime
    runner.streaming_decoder.release.side_effect = released.append
    runner.model.reset_request.side_effect = model_resets.append

    runner.reset_request("request")
    runner.reset_request("request")

    assert runner.request_states == {}
    assert released == ["request", "request"]
    assert model_resets == ["request", "request"]
    assert retained_latent() is None


def test_device_stop_respects_minimum_above_effective_budget(
    runner: VoxCPMModelRunner,
) -> None:
    """A large minimum overflowed device arithmetic and stopped a capped request early."""
    pool = VoxCPMRequestStatePool(
        3, 4, 2, 2, device=torch.device("cpu"), dtype=torch.float32
    )
    runner.model = SimpleNamespace(
        model=SimpleNamespace(state_pool=pool, feat_dim=2, patch_size=2)
    )
    runner.generate_grouped = Mock(return_value={"stop_flag": torch.ones(3)})
    runner.request_states = {str(i): RequestRuntime(row=i) for i in range(3)}
    requests = [
        SimpleNamespace(
            request_id=str(i),
            data=SimpleNamespace(
                noise_generator=None,
                generation_steps=1,
                state=SimpleNamespace(
                    generation_kwargs={
                        "seed": 7,
                        "temperature": 1.0,
                        "cfg_value": 2.0,
                        "min_len": minimum,
                        "max_new_tokens": 16,
                    }
                ),
                stop_token_id=2,
                continue_token_id=101,
            ),
        )
        for i, minimum in enumerate((0, 2**63 - 1, 2**63))
    ]
    result = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=torch.ones(3, 4))
    )
    runner.before_prefill(Mock(), Mock(), requests)
    runner.generate_step(result, requests)
    assert result.next_token_ids.tolist() == [2, 101, 101]


@pytest.mark.parametrize("minimum_length", [0, 2])
def test_stop_uses_official_zero_based_step_boundary(
    runner: VoxCPMModelRunner, minimum_length
):
    """An asserted stop cannot finish before index i strictly exceeds min_len."""
    runner.request_states = {"request": RequestRuntime(row=0)}
    runner.vae_decode_patch_count = 3
    runner.streaming_decoder = SimpleNamespace(
        decode_chunks=lambda latents, request_ids, contexts, **metadata: latents.squeeze(
            1
        )
    )
    request = SimpleNamespace(
        request_id="request",
        data=SimpleNamespace(
            initial_decode_context=None,
            state=SimpleNamespace(
                generation_kwargs={
                    "min_len": minimum_length,
                    "max_new_tokens": 10,
                    "streaming_prefix_len": 1,
                }
            ),
            generated_latents=[],
            generated_audio=[],
            stop_step=None,
            finish_kind=None,
            is_streaming=False,
            decode_whole_utterance=False,
        ),
    )
    for step_count in range(1, minimum_length + 3):
        runner.decode_and_collect_buffered(
            latents=torch.ones(1, 1, 1),
            stop_flags=torch.ones(1),
            step_counts=[step_count],
            requests=[request],
        )
        if step_count <= minimum_length + 1:
            assert request.data.finish_kind is None
        else:
            assert request.data.finish_kind == "stop"
            assert request.data.stop_step == minimum_length + 1


def test_retract_restores_async_audio_on_new_slot(runner: VoxCPMModelRunner) -> None:
    """Re-prefill lost generated patches, decoder history and the noise sequence."""
    history = torch.tensor([[3.0], [0.0]])
    runner.model.model.audio_vae_graphs = SimpleNamespace(
        device_module=SimpleNamespace(stream=nullcontext),
        stream=None,
        arena=SimpleNamespace(layer_tables=[history]),
    )
    runner.model.acquire_row.side_effect = [0, 1]
    runner.model.get_input_embeddings.return_value = nn.Embedding(4, 1)
    request_data = engine_io.VoxCPMSGLangRequestData(
        input_ids=torch.tensor([1]),
        feat=torch.zeros(1, 1, 1),
        feat_mask=torch.tensor([False]),
        req=SimpleNamespace(prefix_len=0, extend_len=2),
        state=VoxCPMState(
            generation_kwargs={
                "seed": 7,
                "temperature": 1.0,
                "cfg_value": 2.0,
                "min_len": 2,
                "max_new_tokens": 10,
            }
        ),
    )
    request = SimpleNamespace(request_id="speech", data=request_data)
    batch = SimpleNamespace(input_ids=torch.tensor([1, 0]))
    runner.before_prefill(batch, Mock(), [request])
    noise = torch.empty(1, 1)
    runner.fill_noise(noise, [request])
    runner.ring_latents_host[0][0].fill_(5)
    runner.ring_audio_host[0].zero_()
    runner.ring_stopped_host[0].zero_()
    runner.ring_reached_limit_host[0].zero_()
    runner.emit_queue.put(
        PendingAudioBatch(
            ring_slot_index=0,
            request_count=1,
            vae_done_event=Mock(),
            request_entries=[
                PendingRequestEmit(
                    request_id="speech",
                    request_data=request_data,
                    step_count=1,
                    is_streaming=False,
                )
            ],
            sample_rate=16000,
        )
    )
    runner.on_request_retracted("speech")
    history[0].zero_()
    runner.ring_latents_host[0].zero_()
    runner.before_prefill(batch, Mock(), [request])
    runner.forward_generation = Mock(side_effect=lambda batch, **inputs: inputs["feat"])
    features = runner.custom_prefill_forward(batch, Mock(), [request])
    assert features.flatten().tolist() == [0.0, 5.0]
    assert history[1].item() == 3.0
    runner.fill_noise(noise, [request])
    expected = torch.Generator().manual_seed(7)
    torch.randn(1, generator=expected)
    torch.testing.assert_close(noise[0], torch.randn(1, generator=expected))


@pytest.mark.parametrize("batch_failure", [False, True])
def test_async_audio_failure_reaches_result(
    runner: VoxCPMModelRunner, tokenizer: MagicMock, batch_failure: bool
) -> None:
    """A failed asynchronous emission used to return truncated audio as success."""
    outbox = Mock()
    outbox.put_nowait.side_effect = [RuntimeError("publication failed"), None]
    runner.set_stream_outbox(outbox, threading.RLock(), set())
    _, finish = engine_io.make_voxcpm_scheduler_adapters(
        model=runner.model,
        tokenizer=tokenizer,
        vae=runner.vae,
        variant="voxcpm2",
        reset_request=runner.reset_request,
        reference_cache_max_bytes=1024,
        max_reference_audio_seconds=30.0,
        flush_audio=runner.flush_audio_queue,
    )
    entries = []
    for request_id in ("first", "second"):
        request = engine_io.VoxCPMSGLangRequestData(
            input_ids=torch.tensor([1]),
            state=VoxCPMState(),
        )
        request.stage_payload = StagePayload(
            request_id=request_id, request=OmniRequest(inputs="hello"), data={}
        )
        entries.append(
            PendingRequestEmit(
                request_id=request_id,
                request_data=request,
                step_count=1,
                is_streaming=True,
            )
        )
    completed = Mock()
    if batch_failure:
        completed.synchronize.side_effect = RuntimeError("copy failed")
    else:
        pass
    runner.ring_audio_host[0].fill_(7)
    runner.ring_latents_host[0].fill_(1)
    runner.ring_stopped_host[0].fill_(True)
    runner.ring_reached_limit_host[0].fill_(False)
    runner.emit_queue.put(
        PendingAudioBatch(
            ring_slot_index=0,
            request_count=2,
            vae_done_event=completed,
            request_entries=entries,
            sample_rate=16000,
        )
    )
    with pytest.raises(
        RuntimeError, match="copy failed" if batch_failure else "publication failed"
    ):
        finish(entries[0].request_data)
    if batch_failure:
        with pytest.raises(RuntimeError, match="copy failed"):
            finish(entries[1].request_data)
    else:
        assert (
            finish(entries[1].request_data).data["audio_data"]
            == array("h", [7]).tobytes()
        )


def test_abort_before_stream_publication_drops_only_cancelled_audio(
    runner: VoxCPMModelRunner,
) -> None:
    """A decoded patch reached the scheduler outbox after abort returned."""
    scheduler = SimpleNamespace(
        outbox=Queue(),
        request_admission_lock=threading.RLock(),
        aborted_request_ids=set(),
    )
    builder = engine_builder.VoxCPMEngineBuilder(
        variant="voxcpm2",
        reference_cache_max_bytes=1024,
        max_reference_audio_seconds=30.0,
    )
    builder.post_scheduler_setup(scheduler, runner)
    with scheduler.request_admission_lock:
        scheduler.aborted_request_ids.add("cancelled")
    runner.emit_audio("cancelled", torch.ones(4))
    runner.emit_audio("active", torch.ones(4))
    assert scheduler.outbox.get_nowait().request_id == "active"
    assert scheduler.outbox.empty()


def test_first_decoded_patch_streams_before_prefix_fills(
    runner: VoxCPMModelRunner,
) -> None:
    """Decoder history length delayed the first playable patch until later steps."""
    runner.request_states = {"speech": RequestRuntime(row=0)}
    runner.set_stream_outbox(Queue(), threading.RLock(), set())
    request = SimpleNamespace(
        request_id="speech",
        data=SimpleNamespace(
            state=SimpleNamespace(
                generation_kwargs={
                    "streaming_prefix_len": 4,
                    "min_len": 2,
                    "max_new_tokens": 8,
                }
            ),
            generated_audio=[],
            generated_latents=[],
            is_streaming=True,
        ),
    )
    for step in range(1, 5):
        runner.collect_host(
            packed_cpu=torch.tensor([[0.0, float(step), 0.0]]),
            latent_shape=(1, 1),
            audio_width=1,
            step_counts=[step],
            requests=[request],
        )
        message = runner.stream_outbox.get_nowait()
        assert message.data["audio_waveform"] == array("f", [step]).tobytes()
        assert runner.stream_outbox.empty()


def test_mixed_offline_and_streaming_decode(runner: VoxCPMModelRunner) -> None:
    """After an offline peer finished, streamed chunks had incompatible dimensions."""
    runner.set_stream_outbox(Queue(), threading.RLock(), set())
    runner.streaming_decoder.decode_chunks.side_effect = (
        lambda latents, *args, **kwargs: latents
    )
    requests = []
    for row, identifier in enumerate(("stream", "offline")):
        runner.request_states[identifier] = RequestRuntime(row=row)
        data = SimpleNamespace(
            initial_decode_context=None,
            state=SimpleNamespace(
                generation_kwargs=dict(
                    min_len=0, max_new_tokens=3, streaming_prefix_len=1
                )
            ),
            generated_latents=[],
            generated_audio=[],
            is_streaming=row == 0,
            decode_whole_utterance=row == 1,
        )
        requests.append(SimpleNamespace(request_id=identifier, data=data))
    runner.decode_and_collect(
        latents=torch.tensor([[[1.0]], [[7.0]]]),
        stop_flags=torch.zeros(2),
        step_counts=[1, 3],
        requests=requests,
    )
    runner.decode_and_collect(
        latents=torch.tensor([[[2.0]]]),
        stop_flags=torch.zeros(1),
        step_counts=[2],
        requests=requests[:1],
    )
    runner.decode_and_collect(
        latents=torch.tensor([[[3.0]]]),
        stop_flags=torch.zeros(1),
        step_counts=[3],
        requests=requests[:1],
    )
    assert torch.cat(requests[0].data.generated_audio).tolist() == [1.0, 2.0, 3.0]
    assert [patch.item() for patch in requests[0].data.generated_latents] == [
        1,
        2,
        3,
    ]
    assert requests[1].data.generated_audio == []
    assert requests[1].data.generated_latents[0].item() == 7.0
    assert requests[1].data.finish_kind == "length"


def test_runner_buffers_three_vae_patches_and_flushes_on_stop(
    runner: VoxCPMModelRunner,
):
    """Reusing decoder output storage must not change previously emitted audio."""
    reusable_audio = torch.empty(1, 3)

    def decode_chunks(latents, request_ids, contexts, **metadata):
        return reusable_audio[:, : latents.size(-1)].copy_(latents.squeeze(1))

    runner.request_states = {"request": RequestRuntime(row=0)}
    runner.set_stream_outbox(Queue(), threading.RLock(), set())
    runner.vae_decode_patch_count = 3
    runner.streaming_decoder.decode_chunks.side_effect = decode_chunks
    data = SimpleNamespace(
        initial_decode_context=None,
        state=SimpleNamespace(
            generation_kwargs={
                "min_len": 0,
                "max_new_tokens": 10,
                "streaming_prefix_len": 4,
            }
        ),
        generated_latents=[],
        generated_audio=[],
        stop_step=None,
        finish_kind=None,
        is_streaming=True,
        decode_whole_utterance=False,
    )
    request = SimpleNamespace(request_id="request", data=data)

    reusable_latents = torch.empty(1, 1, 1)
    for step in range(1, 4):
        reusable_latents.fill_(float(step))
        runner.decode_and_collect_buffered(
            latents=reusable_latents,
            stop_flags=torch.tensor([0]),
            step_counts=[step],
            requests=[request],
        )

    first = runner.stream_outbox.get_nowait()
    assert first.data["audio_waveform"] == array("f", [1, 2, 3]).tobytes()
    assert len(data.generated_latents) == 3
    assert data.generated_audio[0].tolist() == [1.0, 2.0, 3.0]

    runner.decode_and_collect_buffered(
        latents=torch.tensor([[[4.0]]]),
        stop_flags=torch.tensor([1]),
        step_counts=[4],
        requests=[request],
    )

    last = runner.stream_outbox.get_nowait()
    assert last.data["audio_waveform"] == array("f", [4]).tobytes()
    assert runner.stream_outbox.empty()
    assert data.generated_audio[1].tolist() == [4.0]
    emitted = first.data["audio_waveform"] + last.data["audio_waveform"]
    assert torch.cat(data.generated_audio).numpy().tobytes() == emitted
    assert [patch.item() for patch in data.generated_latents] == [1, 2, 3, 4]
    assert data.stop_step == 3
    assert data.finish_kind == "stop"


# The 320-sample references below encode to two frames of four float32 features.
REFERENCE_LATENT_BYTES = 32


class CountingAudioVAE:
    """AudioVAE stub whose latents identify the encode call that produced them."""

    sample_rate: int = 16000
    encoder_chunk_size: int = 160

    def __init__(self) -> None:
        self.encode_calls = 0

    def encode(self, audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        assert sample_rate == self.sample_rate
        self.encode_calls += 1
        frames = audio.shape[-1] // self.encoder_chunk_size
        return torch.full((1, 4, frames), float(self.encode_calls))


def test_reference_latent_cache_reuses_entries_and_isolates_padding_modes(
    tmp_path: Path,
) -> None:
    reference_cache = engine_io.ReferenceLatentCache(max_bytes=1024)
    wav_path = tmp_path / "reference.wav"
    waveform = np.linspace(-0.25, 0.25, 320, dtype=np.float32)
    soundfile.write(wav_path, waveform, 16000)
    vae = CountingAudioVAE()

    def encode(padding_mode: Literal["left", "right"]) -> torch.Tensor:
        patches, _ = engine_io.encode_reference(
            str(wav_path),
            vae=vae,
            max_reference_audio_seconds=30.0,
            reference_cache=reference_cache,
            device=torch.device("cpu"),
            patch_size=2,
            feat_dim=4,
            padding_mode=padding_mode,
            variant="voxcpm2",
        )
        return patches

    first_left = encode("left")
    second_left = encode("left")
    first_right = encode("right")
    assert vae.encode_calls == 2, "cached reference audio must skip repeat VAE encoding"
    torch.testing.assert_close(second_left, first_left)
    assert not torch.equal(
        first_right, first_left
    ), "distinct padding modes must not share cached reference latents"


def test_reference_latent_cache_evicts_the_least_recently_used_entry(
    tmp_path: Path,
) -> None:
    """A full reference cache must evict the entry that has gone unused the longest."""
    reference_cache = engine_io.ReferenceLatentCache(
        max_bytes=3 * REFERENCE_LATENT_BYTES
    )
    vae = CountingAudioVAE()
    wav_paths: list[Path] = []
    for index in range(4):
        wav_path = tmp_path / f"reference_{index}.wav"
        soundfile.write(
            wav_path,
            np.full(320, 0.1 * (index + 1), dtype=np.float32),
            vae.sample_rate,
        )
        wav_paths.append(wav_path)

    def encode(wav_path: Path) -> torch.Tensor:
        patches, _ = engine_io.encode_reference(
            str(wav_path),
            vae=vae,
            max_reference_audio_seconds=30.0,
            reference_cache=reference_cache,
            device=torch.device("cpu"),
            patch_size=2,
            feat_dim=4,
            padding_mode="left",
            variant="voxcpm2",
        )
        return patches

    first, second, third = [encode(wav_path) for wav_path in wav_paths[:3]]
    assert vae.encode_calls == 3
    torch.testing.assert_close(encode(wav_paths[0]), first)
    encode(wav_paths[3])
    assert vae.encode_calls == 4

    torch.testing.assert_close(encode(wav_paths[0]), first)
    torch.testing.assert_close(encode(wav_paths[2]), third)
    assert vae.encode_calls == 4, "eviction must spare recently used reference latents"

    reencoded_second = encode(wav_paths[1])
    assert vae.encode_calls == 5, "eviction must drop the least recently used reference"
    assert not torch.equal(reencoded_second, second)


def test_rewritten_reference_file_does_not_reuse_cached_latents(
    tmp_path: Path,
) -> None:
    """A reference file rewritten in place must be encoded again."""
    reference_cache = engine_io.ReferenceLatentCache(max_bytes=1024)
    vae = CountingAudioVAE()
    wav_path = tmp_path / "reference.wav"
    soundfile.write(
        wav_path, np.linspace(-0.25, 0.25, 320, dtype=np.float32), vae.sample_rate
    )

    def encode() -> torch.Tensor:
        patches, _ = engine_io.encode_reference(
            str(wav_path),
            vae=vae,
            max_reference_audio_seconds=30.0,
            reference_cache=reference_cache,
            device=torch.device("cpu"),
            patch_size=2,
            feat_dim=4,
            padding_mode="left",
            variant="voxcpm2",
        )
        return patches

    encoded_before_rewrite = encode()
    soundfile.write(
        wav_path, np.linspace(0.25, -0.25, 320, dtype=np.float32), vae.sample_rate
    )
    encoded_after_rewrite = encode()
    assert vae.encode_calls == 2, "changed reference audio must not reuse stale latents"
    assert not torch.equal(encoded_after_rewrite, encoded_before_rewrite)


def test_failed_reference_encode_leaves_no_cache_entry(tmp_path: Path) -> None:
    """A failed reference encode must leave the cache empty so a retry can succeed."""
    reference_cache = engine_io.ReferenceLatentCache(max_bytes=1024)
    wav_path = tmp_path / "reference.wav"
    encoder_chunk_size = 160
    soundfile.write(wav_path, np.linspace(-0.25, 0.25, 320, dtype=np.float32), 16000)
    encode_calls = 0

    def encode_audio(audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        nonlocal encode_calls
        encode_calls += 1
        if encode_calls == 1:
            raise RuntimeError("audio vae ran out of memory")
        else:
            frames = audio.shape[-1] // encoder_chunk_size
            return torch.full((1, 4, frames), float(encode_calls))

    vae = SimpleNamespace(
        sample_rate=16000,
        encoder_chunk_size=encoder_chunk_size,
        encode=encode_audio,
    )

    def encode() -> torch.Tensor:
        patches, _ = engine_io.encode_reference(
            str(wav_path),
            vae=vae,
            max_reference_audio_seconds=30.0,
            reference_cache=reference_cache,
            device=torch.device("cpu"),
            patch_size=2,
            feat_dim=4,
            padding_mode="left",
            variant="voxcpm2",
        )
        return patches

    with pytest.raises(RuntimeError, match="audio vae ran out of memory"):
        encode()
    retried = encode()
    torch.testing.assert_close(encode(), retried)
    assert encode_calls == 2, "a failed encode must not be cached or block a retry"


def test_reference_latent_cache_stats_count_lookups_evictions_and_resident_bytes(
    tmp_path: Path,
) -> None:
    reference_cache = engine_io.ReferenceLatentCache(
        max_bytes=2 * REFERENCE_LATENT_BYTES
    )
    vae = CountingAudioVAE()
    wav_paths: list[Path] = []
    for index in range(3):
        wav_path = tmp_path / f"reference_{index}.wav"
        soundfile.write(
            wav_path,
            np.full(320, 0.1 * (index + 1), dtype=np.float32),
            vae.sample_rate,
        )
        wav_paths.append(wav_path)

    def encode(wav_path: Path) -> None:
        engine_io.encode_reference(
            str(wav_path),
            vae=vae,
            max_reference_audio_seconds=30.0,
            reference_cache=reference_cache,
            device=torch.device("cpu"),
            patch_size=2,
            feat_dim=4,
            padding_mode="left",
            variant="voxcpm2",
        )

    encode(wav_paths[0])
    single_entry_bytes = reference_cache.stats().resident_bytes
    assert single_entry_bytes > 0
    encode(wav_paths[0])
    encode(wav_paths[1])
    encode(wav_paths[2])

    assert reference_cache.stats() == engine_io.ReferenceLatentCacheStats(
        hits=1,
        misses=3,
        evictions=1,
        entries=2,
        resident_bytes=2 * single_entry_bytes,
    ), "cache stats must track lookups, evictions and the latents still resident"


def test_reference_latent_cache_keeps_one_copy_that_callers_cannot_change(
    tmp_path: Path,
) -> None:
    """The cache held every reference twice, and on CPU a hit returned the entry itself."""
    reference_cache = engine_io.ReferenceLatentCache(max_bytes=1024)
    vae = CountingAudioVAE()
    wav_path = tmp_path / "reference.wav"
    soundfile.write(
        wav_path, np.linspace(-0.25, 0.25, 320, dtype=np.float32), vae.sample_rate
    )

    def encode() -> torch.Tensor:
        patches, _ = engine_io.encode_reference(
            str(wav_path),
            vae=vae,
            max_reference_audio_seconds=30.0,
            reference_cache=reference_cache,
            device=torch.device("cpu"),
            patch_size=2,
            feat_dim=4,
            padding_mode="left",
            variant="voxcpm2",
        )
        return patches

    encoded = encode().clone()
    assert reference_cache.stats().resident_bytes == encoded.nbytes
    encode().zero_()
    torch.testing.assert_close(encode(), encoded, rtol=0, atol=0)
    assert vae.encode_calls == 1


def test_reference_latent_cache_bounds_resident_bytes_across_reference_lengths(
    tmp_path: Path,
) -> None:
    """The cache counted entries, so long references could grow it without a bound."""
    reference_cache = engine_io.ReferenceLatentCache(
        max_bytes=4 * REFERENCE_LATENT_BYTES
    )
    vae = CountingAudioVAE()

    def encode(name: str, sample_count: int) -> torch.Tensor:
        wav_path = tmp_path / f"{name}.wav"
        soundfile.write(
            wav_path, np.full(sample_count, 0.1, dtype=np.float32), vae.sample_rate
        )
        patches, _ = engine_io.encode_reference(
            str(wav_path),
            vae=vae,
            max_reference_audio_seconds=30.0,
            reference_cache=reference_cache,
            device=torch.device("cpu"),
            patch_size=2,
            feat_dim=4,
            padding_mode="left",
            variant="voxcpm2",
        )
        return patches

    encode("short", 320)
    encode("medium", 640)
    encode("long", 960)
    assert reference_cache.stats() == engine_io.ReferenceLatentCacheStats(
        hits=0,
        misses=3,
        evictions=2,
        entries=1,
        resident_bytes=3 * REFERENCE_LATENT_BYTES,
    ), "a long reference must evict as many older entries as its bytes need"

    over_budget = encode("over_budget", 1600)
    assert over_budget.nbytes == 5 * REFERENCE_LATENT_BYTES
    encode("long", 960)
    assert (
        reference_cache.stats().hits == 1
    ), "latents over the whole budget must not evict what fits"
    encode("over_budget", 1600)
    assert vae.encode_calls == 5, "latents over the whole budget are encoded each time"


@pytest.mark.parametrize("variant", ["voxcpm", "voxcpm2"])
def test_reference_audio_over_the_duration_limit_is_rejected_before_encoding(
    tmp_path: Path, variant: Literal["voxcpm", "voxcpm2"]
) -> None:
    """A small file holding minutes of reference audio ran the AudioVAE out of GPU memory."""
    reference_cache = engine_io.ReferenceLatentCache(max_bytes=1 << 20)
    vae = CountingAudioVAE()

    def encode(sample_count: int) -> None:
        wav_path = tmp_path / f"reference_{sample_count}.wav"
        soundfile.write(
            wav_path, np.full(sample_count, 0.1, dtype=np.float32), vae.sample_rate
        )
        engine_io.encode_reference(
            str(wav_path),
            vae=vae,
            max_reference_audio_seconds=1.0,
            reference_cache=reference_cache,
            device=torch.device("cpu"),
            patch_size=2,
            feat_dim=4,
            padding_mode="left",
            variant=variant,
        )

    with pytest.raises(ValueError, match="longer than the 1 s limit"):
        encode(vae.sample_rate + 1)
    assert vae.encode_calls == 0
    assert reference_cache.stats().entries == 0
    encode(vae.sample_rate)
    assert vae.encode_calls == 1, "a reference exactly at the limit is accepted"
