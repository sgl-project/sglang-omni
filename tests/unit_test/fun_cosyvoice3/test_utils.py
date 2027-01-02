# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
import whisper
from huggingface_hub import try_to_load_from_cache
from torchaudio.compliance import kaldi
from transformers import WhisperFeatureExtractor

from sglang_omni.models.fun_cosyvoice3 import reference_encoders, sglang_model, utils
from sglang_omni.models.fun_cosyvoice3.sglang_model import (
    EOS_ID,
    FILL_ID,
    SOS_ID,
    TASK_ID,
    TOTAL_VOCAB_SIZE,
    VOCAB_SIZE,
    FunCosyVoice3SGLangModel,
)
from sglang_omni.models.fun_cosyvoice3.utils import build_llm_prompt_embeddings
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.interface import OmniPlatform
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.serve.openai_errors import generation_error_status_code


def speech_embed(ids: torch.Tensor) -> torch.Tensor:
    return ids.to(dtype=torch.float32).unsqueeze(-1).expand(*ids.shape, 4)


def test_cosyvoice3_prompt_embeddings_use_speech_control_tokens_and_reference_tokens() -> (
    None
):
    text_embed = torch.tensor([[[10.0, 11.0, 12.0, 13.0], [20.0, 21.0, 22.0, 23.0]]])
    prompt_tokens = torch.tensor([[30, 31]], dtype=torch.int32)

    result = build_llm_prompt_embeddings(
        text_token=torch.tensor([[1, 2]]),
        text_embed=text_embed,
        prompt_speech_token=prompt_tokens,
        speech_embed=speech_embed,
        embedding=torch.full((1, 192), 999.0),
        sos_id=SOS_ID,
        task_id=TASK_ID,
        hidden_size=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert result.shape == (1, 6, 4)
    assert torch.equal(result[0, 0], torch.full((4,), float(SOS_ID)))
    assert torch.equal(result[0, 1:3], text_embed[0])
    assert torch.equal(result[0, 3], torch.full((4,), float(TASK_ID)))
    assert torch.equal(result[0, 4], torch.full((4,), 30.0))
    assert torch.equal(result[0, 5], torch.full((4,), 31.0))
    assert not torch.any(result == 999.0)


def test_cosyvoice3_prompt_embeddings_keep_empty_reference_shape_and_dtype() -> None:
    result = build_llm_prompt_embeddings(
        text_token=torch.tensor([[1]]),
        text_embed=torch.ones(1, 1, 3, dtype=torch.float16),
        prompt_speech_token=torch.zeros(1, 0, dtype=torch.int32),
        speech_embed=lambda ids: torch.ones(*ids.shape, 3, dtype=torch.float32),
        embedding=torch.zeros(0, 192),
        sos_id=SOS_ID,
        task_id=TASK_ID,
        hidden_size=3,
        device=torch.device("cpu"),
        dtype=torch.float16,
    )

    assert result.shape == (1, 3, 3)
    assert result.dtype == torch.float32
    assert result[:, 3:].numel() == 0


def test_cosyvoice3_speech_vocabulary_layout_is_explicit() -> None:
    assert SOS_ID == VOCAB_SIZE
    assert EOS_ID == VOCAB_SIZE + 1
    assert TASK_ID == VOCAB_SIZE + 2
    assert FILL_ID == VOCAB_SIZE + 3
    assert TOTAL_VOCAB_SIZE == VOCAB_SIZE + 200


def test_cosyvoice3_prompt_mel_uses_flow_layout_and_fixed_configuration(
    monkeypatch,
) -> None:
    captured: dict[str, torch.Tensor] = {}

    def fake_mel(waveform: torch.Tensor) -> torch.Tensor:
        captured["waveform"] = waveform
        return torch.arange(1 * 80 * 3, dtype=torch.float32).reshape(1, 80, 3)

    monkeypatch.setattr(utils, "run_cosyvoice3_mel_spectrogram", fake_mel)

    result = utils.extract_prompt_speech_feat(np.zeros(12, dtype=np.float64))

    assert captured["waveform"].shape == (1, 12)
    assert captured["waveform"].dtype == torch.float32
    assert result.shape == (1, 3, 80)
    assert torch.equal(result[0, 0], torch.arange(0, 80 * 3, 3, dtype=torch.float32))


def test_cosyvoice3_reference_encoders_pin_onnx_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[list[str | tuple[str, dict[str, str]]]] = []
    session_configs: list[dict[str, str]] = []

    class SessionOptions:
        def __init__(self) -> None:
            self.config_entries: dict[str, str] = {}

        def add_session_config_entry(self, name: str, value: str) -> None:
            self.config_entries[name] = value

    def fake_session(
        model_path: str,
        sess_options: SessionOptions,
        providers: list[str | tuple[str, dict[str, str]]],
    ) -> None:
        captured.append(providers)
        session_configs.append(sess_options.config_entries)

    fake_onnxruntime = types.SimpleNamespace(
        SessionOptions=SessionOptions,
        GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99),
        InferenceSession=fake_session,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnxruntime)
    monkeypatch.setattr(utils.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(utils.current_platform, "is_rocm", lambda: False)

    utils.SpeechTokenizerV3("speech_tokenizer_v3.onnx", device="cuda:0")
    utils.SpeechTokenizerV3("speech_tokenizer_v3.onnx", device="cpu")
    utils.SpeakerEncoder("campplus.onnx", device="cuda:0")

    assert captured == [
        [
            ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
            "CPUExecutionProvider",
        ],
        ["CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]
    assert session_configs == [{}, {}, {"session.intra_op.allow_spinning": "0"}]


@pytest.mark.parametrize(
    ("available_providers", "expected_providers"),
    [
        (["AzureExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]),
        (
            ["ROCMExecutionProvider", "CPUExecutionProvider"],
            ["ROCMExecutionProvider", "CPUExecutionProvider"],
        ),
    ],
)
def test_cosyvoice3_speech_tokenizer_selects_rocm_compatible_onnx_providers(
    monkeypatch: pytest.MonkeyPatch,
    available_providers: list[str],
    expected_providers: list[str],
) -> None:
    """ROCm uses the cuda device prefix without CUDAExecutionProvider, so providers follow available ROCm or CPU ORT providers."""
    captured_providers: list[list[str | tuple[str, dict[str, str]]]] = []

    class SessionOptions:
        pass

    def fake_session(
        model_path: str,
        sess_options: SessionOptions,
        providers: list[str | tuple[str, dict[str, str]]],
    ) -> None:
        captured_providers.append(providers)

    fake_onnxruntime = types.SimpleNamespace(
        SessionOptions=SessionOptions,
        GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99),
        InferenceSession=fake_session,
        get_available_providers=lambda: available_providers,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnxruntime)
    monkeypatch.setattr(utils, "current_platform", ROCMOmniPlatform())

    utils.SpeechTokenizerV3("speech_tokenizer_v3.onnx", device="cuda:0")

    assert captured_providers == [expected_providers]


@pytest.mark.parametrize(
    ("platform", "uses_float32_mm"),
    [
        (CUDAOmniPlatform(), True),
        (ROCMOmniPlatform(), True),
        (CPUOmniPlatform(), False),
    ],
)
def test_cosyvoice3_speech_head_requests_float32_mm_on_cuda_and_rocm(
    monkeypatch: pytest.MonkeyPatch,
    platform: OmniPlatform,
    uses_float32_mm: bool,
) -> None:
    """Both CUDA and ROCm precompile repetition penalties for float32 logits, so both write float32 logits via torch.mm."""
    recorded_out_dtypes: list[torch.dtype | None] = []

    def recording_mm(
        hidden_states: torch.Tensor,
        decoder_weight: torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        recorded_out_dtypes.append(out_dtype)
        target_dtype = hidden_states.dtype if out_dtype is None else out_dtype
        return (hidden_states.float() @ decoder_weight.float()).to(target_dtype)

    monkeypatch.setattr(sglang_model, "current_platform", platform)
    monkeypatch.setattr(torch, "mm", recording_mm)
    model = object.__new__(FunCosyVoice3SGLangModel)
    torch.nn.Module.__init__(model)
    decoder_hidden_states = torch.ones((2, 4), dtype=torch.bfloat16)
    model.speech_embedding = torch.nn.Embedding(8, 4, dtype=torch.bfloat16)
    model.llm_decoder = torch.nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
    model.model = (
        lambda input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors: (
            decoder_hidden_states
        )
    )
    model.capture_aux_hidden_states = False
    forward_batch = types.SimpleNamespace(
        forward_mode=types.SimpleNamespace(
            is_decode=lambda: True, is_extend=lambda: False
        )
    )
    token_ids = torch.zeros(2, dtype=torch.long)

    output = model(token_ids, token_ids, forward_batch)

    if uses_float32_mm:
        assert recorded_out_dtypes == [torch.float32]
        assert output.next_token_logits.dtype == torch.float32
    else:
        assert recorded_out_dtypes == []
        assert output.next_token_logits.dtype == torch.bfloat16


@pytest.mark.parametrize("samples", [720, 64039, 480000])
def test_onnx_speech_tokenizer_reads_whisper_features(samples: int) -> None:
    """The features come from transformers because the CPU install leaves openai-whisper out."""
    fed: dict[str, np.ndarray] = {}

    def run(outputs: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        fed.update(inputs)
        return [np.zeros((1, 2), dtype=np.int32)]

    names = [types.SimpleNamespace(name=name) for name in ("feats", "feats_length")]
    tokenizer = object.__new__(utils.SpeechTokenizerV3)
    tokenizer.encoder = None
    tokenizer.feature_extractor = WhisperFeatureExtractor(feature_size=128)
    tokenizer.session = types.SimpleNamespace(get_inputs=lambda: names, run=run)
    audio = np.random.default_rng(123).normal(0, 0.08, samples).astype(np.float32)

    tokenizer.extract_speech_token(audio)

    expected = whisper.log_mel_spectrogram(audio, n_mels=128)[None].numpy()
    assert fed["feats"].dtype == np.float32
    assert fed["feats_length"].tolist() == [expected.shape[2]]
    np.testing.assert_allclose(fed["feats"], expected, rtol=0, atol=1e-5)


def test_rotary_tables_can_appear_in_reverse_order(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    nodes = [
        onnx.helper.make_node(
            "Constant",
            [],
            [name],
            name=f"/blocks.0/attn/rotary_emb/{name}",
            value=onnx.numpy_helper.from_array(np.full((2, 64), value, np.float32)),
        )
        for name, value in (("Constant_5", 0), ("Constant", 1))
    ]
    path = tmp_path / "reference.onnx"
    onnx.save(
        onnx.helper.make_model(onnx.helper.make_graph(nodes, "test", [], [])), path
    )
    weights = reference_encoders.load_reference_weights(str(path), torch.device("cpu"))
    assert weights["cos"].eq(1).all()
    assert weights["sin"].eq(0).all()


@pytest.mark.parametrize("samples", [400, 560, 719])
def test_short_speaker_reference_is_a_bad_request(samples: int) -> None:
    speaker = object.__new__(utils.SpeakerEncoder)
    with pytest.raises(ValueError, match="45 ms") as failure:
        speaker.enqueue_embedding(np.zeros(samples, dtype=np.float32))
    assert generation_error_status_code(failure.value) == 400


def test_long_reference_is_a_bad_request() -> None:
    audio = np.zeros(31 * 16000, dtype=np.float32)
    speech = object.__new__(utils.SpeechTokenizerV3)
    speaker = object.__new__(utils.SpeakerEncoder)
    speaker.encoder = object.__new__(reference_encoders.TorchReferenceEncoder)
    speaker.encoder.kind = "speaker"
    for encode in (speech.enqueue_speech_token, speaker.enqueue_embedding):
        with pytest.raises(ValueError, match="30") as failure:
            encode(audio)
        assert generation_error_status_code(failure.value) == 400


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_reference_features_mask_padding_at_waveform_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare the captured front ends to CPU features before S3 quantization."""

    def return_features(features, frames, weights):
        # Keep the entire feature plane under the speech output's token slice.
        return features.unsqueeze(1)

    monkeypatch.setattr(reference_encoders, "load_reference_weights", lambda *args: {})
    monkeypatch.setattr(reference_encoders, "campplus", return_features)
    monkeypatch.setattr(reference_encoders, "speech_tokens", return_features)
    device = torch.device("cuda:0")
    speech = reference_encoders.TorchReferenceEncoder("unused", device, "speech")
    speaker = reference_encoders.TorchReferenceEncoder("unused", device, "speaker")
    generator = np.random.default_rng(123)
    # The last Whisper window ends 40 samples beyond the final complete hop.
    for samples in (480000, 64039, 64041, 31999, 64240, 63999):
        waveform = torch.from_numpy(
            generator.normal(0, 0.08, (1, samples)).astype(np.float32)
        )
        mel = whisper.log_mel_spectrogram(waveform, n_mels=128)
        fbank = kaldi.fbank(waveform, num_mel_bins=80, dither=0, sample_frequency=16000)
        fbank = (fbank - fbank.mean(dim=0, keepdim=True)).T.unsqueeze(0)
        for encoder, expected, atol in ((speech, mel, 5e-5), (speaker, fbank, 1e-3)):
            actual = encoder(waveform).wait().squeeze(1)
            frames = expected.size(-1)
            torch.testing.assert_close(
                actual[..., :frames], expected, rtol=0, atol=atol
            )
            assert not actual[..., frames:].count_nonzero()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_reference_graphs_match_original_checkpoint_across_lengths() -> None:
    """A short reference after a long one must exclude padding from both encoders."""
    checkpoint = try_to_load_from_cache(
        "FunAudioLLM/Fun-CosyVoice3-0.5B-2512", "speech_tokenizer_v3.onnx"
    )
    if not isinstance(checkpoint, str):
        pytest.skip("requires cached Fun-CosyVoice3 weights")
    else:
        speaker_path = Path(checkpoint).with_name("campplus.onnx")
    if not speaker_path.is_file():
        pytest.skip("requires cached CAMPPlus weights")
    else:
        pass
    speech = utils.SpeechTokenizerV3(checkpoint, device="cuda:0")
    speaker = utils.SpeakerEncoder(str(speaker_path), device="cuda:0")
    reference_speech = utils.SpeechTokenizerV3(checkpoint)
    reference_speaker = utils.SpeakerEncoder(str(speaker_path))
    generator = np.random.default_rng(123)
    shortest = np.zeros(720, dtype=np.float32)
    for encoder in (speaker, reference_speaker):
        assert torch.isfinite(encoder.extract_embedding(shortest)).all()
    clips = []
    encoded = []
    for frame_count in (799, 601, 600, 401, 400, 199):
        audio = generator.normal(0, 0.08, frame_count * 160).astype(np.float32)
        clips.append(audio)
        expected = reference_speech.extract_speech_token(audio)
        actual = speech.extract_speech_token(audio)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype == torch.int32
        encoded.append(actual)
        similarity = torch.nn.functional.cosine_similarity(
            speaker.extract_embedding(audio),
            reference_speaker.extract_embedding(audio),
        )
        assert similarity.min() > 0.9999
        assert (actual != expected).float().mean() <= 0.02
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending_tokens = list(pool.map(speech.enqueue_speech_token, clips))
        pending_embeddings = list(pool.map(speaker.enqueue_embedding, clips))
    for index in reversed(range(len(clips))):
        torch.testing.assert_close(
            pending_tokens[index].wait(), encoded[index], rtol=0, atol=0
        )
        torch.testing.assert_close(
            pending_embeddings[index].wait(),
            speaker.extract_embedding(clips[index]),
            rtol=0,
            atol=0,
        )
