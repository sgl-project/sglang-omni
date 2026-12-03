# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import subprocess
import sys
import weakref
from array import array
from pathlib import Path
from types import SimpleNamespace

import librosa
import numpy as np
import pytest
import torch
import torchaudio
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.sampling.sampling_params import SamplingParams
from torch import nn

from sglang_omni.models.voxcpm_common import engine_io
from sglang_omni.models.voxcpm_common.audio_vae import (
    CausalConv1d,
    CausalTransposeConv1d,
)
from sglang_omni.models.voxcpm_common.engine_io import (
    CJKSplitTokenizer,
    VoxCPMRequest,
    build_prompt_tensors,
    cap_generation_length,
    validate_prompt_length,
)
from sglang_omni.models.voxcpm_common.model_runner import (
    RequestRuntime,
    VoxCPMModelRunner,
)
from sglang_omni.models.voxcpm_common.streaming_vae import BatchedStreamingVAEDecoder
from sglang_omni.proto import OmniRequest, StagePayload


def test_request_admission_honors_effective_numerical_context() -> None:
    """Reduced candidate context must reject requests before attention gather."""
    model = nn.Linear(1, 1)
    model.model = SimpleNamespace(patch_size=2, feat_dim=2)
    model.config = SimpleNamespace(max_position_embeddings=32768)
    tokenizer = SimpleNamespace(encode=lambda text: [7, 8], eos_token_id=2)
    request_builder, result_adapter = engine_io.make_voxcpm_scheduler_adapters(
        model=model,
        tokenizer=tokenizer,
        vae=None,
        variant="voxcpm",
        reset_request=lambda request_id: None,
        context_capacity=3,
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


@pytest.mark.accelerator
@pytest.mark.parametrize(
    ("version", "reference_mode"),
    [
        ("v1", "text"),
        ("v15", "text"),
        ("v2", "text"),
        ("v1", "continuation"),
        ("v15", "continuation"),
        ("v2", "continuation"),
        ("v2", "isolated"),
    ],
)
def test_live_kv_retraction_preserves_waveform_on_allocated_gpu(
    tmp_path: Path,
    version: str,
    reference_mode: str,
) -> None:
    """Actual scheduler retraction must preserve a request's emitted waveform."""
    checkpoint = os.environ.get(f"VOXCPM_TEST_CHECKPOINT_{version.upper()}")
    if checkpoint is None or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.skip(
            "explicit checkpoint and allocated CUDA_VISIBLE_DEVICES are required"
        )
    else:
        pass
    reference_arguments: list[str] = []
    expected_retractions = 1
    if reference_mode != "text":
        reference_audio = os.environ.get("VOXCPM_TEST_REFERENCE_AUDIO")
        reference_text = os.environ.get("VOXCPM_TEST_REFERENCE_TEXT")
        if reference_audio is None or (
            reference_mode == "continuation" and not reference_text
        ):
            pytest.skip(
                "explicit reference audio/transcript are required for reference mode"
            )
        else:
            pass
        reference_arguments = [
            "--reference-audio",
            reference_audio,
            "--cfm-steps",
            "4",
            "--retractions",
            "2",
        ]
        if reference_mode == "continuation":
            assert reference_text is not None
            reference_arguments.extend(["--reference-text", reference_text])
        else:
            pass
        expected_retractions = 2
    else:
        pass
    output = tmp_path / "live-retraction"
    environment = dict(os.environ, SGLANG_VOXCPM_ENABLE_KV_REPLAY="1")
    process = subprocess.run(
        [
            sys.executable,
            "-B",
            "scripts/voxcpm_retraction_check.py",
            "--checkpoint",
            checkpoint,
            "--variant",
            "voxcpm2" if version == "v2" else "voxcpm",
            "--output-directory",
            str(output),
            *reference_arguments,
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=360,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads((output / "results.json").read_text())
    assert report["comparison"]["sample_exact"] is True
    assert report["metadata_exact"] is True
    assert report["resources_reclaimed"] is True
    assert (
        len(report["pauses"]) == report["requested_retractions"] == expected_retractions
    )


def test_replay_input_view_preserves_committed_native_output_history() -> None:
    """Prompt-only restoration must not erase or duplicate committed output IDs."""
    request = VoxCPMRequest(
        rid="replay-view",
        origin_input_text="",
        origin_input_ids=array("q", [1, 2, 3]),
        sampling_params=SamplingParams(max_new_tokens=8),
    )
    request.output_ids.extend([4, 5])
    committed_outputs = request.output_ids
    request.replay_input_end = 3
    request.init_next_round_input()
    request.reset_for_retract()
    request.init_next_round_input()
    assert request.replay_input_end == 3
    assert request.retraction_count == 1
    assert list(request.full_untruncated_fill_ids) == [1, 2, 3]
    assert request.output_ids is committed_outputs
    assert list(committed_outputs) == [4, 5]
    request.replay_input_end = None
    request.refresh_fill_ids()
    request.output_ids.append(6)
    request.refresh_fill_ids()
    assert list(request.full_untruncated_fill_ids) == [1, 2, 3, 4, 5, 6]
    assert request.output_ids is committed_outputs


def test_replay_restores_generated_feedback_without_reencoding() -> None:
    """KV replay must restore the original feedback, not recompute a different embedding."""
    request = VoxCPMRequest(
        rid="retained-feedback",
        origin_input_text="",
        origin_input_ids=array("q", [1, 2]),
        sampling_params=SamplingParams(max_new_tokens=4),
    )
    request.output_ids.append(4)
    request.begin_kv_replay(1)
    runtime = RequestRuntime(row=0, generated=[torch.ones(2, 2)])
    expected_feedback = torch.tensor([3.0, 5.0, 7.0, 11.0])
    runtime.generated_feedback = [expected_feedback.clone()]

    def reject_encoding(*arguments, **parameters):
        raise RuntimeError("replay attempted to recompute generated feedback")

    pool = SimpleNamespace(latents=torch.zeros(1, 2, 2), feedback=torch.zeros(1, 4))
    runner = VoxCPMModelRunner.__new__(VoxCPMModelRunner)
    runner.request_states = {request.rid: runtime}
    runner.model = SimpleNamespace(
        model=SimpleNamespace(
            state_pool=pool,
            request_local_numerics=True,
            encode_audio_feedback=reject_encoding,
        )
    )
    assert runner.prepare_replay_patch(request) == 4
    assert torch.equal(pool.feedback[0], expected_feedback)
    assert torch.equal(pool.latents[0], runtime.generated[0])
    assert len(runtime.generated_feedback) == 1
    runtime.generated_feedback.clear()
    with pytest.raises(RuntimeError, match="retained generated feedback"):
        runner.prepare_replay_patch(request)


@pytest.mark.parametrize("patch_count", [1, 3])
def test_replay_cursor_leaves_last_patch_for_normal_generation(
    patch_count: int,
) -> None:
    """Only retained patches before the final one may be consumed without generation."""
    request = VoxCPMRequest(
        rid="replay-cursor",
        origin_input_text="",
        origin_input_ids=array("q", [1, 2, 3]),
        sampling_params=SamplingParams(max_new_tokens=8),
    )
    request.output_ids.extend([4] * patch_count)
    request.begin_kv_replay(patch_count)
    for patch_index in range(patch_count - 1):
        assert request.replay_patch_cursor == patch_index
        request.advance_kv_replay()
    assert request.replay_patch_cursor == patch_count - 1
    with pytest.raises(ValueError, match="resume generation"):
        request.advance_kv_replay()
    request.finish_kv_replay()
    request.init_next_round_input()
    assert request.replay_patch_cursor is None
    assert request.replay_input_end is None
    assert list(request.full_untruncated_fill_ids) == [1, 2, 3] + [4] * patch_count
    assert list(request.output_ids) == [4] * patch_count


@pytest.mark.parametrize("boundary", [2, 6])
def test_replay_input_view_rejects_out_of_history_boundary(boundary: int) -> None:
    """A restore boundary must not omit prompt rows or invent history rows."""
    request = VoxCPMRequest(
        rid="invalid-replay-view",
        origin_input_text="",
        origin_input_ids=array("q", [1, 2, 3]),
        sampling_params=SamplingParams(max_new_tokens=8),
    )
    request.output_ids.extend([4, 5])
    request.replay_input_end = boundary
    with pytest.raises(ValueError, match="replay input boundary"):
        request.refresh_fill_ids()
    assert list(request.output_ids) == [4, 5]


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
        "sglang_omni.models.voxcpm_common.engine_io.load_with_torchaudio",
        lambda *args, **kwargs: (torch.tensor([[1.0, 2.0, 3.0]]), 16000),
    )
    vae = SimpleNamespace(sample_rate=16000, encoder_chunk_size=2, encode=encode)
    engine_io.encode_reference(
        "reference.wav",
        vae=vae,
        device=torch.device("cpu"),
        patch_size=2,
        feat_dim=1,
        padding_mode=padding_mode,
    )
    assert observed[0].tolist() == [expected]


@pytest.mark.parametrize("variant", ["voxcpm", "voxcpm2"])
def test_reference_resampling_matches_official_waveform(variant, monkeypatch):
    """Reference resampling must use the same kernel before VAE encoding."""
    waveform = np.sin(np.arange(97, dtype=np.float32) * 0.17)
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


def test_custom_prefill_publishes_attention_forward_context() -> None:
    """Direct prefill must publish the backend consumed by RadixAttention."""
    runner = object.__new__(VoxCPMModelRunner)
    backend = SimpleNamespace(init_forward_metadata=lambda batch: None)
    runner.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(attn_backend=backend)
    )
    expected = torch.ones(1, 4)

    def model_forward(**parameters):
        assert get_attn_backend() is backend
        return parameters["input_embeds"]

    runner.model = model_forward
    result = runner.forward_generation(
        SimpleNamespace(
            mrope_positions=None,
            positions=torch.tensor([0]),
            input_ids=torch.tensor([1]),
            moe_num_token_non_padded=None,
        ),
        input_embeds=expected,
        feat=torch.zeros(1, 2, 2),
        feat_mask=torch.tensor([False]),
        row_ids=torch.tensor([0]),
    )
    torch.testing.assert_close(result.logits_output, expected)


def test_replay_decode_publishes_context_without_generation() -> None:
    """KV-only decode must call the core model, not sampling or diffusion."""
    runner = object.__new__(VoxCPMModelRunner)
    backend = SimpleNamespace(init_forward_metadata=lambda batch: None)
    runner.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(attn_backend=backend)
    )
    expected = torch.ones(1, 4)
    observed = {}

    def model_forward(**parameters):
        assert get_attn_backend() is backend
        observed.update(parameters)
        return expected

    runner.model = model_forward
    batch = SimpleNamespace(
        input_ids=torch.tensor([0]),
        positions=torch.tensor([6]),
        mrope_positions=None,
        voxcpm_rows=torch.tensor([0]),
        moe_num_token_non_padded=None,
    )
    schedule = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True))
    result = runner.custom_replay_decode_forward(
        batch, schedule, [SimpleNamespace(request_id="request")]
    )
    assert result.logits_output is expected
    assert result.next_token_ids is None
    assert observed["input_embeds"] is None
    assert observed["feat"] is None
    assert observed["feat_mask"] is None
    torch.testing.assert_close(observed["row_ids"], torch.tensor([0]))


def test_prefill_slices_current_request_prefix_and_extend_fields() -> None:
    """Prefill must accept current Req ranges without retired prefix_indices fields."""
    runner = object.__new__(VoxCPMModelRunner)
    embedding = nn.Embedding(8, 4)
    runner.model = SimpleNamespace(get_input_embeddings=lambda: embedding)
    runner.request_states = {"request": SimpleNamespace(row=0, generated=[])}
    observed = {}

    def forward(batch, **parameters):
        observed.update(parameters)
        return parameters["input_embeds"]

    runner.forward_generation = forward
    request = SimpleNamespace(
        request_id="request",
        data=SimpleNamespace(
            req=SimpleNamespace(prefix_len=1, extend_len=2),
            input_ids=torch.tensor([1, 2, 3]),
            continue_token_id=0,
            feat=torch.zeros(3, 2, 2),
            feat_mask=torch.zeros(3, dtype=torch.bool),
        ),
    )
    result = runner.custom_prefill_forward(
        SimpleNamespace(input_ids=torch.tensor([2, 3])), None, [request]
    )
    torch.testing.assert_close(result, embedding(torch.tensor([2, 3])))
    assert observed["feat"].shape == (2, 2, 2)
    assert observed["row_ids"].tolist() == [0]


def test_reprefill_replays_generated_latents_with_audio_mask():
    """Retraction must replay generated patches as audio, not placeholder text tokens."""
    runner = object.__new__(VoxCPMModelRunner)
    embedding = nn.Embedding(8, 4)
    runner.model = SimpleNamespace(get_input_embeddings=lambda: embedding)
    generated = [torch.full((2, 2), 3.0), torch.full((2, 2), 7.0)]
    runner.request_states = {"request": RequestRuntime(row=0, generated=generated)}
    captured = {}

    def forward(batch, **parameters):
        captured.update(parameters)
        return parameters["input_embeds"]

    runner.forward_generation = forward
    request = SimpleNamespace(
        request_id="request",
        data=SimpleNamespace(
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


def test_cjk_multichar_tokens_are_split():
    assert CJKSplitTokenizer(StubTokenizer()).encode("你好") == [8, 9]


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
    [("voxcpm", 2, 3), ("voxcpm", 4, 3), ("voxcpm2", 4, 4), ("voxcpm2", 4, 1)],
)
def test_continuation_context_counts_patches_not_fixed_frames(
    variant, patch_size, prefix_patches
):
    """V1.5 context must retain two full patches rather than the V1.0 frame count."""
    latents = torch.arange(4 * patch_size * 3, dtype=torch.float32).reshape(
        4, patch_size, 3
    )
    _, _, _, context = build_prompt_tensors(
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
    if prefix_patches == 1:
        assert context is None
    else:
        torch.testing.assert_close(
            context, latents[-(prefix_patches - 1) :].reshape(-1, 3)
        )


def test_continuation_retains_version_decode_history():
    latents = torch.arange(16 * 3, dtype=torch.float32).reshape(4, 4, 3)
    ids, _, mask, context = build_prompt_tensors(
        variant="voxcpm2",
        tokenizer=CJKSplitTokenizer(StubTokenizer()),
        target_text="x",
        reference_text="x",
        reference_mode="continuation",
        reference_latents=latents,
        patch_size=4,
        feat_dim=3,
    )
    assert len(ids) == len(mask) == 7
    assert context.shape == (12, 3)
    torch.testing.assert_close(context, latents.reshape(-1, 3)[-12:])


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


@pytest.mark.parametrize("retain_feedback", [False, True])
def test_request_noise_matches_continuous_seed_stream_across_batch_changes(
    retain_feedback,
):
    """Seeded requests must advance independent official-style random streams."""
    runner = object.__new__(VoxCPMModelRunner)
    runner.supports_kv_replay = retain_feedback
    runner.request_states = {
        "first": RequestRuntime(row=0),
        "second": RequestRuntime(row=1),
    }
    pool = SimpleNamespace(
        temperature=torch.ones(3),
        cfg_value=torch.ones(3),
        done=torch.zeros(3, dtype=torch.bool),
        padding_row=2,
        feedback=torch.arange(12, dtype=torch.float32).reshape(3, 4),
    )
    runner.model = SimpleNamespace(
        model=SimpleNamespace(
            state_pool=pool, feat_dim=2, patch_size=2, request_local_numerics=True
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
                generation_steps=0,
                state=SimpleNamespace(
                    generation_kwargs={"seed": 7, "min_len": 2, "max_new_tokens": 10}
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
    runner.generate_step(result, requests)
    runner.generate_step(result, requests[:1])
    generator = torch.Generator().manual_seed(7)
    expected_first = torch.randn(2, 2, generator=generator)
    expected_second = torch.randn(2, 2, generator=generator)
    torch.testing.assert_close(captured[0][0], expected_first, rtol=0, atol=0)
    torch.testing.assert_close(captured[0][1], expected_first, rtol=0, atol=0)
    torch.testing.assert_close(captured[1][0], expected_second, rtol=0, atol=0)
    if retain_feedback:
        first = runner.request_states["first"].generated_feedback
        second = runner.request_states["second"].generated_feedback
        assert len(first) == 2 and len(second) == 1
        assert torch.equal(first[0], pool.feedback[0])
        assert torch.equal(second[0], pool.feedback[1])
        pool.feedback.zero_()
        assert first[0].count_nonzero() > 0
        assert second[0].count_nonzero() > 0
    else:
        assert not runner.request_states["first"].generated_feedback
        assert not runner.request_states["second"].generated_feedback


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        conv = CausalConv1d(1, 1, 3, padding=1, bias=False)
        nn.init.constant_(conv.weight, 1.0)
        self.decoder = nn.Sequential(conv)

    def decode(self, latents):
        return self.decoder(latents)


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


@pytest.mark.parametrize("request_local_numerics", [False, True])
@pytest.mark.parametrize("decode_policy", ["stateful", "window"])
def test_streaming_vae_history_survives_reused_input_and_batch_reordering(
    request_local_numerics: bool, decode_policy: str
) -> None:
    """Overwriting caller buffers must not alter either stream's causal history."""
    vae = TinyDecoder()
    transpose = CausalTransposeConv1d(1, 1, 4, stride=2, padding=1, bias=False)
    nn.init.constant_(transpose.weight, 1.0)
    vae.decoder.append(transpose)
    decoder = BatchedStreamingVAEDecoder(vae, CausalConv1d, CausalTransposeConv1d)
    decoder.request_local_numerics = request_local_numerics
    decoder.decode_policy = decode_policy
    control_vae = TinyDecoder()
    control_transpose = CausalTransposeConv1d(1, 1, 4, stride=2, padding=1, bias=False)
    nn.init.constant_(control_transpose.weight, 1.0)
    control_vae.decoder.append(control_transpose)
    control = BatchedStreamingVAEDecoder(
        control_vae, CausalConv1d, CausalTransposeConv1d
    )
    control.request_local_numerics = request_local_numerics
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


def test_request_local_vae_rolls_back_all_rows_after_later_failure(monkeypatch) -> None:
    """A later stream failure must undo earlier stream and reference-context progress."""
    vae = TinyDecoder()
    decoder = BatchedStreamingVAEDecoder(vae, CausalConv1d, CausalTransposeConv1d)
    decoder.request_local_numerics = True
    control = BatchedStreamingVAEDecoder(
        TinyDecoder(), CausalConv1d, CausalTransposeConv1d
    )
    control.request_local_numerics = True
    prefix = torch.tensor([[[1.0, 2.0]]])
    decoder.decode_chunks(prefix, ["existing"])
    control.decode_chunks(prefix, ["existing"])
    original_forward = vae.decoder.forward

    def fail_after_state_update(latents: torch.Tensor) -> torch.Tensor:
        output = original_forward(latents)
        if torch.equal(latents, torch.full_like(latents, 9)):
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


def test_runner_reset_releases_request_and_decoder_state():
    released = []
    model_resets = []
    runner = object.__new__(VoxCPMModelRunner)
    runtime = RequestRuntime(row=0, generated_feedback=[torch.ones(4)])
    retained_feedback = weakref.ref(runtime.generated_feedback[0])
    runner.request_states = {"request": runtime}
    del runtime
    runner.streaming_decoder = SimpleNamespace(release=released.append)
    runner.model = SimpleNamespace(reset_request=model_resets.append)

    runner.reset_request("request")
    runner.reset_request("request")

    assert runner.request_states == {}
    assert released == ["request", "request"]
    assert model_resets == ["request", "request"]
    assert retained_feedback() is None


def test_async_lookahead_rejects_custom_steps_from_current_request_data():
    """Custom CFM steps must disable lookahead using current request bindings."""
    runner = object.__new__(VoxCPMModelRunner)
    runner.vae_decode_patch_count = 1
    runner.model = SimpleNamespace(
        diffusion_graph_max_bs=2,
        model=SimpleNamespace(feat_decoder=SimpleNamespace(inference_timesteps=10)),
    )
    request = SimpleNamespace(
        omni_data=SimpleNamespace(
            state=SimpleNamespace(generation_kwargs={"inference_timesteps": 4})
        )
    )
    assert runner.lookahead_eligible(SimpleNamespace(reqs=[request])) is False


def test_async_decode_launch_uses_shared_host_staging_interface():
    """Async decode must use the current base runner's host-staging method."""
    runner = object.__new__(VoxCPMModelRunner)
    requests = [SimpleNamespace(request_id="request")]
    latents = torch.ones(1, 2, 3)
    stop_flags = torch.zeros(1, dtype=torch.long)
    staging = torch.arange(8, dtype=torch.float32).reshape(1, 8)
    host_buffer = torch.empty_like(staging)

    def generate_step(result, requests, *, rows):
        return {"latents": latents, "stop_flag": stop_flags}, [1]

    def decode_pack_gpu(*, latents, stop_flags, requests):
        return staging, (2, 3), 1

    def next_host_staging(shape, dtype):
        assert shape == staging.shape
        assert dtype == staging.dtype
        return host_buffer

    runner.generate_step = generate_step
    runner.decode_pack_gpu = decode_pack_gpu
    runner.next_host_staging = next_host_staging
    launched = runner.post_decode_launch(
        SimpleNamespace(), SimpleNamespace(voxcpm_rows=torch.tensor([0])), requests
    )

    assert launched is not None
    torch.testing.assert_close(launched.host_buffer, staging)
    assert launched.latent_shape == (2, 3)
    assert launched.audio_width == 1
    assert launched.step_counts == [1]


def test_async_lookahead_routes_done_rows_to_padding_and_trims_input():
    runner = object.__new__(VoxCPMModelRunner)
    runner.request_states = {
        "done": SimpleNamespace(row=0),
        "active": SimpleNamespace(row=1),
    }
    pool = SimpleNamespace(
        done=torch.tensor([True, False, False]),
        padding_row=2,
    )
    runner.model = SimpleNamespace(model=SimpleNamespace(state_pool=pool))
    forward_batch = SimpleNamespace(input_ids=torch.tensor([9, 9, 9, 9]))
    requests = [
        SimpleNamespace(request_id="done"),
        SimpleNamespace(request_id="active"),
    ]

    runner.before_decode(
        forward_batch,
        schedule_batch=None,
        requests=requests,
        is_lookahead=True,
    )

    assert forward_batch.input_ids.tolist() == [2, 1]
    assert forward_batch.voxcpm_rows.tolist() == [2, 1]


def test_async_collection_preserves_mixed_finish_rows_and_flushes_tail() -> None:
    """Filtering completed rows must preserve each remaining audio and stop boundary."""
    runner = object.__new__(VoxCPMModelRunner)
    runner.request_states = {
        request_id: RequestRuntime(row=index)
        for index, request_id in enumerate(("finished", "stop", "length"))
    }
    emitted = {}
    runner.emit_audio = lambda request_id, chunks: emitted.update(
        {request_id: torch.cat(chunks).clone()}
    )
    requests = []
    for request_id, maximum_tokens in (("finished", 10), ("stop", 10), ("length", 2)):
        data = SimpleNamespace(
            req=SimpleNamespace(finished=lambda: False, is_retracted=False),
            state=SimpleNamespace(
                generation_kwargs={
                    "min_len": 2,
                    "max_new_tokens": maximum_tokens,
                    "streaming_prefix_len": 8,
                }
            ),
            generated_latents=[],
            generated_audio=[],
            stop_step=None,
            finish_kind=None,
            is_streaming=True,
        )
        requests.append(SimpleNamespace(request_id=request_id, data=data))
    requests[0].data.req.finished = lambda: True
    packed_cpu = torch.tensor([[99.0, 99.0, 1.0], [4.0, 40.0, 1.0], [2.0, 20.0, 0.0]])
    launch = SimpleNamespace(
        host_buffer=packed_cpu,
        latent_shape=(1, 1),
        audio_width=1,
        step_counts=[99, 4, 2],
    )

    runner.post_decode_resolve(launch, None, None, None, requests)
    packed_cpu.fill_(-1)

    assert requests[0].data.generated_latents == []
    assert requests[0].data.generated_audio == []
    assert requests[1].data.finish_kind == "stop"
    assert requests[1].data.stop_step == 3
    assert requests[2].data.finish_kind == "length"
    assert requests[2].data.stop_step is None
    for request_id, expected_latent, expected_audio in (
        ("stop", 4.0, 40.0),
        ("length", 2.0, 20.0),
    ):
        runtime = runner.request_states[request_id]
        assert runtime.generated[0].item() == expected_latent
        assert runtime.audio[0].item() == expected_audio
        assert emitted[request_id].tolist() == [expected_audio]
        assert runtime.stream_pending == []


def test_runner_reuses_packed_collect_staging():
    runner = object.__new__(VoxCPMModelRunner)
    runner.model = SimpleNamespace(
        model=SimpleNamespace(state_pool=SimpleNamespace(capacity=4), patch_size=1)
    )
    runner.request_states = {
        rid: SimpleNamespace(decoder_initialized=False) for rid in ("first", "second")
    }
    runner.collect_device_staging = None
    runner.vae = SimpleNamespace(decoder_chunk_size=1)
    runner.streaming_decoder = SimpleNamespace(
        decode_chunks=lambda latents, request_ids, contexts, **metadata: torch.tensor(
            [[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]]
        )
    )
    requests = [
        SimpleNamespace(
            request_id=rid,
            data=SimpleNamespace(
                initial_decode_context=None,
                state=SimpleNamespace(generation_kwargs={"streaming_prefix_len": 1}),
            ),
        )
        for rid in ("first", "second")
    ]

    first, latent_shape, audio_width = runner.decode_pack_gpu(
        latents=torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]]),
        stop_flags=torch.tensor([0, 1]),
        requests=requests,
    )
    staging_ptr = runner.collect_device_staging.data_ptr()
    second, _, _ = runner.decode_pack_gpu(
        latents=torch.tensor([[[5.0, 6.0]], [[7.0, 8.0]]]),
        stop_flags=torch.tensor([1, 0]),
        requests=requests,
    )

    assert latent_shape == (1, 2)
    assert audio_width == 3
    assert runner.collect_device_staging.data_ptr() == staging_ptr
    assert first.data_ptr() == second.data_ptr()
    assert second.tolist() == [
        [5.0, 6.0, 10.0, 11.0, 12.0, 1.0],
        [7.0, 8.0, 20.0, 21.0, 22.0, 0.0],
    ]


@pytest.mark.parametrize("minimum_length", [0, 2])
def test_stop_uses_official_zero_based_step_boundary(minimum_length):
    """An asserted stop cannot finish before index i strictly exceeds min_len."""
    runner = object.__new__(VoxCPMModelRunner)
    runner.model = SimpleNamespace(
        model=SimpleNamespace(state_pool=SimpleNamespace(capacity=1), patch_size=1)
    )
    runner.request_states = {"request": RequestRuntime(row=0)}
    runner.latent_collect_staging = None
    runner.vae = SimpleNamespace(decoder_chunk_size=1)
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


def test_runner_buffers_three_vae_patches_and_flushes_on_stop():
    decode_inputs = []

    def decode_chunks(latents, request_ids, contexts, **metadata):
        decode_inputs.append((latents.clone(), request_ids, contexts))
        return latents.squeeze(1)

    runner = object.__new__(VoxCPMModelRunner)
    runner.model = SimpleNamespace(
        model=SimpleNamespace(state_pool=SimpleNamespace(capacity=4), patch_size=1)
    )
    runner.request_states = {"request": RequestRuntime(row=0)}
    runner.latent_collect_staging = None
    runner.vae = SimpleNamespace(decoder_chunk_size=1)
    runner.vae_decode_patch_count = 3
    runner.streaming_decoder = SimpleNamespace(decode_chunks=decode_chunks)
    data = SimpleNamespace(
        initial_decode_context=None,
        state=SimpleNamespace(
            generation_kwargs={
                "min_len": 0,
                "max_new_tokens": 10,
                "streaming_prefix_len": 1,
            }
        ),
        generated_latents=[],
        generated_audio=[],
        stop_step=None,
        finish_kind=None,
        is_streaming=False,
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

    assert len(decode_inputs) == 1
    assert decode_inputs[0][0].tolist() == [[[1.0, 2.0, 3.0]]]
    assert len(data.generated_latents) == 3
    assert data.generated_audio[0].tolist() == [1.0, 2.0, 3.0]

    runner.decode_and_collect_buffered(
        latents=torch.tensor([[[4.0]]]),
        stop_flags=torch.tensor([1]),
        step_counts=[4],
        requests=[request],
    )

    assert len(decode_inputs) == 2
    assert decode_inputs[1][0].tolist() == [[[4.0]]]
    assert data.generated_audio[1].tolist() == [4.0]
    assert data.stop_step == 3
    assert data.finish_kind == "stop"


def test_runner_passes_mixed_cfm_step_counts_without_global_mutation():
    captured = {}

    class _Model:
        def generate_batch(self, hidden, rows, **kwargs):
            captured.update(kwargs)
            return {
                "latents": hidden.new_zeros((2, 1, 1)),
                "stop_flag": torch.zeros(2, dtype=torch.long),
            }

    runner = object.__new__(VoxCPMModelRunner)
    runner.model = _Model()
    requests = [
        SimpleNamespace(
            data=SimpleNamespace(
                state=SimpleNamespace(generation_kwargs={"inference_timesteps": steps})
            )
        )
        for steps in (2, 5)
    ]
    output = runner.generate_grouped(
        hidden=torch.ones(2, 3),
        rows=torch.tensor([0, 1]),
        temperatures=torch.ones(2),
        cfg_values=torch.ones(2),
        noise=torch.ones(2, 1, 1),
        requests=requests,
    )

    assert output["latents"].shape == (2, 1, 1)
    assert captured["inference_timesteps"].tolist() == [2, 5]


def test_runner_uses_diffusion_graph_for_default_step_count():
    captured = {}

    class _Model:
        model = SimpleNamespace(feat_decoder=SimpleNamespace(inference_timesteps=10))
        diffusion_graph_max_bs = 8

        def generate_batch_graphed(self, hidden, rows, **kwargs):
            captured.update(kwargs)
            return {
                "latents": hidden.new_zeros((2, 1, 1)),
                "stop_flag": torch.zeros(2, dtype=torch.long),
            }

        def generate_batch(self, *_args, **_kwargs):
            raise AssertionError("default step count should use the diffusion graph")

    runner = object.__new__(VoxCPMModelRunner)
    runner.model = _Model()
    requests = [
        SimpleNamespace(
            data=SimpleNamespace(
                state=SimpleNamespace(generation_kwargs={"inference_timesteps": 10})
            )
        )
        for _ in range(2)
    ]
    output = runner.generate_grouped(
        hidden=torch.ones(2, 3),
        rows=torch.tensor([0, 1]),
        temperatures=torch.ones(2),
        cfg_values=torch.ones(2),
        noise=torch.ones(2, 1, 1),
        requests=requests,
    )

    assert output["latents"].shape == (2, 1, 1)
    assert captured["z_noise"].shape == (2, 1, 1)
