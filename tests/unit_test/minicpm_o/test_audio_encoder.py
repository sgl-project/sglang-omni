# SPDX-License-Identifier: Apache-2.0
"""Tests for the native MiniCPM-o audio encoder.

The golden-parity test compares the native encoder against the checkpoint's
remote-code MiniCPMWhisperEncoder on shared random weights, so it needs a
checkpoint directory with the remote modeling files (weights not required).
Set MINICPMO_CHECKPOINT or place MiniCPM-o-4_6 / MiniCPM-o-4_5 in the repo
root; the test skips otherwise.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.models.minicpm_o import stages
from sglang_omni.models.minicpm_o.audio_encoder_batching import (
    batch_audio_encoder_payloads,
)
from sglang_omni.models.minicpm_o.components.audio_encoder import (
    MiniCPMOAudioEncoder,
    MultiModalProjector,
    StreamingAudioChunk,
    chunked_causal_mask,
    feature_lens_after_pooling,
    fuse_qkv,
    min_mel_frames,
)
from sglang_omni.models.minicpm_o.components.whisper_encoder import (
    AudioEncoderState,
    MiniCPMWhisperEncoder,
)
from sglang_omni.models.minicpm_o.config import (
    MiniCPMOPipelineConfig,
    MiniCPMOSpeechPipelineConfig,
)
from sglang_omni.models.minicpm_o.payload_types import MiniCPMOPipelineState
from sglang_omni.models.minicpm_o.stages import create_encoder_executor
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.stage_cache import StageOutputCache
from tests.unit_test.fixtures.accelerator import require_device_streams
from tests.unit_test.fixtures.pipeline_fakes import make_stage_payload

REPO_ROOT = Path(__file__).resolve().parents[3]


def checkpoint_dir() -> Path | None:
    env = os.environ.get("MINICPMO_CHECKPOINT")
    candidates = [Path(env)] if env else []
    candidates += [REPO_ROOT / "MiniCPM-o-4_6", REPO_ROOT / "MiniCPM-o-4_5"]
    for path in candidates:
        if (path / "modeling_minicpmo.py").exists():
            return path
    return None


def small_whisper_config():
    from transformers import WhisperConfig

    return WhisperConfig(
        num_mel_bins=80,
        d_model=64,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=256,
        max_source_positions=1500,
        activation_function="gelu",
    )


def native_state_from_hf(encoder: torch.nn.Module) -> dict[str, torch.Tensor]:
    return fuse_qkv(dict(encoder.state_dict()))


def build_remote_encoder(checkpoint: Path, config):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    remote_cls = get_class_from_dynamic_module(
        "modeling_minicpmo.MiniCPMWhisperEncoder", str(checkpoint)
    )
    config._attn_implementation = "sdpa"  # noqa: leading-underscore  # production name
    remote = remote_cls(config).eval()
    # transformers v5 attention returns (out, weights); the remote layer
    # unpacks a v4-era 3-tuple. Pad the return for the golden run.
    for layer in remote.layers:
        attn = layer.self_attn
        orig_forward = attn.forward

        def forward(*args, _orig=orig_forward, **kwargs):
            out = _orig(*args, **kwargs)
            if isinstance(out, tuple) and len(out) == 2:
                return (*out, None)
            return out

        attn.forward = forward
    return remote


@pytest.mark.parametrize("lens", [[3000, 2000, 137], [700]])
def test_golden_parity_vs_remote_code(lens: list[int]) -> None:
    checkpoint = checkpoint_dir()
    if checkpoint is None:
        pytest.skip("no MiniCPM-o checkpoint with remote modeling files")

    torch.manual_seed(0)
    config = small_whisper_config()
    remote = build_remote_encoder(checkpoint, config)

    native = MiniCPMWhisperEncoder(config).eval()
    native.load_state_dict(native_state_from_hf(remote), strict=True)

    batch = len(lens)
    max_mel = max(lens)
    mel = torch.randn(batch, config.num_mel_bins, max_mel)
    for i, length in enumerate(lens):
        mel[i, :, length:] = 0.0
    feat_lens = torch.tensor(lens)

    max_seq_len = (max_mel - 1) // 2 + 1
    # chunk spanning frame boundaries: audio_chunk_length=1s → 50 frames
    chunk = 50
    seq_range = torch.arange(max_seq_len)
    valid = seq_range[None, :] < ((feat_lens - 1) // 2 + 1)[:, None]
    allowed = (
        chunked_causal_mask(max_seq_len, chunk, torch.device("cpu"))[None]
        & valid[:, None, :]
    )

    # Remote path: additive -inf mask, output_hidden_states, last hidden state.
    remote_mask = torch.zeros(batch, 1, max_seq_len, max_seq_len)
    remote_mask[~allowed.unsqueeze(1).expand(batch, 1, max_seq_len, max_seq_len)] = (
        float("-inf")
    )
    with torch.no_grad():
        golden = remote(
            mel, attention_mask=remote_mask, output_hidden_states=True
        ).hidden_states[-1]

    native_mask = torch.where(allowed, 0.0, -1e9).unsqueeze(1)
    with torch.no_grad():
        got = native(mel, native_mask)

    for i, length in enumerate(lens):
        valid_frames = (length - 1) // 2 + 1
        torch.testing.assert_close(
            got[i, :valid_frames], golden[i, :valid_frames], rtol=1e-4, atol=1e-4
        )


def tiny_audio_encoder(pool_step: int = 2) -> MiniCPMOAudioEncoder:
    """A MiniCPMOAudioEncoder with random weights and no checkpoint I/O."""
    torch.manual_seed(0)
    config = small_whisper_config()
    encoder = object.__new__(MiniCPMOAudioEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.device = torch.device("cpu")
    encoder.dtype = torch.float32
    encoder.apm = MiniCPMWhisperEncoder(config)
    encoder.audio_projection_layer = MultiModalProjector(
        in_dim=config.d_model, out_dim=16
    )
    encoder.audio_pool_step = pool_step
    encoder.audio_avg_pooler = torch.nn.AvgPool1d(pool_step, stride=pool_step)
    encoder.chunk_num_frame = 50
    encoder.chunk_mask_cache = None
    encoder.graph_runner = None
    return encoder


@pytest.mark.parametrize("padding", ["random", "nan"])
def test_padding_content_does_not_change_valid_output(padding: str) -> None:
    """Padding must affect neither valid embeddings nor the caller's input."""
    encoder = tiny_audio_encoder()
    short_len, long_len = 137, 3000

    torch.manual_seed(1)
    short_mel = torch.randn(80, short_len)
    long_mel = torch.randn(80, long_len)

    padded_mel = torch.zeros(2, 80, long_len)
    padded_mel[0, :, :long_len] = long_mel
    padded_mel[1, :, :short_len] = short_mel
    lens = torch.tensor([long_len, short_len])

    with torch.no_grad():
        clean = encoder(audio_features=padded_mel, audio_feature_lens=lens)

        torch.manual_seed(2)
        polluted_mel = padded_mel.clone()
        polluted_mel[1, :, short_len:] = (
            torch.randn(80, long_len - short_len) if padding == "random" else torch.nan
        )
        original_mel = polluted_mel.clone()
        polluted = encoder(audio_features=polluted_mel, audio_feature_lens=lens)

    torch.testing.assert_close(
        polluted_mel, original_mel, rtol=0, atol=0, equal_nan=True
    )
    pooled_short = int(
        feature_lens_after_pooling(torch.tensor([short_len]), encoder.audio_pool_step)
    )
    # Rows are emitted in chunk order with each chunk trimmed to its pooled
    # length, so the short row sits at the end of the flattened output.
    torch.testing.assert_close(
        polluted["audio_embeds"][-pooled_short:],
        clean["audio_embeds"][-pooled_short:],
        rtol=0,
        atol=0,
    )


def test_short_audio_is_rejected_before_pooling() -> None:
    """A clip too short for one pooling window must raise a typed error."""
    pool_step = 5
    encoder = tiny_audio_encoder(pool_step=pool_step)
    too_short = min_mel_frames(pool_step) - 1
    mel = torch.randn(1, 80, too_short).to(encoder.dtype)
    lens = torch.tensor([too_short])

    with pytest.raises(ValueError, match="accepts audio up to"):
        with torch.no_grad():
            encoder(audio_features=mel, audio_feature_lens=lens)


def test_sub_pooling_tail_keeps_long_audio_embeddings() -> None:
    """A partial final segment contributes no tokens without rejecting its clip."""
    encoder = tiny_audio_encoder(pool_step=5)
    mel = torch.randn(2, 80, 3000)
    mel[1, :, 5:] = 0

    expected = encoder(audio_features=mel[:1], audio_feature_lens=torch.tensor([3000]))[
        "audio_embeds"
    ]
    actual = encoder(audio_features=mel, audio_feature_lens=torch.tensor([3000, 5]))[
        "audio_embeds"
    ]

    assert actual.shape == (300, 16)
    torch.testing.assert_close(actual, expected)


def test_minimum_length_audio_still_encodes() -> None:
    """The shortest accepted clip yields exactly one pooled frame."""
    pool_step = 5
    encoder = tiny_audio_encoder(pool_step=pool_step)
    shortest = min_mel_frames(pool_step)
    mel = torch.randn(1, 80, shortest).to(encoder.dtype)
    lens = torch.tensor([shortest])

    with torch.no_grad():
        out = encoder(audio_features=mel, audio_feature_lens=lens)

    assert out["audio_embeds"].shape[0] == 1


STREAMING_MEL_FRAMES = 104


def random_history(length: int, generator: torch.Generator) -> AudioEncoderState | None:
    """A session's attention history of the given length, or none for a new session."""
    config = small_whisper_config()
    head_dim = config.d_model // config.encoder_attention_heads
    if length == 0:
        return None
    else:
        return AudioEncoderState(
            key_value_states=torch.randn(
                (
                    config.encoder_layers,
                    2,
                    1,
                    config.encoder_attention_heads,
                    length,
                    head_dim,
                ),
                generator=generator,
            )
        )


@pytest.mark.parametrize(
    "history_lengths",
    [(300,), (0, 50, 200), (0, 0, 0), (1480, 100, 0)],
    ids=["single", "staggered", "all_empty", "reset_in_batch"],
)
def test_batched_streaming_matches_each_session_alone(
    history_lengths: tuple[int, ...],
) -> None:
    """Each session in a batch gets its own result and owns exactly its own history."""
    encoder = tiny_audio_encoder()
    generator = torch.Generator().manual_seed(1)
    chunks = [
        StreamingAudioChunk(
            audio_features=torch.randn(
                1, 80, STREAMING_MEL_FRAMES, generator=generator
            ),
            state=random_history(length, generator),
            prefix_extra_frames=2,
            suffix_extra_frames=2,
        )
        for length in history_lengths
    ]
    batch_chunks = [dataclasses.replace(chunk) for chunk in chunks]
    batched = encoder.forward_streaming_batch(batch_chunks)
    assert all(chunk.state is None for chunk in batch_chunks)
    for chunk, (embeds, state) in zip(chunks, batched, strict=True):
        [(alone_embeds, alone_state)] = encoder.forward_streaming_batch([chunk])
        torch.testing.assert_close(embeds, alone_embeds, rtol=1e-5, atol=1e-5)
        assert state.past_length == alone_state.past_length
        torch.testing.assert_close(
            state.key_value_states,
            alone_state.key_value_states,
            rtol=1e-5,
            atol=1e-5,
        )
        assert (
            state.key_value_states.untyped_storage().nbytes()
            == state.key_value_states.nbytes
        )


def audio_payload(
    request_id: str,
    audio_features: torch.Tensor,
    audio_feature_lengths: torch.Tensor,
    *,
    cache_key: str | None,
) -> StagePayload:
    state = MiniCPMOPipelineState(
        encoder_inputs={
            "audio_encoder": {
                "audio_features": audio_features,
                "audio_feature_lens": audio_feature_lengths,
                "cache_key": cache_key,
            }
        }
    )
    return make_stage_payload(state.to_dict(), request_id=request_id, inputs={})


def test_cross_request_batch_routes_results_and_errors() -> None:
    """Duplicate requests share an encoding, while a too-short neighbor fails independently."""
    encoder = Mock()
    encoder.audio_pool_step = 5
    encoder.return_value = {
        "audio_embeds": torch.tensor([[1.0, 2.0], [3.0, 4.0], [7.0, 8.0]])
    }
    cache = StageOutputCache(cache_device="cpu")
    short_features = torch.ones(1, 80, 8)
    long_features = torch.ones(2, 80, 19)
    other_features = torch.full((1, 80, 11), 2.0)
    payloads = [
        audio_payload(
            "leader", long_features, torch.tensor([19, 5]), cache_key="shared"
        ),
        audio_payload(
            "follower", long_features, torch.tensor([19, 5]), cache_key="shared"
        ),
        audio_payload("short", short_features, torch.tensor([8]), cache_key="short"),
        audio_payload("other", other_features, torch.tensor([11]), cache_key="other"),
    ]

    leader, follower, short, other = batch_audio_encoder_payloads(
        payloads, encoder=encoder, cache=cache
    )

    assert isinstance(short, ValueError)
    assert cache.get("short") is None
    assert [leader.request_id, follower.request_id, other.request_id] == [
        "leader",
        "follower",
        "other",
    ]
    encoder_call_kwargs = encoder.call_args.kwargs
    assert encoder_call_kwargs["audio_features"].shape == (3, 80, 19)
    assert torch.equal(
        encoder_call_kwargs["audio_features"][2, :, :11], other_features[0]
    )
    # note (wirybeaver): the leader's second chunk has 5 valid frames but shares the first chunk's 19-frame tensor width.
    assert torch.equal(
        encoder_call_kwargs["audio_feature_lens"], torch.tensor([19, 5, 11])
    )
    assert torch.equal(
        encoder_call_kwargs["original_mel_frame_counts"], torch.tensor([19, 19, 11])
    )

    leader_embeddings, follower_embeddings, other_embeddings = (
        payload.data["encoder_outs"]["audio_encoder"]["audio_embeds"]
        for payload in (leader, follower, other)
    )
    assert torch.equal(leader_embeddings, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    assert torch.equal(follower_embeddings, leader_embeddings)
    assert torch.equal(other_embeddings, torch.tensor([[7.0, 8.0]]))

    cached = batch_audio_encoder_payloads(
        [
            audio_payload(
                "cached-again", long_features, torch.tensor([19, 5]), cache_key="shared"
            )
        ],
        encoder=encoder,
        cache=cache,
    )
    encoder.assert_called_once()
    assert torch.equal(
        cached[0].data["encoder_outs"]["audio_encoder"]["audio_embeds"],
        leader_embeddings,
    )


def test_audio_batch_budget_accounts_for_padding() -> None:
    """The third request would bring nine chunks from 11,200 input frames to 27,000 after padding."""
    scheduler = create_encoder_executor(
        tiny_audio_encoder(),
        stage_name="audio_encoder",
        max_batch_size=8,
        max_batch_wait_ms=0,
        max_batch_mel_frames=24000,
    )
    messages = [
        IncomingMessage(
            request_id=request_id,
            type="new_request",
            data=audio_payload(
                request_id,
                torch.empty(chunk_count, 80, mel_frames),
                torch.full((chunk_count,), mel_frames),
                cache_key=None,
            ),
        )
        for request_id, chunk_count, mel_frames in (
            ("long", 3, 3000),
            ("short", 4, 300),
            ("deferred", 2, 500),
        )
    ]
    for message in messages[1:]:
        scheduler.enqueue(message)

    batch = scheduler.collect_batch(messages[0])

    assert [message.request_id for message in batch] == ["long", "short"]


def test_encoder_without_device_graphs_stays_eager() -> None:
    encoder = tiny_audio_encoder()
    torch.manual_seed(1)
    mel = torch.randn(2, 80, 700)
    lens = torch.tensor([700, 333])
    with torch.no_grad():
        eager = encoder(audio_features=mel, audio_feature_lens=lens)
    encoder.enable_cuda_graphs(max_batch_size=4, max_batch_mel_frames=None)
    assert encoder.graph_runner.captured_buckets == ()
    with torch.no_grad():
        result = encoder(audio_features=mel, audio_feature_lens=lens)
    torch.testing.assert_close(
        result["audio_embeds"], eager["audio_embeds"], rtol=0, atol=0
    )


def graph_audio_encoder(
    device: torch.device, max_batch_size: int
) -> tuple[MiniCPMOAudioEncoder, MiniCPMOAudioEncoder]:
    """A graph-enabled tiny encoder and an eager copy with the same weights."""
    encoder = tiny_audio_encoder().to(device)
    encoder.device = device
    eager = tiny_audio_encoder().to(device)
    eager.device = device
    encoder.enable_cuda_graphs(
        max_batch_size=max_batch_size, max_batch_mel_frames=max_batch_size * 1500
    )
    return encoder, eager


def eager_forward_is_an_error() -> Mock:
    """Stand in for encode_padded after capture, so only a graph replay can produce the output."""
    return Mock(side_effect=AssertionError("the encoder ran eager"))


@pytest.mark.accelerator
def test_graph_replay_matches_eager_on_padded_mixed_lengths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = require_device_streams()
    encoder, eager = graph_audio_encoder(device, max_batch_size=4)
    torch.manual_seed(3)
    lens = torch.tensor([1234, 1000, 99])
    mel = torch.randn(3, 80, 1234, device=device)
    mel[2, :, 99:] = torch.nan
    counts = torch.tensor([1234, 1001, 100])
    monkeypatch.setattr(encoder, "encode_padded", eager_forward_is_an_error())

    with torch.no_grad():
        graph_out = encoder(
            audio_features=mel,
            audio_feature_lens=lens,
            original_mel_frame_counts=counts,
        )
        reference = eager(
            audio_features=mel,
            audio_feature_lens=lens,
            original_mel_frame_counts=counts,
        )
    assert graph_out["audio_embeds"].shape == reference["audio_embeds"].shape
    torch.testing.assert_close(
        graph_out["audio_embeds"], reference["audio_embeds"], rtol=1e-4, atol=1e-4
    )


@pytest.mark.accelerator
def test_graph_replay_matches_eager_without_frame_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = require_device_streams()
    encoder, eager = graph_audio_encoder(device, max_batch_size=4)
    torch.manual_seed(5)
    # note (Jiaxuan Huang): 1235 frames make conv2's last kept window read one frame past the audio, so a wrong inferred frame count changes the output.
    lens = torch.tensor([1235])
    mel = torch.randn(1, 80, 1235, device=device)
    monkeypatch.setattr(encoder, "encode_padded", eager_forward_is_an_error())

    with torch.no_grad():
        graph_out = encoder(audio_features=mel, audio_feature_lens=lens)
        reference = eager(audio_features=mel, audio_feature_lens=lens)
    assert graph_out["audio_embeds"].shape == reference["audio_embeds"].shape
    torch.testing.assert_close(
        graph_out["audio_embeds"], reference["audio_embeds"], rtol=1e-4, atol=1e-4
    )


@pytest.mark.accelerator
def test_batches_outside_the_frame_budget_or_row_buckets_stay_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = require_device_streams()
    encoder, eager = graph_audio_encoder(device, max_batch_size=2)
    eager_forward = Mock(wraps=encoder.encode_padded)
    monkeypatch.setattr(encoder, "encode_padded", eager_forward)
    torch.manual_seed(4)
    over_budget = torch.randn(2, 80, 3000, device=device)
    too_many_rows = torch.randn(3, 80, 400, device=device)
    for mel in (over_budget, too_many_rows):
        lens = torch.full((mel.shape[0],), mel.shape[-1])
        eager_forward.reset_mock()
        with torch.no_grad():
            result = encoder(audio_features=mel, audio_feature_lens=lens)
        eager_forward.assert_called_once()
        with torch.no_grad():
            reference = eager(audio_features=mel, audio_feature_lens=lens)
        torch.testing.assert_close(
            result["audio_embeds"], reference["audio_embeds"], rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "config_cls", [MiniCPMOPipelineConfig, MiniCPMOSpeechPipelineConfig]
)
@pytest.mark.parametrize(
    ("is_cuda", "device", "default"),
    [(True, "cuda", True), (True, "cpu", False), (False, "cuda", False)],
)
def test_encoder_graphs_default_to_cuda_and_yield_to_the_stage_setting(
    monkeypatch: pytest.MonkeyPatch,
    config_cls: type[MiniCPMOPipelineConfig],
    is_cuda: bool,
    device: str,
    default: bool,
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: is_cuda)
    config = config_cls(model_path="unused")
    stage = config.stage_named("audio_encoder")

    encoder_cls = Mock()
    encoder_cls.return_value.device = torch.device(device)
    monkeypatch.setattr(stages, "MiniCPMOAudioEncoder", encoder_cls)
    monkeypatch.setattr(stages, "create_encoder_executor", Mock())
    monkeypatch.setattr(stages, "resolve_concrete_device", Mock())

    def enabled() -> bool:
        encoder_cls.reset_mock()
        stages.create_audio_encoder_executor(
            **resolve_stage_factory_args(stage, config)
        )
        return encoder_cls.return_value.enable_cuda_graphs.called

    assert enabled() is default
    stage.factory.enable_encoder_cuda_graph = not default
    assert enabled() is not default
