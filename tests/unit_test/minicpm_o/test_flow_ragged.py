# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from sglang_omni.models.minicpm_o.components.token2wav.conformer import (
    UpsampleConformerEncoderV2,
)
from sglang_omni.models.minicpm_o.components.token2wav.conformer_state import (
    ConformerState,
)
from sglang_omni.models.minicpm_o.components.token2wav.dit import DiT
from sglang_omni.models.minicpm_o.components.token2wav.flow import (
    FLOW_CACHE_TAIL_FRAMES,
    CausalConditionalCFM,
    CausalMaskedDiffWithXvec,
)
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
    MEL_CACHE_FRAMES,
    SAMPLES_PER_MEL_FRAME,
    SpeakerPrompt,
    StreamChunk,
    Token2Wav,
)
from sglang_omni.models.minicpm_o.components.tts_runtime import (
    CODEC_CHUNK_SIZE,
    SILENCE_PREFIX_LENGTH,
    MiniCPMOVocoderRuntime,
    SynthesisRequest,
)
from sglang_omni.models.minicpm_o.native_config import (
    DEFAULT_SPEECH_STATE_BYTES_PER_SESSION,
)
from sglang_omni.platforms.device_graph import torch_npu
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.unit_test.fixtures.torch_backend_flags import (  # noqa: F401  # fixture
    CublasFlagSetter,
    cublas_flags,
)

MEL_CHANNELS = 8
# note (Junnan Li): The silence token that pads every stream is id 4218, so the vocabulary keeps the checkpoint's size.
VOCABULARY_SIZE = 6561
SPEAKER_DIMENSION = 4
PROMPT_TOKENS = 8
UP_RATE = 2
PROMPT_FRAMES = PROMPT_TOKENS * UP_RATE
N_TIMESTEPS = 3
WINDOW_TOKENS = 28


def tiny_flow() -> CausalMaskedDiffWithXvec:
    torch.manual_seed(0)
    encoder = UpsampleConformerEncoderV2(
        input_size=16,
        output_size=16,
        num_blocks=1,
        num_up_blocks=1,
        up_stride=UP_RATE,
        attention_heads=2,
        linear_units=32,
        dropout_rate=0.0,
        positional_dropout_rate=0.0,
        attention_dropout_rate=0.0,
    )
    estimator = DiT(
        in_channels=4 * MEL_CHANNELS,
        out_channels=MEL_CHANNELS,
        depth=2,
        num_heads=2,
        head_dim=8,
        hidden_size=16,
    )
    for parameter in estimator.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    flow = CausalMaskedDiffWithXvec(
        encoder,
        CausalConditionalCFM(estimator),
        input_size=16,
        output_size=MEL_CHANNELS,
        spk_embed_dim=SPEAKER_DIMENSION,
        vocab_size=VOCABULARY_SIZE,
    )
    return flow.eval()


def random_token_ids(length: int, seed: int) -> torch.Tensor:
    return torch.randint(
        0, VOCABULARY_SIZE, (1, length), generator=torch.Generator().manual_seed(seed)
    )


def speaker_embedding(seed: int) -> torch.Tensor:
    return torch.randn(
        1, SPEAKER_DIMENSION, generator=torch.Generator().manual_seed(seed)
    )


def prompt_mel(seed: int) -> torch.Tensor:
    return torch.randn(
        1,
        PROMPT_TOKENS * UP_RATE,
        MEL_CHANNELS,
        generator=torch.Generator().manual_seed(seed),
    )


def clone(cache: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.clone() for key, value in cache.items()}


def warmed_caches(
    flow: CausalMaskedDiffWithXvec,
    warmup_chunks: list[int],
    n_timesteps: int = N_TIMESTEPS,
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    speakers, caches = [], []
    for stream, chunks in enumerate(warmup_chunks):
        speaker = speaker_embedding(stream)
        cache = flow.setup_cache(
            random_token_ids(PROMPT_TOKENS + flow.pre_lookahead_len, stream),
            prompt_mel(stream),
            speaker,
            n_timesteps=n_timesteps,
        )
        for step in range(chunks):
            ((_, cache),) = flow.inference_chunks(
                [random_token_ids(WINDOW_TOKENS, 100 * stream + step)],
                speaker,
                [cache],
                is_last_chunk=[False],
                n_timesteps=n_timesteps,
            )
        speakers.append(speaker)
        caches.append(cache)
    return speakers, caches


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.accelerator)]
)
@pytest.mark.parametrize("is_channels_last", [False, True])
@pytest.mark.parametrize(
    ("lengths", "is_last_chunk", "warmup_chunks"),
    [
        ((28, 10, 15), [False, False, False], [0, 1, 2]),
        ((28, 9, 15, 28), [False, True, False, False], [1, 1, 0, 2]),
        ((28, 28), [False, False], [1, 1]),
    ],
)
def test_ragged_chunks_match_each_stream_alone(
    monkeypatch: pytest.MonkeyPatch,
    cublas_flags: CublasFlagSetter,
    device: str,
    is_channels_last: bool,
    lengths: tuple[int, ...],
    is_last_chunk: list[bool],
    warmup_chunks: list[int],
) -> None:
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    cublas_flags("allow_tf32", False)
    flow = tiny_flow()
    if is_channels_last:
        for block in flow.decoder.estimator.blocks:
            block.conv.use_channels_last()
    else:
        pass
    with torch.inference_mode():
        speakers, caches = warmed_caches(flow, warmup_chunks)
        flow.to(device)
        speakers = [speaker.to(device) for speaker in speakers]
        caches = [
            {key: value.to(device) for key, value in cache.items()} for cache in caches
        ]
        if device == "cuda":
            flow.decoder.capture_chunk_graphs(
                stream_counts=(1, 2, 4),
                frame_counts=(
                    (WINDOW_TOKENS - flow.pre_lookahead_len) * UP_RATE,
                    (WINDOW_TOKENS - 1) * UP_RATE,
                ),
                history_capacity=PROMPT_TOKENS * UP_RATE + FLOW_CACHE_TAIL_FRAMES,
                convolution_cache=caches[0]["estimator_convolution_cache"],
                attention_cache=caches[0]["estimator_attention_cache"],
            )
        else:
            pass
        token_ids = [
            random_token_ids(length, 1000 + row).to(device)
            for row, length in enumerate(lengths)
        ]
        together = flow.inference_chunks(
            token_ids,
            torch.cat(speakers),
            [clone(cache) for cache in caches],
            is_last_chunk=is_last_chunk,
            n_timesteps=N_TIMESTEPS,
        )
        for row in range(len(lengths)):
            ((mel, cache),) = flow.inference_chunks(
                [token_ids[row]],
                speakers[row],
                [clone(caches[row])],
                is_last_chunk=[is_last_chunk[row]],
                n_timesteps=N_TIMESTEPS,
            )
            batched_mel, batched_cache = together[row]
            torch.testing.assert_close(batched_mel, mel, rtol=1e-4, atol=1e-4)
            assert batched_cache.keys() == cache.keys()
            for key in cache:
                torch.testing.assert_close(
                    batched_cache[key], cache[key], rtol=1e-4, atol=1e-4
                )


@pytest.mark.parametrize(
    ("prompt_counts", "warmup_chunks"),
    [
        ([PROMPT_FRAMES], [0, 0]),
        ([PROMPT_FRAMES] * 3, [0, 0]),
        ([PROMPT_FRAMES, -1], [0, 0]),
        ([PROMPT_FRAMES, PROMPT_FRAMES + 1], [0, 0]),
        ([PROMPT_FRAMES, PROMPT_FRAMES], [0, 1]),
    ],
)
@torch.inference_mode()
def test_invalid_retention_preserves_all_input_caches(
    prompt_counts: list[int], warmup_chunks: list[int]
) -> None:
    flow = tiny_flow()
    speakers, caches = warmed_caches(flow, warmup_chunks)
    attention = [cache["estimator_attention_cache"] for cache in caches]
    with pytest.raises(ValueError, match="prompt"):
        flow.inference_chunks(
            [random_token_ids(WINDOW_TOKENS, row) for row in range(2)],
            torch.cat(speakers),
            caches,
            is_last_chunk=[False, False],
            n_timesteps=N_TIMESTEPS,
            prompt_frame_counts=prompt_counts,
        )
    for cache, original in zip(caches, attention, strict=True):
        assert cache["estimator_attention_cache"] is original


@torch.inference_mode()
def test_ragged_retention_keeps_each_streams_own_window_boundaries() -> None:
    flow = tiny_flow()
    speakers, caches = warmed_caches(flow, [0, 0, 0])
    prompts = [cache["estimator_attention_cache"] for cache in caches]
    for step, lengths in enumerate(((25, 25, 8), (25, 25, 8), (19, 25, 8))):
        previous = [cache["estimator_attention_cache"] for cache in caches]
        outputs = flow.inference_chunks(
            [
                random_token_ids(length + flow.pre_lookahead_len, 10 * step + row)
                for row, length in enumerate(lengths)
            ],
            torch.cat(speakers),
            caches,
            is_last_chunk=[False] * 3,
            n_timesteps=N_TIMESTEPS,
            prompt_frame_counts=[PROMPT_FRAMES] * 3,
        )
        caches = [cache for _, cache in outputs]

    # note (heavywood): The same batch cuts through a window, lands on a window boundary, and leaves one short history intact.
    assert [cache["estimator_window_ends"].tolist() for cache in caches] == [
        [38, 88, 100],
        [50, 100],
        [16, 32, 48],
    ]
    expected = [
        torch.cat((previous[0][..., :50, :], previous[0][..., 88:, :]), dim=4),
        torch.cat((previous[1][..., :50, :], prompts[1]), dim=4),
        previous[2],
    ]
    for cache, frames, history in zip(caches, (38, 50, 16), expected, strict=True):
        attention = cache["estimator_attention_cache"]
        assert torch.equal(attention[..., frames:, :], history)


@pytest.mark.accelerator
@torch.inference_mode()
def test_bounded_chunk_graph_with_a_spare_row_preserves_previous_caches(
    monkeypatch: pytest.MonkeyPatch, cublas_flags: CublasFlagSetter
) -> None:
    require_cuda()
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    cublas_flags("allow_tf32", False)
    eager, captured = tiny_flow(), tiny_flow()
    embeddings, caches = warmed_caches(eager, [0, 0, 0])
    speakers = torch.cat(embeddings).cuda()
    eager.cuda()
    captured.cuda()
    eager_caches = [
        {key: value.cuda() for key, value in cache.items()} for cache in caches
    ]
    graph_caches = [clone(cache) for cache in eager_caches]
    captured.decoder.capture_chunk_graphs(
        stream_counts=(4,),
        frame_counts=(CODEC_CHUNK_SIZE * UP_RATE,),
        history_capacity=PROMPT_FRAMES + FLOW_CACHE_TAIL_FRAMES,
        convolution_cache=graph_caches[0]["estimator_convolution_cache"],
        attention_cache=graph_caches[0]["estimator_attention_cache"],
    )
    replay = Mock(wraps=captured.decoder.replay_chunk)
    captured.decoder.replay_chunk = replay
    lengths = ((25, 25, 8), (25, 25, 8), (19, 25, 8), (25, 19, 8))
    for step, sizes in enumerate(lengths):
        tokens = [
            random_token_ids(size + eager.pre_lookahead_len, 10 * step + row).cuda()
            for row, size in enumerate(sizes)
        ]
        previous = [cache["estimator_attention_cache"] for cache in graph_caches]
        snapshots = [tensor.clone() for tensor in previous]
        expected = eager.inference_chunks(
            tokens,
            speakers,
            eager_caches,
            [False] * 3,
            N_TIMESTEPS,
            prompt_frame_counts=[PROMPT_FRAMES] * 3,
        )
        actual = captured.inference_chunks(
            tokens,
            speakers,
            graph_caches,
            [False] * 3,
            N_TIMESTEPS,
            prompt_frame_counts=[PROMPT_FRAMES] * 3,
        )
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(previous, snapshots, atol=0, rtol=0)
        eager_caches = [cache for _, cache in expected]
        graph_caches = [cache for _, cache in actual]
    assert replay.call_count == len(lengths)


@pytest.mark.accelerator
@pytest.mark.parametrize("enable_fused_qkv", [False, True])
def test_a_chunk_after_a_short_one_in_chunk_graphs_matches_the_plain_flow(
    enable_fused_qkv: bool,
) -> None:
    require_cuda()
    device = torch.device("cuda")
    plain = tiny_flow()
    channels_last = tiny_flow()
    for block in channels_last.decoder.estimator.blocks:
        block.conv.use_channels_last()
    with torch.inference_mode():
        speakers, caches = warmed_caches(plain, [1])
        speaker = speakers[0].to(device)
        cache = {key: value.to(device) for key, value in caches[0].items()}
        plain.to(device)
        channels_last.to(device)
        if enable_fused_qkv:
            for block in channels_last.decoder.estimator.blocks:
                block.attn.enable_fused_qkv()
        else:
            pass
        channels_last.decoder.capture_chunk_graphs(
            stream_counts=(1,),
            frame_counts=((WINDOW_TOKENS - channels_last.pre_lookahead_len) * UP_RATE,),
            history_capacity=PROMPT_TOKENS * UP_RATE + FLOW_CACHE_TAIL_FRAMES,
            convolution_cache=cache["estimator_convolution_cache"],
            attention_cache=cache["estimator_attention_cache"],
        )
        mels = []
        for flow in (plain, channels_last):
            torch.manual_seed(0)
            state = clone(cache)
            for length, seed in ((10, 7), (WINDOW_TOKENS, 8)):
                ((mel, state),) = flow.inference_chunks(
                    [random_token_ids(length, seed).to(device)],
                    speaker,
                    [state],
                    is_last_chunk=[False],
                    n_timesteps=N_TIMESTEPS,
                )
            mels.append(mel)

    torch.testing.assert_close(mels[1], mels[0], rtol=1e-4, atol=1e-4)


@pytest.mark.accelerator
@pytest.mark.parametrize("n_timesteps", [3, 6])
def test_npu_chunk_graph_storage_replay_and_eager_fallback(
    n_timesteps: int,
) -> None:
    if torch_npu is None or not torch.npu.is_available():
        pytest.skip("Requires an Ascend NPU")
    else:
        pass
    # note (GitWJW): NPU queues are selected at runtime initialization, including in earlier tests of this worker.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from tests.unit_test.minicpm_o.test_flow_ragged import check_npu_chunk_graph\n"
            "check_npu_chunk_graph(int(sys.argv[1]))",
            str(n_timesteps),
        ],
        cwd=Path(__file__).resolve().parents[3],
        env={
            **os.environ,
            "PER_STREAM_QUEUE": "1",
            "TASK_QUEUE_ENABLE": "1",
            "ASCEND_LAUNCH_BLOCKING": "0",
        },
        check=True,
        timeout=120,
    )


def check_npu_chunk_graph(n_timesteps: int) -> None:
    """Exercise capture and owned outputs in the fresh NPU subprocess."""
    assert torch_npu is not None and torch.npu.is_available()
    device = torch.device("npu", torch.npu.current_device())
    torch.npu.config.allow_internal_format = False
    eager, captured = tiny_flow(), tiny_flow()
    with torch.inference_mode():
        speakers, caches = warmed_caches(eager, [1, 2], n_timesteps)
        eager.to(device)
        captured.to(device)
        speakers = [speaker.to(device) for speaker in speakers]
        caches = [
            {name: tensor.to(device) for name, tensor in cache.items()}
            for cache in caches
        ]
        captured.decoder.capture_chunk_graphs(
            stream_counts=(1,),
            frame_counts=(UP_RATE * 10, UP_RATE * (WINDOW_TOKENS - 1)),
            history_capacity=PROMPT_TOKENS * UP_RATE + FLOW_CACHE_TAIL_FRAMES,
            convolution_cache=caches[0]["estimator_convolution_cache"],
            attention_cache=caches[0]["estimator_attention_cache"],
        )
        graphs = captured.decoder.chunk_graphs
        assert len(graphs) == 2
        assert graphs[0].attention_window.untyped_storage().data_ptr() == (
            graphs[1].attention_window.untyped_storage().data_ptr()
        )
        replay = Mock(wraps=captured.decoder.replay_chunk)
        captured.decoder.replay_chunk = replay
        eager_cache, graph_cache = clone(caches[0]), clone(caches[0])
        saved_mel, saved_cache = None, None
        for length, seed in ((10, 7), (WINDOW_TOKENS, 8)):
            tokens = random_token_ids(length, seed).to(device)
            ((expected_mel, eager_cache),) = eager.inference_chunks(
                [tokens], speakers[0], [eager_cache], [False], n_timesteps
            )
            ((actual_mel, graph_cache),) = captured.inference_chunks(
                [tokens], speakers[0], [graph_cache], [False], n_timesteps
            )
            torch.testing.assert_close(actual_mel, expected_mel, atol=1e-4, rtol=1e-4)
            for name, tensor in graph_cache.items():
                torch.testing.assert_close(
                    tensor, eager_cache[name], atol=1e-4, rtol=1e-4
                )
            if saved_mel is None:
                saved_mel = (actual_mel, actual_mel.clone())
                saved_cache = (
                    graph_cache["estimator_attention_cache"],
                    graph_cache["estimator_attention_cache"].clone(),
                )
            else:
                pass
        assert replay.call_count == 2
        assert saved_mel is not None and saved_cache is not None
        torch.testing.assert_close(*saved_mel, rtol=0, atol=0)
        torch.testing.assert_close(*saved_cache, rtol=0, atol=0)

        assert captured.decoder.chunk_graph(2, 20, 16) is None
        assert (
            captured.decoder.chunk_graph(1, 20, graphs[0].history_capacity + 1) is None
        )
        # Two streams must run eagerly, not split into graph-sized batches.
        tokens = [random_token_ids(10, seed).to(device) for seed in (1, 2)]
        captured.inference_chunks(
            tokens,
            torch.cat(speakers),
            [clone(cache) for cache in caches],
            [False, False],
            n_timesteps,
        )
        assert replay.call_count == 2

        # note (GitWJW): Replaying three rows after a full batch must ignore the previous fourth row.
        wide_flow = tiny_flow().to(device)
        wide_flow.decoder.capture_chunk_graphs(
            stream_counts=(1, 2, 4),
            frame_counts=(UP_RATE * CODEC_CHUNK_SIZE, UP_RATE * (WINDOW_TOKENS - 1)),
            history_capacity=PROMPT_TOKENS * UP_RATE + FLOW_CACHE_TAIL_FRAMES,
            convolution_cache=caches[0]["estimator_convolution_cache"],
            attention_cache=caches[0]["estimator_attention_cache"],
        )
        wide_graphs = wide_flow.decoder.chunk_graphs
        assert len(wide_graphs) == 6
        attention_window_storage_addresses = {
            graph.attention_window.untyped_storage().data_ptr() for graph in wide_graphs
        }
        assert len(attention_window_storage_addresses) == 1
        assert wide_flow.decoder.chunk_graph(5, 20, 16) is None
        wide_replay = Mock(wraps=wide_flow.decoder.replay_chunk)
        wide_flow.decoder.replay_chunk = wide_replay
        for replay_number, stream_count in enumerate((3, 4, 2, 1, 3), start=1):
            stream_token_counts = (WINDOW_TOKENS, 9, 15, 27)[:stream_count]
            codec_token_ids = [
                random_token_ids(token_count, 100 * replay_number + stream_index).to(
                    device
                )
                for stream_index, token_count in enumerate(stream_token_counts)
            ]
            speaker_embeddings = torch.cat((speakers * 2)[:stream_count])
            is_last_chunks = [False, True, False, True][:stream_count]
            expected_outputs = eager.inference_chunks(
                codec_token_ids,
                speaker_embeddings,
                [clone(cache) for cache in (caches * 2)[:stream_count]],
                is_last_chunks,
                n_timesteps,
            )
            actual_outputs = wide_flow.inference_chunks(
                codec_token_ids,
                speaker_embeddings,
                [clone(cache) for cache in (caches * 2)[:stream_count]],
                is_last_chunks,
                n_timesteps,
            )
            assert wide_replay.call_count == replay_number
            assert wide_replay.call_args.args[0].stream_count == (
                4 if stream_count == 3 else stream_count
            )
            torch.testing.assert_close(
                actual_outputs, expected_outputs, atol=1e-4, rtol=1e-4
            )
    torch.npu.synchronize()


class MelEnvelopeVocoder(torch.nn.Module):
    """Deterministic stand-in for HiFT, which draws fresh noise on every call."""

    def forward(
        self, mel: torch.Tensor, source: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        speech = torch.tanh(mel.mean(dim=1)).repeat_interleave(
            SAMPLES_PER_MEL_FRAME, dim=1
        )
        return speech, speech[:, None, :]


def tiny_token2wav() -> Token2Wav:
    token2wav = Token2Wav.__new__(Token2Wav)
    torch.nn.Module.__init__(token2wav)
    token2wav.device = torch.device("cpu")
    token2wav.dtype = torch.float32
    token2wav.n_timesteps = N_TIMESTEPS
    token2wav.flow = tiny_flow()
    token2wav.hift = MelEnvelopeVocoder()
    token2wav.mel_cache_len = MEL_CACHE_FRAMES
    token2wav.source_cache_len = MEL_CACHE_FRAMES * SAMPLES_PER_MEL_FRAME
    token2wav.speech_window = torch.from_numpy(
        np.hamming(2 * token2wav.source_cache_len)
    )
    return token2wav


def unpack_conformer_state(cache: dict[str, torch.Tensor]) -> ConformerState:
    return ConformerState.from_packed(
        cache["conformer_convolution_cache"],
        cache["conformer_attention_cache"],
        1,
        UP_RATE,
    )


def untrimmed_flow_caches(
    vocoder: Token2Wav, chunk: StreamChunk
) -> tuple[torch.Tensor, ConformerState]:
    """Decode the same chunk without a retention limit, keeping the stream's input cache intact."""
    ((_, cache),) = vocoder.flow.inference_chunks(
        token_ids=[torch.tensor([chunk.token_ids], dtype=torch.int32)],
        speaker_embeddings=chunk.prompt.speaker_embedding,
        caches=[chunk.caches[0].copy()],
        is_last_chunk=[chunk.is_last_chunk],
        n_timesteps=vocoder.n_timesteps,
    )
    return cache["estimator_attention_cache"], unpack_conformer_state(cache)


@torch.inference_mode()
def test_long_stream_retains_prompt_and_newest_attention_rows() -> None:
    """Trimming a long stream keeps prompt rows, newest generated rows, and partial-window suffixes across estimator and conformer caches."""
    vocoder = tiny_token2wav()
    prompt = SpeakerPrompt(
        prompt_tokens=random_token_ids(75, 1),
        prompt_token_lengths=torch.tensor([75]),
        speaker_embedding=speaker_embedding(1),
        prompt_mel=torch.zeros(1, 150, MEL_CHANNELS),
    )
    caches = vocoder.open_stream(prompt)
    prompt_rows = caches[0]["estimator_attention_cache"]

    for step, tokens in enumerate((25, 25, 19, 25)):
        ids = random_token_ids(tokens + vocoder.flow.pre_lookahead_len, step)
        chunk = StreamChunk(
            token_ids=ids[0].tolist(), prompt=prompt, caches=caches, is_last_chunk=False
        )
        previous = caches[0]["estimator_attention_cache"]
        before = unpack_conformer_state(caches[0])
        pre_trim_estimator, pre_trim_conformer = untrimmed_flow_caches(vocoder, chunk)
        ((_, caches),) = vocoder.stream_batch([chunk])
        estimator = caches[0]["estimator_attention_cache"]
        frames = tokens * UP_RATE
        assert torch.equal(estimator[..., -150:, :], prompt_rows)
        assert torch.equal(
            estimator[..., :frames, :], pre_trim_estimator[..., :frames, :]
        )
        if step < 2:
            assert torch.equal(estimator[..., frames:, :], previous)
        else:
            # note (goldenfox2025): only the oldest window loses its first 38 frames.
            newer = 50 if step == 2 else 38
            expected = torch.cat(
                (previous[..., :newer, :], previous[..., newer + 38 : newer + 50, :]),
                dim=4,
            )
            assert torch.equal(estimator[..., frames:-150, :], expected)
            after = unpack_conformer_state(caches[0])
            for old, pre_trim, new, prefix, added in (
                (
                    before.attention,
                    pre_trim_conformer.attention,
                    after.attention,
                    75,
                    tokens,
                ),
                (
                    before.up_attention,
                    pre_trim_conformer.up_attention,
                    after.up_attention,
                    150,
                    frames,
                ),
            ):
                history = old[0].history
                retained = torch.cat(
                    (history[:, :, :prefix], history[:, :, prefix + added :]), dim=2
                )
                assert torch.equal(new[0].history[:, :, :-added], retained)
                assert torch.equal(
                    new[0].history[:, :, -added:], pre_trim[0].history[:, :, -added:]
                )


@torch.inference_mode()
def test_single_chunk_wider_than_tail_keeps_newest_suffix_and_prompt() -> None:
    """A single chunk wider than FLOW_CACHE_TAIL_FRAMES trims its own oldest prefix while keeping prompt and newest suffix."""
    vocoder = tiny_token2wav()
    prompt = SpeakerPrompt(
        prompt_tokens=random_token_ids(75, 1),
        prompt_token_lengths=torch.tensor([75]),
        speaker_embedding=speaker_embedding(1),
        prompt_mel=torch.zeros(1, 150, MEL_CHANNELS),
    )
    caches = vocoder.open_stream(prompt)
    prompt_rows = caches[0]["estimator_attention_cache"]
    tokens = FLOW_CACHE_TAIL_FRAMES // UP_RATE + 5
    frames = tokens * UP_RATE
    ids = random_token_ids(tokens + vocoder.flow.pre_lookahead_len, 9)
    chunk = StreamChunk(
        token_ids=ids[0].tolist(), prompt=prompt, caches=caches, is_last_chunk=False
    )

    pre_trim_estimator, pre_trim_conformer = untrimmed_flow_caches(vocoder, chunk)
    ((_, caches),) = vocoder.stream_batch([chunk])
    estimator = caches[0]["estimator_attention_cache"]
    skipped_frames = frames - FLOW_CACHE_TAIL_FRAMES
    assert estimator.shape[4] == FLOW_CACHE_TAIL_FRAMES + 150
    assert torch.equal(estimator[..., -150:, :], prompt_rows)
    assert torch.equal(
        estimator[..., :FLOW_CACHE_TAIL_FRAMES, :],
        pre_trim_estimator[..., skipped_frames:frames, :],
    )

    after = unpack_conformer_state(caches[0])
    for pre_trim, new, prefix, tail in (
        (
            pre_trim_conformer.attention,
            after.attention,
            75,
            FLOW_CACHE_TAIL_FRAMES // UP_RATE,
        ),
        (
            pre_trim_conformer.up_attention,
            after.up_attention,
            150,
            FLOW_CACHE_TAIL_FRAMES,
        ),
    ):
        expected = torch.cat(
            (pre_trim[0].history[:, :, :prefix], pre_trim[0].history[:, :, -tail:]),
            dim=2,
        )
        assert torch.equal(new[0].history, expected)


class TinyCode2Wav:
    def __init__(self, token2wav: Token2Wav) -> None:
        self.token2wav = token2wav
        self.decode_stream = torch.cpu.Stream()

    def resolve_reference_key(self, reference: bytes) -> tuple[str, bytes]:
        return reference.decode(), reference

    def prepare_references(self, references: list[bytes]) -> list[SpeakerPrompt]:
        return [
            SpeakerPrompt(
                prompt_tokens=random_token_ids(PROMPT_TOKENS, int(reference)),
                prompt_token_lengths=torch.tensor([PROMPT_TOKENS]),
                speaker_embedding=speaker_embedding(int(reference)),
                prompt_mel=prompt_mel(int(reference)),
            )
            for reference in references
        ]


SESSIONS = 6
# note (Junnan Li): Turn-start flushes of 25, 10 and 40 tokens give chunks of 28, 13, then 28 and 18 tokens; 30 tokens mid-turn give one 28-token chunk; the last two units end their turns with a last chunk.
FINAL_UNITS = (
    (CODEC_CHUNK_SIZE, True, False),
    (10, True, False),
    (40, True, False),
    (30, False, False),
    (12, False, True),
    (CODEC_CHUNK_SIZE, True, True),
)


def unit(
    session: int, index: int, length: int, is_turn_start: bool, end_of_turn: bool
) -> SynthesisRequest:
    return SynthesisRequest(
        session_id=str(session),
        codec_token_ids=random_token_ids(length, 10_000 * session + index)[0].tolist(),
        is_turn_start=is_turn_start,
        end_of_turn=end_of_turn,
    )


def run_sessions(
    token2wav: Token2Wav, *, together: bool
) -> tuple[MiniCPMOVocoderRuntime, dict[str, np.ndarray | None]]:
    runtime = MiniCPMOVocoderRuntime(
        TinyCode2Wav(token2wav),
        max_state_bytes_per_session=DEFAULT_SPEECH_STATE_BYTES_PER_SESSION,
        max_open_sessions=SESSIONS,
    )
    waveforms: dict[str, np.ndarray | None] = {}

    def synthesize(requests: list[SynthesisRequest]) -> None:
        for position, waveform in runtime.synthesize_batch(requests):
            waveforms[requests[position].session_id] = waveform

    for session in range(SESSIONS):
        runtime.open_session(str(session), reference_audio=str(session).encode())
        for index in range(session % 4):
            synthesize([unit(session, index, CODEC_CHUNK_SIZE, index == 0, False)])
    final_units = [
        unit(session, 99, *FINAL_UNITS[session % len(FINAL_UNITS)])
        for session in range(SESSIONS)
    ]
    if together:
        synthesize(final_units)
    else:
        for final_unit in final_units:
            synthesize([final_unit])
    return runtime, waveforms


def test_reply_audio_holds_each_decoded_frame_once_from_its_first_sample() -> None:
    """A reply plays each decoded frame once, at full level from its first sample; leading padding or audio held back in the first unit would delay every reply's onset, and a fade-in would soften it."""
    runtime = MiniCPMOVocoderRuntime(
        TinyCode2Wav(tiny_token2wav()),
        max_state_bytes_per_session=DEFAULT_SPEECH_STATE_BYTES_PER_SESSION,
        max_open_sessions=1,
    )
    runtime.open_session("0", reference_audio=b"0")
    lookahead_tokens = runtime.token2wav.flow.pre_lookahead_len
    # note (wenyao): The last unit's 30 tokens decode one non-last window before its last chunk, so a chunk after the first must trim its crossfade tail too.
    first_unit_tokens, last_unit_tokens = 10, 30

    ((_, first_unit),) = runtime.synthesize_batch(
        [unit(0, 0, first_unit_tokens, True, False)]
    )
    ((_, last_unit),) = runtime.synthesize_batch(
        [unit(0, 1, last_unit_tokens, False, True)]
    )

    first_frame = first_unit[:SAMPLES_PER_MEL_FRAME]
    assert first_frame[0] != 0
    assert np.all(first_frame == first_frame[0])
    assert first_unit.size == SAMPLES_PER_MEL_FRAME * (
        (SILENCE_PREFIX_LENGTH + first_unit_tokens - lookahead_tokens) * UP_RATE
        - MEL_CACHE_FRAMES
    )
    assert first_unit.size + last_unit.size == SAMPLES_PER_MEL_FRAME * UP_RATE * (
        SILENCE_PREFIX_LENGTH + first_unit_tokens + last_unit_tokens
    )


def test_sessions_decoded_together_match_each_session_alone() -> None:
    token2wav = tiny_token2wav()
    # note (Junnan Li): Two warm-up chunks reach exactly the prompt plus the kept tail, so session 2's next chunk is its first trimmed one.
    assert 2 * CODEC_CHUNK_SIZE * UP_RATE == FLOW_CACHE_TAIL_FRAMES
    alone, alone_waveforms = run_sessions(token2wav, together=False)
    together, together_waveforms = run_sessions(token2wav, together=True)

    for session in map(str, range(SESSIONS)):
        alone_flow_cache = alone.sessions[session].caches[0]
        together_flow_cache = together.sessions[session].caches[0]
        assert together_flow_cache.keys() == alone_flow_cache.keys()
        for key in alone_flow_cache:
            torch.testing.assert_close(
                together_flow_cache[key], alone_flow_cache[key], rtol=1e-5, atol=1e-5
            )
        np.testing.assert_allclose(
            together_waveforms[session], alone_waveforms[session], atol=2 / 32768
        )
    assert (
        together.sessions["2"].caches[0]["estimator_attention_cache"].shape[4]
        == PROMPT_TOKENS * UP_RATE + FLOW_CACHE_TAIL_FRAMES
    )
