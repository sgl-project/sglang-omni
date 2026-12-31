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
    CausalConditionalCFM,
    CausalMaskedDiffWithXvec,
)
from sglang_omni.models.minicpm_o.components.token2wav.hift import (
    ConvRNNF0Predictor,
    HiFTGenerator,
)
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
    FLOW_CACHE_TAIL_FRAMES,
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
    clone_caches,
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


def record_pre_trim_flow_caches(
    vocoder: Token2Wav,
) -> list[tuple[torch.Tensor, ConformerState]]:
    """Wrap flow.inference_chunks to record pre-trim caches before stream_batch trims them."""
    recorded: list[tuple[torch.Tensor, ConformerState]] = []
    real_inference_chunks = vocoder.flow.inference_chunks

    def wrapped(
        *args: object, **kwargs: object
    ) -> list[tuple[torch.Tensor, dict[str, torch.Tensor]]]:
        outputs = real_inference_chunks(*args, **kwargs)
        for _, flow_cache in outputs:
            recorded.append(
                (
                    flow_cache["estimator_attention_cache"],
                    unpack_conformer_state(flow_cache),
                )
            )
        return outputs

    vocoder.flow.inference_chunks = wrapped
    return recorded


@torch.inference_mode()
def test_long_stream_retains_prompt_and_newest_attention_rows() -> None:
    """Trimming a long stream keeps prompt rows, newest generated rows, and partial-window suffixes across estimator and conformer caches."""
    vocoder = tiny_token2wav()
    pre_trim_records = record_pre_trim_flow_caches(vocoder)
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
        ((_, caches),) = vocoder.stream_batch([chunk])
        pre_trim_estimator, pre_trim_conformer = pre_trim_records[-1]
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
    pre_trim_records = record_pre_trim_flow_caches(vocoder)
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

    ((_, caches),) = vocoder.stream_batch([chunk])
    pre_trim_estimator, pre_trim_conformer = pre_trim_records[-1]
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


@torch.inference_mode()
def test_dense_dit_dispatch_leaves_streaming_blocks_eager() -> None:
    flow = tiny_flow()
    estimator = flow.decoder.estimator
    mel = torch.randn(1, MEL_CHANNELS, 4)
    args = (mel, torch.ones(1, 1, 4), mel, torch.ones(1), mel[:, :, 0], mel)
    expected = estimator(*args)
    dense = [Mock(wraps=block) for block in estimator.blocks]
    estimator.dense_blocks = dense
    torch.testing.assert_close(estimator(*args), expected)
    warmed_caches(flow, [1])
    for block in dense:
        block.assert_called_once()


@torch.inference_mode()
def test_stream_waveforms_preserves_float_samples_until_session_encoding() -> None:
    vocoder = tiny_token2wav()
    (prompt,) = TinyCode2Wav(vocoder).prepare_references([b"1"])
    caches = vocoder.open_stream(prompt)

    def chunk() -> StreamChunk:
        return StreamChunk(
            token_ids=[7, 8],
            prompt=prompt,
            caches=clone_caches(caches),
            is_last_chunk=True,
        )

    ((waveform, _),) = vocoder.stream_waveforms([chunk()])
    ((encoded, _),) = vocoder.stream_batch([chunk()])
    assert waveform.dtype == np.float32
    scaled = waveform * 32767.0
    assert np.any(scaled != np.trunc(scaled))
    np.testing.assert_array_equal(np.frombuffer(encoded, dtype="<i2"), np.trunc(scaled))


@torch.inference_mode()
def test_seeded_hift_rows_match_single_streams_and_use_compiled_decoder() -> None:
    vocoder = tiny_token2wav()
    hift = HiFTGenerator(
        in_channels=MEL_CHANNELS,
        base_channels=32,
        f0_predictor=ConvRNNF0Predictor(in_channels=MEL_CHANNELS, cond_channels=16),
    ).eval()
    vocoder.hift = hift
    hift.compiled_decode_body = Mock(wraps=hift.decode_body)
    (prompt,) = TinyCode2Wav(vocoder).prepare_references([b"1"])
    caches = vocoder.open_stream(prompt)

    def chunk(seed: int | None) -> StreamChunk:
        return StreamChunk(
            token_ids=[7, 8],
            prompt=prompt,
            caches=clone_caches(caches),
            is_last_chunk=True,
            noise_generator=(
                torch.Generator().manual_seed(seed) if seed is not None else None
            ),
        )

    batched = vocoder.stream_batch([chunk(11), chunk(None), chunk(12)])
    assert batched[0][0] != batched[2][0]
    session_rng = hift.noise_generator.get_state()
    for index, seed in ((0, 11), (2, 12)):
        ((single, _),) = vocoder.stream_batch([chunk(seed)])
        np.testing.assert_allclose(
            np.frombuffer(batched[index][0], dtype="<i2"),
            np.frombuffer(single, dtype="<i2"),
            atol=1,
            rtol=0,
        )
    assert hift.compiled_decode_body.call_count == 4
    assert torch.equal(hift.noise_generator.get_state(), session_rng)


@pytest.mark.accelerator
@pytest.mark.serial
@torch.inference_mode()
def test_chunk_graph_replay_matches_eager_and_preserves_offline_flow_graphs() -> None:
    """Captured streaming chunk graphs match eager streaming and leave offline flow CUDA graphs intact."""
    require_cuda()
    torch.manual_seed(0)
    vocoder = tiny_token2wav().to(device="cuda", dtype=torch.float16).eval()
    vocoder.device = torch.device("cuda")
    vocoder.dtype = torch.float16
    vocoder.speech_window = vocoder.speech_window.to(device="cuda")
    prompt = SpeakerPrompt(
        prompt_tokens=random_token_ids(16, 1).cuda(),
        prompt_token_lengths=torch.tensor([16], dtype=torch.int32, device="cuda"),
        speaker_embedding=speaker_embedding(1).to(device="cuda", dtype=torch.float16),
        prompt_mel=torch.zeros(1, 32, MEL_CHANNELS, device="cuda", dtype=torch.float16),
    )
    offline_tokens = random_token_ids(8, 2).cuda()
    offline_lengths = torch.tensor([8], dtype=torch.int32, device="cuda")

    vocoder.capture_flow_graphs(((1, 48),), ())
    assert vocoder.flow.decoder.graph_runner is not None
    offline_step_spy = Mock(wraps=vocoder.flow.decoder.graph_runner.run_step)
    vocoder.flow.decoder.graph_runner.run_step = offline_step_spy
    with torch.amp.autocast("cuda", dtype=torch.float16):
        offline_before = vocoder.flow.inference(
            offline_tokens,
            offline_lengths,
            prompt.prompt_tokens,
            prompt.prompt_token_lengths,
            prompt.prompt_mel,
            prompt.speaker_embedding,
            n_timesteps=vocoder.n_timesteps,
        ).clone()
    assert offline_step_spy.call_count == vocoder.n_timesteps

    base_caches = vocoder.open_stream(prompt)
    chunk_tokens = random_token_ids(6 + vocoder.flow.pre_lookahead_len, 3)[0].tolist()
    eager_chunk = StreamChunk(
        token_ids=chunk_tokens,
        prompt=prompt,
        caches=clone_caches(base_caches),
        is_last_chunk=False,
        noise_generator=None,
    )
    ((eager_wave, _),) = vocoder.stream_waveforms([eager_chunk])

    vocoder.capture_chunk_graphs(
        prompt,
        base_caches,
        stream_counts=(1, 2),
        frame_counts=(12, 16),
    )
    assert len(vocoder.flow.decoder.chunk_graphs) == 4
    chunk_replay_spy = Mock(wraps=vocoder.flow.decoder.replay_chunk)
    vocoder.flow.decoder.replay_chunk = chunk_replay_spy
    graphed_chunk = StreamChunk(
        token_ids=chunk_tokens,
        prompt=prompt,
        caches=clone_caches(base_caches),
        is_last_chunk=False,
        noise_generator=None,
    )
    ((graphed_wave, _),) = vocoder.stream_waveforms([graphed_chunk])
    assert chunk_replay_spy.call_count == 1
    np.testing.assert_allclose(graphed_wave, eager_wave, rtol=1e-2, atol=2e-2)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        offline_after = vocoder.flow.inference(
            offline_tokens,
            offline_lengths,
            prompt.prompt_tokens,
            prompt.prompt_token_lengths,
            prompt.prompt_mel,
            prompt.speaker_embedding,
            n_timesteps=vocoder.n_timesteps,
        ).clone()
    assert offline_step_spy.call_count == 2 * vocoder.n_timesteps
    torch.testing.assert_close(offline_after, offline_before, rtol=0, atol=0)


@pytest.mark.accelerator
@pytest.mark.serial
@torch.inference_mode()
def test_extended_history_chunk_graphs_share_window_storage_and_padded_hift_preserves_rng() -> (
    None
):
    """Extended-history chunk graphs reuse window_storage at zero extra window VRAM and padded HiFT preserves per-stream RNG."""
    require_cuda()
    torch.manual_seed(0)
    vocoder = tiny_token2wav().to(device="cuda", dtype=torch.float16).eval()
    vocoder.device = torch.device("cuda")
    vocoder.dtype = torch.float16
    vocoder.speech_window = vocoder.speech_window.to(device="cuda")
    short_prompt = SpeakerPrompt(
        prompt_tokens=random_token_ids(16, 1).cuda(),
        prompt_token_lengths=torch.tensor([16], dtype=torch.int32, device="cuda"),
        speaker_embedding=speaker_embedding(1).to(device="cuda", dtype=torch.float16),
        prompt_mel=torch.zeros(1, 32, MEL_CHANNELS, device="cuda", dtype=torch.float16),
    )
    long_prompt = SpeakerPrompt(
        prompt_tokens=random_token_ids(90, 2).cuda(),
        prompt_token_lengths=torch.tensor([90], dtype=torch.int32, device="cuda"),
        speaker_embedding=speaker_embedding(1).to(device="cuda", dtype=torch.float16),
        prompt_mel=torch.zeros(
            1, 180, MEL_CHANNELS, device="cuda", dtype=torch.float16
        ),
    )
    short_base = vocoder.open_stream(short_prompt)
    long_base = vocoder.open_stream(long_prompt)
    chunk_tokens = random_token_ids(6 + vocoder.flow.pre_lookahead_len, 3)[0].tolist()

    ((eager_long_wave, eager_next_caches),) = vocoder.stream_waveforms(
        [
            StreamChunk(
                token_ids=chunk_tokens,
                prompt=long_prompt,
                caches=clone_caches(long_base),
                is_last_chunk=False,
                noise_generator=None,
            )
        ]
    )
    ((eager_long_wave_2, _),) = vocoder.stream_waveforms(
        [
            StreamChunk(
                token_ids=chunk_tokens,
                prompt=long_prompt,
                caches=eager_next_caches,
                is_last_chunk=False,
                noise_generator=None,
            )
        ]
    )
    # 2 * (16 + 132) = 296 stream-frames -> bs=1 supports extended history 296 - 16 = 280.
    vocoder.capture_chunk_graphs(
        short_prompt,
        short_base,
        stream_counts=(1, 2),
        frame_counts=(12, 16),
        extended_history_capacities=(280,),
    )
    graphs = vocoder.flow.decoder.chunk_graphs
    assert len(graphs) == 6
    storage_ptrs = {
        graph.attention_window.untyped_storage().data_ptr() for graph in graphs
    }
    assert (
        len(storage_ptrs) == 1
    ), "all chunk graphs must share one window_storage buffer"

    chunk_replay_spy = Mock(wraps=vocoder.flow.decoder.replay_chunk)
    vocoder.flow.decoder.replay_chunk = chunk_replay_spy
    ((graphed_long_wave, graphed_next_caches),) = vocoder.stream_waveforms(
        [
            StreamChunk(
                token_ids=chunk_tokens,
                prompt=long_prompt,
                caches=clone_caches(long_base),
                is_last_chunk=False,
                noise_generator=None,
            )
        ]
    )
    ((graphed_long_wave_2, _),) = vocoder.stream_waveforms(
        [
            StreamChunk(
                token_ids=chunk_tokens,
                prompt=long_prompt,
                caches=graphed_next_caches,
                is_last_chunk=False,
                noise_generator=None,
            )
        ]
    )
    assert chunk_replay_spy.call_count == 2
    assert all(
        call.args[0].history_capacity == 280 for call in chunk_replay_spy.call_args_list
    )
    np.testing.assert_allclose(graphed_long_wave, eager_long_wave, rtol=1e-2, atol=2e-2)
    np.testing.assert_allclose(
        graphed_long_wave_2, eager_long_wave_2, rtol=1e-2, atol=2e-2
    )

    # Padded HiFT (3 rows -> padded to 4) with per-stream noise_generators matches unpadded and keeps RNG state exact.
    real_hift = (
        HiFTGenerator(
            in_channels=MEL_CHANNELS,
            base_channels=32,
            f0_predictor=ConvRNNF0Predictor(in_channels=MEL_CHANNELS, cond_channels=16),
        )
        .to(device="cuda")
        .eval()
    )
    mel = torch.randn(3, MEL_CHANNELS, 20, device="cuda", dtype=torch.float32)
    padded_mel = torch.cat((mel, mel[-1:].expand(1, -1, -1)))
    unpadded_gens = [
        torch.Generator(device="cuda").manual_seed(100 + i) for i in range(3)
    ]
    padded_gens = [
        torch.Generator(device="cuda").manual_seed(100 + i) for i in range(3)
    ]
    unpadded_out, _ = real_hift(mel, noise_generators=unpadded_gens)
    padded_out, _ = real_hift(padded_mel, noise_generators=padded_gens)
    torch.testing.assert_close(padded_out[:3], unpadded_out, rtol=1e-3, atol=1e-3)
    for g1, g2 in zip(unpadded_gens, padded_gens, strict=True):
        assert torch.equal(g1.get_state(), g2.get_state())


@pytest.mark.accelerator
@pytest.mark.serial
@torch.inference_mode()
def test_chunk_graph_capture_falls_back_to_eager_on_low_vram_or_capture_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunk graph headroom check and capture RuntimeError fall back to eager without breaking startup."""
    from sglang_omni.platforms import current_platform

    require_cuda()
    torch.manual_seed(0)
    vocoder = tiny_token2wav().to(device="cuda", dtype=torch.float16).eval()
    vocoder.device = torch.device("cuda")
    vocoder.dtype = torch.float16
    vocoder.speech_window = vocoder.speech_window.to(device="cuda")
    short_prompt = SpeakerPrompt(
        prompt_tokens=random_token_ids(16, 1).cuda(),
        prompt_token_lengths=torch.tensor([16], dtype=torch.int32, device="cuda"),
        speaker_embedding=speaker_embedding(1).to(device="cuda", dtype=torch.float16),
        prompt_mel=torch.zeros(1, 32, MEL_CHANNELS, device="cuda", dtype=torch.float16),
    )
    base = vocoder.open_stream(short_prompt)
    chunk_tokens = random_token_ids(6 + vocoder.flow.pre_lookahead_len, 3)[0].tolist()

    # Case A: insufficient free VRAM before allocating window_storage -> returns on initial check before pool/window allocation.
    real_backend = current_platform.get_device_graph_backend(torch.device("cuda"))
    assert real_backend is not None
    minimum_free_bytes = (
        vocoder.flow.decoder.graph_runner.minimum_free_bytes
        if vocoder.flow.decoder.graph_runner is not None
        else int(3.0 * 1024**3)
    )
    mem_info_calls = 0

    def low_initial_headroom(device: object = None) -> tuple[int, int]:
        nonlocal mem_info_calls
        mem_info_calls += 1
        # Equal to minimum_free_bytes so per-bucket checks would pass while initial minimum_free_bytes + window_bytes fails.
        return (minimum_free_bytes, 80 * 1024**3)

    class FailIfPoolReachedBackend:
        def graph_pool_handle(self) -> object:
            raise AssertionError(
                "initial headroom check must return before window allocation and graph pool"
            )

        def capture(self, *, pool: object) -> object:
            raise AssertionError("initial headroom check must return before capture")

    real_empty = torch.empty

    def fail_if_window_allocated(*args: object, **kwargs: object) -> torch.Tensor:
        if args and isinstance(args[0], int) and args[0] > 1024:
            raise AssertionError(
                "initial headroom check must return before window_storage allocation"
            )
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "mem_get_info", low_initial_headroom)
    monkeypatch.setattr(torch, "empty", fail_if_window_allocated)
    monkeypatch.setattr(
        current_platform,
        "get_device_graph_backend",
        lambda dev: FailIfPoolReachedBackend(),
    )
    vocoder.capture_chunk_graphs(
        short_prompt, base, stream_counts=(1, 2), frame_counts=(12, 16)
    )
    assert mem_info_calls == 1
    assert vocoder.flow.decoder.chunk_graphs == []
    ((eager_wave, _),) = vocoder.stream_waveforms(
        [
            StreamChunk(
                token_ids=chunk_tokens,
                prompt=short_prompt,
                caches=clone_caches(base),
                is_last_chunk=False,
                noise_generator=None,
            )
        ]
    )
    assert np.isfinite(eager_wave).all()

    # Case B: recoverable RuntimeError capturing a later bucket keeps earlier captured graphs usable.
    monkeypatch.undo()
    capture_calls = 0

    class FailingSecondCaptureBackend:
        def graph_pool_handle(self) -> object:
            return real_backend.graph_pool_handle()

        def capture(self, *, pool: object) -> object:
            nonlocal capture_calls
            capture_calls += 1
            if capture_calls >= 2:
                raise RuntimeError("simulated CUDA graph OOM on second bucket")
            else:
                return real_backend.capture(pool=pool)

    monkeypatch.setattr(
        current_platform,
        "get_device_graph_backend",
        lambda _dev: FailingSecondCaptureBackend(),
    )
    vocoder.capture_chunk_graphs(
        short_prompt, base, stream_counts=(1, 2), frame_counts=(12, 16)
    )
    assert len(vocoder.flow.decoder.chunk_graphs) == 1
    ((partial_wave, _),) = vocoder.stream_waveforms(
        [
            StreamChunk(
                token_ids=chunk_tokens,
                prompt=short_prompt,
                caches=clone_caches(base),
                is_last_chunk=False,
                noise_generator=None,
            )
        ]
    )
    np.testing.assert_allclose(partial_wave, eager_wave, rtol=1e-2, atol=2e-2)

    # Case C: warmup failure on side_stream after queueing K/V writes still joins side_stream before next bucket zeroes window_storage.
    monkeypatch.undo()
    vocoder.flow.decoder.chunk_graphs.clear()
    main_stream = torch.cuda.current_stream()
    joined_side_streams: list[torch.cuda.Stream] = []
    failed_side_stream: torch.cuda.Stream | None = None
    real_wait_stream = torch.cuda.Stream.wait_stream

    def spy_wait_stream(
        self_stream: torch.cuda.Stream, other_stream: torch.cuda.Stream
    ) -> None:
        if self_stream == main_stream:
            joined_side_streams.append(other_stream)
        real_wait_stream(self_stream, other_stream)

    warmup_fail_calls = 0
    real_solve = vocoder.flow.decoder.solve_euler

    def fail_first_warmup_after_write(*args: object, **kwargs: object) -> object:
        nonlocal warmup_fail_calls, failed_side_stream
        warmup_fail_calls += 1
        if warmup_fail_calls == 1:
            failed_side_stream = torch.cuda.current_stream()
            # Queue an in-place write into the shared attention window before failing on side_stream.
            args[6][0].attention.fill_(1.0)
            raise RuntimeError("simulated warmup failure after K/V write")
        return real_solve(*args, **kwargs)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", spy_wait_stream)
    monkeypatch.setattr(
        vocoder.flow.decoder, "solve_euler", fail_first_warmup_after_write
    )
    vocoder.capture_chunk_graphs(
        short_prompt, base, stream_counts=(1, 2), frame_counts=(12, 16)
    )
    assert failed_side_stream is not None
    assert failed_side_stream in joined_side_streams
    assert len(vocoder.flow.decoder.chunk_graphs) == 3

    # Case D: failure inside backend.capture() entry/exit after switching streams restores caller stream and waits on abandoned capture stream.
    monkeypatch.undo()
    vocoder.flow.decoder.chunk_graphs.clear()
    main_stream = torch.cuda.current_stream()
    abandoned_streams: list[torch.cuda.Stream] = []
    joined_abandoned: list[torch.cuda.Stream] = []
    seen_bucket_streams: list[torch.cuda.Stream] = []

    def spy_wait_abandoned(
        self_stream: torch.cuda.Stream, other_stream: torch.cuda.Stream
    ) -> None:
        if self_stream == main_stream:
            joined_abandoned.append(other_stream)
        real_wait_stream(self_stream, other_stream)

    class LeakyCaptureContext:
        def __init__(self, fail_on_enter: bool) -> None:
            self.fail_on_enter = fail_on_enter
            self.capture_stream = torch.cuda.Stream()

        def __enter__(self) -> object:
            abandoned_streams.append(self.capture_stream)
            torch.cuda.set_stream(self.capture_stream)
            if self.fail_on_enter:
                raise RuntimeError("simulated capture_begin failure after set_stream")
            return object()

        def __exit__(self, *_exc: object) -> None:
            raise RuntimeError("simulated capture_end failure before stream restore")

    leak_calls = 0

    class LeakyCaptureBackend:
        def graph_pool_handle(self) -> object:
            return real_backend.graph_pool_handle()

        def capture(self, *, pool: object) -> object:
            nonlocal leak_calls
            seen_bucket_streams.append(torch.cuda.current_stream())
            leak_calls += 1
            if leak_calls == 1:
                return LeakyCaptureContext(fail_on_enter=True)
            if leak_calls == 2:
                return LeakyCaptureContext(fail_on_enter=False)
            return real_backend.capture(pool=pool)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", spy_wait_abandoned)
    monkeypatch.setattr(
        current_platform,
        "get_device_graph_backend",
        lambda _dev: LeakyCaptureBackend(),
    )
    vocoder.capture_chunk_graphs(
        short_prompt, base, stream_counts=(1, 2), frame_counts=(12, 16)
    )
    assert torch.cuda.current_stream() == main_stream
    assert all(s == main_stream for s in seen_bucket_streams)
    assert len(abandoned_streams) == 2
    assert all(s in joined_abandoned for s in abandoned_streams)
    assert len(vocoder.flow.decoder.chunk_graphs) == 2


@pytest.mark.accelerator
@pytest.mark.serial
@torch.inference_mode()
def test_stream_waveforms_coalesces_host_readback_across_mixed_hift_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed first+continuation HiFT groups share one single coalesced .cpu() readback."""
    require_cuda()
    torch.manual_seed(0)
    vocoder = tiny_token2wav().to(device="cuda", dtype=torch.float16).eval()
    vocoder.device = torch.device("cuda")
    vocoder.dtype = torch.float16
    vocoder.speech_window = vocoder.speech_window.to(device="cuda")
    short_prompt = SpeakerPrompt(
        prompt_tokens=random_token_ids(16, 1).cuda(),
        prompt_token_lengths=torch.tensor([16], dtype=torch.int32, device="cuda"),
        speaker_embedding=speaker_embedding(1).to(device="cuda", dtype=torch.float16),
        prompt_mel=torch.zeros(1, 32, MEL_CHANNELS, device="cuda", dtype=torch.float16),
    )
    base = vocoder.open_stream(short_prompt)
    chunk_tokens = random_token_ids(6 + vocoder.flow.pre_lookahead_len, 3)[0].tolist()
    ((solo_first, cont_cache),) = vocoder.stream_waveforms(
        [
            StreamChunk(
                token_ids=chunk_tokens,
                prompt=short_prompt,
                caches=clone_caches(base),
                is_last_chunk=False,
                noise_generator=None,
            )
        ]
    )
    ((solo_second, _),) = vocoder.stream_waveforms(
        [
            StreamChunk(
                token_ids=chunk_tokens,
                prompt=short_prompt,
                caches=clone_caches(cont_cache),
                is_last_chunk=False,
                noise_generator=None,
            )
        ]
    )

    cpu_calls = 0
    real_cpu = torch.Tensor.cpu

    def counted_cpu(
        self: torch.Tensor, *args: object, **kwargs: object
    ) -> torch.Tensor:
        nonlocal cpu_calls
        if self.device.type == "cuda":
            cpu_calls += 1
        else:
            pass
        return real_cpu(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", counted_cpu)
    (mixed_first, _), (mixed_second, _) = vocoder.stream_waveforms(
        [
            StreamChunk(
                token_ids=chunk_tokens,
                prompt=short_prompt,
                caches=clone_caches(base),
                is_last_chunk=False,
                noise_generator=None,
            ),
            StreamChunk(
                token_ids=chunk_tokens,
                prompt=short_prompt,
                caches=clone_caches(cont_cache),
                is_last_chunk=False,
                noise_generator=None,
            ),
        ]
    )
    assert cpu_calls == 1
    np.testing.assert_allclose(mixed_first, solo_first, rtol=1e-2, atol=2e-2)
    np.testing.assert_allclose(mixed_second, solo_second, rtol=1e-2, atol=2e-2)
