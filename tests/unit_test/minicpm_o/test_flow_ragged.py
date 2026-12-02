# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import pytest
import torch

from sglang_omni.models.minicpm_o.components.token2wav.conformer import (
    UpsampleConformerEncoderV2,
)
from sglang_omni.models.minicpm_o.components.token2wav.dit import DiT
from sglang_omni.models.minicpm_o.components.token2wav.flow import (
    CausalConditionalCFM,
    CausalMaskedDiffWithXvec,
)
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
    FLOW_CACHE_TAIL_FRAMES,
    MEL_CACHE_FRAMES,
    SAMPLES_PER_MEL_FRAME,
    SpeakerPrompt,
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
    flow: CausalMaskedDiffWithXvec, warmup_chunks: list[int]
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    speakers, caches = [], []
    for stream, chunks in enumerate(warmup_chunks):
        speaker = speaker_embedding(stream)
        cache = flow.setup_cache(
            random_token_ids(PROMPT_TOKENS + flow.pre_lookahead_len, stream),
            prompt_mel(stream),
            speaker,
            n_timesteps=N_TIMESTEPS,
        )
        for step in range(chunks):
            ((_, cache),) = flow.inference_chunks(
                [random_token_ids(WINDOW_TOKENS, 100 * stream + step)],
                speaker,
                [cache],
                is_last_chunk=[False],
                n_timesteps=N_TIMESTEPS,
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
def test_a_chunk_after_a_short_one_in_chunk_graphs_matches_the_plain_flow() -> None:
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


def reference_trim_flow_cache(
    flow_cache: dict[str, torch.Tensor], prompt_frames: int, tail_frames: int
) -> dict[str, torch.Tensor]:
    trimmed = dict(flow_cache)
    max_frames = prompt_frames + tail_frames
    if trimmed["estimator_attention_cache"].shape[4] > max_frames:
        if tail_frames > 0:
            trimmed["estimator_attention_cache"] = torch.cat(
                [
                    trimmed["estimator_attention_cache"][:, :, :, :, :prompt_frames],
                    trimmed["estimator_attention_cache"][:, :, :, :, -tail_frames:],
                ],
                dim=4,
            )
        else:
            trimmed["estimator_attention_cache"] = trimmed["estimator_attention_cache"][
                :, :, :, :, :prompt_frames
            ].clone()
    else:
        pass
    if trimmed["conformer_attention_cache"].shape[3] > max_frames:
        if tail_frames > 0:
            trimmed["conformer_attention_cache"] = torch.cat(
                [
                    trimmed["conformer_attention_cache"][:, :, :, :prompt_frames, :],
                    trimmed["conformer_attention_cache"][:, :, :, -tail_frames:, :],
                ],
                dim=3,
            )
        else:
            trimmed["conformer_attention_cache"] = trimmed["conformer_attention_cache"][
                :, :, :, :prompt_frames, :
            ].clone()
    else:
        pass
    return trimmed


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.accelerator)]
)
@pytest.mark.parametrize(
    ("prompt_token_counts", "tail_frames", "rounds"),
    [
        # Single stream crossing the trim boundary across 5 rounds (below cap -> exact cap -> trimmed -> short last).
        (
            (PROMPT_TOKENS,),
            FLOW_CACHE_TAIL_FRAMES,
            [
                ((WINDOW_TOKENS,), [False]),
                ((WINDOW_TOKENS,), [False]),
                ((WINDOW_TOKENS,), [False]),
                ((WINDOW_TOKENS,), [False]),
                ((12,), [True]),
            ],
        ),
        # Multi-stream equal lengths crossing the trim boundary together.
        (
            (PROMPT_TOKENS, PROMPT_TOKENS, PROMPT_TOKENS),
            FLOW_CACHE_TAIL_FRAMES,
            [
                ((WINDOW_TOKENS, WINDOW_TOKENS, WINDOW_TOKENS), [False, False, False]),
                ((WINDOW_TOKENS, WINDOW_TOKENS, WINDOW_TOKENS), [False, False, False]),
                ((WINDOW_TOKENS, WINDOW_TOKENS, WINDOW_TOKENS), [False, False, False]),
                ((WINDOW_TOKENS, WINDOW_TOKENS, WINDOW_TOKENS), [False, True, False]),
            ],
        ),
        # Multi-stream ragged lengths + heterogeneous prompt sizes (both < frame_count and > frame_count) + short tail.
        (
            (6, 30, 8, 20),
            40,
            [
                ((28, 14, 28, 19), [False, False, False, False]),
                ((15, 28, 28, 28), [False, False, False, False]),
                ((28, 20, 11, 28), [False, False, True, False]),
                ((12, 28, 28, 9), [True, False, False, True]),
            ],
        ),
    ],
)
def test_direct_window_trim_matches_post_trim_cat_bitwise(
    device: str,
    prompt_token_counts: tuple[int, ...],
    tail_frames: int,
    rounds: list[tuple[tuple[int, ...], list[bool]]],
) -> None:
    if device == "cuda":
        require_cuda()
    else:
        pass
    flow = tiny_flow().to(device)
    with torch.inference_mode():
        speakers: list[torch.Tensor] = []
        initial_caches: list[dict[str, torch.Tensor]] = []
        prompt_mel_frames: list[int] = []
        for stream, prompt_tokens in enumerate(prompt_token_counts):
            speaker = speaker_embedding(stream).to(device)
            mel = torch.randn(
                1,
                prompt_tokens * UP_RATE,
                MEL_CHANNELS,
                generator=torch.Generator().manual_seed(stream),
            ).to(device)
            cache = flow.setup_cache(
                random_token_ids(prompt_tokens + flow.pre_lookahead_len, stream).to(
                    device
                ),
                mel,
                speaker,
                n_timesteps=N_TIMESTEPS,
            )
            speakers.append(speaker)
            initial_caches.append(cache)
            prompt_mel_frames.append(mel.shape[1])

        if device == "cuda":
            flow.decoder.capture_chunk_graphs(
                stream_counts=(1, 2, 4),
                frame_counts=(
                    (WINDOW_TOKENS - flow.pre_lookahead_len) * UP_RATE,
                    (WINDOW_TOKENS - 1) * UP_RATE,
                ),
                history_capacity=max(prompt_mel_frames) + tail_frames,
                convolution_cache=initial_caches[0]["estimator_convolution_cache"],
                attention_cache=initial_caches[0]["estimator_attention_cache"],
            )
        else:
            pass

        ref_caches = [clone(cache) for cache in initial_caches]
        opt_caches = [clone(cache) for cache in initial_caches]
        batched_speakers = torch.cat(speakers)
        saw_trimmed_round = False

        for round_index, (lengths, is_last_chunk) in enumerate(rounds):
            tokens = [
                random_token_ids(length, 500 + 10 * round_index + row).to(device)
                for row, length in enumerate(lengths)
            ]
            pre_histories = [
                cache["estimator_attention_cache"].shape[4] for cache in ref_caches
            ]
            torch.manual_seed(100 + round_index)
            ref_decoded = flow.inference_chunks(
                tokens,
                batched_speakers,
                ref_caches,
                is_last_chunk=is_last_chunk,
                n_timesteps=N_TIMESTEPS,
            )
            ref_caches = [
                reference_trim_flow_cache(
                    flow_cache, prompt_mel_frames[row], tail_frames
                )
                for row, (_, flow_cache) in enumerate(ref_decoded)
            ]

            torch.manual_seed(100 + round_index)
            opt_decoded = flow.inference_chunks(
                tokens,
                batched_speakers,
                opt_caches,
                is_last_chunk=is_last_chunk,
                n_timesteps=N_TIMESTEPS,
                prompt_mel_frames=prompt_mel_frames,
                tail_frames=tail_frames,
            )
            opt_caches = [flow_cache for _, flow_cache in opt_decoded]

            for row in range(len(lengths)):
                ref_mel = ref_decoded[row][0]
                opt_mel = opt_decoded[row][0]
                if (
                    pre_histories[row] + ref_mel.shape[2]
                    > prompt_mel_frames[row] + tail_frames
                ):
                    saw_trimmed_round = True
                else:
                    pass
                torch.testing.assert_close(opt_mel, ref_mel, rtol=0, atol=0)
                assert opt_caches[row].keys() == ref_caches[row].keys()
                for key in ref_caches[row]:
                    torch.testing.assert_close(
                        opt_caches[row][key], ref_caches[row][key], rtol=0, atol=0
                    )

        assert saw_trimmed_round


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.accelerator)]
)
def test_single_group_ragged_encoder_matches_each_stream_alone_across_rounds(
    monkeypatch: pytest.MonkeyPatch,
    cublas_flags: CublasFlagSetter,
    device: str,
) -> None:
    if device == "cuda":
        require_cuda()
    else:
        pass
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    cublas_flags("allow_tf32", False)
    flow = tiny_flow().to(device)

    prompt_tokens_by_stream = (6, 8, 10, 12, 8, 14)
    warmup_chunks_by_stream = (0, 1, 2, 0, 3, 1)
    rounds = (
        (
            (WINDOW_TOKENS, WINDOW_TOKENS, WINDOW_TOKENS, 15, WINDOW_TOKENS, 19),
            [False, False, False, False, False, False],
        ),
        (
            (WINDOW_TOKENS, 14, WINDOW_TOKENS, WINDOW_TOKENS, 12, WINDOW_TOKENS),
            [False, False, False, False, True, False],
        ),
        (
            (11, WINDOW_TOKENS, 9, WINDOW_TOKENS, WINDOW_TOKENS, 16),
            [True, False, True, False, False, False],
        ),
    )

    with torch.inference_mode():
        speakers: list[torch.Tensor] = []
        initial_caches: list[dict[str, torch.Tensor]] = []
        for stream, (prompt_tokens, warmup_count) in enumerate(
            zip(prompt_tokens_by_stream, warmup_chunks_by_stream, strict=True)
        ):
            speaker = speaker_embedding(stream).to(device)
            mel = torch.randn(
                1,
                prompt_tokens * UP_RATE,
                MEL_CHANNELS,
                generator=torch.Generator().manual_seed(stream),
            ).to(device)
            cache = flow.setup_cache(
                random_token_ids(prompt_tokens + flow.pre_lookahead_len, stream).to(
                    device
                ),
                mel,
                speaker,
                n_timesteps=N_TIMESTEPS,
            )
            for step in range(warmup_count):
                ((_, cache),) = flow.inference_chunks(
                    [random_token_ids(WINDOW_TOKENS, 200 * stream + step).to(device)],
                    speaker,
                    [cache],
                    is_last_chunk=[False],
                    n_timesteps=N_TIMESTEPS,
                )
            speakers.append(speaker)
            initial_caches.append(cache)

        history_lengths = [
            cache["conformer_attention_cache"].shape[3] for cache in initial_caches
        ]
        assert len(set(history_lengths)) == len(initial_caches)

        batched_caches = [clone(cache) for cache in initial_caches]
        alone_caches = [clone(cache) for cache in initial_caches]
        batched_speakers = torch.cat(speakers)

        run_stages_calls = 0
        original_run_stages = flow.encoder.run_stages

        def counting_run_stages(
            *args: object, **kwargs: object
        ) -> tuple[torch.Tensor, torch.Tensor, object]:
            nonlocal run_stages_calls
            run_stages_calls += 1
            return original_run_stages(*args, **kwargs)

        monkeypatch.setattr(flow.encoder, "run_stages", counting_run_stages)

        for round_index, (lengths, is_last_chunk) in enumerate(rounds):
            tokens = [
                random_token_ids(length, 2_000 + 20 * round_index + row).to(device)
                for row, length in enumerate(lengths)
            ]

            before_calls = run_stages_calls
            batched_hidden, batched_conformer = flow.encode_chunks(
                tokens, batched_caches, is_last_chunk
            )
            assert run_stages_calls - before_calls == 1

            for row in range(len(lengths)):
                (alone_hidden,), (alone_conformer,) = flow.encode_chunks(
                    [tokens[row]], [alone_caches[row]], [is_last_chunk[row]]
                )
                torch.testing.assert_close(
                    batched_hidden[row], alone_hidden, rtol=1e-4, atol=1e-4
                )
                torch.testing.assert_close(
                    batched_conformer[row][0],
                    alone_conformer[0],
                    rtol=1e-4,
                    atol=1e-4,
                )
                torch.testing.assert_close(
                    batched_conformer[row][1],
                    alone_conformer[1],
                    rtol=1e-4,
                    atol=1e-4,
                )

            before_calls = run_stages_calls
            together = flow.inference_chunks(
                tokens,
                batched_speakers,
                batched_caches,
                is_last_chunk=is_last_chunk,
                n_timesteps=N_TIMESTEPS,
            )
            assert run_stages_calls - before_calls == 1
            batched_caches = [flow_cache for _, flow_cache in together]

            next_alone_caches: list[dict[str, torch.Tensor]] = []
            for row in range(len(lengths)):
                ((alone_mel, alone_cache),) = flow.inference_chunks(
                    [tokens[row]],
                    speakers[row],
                    [alone_caches[row]],
                    is_last_chunk=[is_last_chunk[row]],
                    n_timesteps=N_TIMESTEPS,
                )
                next_alone_caches.append(alone_cache)
                batched_mel, batched_cache = together[row]
                torch.testing.assert_close(
                    batched_mel, alone_mel, rtol=1e-4, atol=1e-4
                )
                for key in (
                    "conformer_convolution_cache",
                    "conformer_attention_cache",
                    "estimator_convolution_cache",
                    "estimator_attention_cache",
                ):
                    torch.testing.assert_close(
                        batched_cache[key], alone_cache[key], rtol=1e-4, atol=1e-4
                    )
            alone_caches = next_alone_caches

