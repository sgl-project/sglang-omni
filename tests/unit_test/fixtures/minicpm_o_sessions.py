# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o session stages without a checkpoint: a thinker adapter, a talker model and a vocoder runtime on fakes."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from sglang_omni.audio.vad import StatelessVAD
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
    StreamCaches,
    StreamChunk,
)
from sglang_omni.models.minicpm_o.components.tts_runtime import (
    CODEC_CHUNK_SIZE,
    MiniCPMOVocoderRuntime,
)
from sglang_omni.models.minicpm_o.native_config import (
    DEFAULT_MAX_SESSIONS,
    DEFAULT_SPEECH_SETTINGS,
    DEFAULT_SPEECH_STATE_BYTES_PER_SESSION,
    MiniCPMODuplexSampling,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.minicpm_o.native_stages import SpeechHooks
from sglang_omni.models.minicpm_o.session_adapters import ThinkerAdapter
from sglang_omni.models.minicpm_o.special_tokens import REQUIRED_SPECIAL_TOKENS
from sglang_omni.models.minicpm_o.thinker_state import MiniCPMOThinkerSessionState
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import SessionAppend, SessionContext

HIDDEN_SIZE = 4
CODEC_VOCAB_SIZE = 16
# note (0xtoward): The checkpoint's talker request limit; these few units never roll the history over.
TALKER_MAX_REQUEST_LENGTH = 4095
WINDOW_IDENTITY = SessionIdentity("window")
HEAD_DIM = 128
ROPE_THETA = 1_000_000.0
PRE_LOOKAHEAD = 3
UP_RATE = 2
# note (Junnan Li): Large enough that a session's pending-token list is a rounding error next to its caches.
OPENED_HISTORY_FRAMES = 8192
SPEAKING_TOKENS = list(range(CODEC_CHUNK_SIZE))


def talker_model() -> SimpleNamespace:
    return SimpleNamespace(
        codec_eos_id=CODEC_VOCAB_SIZE - 1,
        num_audio_tokens=CODEC_VOCAB_SIZE,
        emb_text=torch.nn.Embedding(8, HIDDEN_SIZE),
        projector_semantic=torch.nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
        audio_bos_token_id=1,
        normalize_projected_hidden=True,
    )


def make_adapter(window: MiniCPMODuplexWindow) -> ThinkerAdapter:
    tokenizer = Mock(unk_token_id=0, bad_token_ids=[])
    tokenizer.convert_tokens_to_ids.side_effect = dict(
        zip(REQUIRED_SPECIAL_TOKENS, range(1, len(REQUIRED_SPECIAL_TOKENS) + 1))
    ).get
    # note (0xtoward): SGLang's RotaryEmbedding imports a vLLM kernel when no GPU is visible, so the tests build its cos_sin_cache rows.
    angles = torch.outer(
        torch.arange(8192, dtype=torch.float32),
        1.0
        / ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM),
    )
    adapter = ThinkerAdapter(
        tokenizer,
        64,
        random_seed=0,
        window=window,
        rotary_embedding=SimpleNamespace(
            head_size=HEAD_DIM,
            rotary_dim=HEAD_DIM,
            is_neox_style=True,
            cos_sin_cache=torch.cat((angles.cos(), angles.sin()), dim=-1),
        ),
        is_draft_enabled=True,
    )
    adapter.states[WINDOW_IDENTITY] = MiniCPMOThinkerSessionState(
        sampling=MiniCPMODuplexSampling(), speech_detector=Mock(spec=StatelessVAD)
    )
    return adapter


class FakeToken2Wav:
    def __init__(self) -> None:
        self.flow = SimpleNamespace(pre_lookahead_len=PRE_LOOKAHEAD, up_rate=UP_RATE)
        self.device = torch.device("cpu")
        self.forward_sizes: list[int] = []
        self.captured_graphs: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self.vocoder_warm_ups: list[tuple[int, int]] = []

    def capture_chunk_graphs(
        self,
        prompt: None,
        caches: StreamCaches,
        *,
        stream_counts: tuple[int, ...],
        frame_counts: tuple[int, ...],
    ) -> None:
        self.captured_graphs.append((stream_counts, frame_counts))

    def warm_up_vocoder(self, max_rows: int, max_chunk_frames: int) -> None:
        self.vocoder_warm_ups.append((max_rows, max_chunk_frames))

    def open_stream(self, prompt: object) -> StreamCaches:
        return {"history": torch.zeros(1, OPENED_HISTORY_FRAMES)}, {
            "speech": torch.zeros(1, 0)
        }

    def stream_batch(
        self, chunks: list[StreamChunk]
    ) -> list[tuple[bytes, StreamCaches]]:
        self.forward_sizes.append(len(chunks))
        results = []
        for chunk in chunks:
            flow_cache, hift_cache = chunk.caches
            history = flow_cache["history"].shape[1]
            pcm = np.array(
                chunk.token_ids + [history, int(chunk.is_last_chunk)], dtype="<i2"
            ).tobytes()
            results.append(
                (pcm, ({"history": torch.zeros(1, history + 1)}, hift_cache))
            )
        return results


class FakeCode2Wav:
    def __init__(self) -> None:
        self.token2wav = FakeToken2Wav()
        self.decode_stream = torch.cpu.Stream()

    def resolve_reference_key(self, reference: bytes) -> tuple[str, bytes]:
        return reference.decode(), reference

    def prepare_references(self, references: list[bytes]) -> list[None]:
        return [None for _ in references]


def open_runtime(
    session_ids: list[str],
    max_state_bytes_per_session: int = DEFAULT_SPEECH_STATE_BYTES_PER_SESSION,
) -> MiniCPMOVocoderRuntime:
    runtime = MiniCPMOVocoderRuntime(
        FakeCode2Wav(),
        max_state_bytes_per_session=max_state_bytes_per_session,
        max_open_sessions=DEFAULT_MAX_SESSIONS,
    )
    for session_id in session_ids:
        runtime.open_session(session_id, reference_audio=b"voice")
    return runtime


def speech_hooks(runtime: MiniCPMOVocoderRuntime) -> SpeechHooks:
    return SpeechHooks(
        runtime, b"voice", gather_window_ms=DEFAULT_SPEECH_SETTINGS.gather_window_ms
    )


def speech_append(
    session_identity: SessionIdentity,
    emitted: list[TimedChunk],
    *,
    codec_tokens: list[int],
    is_listen: bool,
    end_of_turn: bool = False,
    eos: bool = False,
) -> SessionAppend:
    return SessionAppend(
        chunk=TimedChunk("text", 0, 1000, 0, None, eos=eos),
        payload=SimpleNamespace(
            data=dict(
                text="hi",
                delegates=[],
                codec_tokens=codec_tokens,
                talker_conditions=[] if is_listen else [object()],
                is_listen=is_listen,
                end_of_turn=end_of_turn,
                speech_turn_start=True,
                is_speech_cut=False,
                ends_previous_turn=False,
                context_tokens=0,
                text_tokens=0,
                audio_tokens=len(codec_tokens),
            )
        ),
        context=SessionContext(
            session_identity=session_identity,
            cancelled=threading.Event(),
            emit=emitted.append,
        ),
    )
