# SPDX-License-Identifier: Apache-2.0
"""Unit and GPU parity tests for AmphionLive Stage 1 fusion and Thinker."""

from __future__ import annotations

import os
import queue
import statistics
import threading
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.models.qwen3 import Qwen3ForCausalLM as SGLangQwen3ForCausalLM
from sglang.srt.models.qwen3_5_text import Qwen3_5ForCausalLM as SGLangQwen35ForCausalLM
from transformers import AutoTokenizer, Qwen3ForCausalLM
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM

from sglang_omni.models.amphionlive.fusion import (
    CONTROL_SLOTS,
    AudioProjector,
    DuplexHeads,
    UserChannelFusion,
)
from sglang_omni.models.amphionlive.spec import (
    AMPHIONLIVE_INSERT_FORMAT,
    AmphionLiveSpec,
    DecodePresetSpec,
    FrontendContract,
    SessionPromptLayout,
    ToolSchemaSpec,
    YieldAudioSpec,
)
from sglang_omni.models.amphionlive.thinker import (
    DUPLEX_HEAD_WEIGHT_PREFIXES,
    TALKER_SPEAKING_CONTROL_FORMAT,
    TALKER_SPEAKING_CONTROL_TYPE,
    ActiveReplyState,
    AmphionLiveQwen3ForCausalLM,
    AmphionLiveQwen35ForCausalLM,
    AmphionLiveSessionState,
    AmphionLiveThinkerAdapter,
    AmphionLiveThinkerEngineBuilder,
    AmphionLiveThinkerRunner,
    AmphionLiveUnitRequestData,
    build_prefill_token_buckets,
    checked_tool_call,
    create_thinker_scheduler,
    is_duplex_head_weight_name,
    materialize_prefill_fusion_batch,
    parse_tool_call,
    slice_fusion_suffix,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler


@dataclass(frozen=True, kw_only=True)
class FakeTokenEncoding:
    input_ids: list[int]


class MinimalChatTokenizer:
    """Deterministic tokenizer double satisfying ChatTemplateTokenizer for CPU tests."""

    def __init__(self, *, bos_token_id: int | None = 0) -> None:
        self.bos_token_id = bos_token_id
        self.pad_token_id = 0
        self.token_to_id: dict[str, int] = {
            "<|im_start|>": 10,
            "<|im_end|>": 11,
            "<tool_call>": 12,
            "</tool_call>": 13,
        }

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tools: list[dict[str, object]] | None = None,
        tokenize: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        if tokenize or enable_thinking:
            raise ValueError("MinimalChatTokenizer only renders untokenized prompts")
        else:
            pass
        parts: list[str] = []
        for message in conversation:
            role = message["role"]
            content = message["content"]
            if role == "assistant":
                parts.append(
                    f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>"
                )
            else:
                suffix = f" tools={len(tools)}" if tools else ""
                parts.append(f"<|im_start|>{role}\n{content}{suffix}<|im_end|>")
        return "".join(parts)

    def __call__(
        self, text: str, *, add_special_tokens: bool = False
    ) -> FakeTokenEncoding:
        if add_special_tokens:
            raise ValueError("MinimalChatTokenizer expects add_special_tokens=False")
        else:
            pass
        token_ids: list[int] = []
        for piece in text.split():
            if piece in self.token_to_id:
                token_ids.append(self.token_to_id[piece])
            else:
                token_ids.append(20 + (sum(ord(ch) for ch in piece) % 50))
        if not token_ids:
            token_ids = [20]
        else:
            pass
        return FakeTokenEncoding(input_ids=token_ids)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.token_to_id[token]

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            visible = [tid for tid in token_ids if tid >= 20]
        else:
            visible = list(token_ids)
        return " ".join(f"t{tid}" for tid in visible)


class MinimalBackboneDouble:
    """Minimal embedding provider for CPU adapter unit tests."""

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        self.embeddings = torch.nn.Embedding(vocab_size, hidden_size)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embeddings


def make_test_spec(*, hidden_size: int = 32, encoder_dim: int = 16) -> AmphionLiveSpec:
    return AmphionLiveSpec(
        model_dir=Path("."),
        model_type="qwen3",
        hidden_size=hidden_size,
        vocab_size=128,
        pad_token_id=0,
        im_start_token_id=10,
        im_end_token_id=11,
        tool_open_token_id=12,
        tool_close_token_id=13,
        speech_delay_frames=1,
        user_frame_lag=1,
        encoder_dim=encoder_dim,
        fusion_dim=16,
        fusion_window_frames=7,
        open_user_norm=False,
        yield_audio=YieldAudioSpec(
            audio_dim=encoder_dim,
            dim=16,
            window_frames=9,
            num_layers=2,
            num_heads=4,
            ffn_mult=2,
            null_hidden=True,
            banded=True,
        ),
        fused_call_after_reply=True,
        header_frames=0,
        decode_preset=DecodePresetSpec(
            yield_readout="null",
            yield_threshold=0.03,
            yield_window=3,
            min_user_speech_frames=3,
            yield_speech_grace_frames=3,
            start_pad_bias=-1.5,
            bias_window_start_frames=10,
            bias_window_end_frames=38,
        ),
    )


def make_test_layout(tokenizer: MinimalChatTokenizer) -> SessionPromptLayout:
    contract = FrontendContract(
        protocol="duplex_v5_1",
        system_prompt="You are a voice agent.",
        qa_system_prompt="You are a helpful voice assistant.",
        tool_schemas=(
            ToolSchemaSpec(
                name="delegate",
                description="Delegate task",
                parameters={"type": "object", "properties": {}, "required": []},
            ),
        ),
        sha256="0" * 64,
        qa_sha256="0" * 64,
    )
    return SessionPromptLayout(tokenizer, contract)


@pytest.mark.parametrize("open_user_norm", [False, True])
def test_audio_projector_and_user_channel_fusion_incremental_matches_full(
    open_user_norm: bool,
) -> None:
    """Step-by-step causal fusion with history must equal full-sequence forward."""
    torch.manual_seed(7)
    projector = AudioProjector(input_dim=16, hidden_size=32).eval()
    fusion = UserChannelFusion(
        hidden_size=32,
        dim=16,
        window_frames=7,
        num_layers=2,
        num_heads=4,
        ffn_mult=2,
        open_user_norm=open_user_norm,
    ).eval()
    with torch.no_grad():
        fusion.residual_scale.fill_(0.25)
        fusion.open_user_scale.fill_(0.15)
        if open_user_norm:
            fusion.text_rms.fill_(0.8)
        else:
            pass

        encoder_frames = torch.randn(2, 12, 16)
        user_embeds = projector(encoder_frames)
        text_embeds = torch.randn(2, 12, 32)
        is_closed = torch.tensor(
            [
                [
                    True,
                    True,
                    False,
                    False,
                    False,
                    True,
                    True,
                    False,
                    True,
                    False,
                    True,
                    True,
                ],
                [
                    True,
                    False,
                    False,
                    True,
                    True,
                    True,
                    False,
                    False,
                    False,
                    True,
                    True,
                    False,
                ],
            ]
        )
        fused_full, projected_full = fusion(text_embeds, user_embeds, is_closed)

        history: torch.Tensor | None = None
        incremental_outputs: list[torch.Tensor] = []
        keep_len = fusion.window_frames - 1
        for frame_index in range(12):
            fused_step, projected_step = fusion(
                text_embeds[:, frame_index : frame_index + 1],
                user_embeds[:, frame_index : frame_index + 1],
                is_closed[:, frame_index : frame_index + 1],
                history=history,
            )
            incremental_outputs.append(fused_step)
            if history is None:
                history = projected_step[:, -keep_len:]
            else:
                history = torch.cat([history, projected_step], dim=1)[:, -keep_len:]
        fused_incremental = torch.cat(incremental_outputs, dim=1)

    assert projected_full.shape == (2, 12, 16)
    assert torch.allclose(fused_full, fused_incremental, atol=1e-5, rtol=1e-5)


def test_causal_audio_yield_head_incremental_and_state_aware_readout() -> None:
    """Yield head incremental history matches full forward and respects h_t vs h_null readout."""
    torch.manual_seed(11)
    spec = make_test_spec(hidden_size=32, encoder_dim=16)
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=spec.open_user_norm,
        yield_audio=spec.yield_audio,
    ).eval()
    assert heads.audio_yield_head is not None
    with torch.no_grad():
        heads.audio_yield_head.readout[-1].weight.uniform_(-0.2, 0.2)
        heads.audio_yield_head.readout[-1].bias.fill_(0.05)
        assert heads.audio_yield_head.null_hidden is not None
        heads.audio_yield_head.null_hidden.uniform_(-0.5, 0.5)

        hidden_states = torch.randn(1, 10, 32)
        encoder_frames = torch.randn(1, 10, 16)
        is_text = torch.tensor(
            [[False, False, True, True, True, False, True, False, True, False]]
        )

        full_result = heads.readout_yield_logits(
            hidden_states,
            encoder_frames,
            is_text_frame=is_text,
            readout="null",
        )
        history: torch.Tensor | None = None
        step_logits: list[torch.Tensor] = []
        for frame_index in range(10):
            step_result = heads.readout_yield_logits(
                hidden_states[:, frame_index : frame_index + 1],
                encoder_frames[:, frame_index : frame_index + 1],
                audio_history=history,
                is_text_frame=is_text[:, frame_index : frame_index + 1],
                readout="null",
            )
            history = step_result.audio_history
            step_logits.append(step_result.selected_logits)
        incremental_logits = torch.cat(step_logits, dim=1)

        either_result = heads.readout_yield_logits(
            hidden_states,
            encoder_frames,
            is_text_frame=is_text,
            readout="either",
            null_logit_penalty=0.5,
        )

    assert heads.control_embedding.weight.shape == (CONTROL_SLOTS, 32)
    assert torch.allclose(
        full_result.selected_logits, incremental_logits, atol=1e-5, rtol=1e-5
    )
    # PAD frames must match real_logits exactly; active TEXT frames must match null_logits.
    assert full_result.null_logits is not None
    pad_mask = ~is_text
    assert torch.allclose(
        full_result.selected_logits[pad_mask], full_result.real_logits[pad_mask]
    )
    assert torch.allclose(
        full_result.selected_logits[is_text], full_result.null_logits[is_text]
    )
    expected_either = torch.maximum(
        either_result.real_logits.float(),
        either_result.null_logits.float() - 0.5,
    )
    assert torch.allclose(either_result.selected_logits, expected_either)


@pytest.mark.parametrize(
    ("raw_text", "expected_name", "expected_args", "delegate_mode"),
    [
        (
            "<tool_call><function=delegate><parameter=task>check logs</parameter></function></tool_call>",
            "delegate",
            {"task": "check logs"},
            "steer",
        ),
        (
            "<tool_call><function=set_volume><parameter=level>50</parameter><parameter=mute>false</parameter></function></tool_call>",
            "set_volume",
            {"level": "50", "mute": "false"},
            "steer",
        ),
    ],
)
def test_checked_tool_call_parsing_accepts_valid_envelopes(
    raw_text: str,
    expected_name: str,
    expected_args: dict[str, str],
    delegate_mode: str,
) -> None:
    """Valid XML tool_call envelopes parse name, arguments, and delegate_mode."""
    parsed = checked_tool_call(raw_text, delegate_mode=delegate_mode)
    assert parsed.name == expected_name
    assert parsed.arguments == expected_args
    assert parsed.text == raw_text
    if expected_name == "delegate":
        assert parsed.delegate_mode == delegate_mode
    else:
        assert parsed.delegate_mode is None
    loose_name, loose_args = parse_tool_call(raw_text)
    assert loose_name == expected_name
    assert loose_args == expected_args


@pytest.mark.parametrize(
    "malformed_text",
    [
        "<tool_call><function=delegate></function>",
        "<tool_call>garbage</tool_call>",
        "<tool_call><function=bad name></function></tool_call>",
        "<tool_call><function=f><parameter=a>1</parameter><parameter=a>2</parameter></function></tool_call>",
        "<tool_call><function=f>trailing<parameter=a>1</parameter></function></tool_call>",
    ],
)
def test_checked_tool_call_rejects_malformed_envelopes(malformed_text: str) -> None:
    """Malformed, incomplete, or duplicate-parameter tool calls must raise ValueError."""
    with pytest.raises(ValueError):
        checked_tool_call(malformed_text)


def test_session_state_yield_window_speech_gate_bias_window_and_barge_replay() -> None:
    """Verify windowed yield accumulation, speech grace gating, bias_window, and replay collection."""
    preset = DecodePresetSpec(
        yield_readout="null",
        yield_threshold=0.05,
        yield_window=3,
        min_user_speech_frames=3,
        yield_speech_grace_frames=2,
        start_pad_bias=-1.5,
        bias_window_start_frames=2,
        bias_window_end_frames=5,
    )
    state = AmphionLiveSessionState(
        mode="qa",
        decode_preset=preset,
        system_ids=[1, 2],
        prev_token_id=0,
    )
    # Bias window opens 2..5 frames after the user stops speaking and closes on mark_answered.
    state.block_listening = [True, True, False, False, False, False, False, False]
    state.block_talking_over = [False, False, False, True, True, True, False, False]
    state.block_rms = [0.05 if flag else 0.001 for flag in state.block_listening]
    assert not state.is_bias_open(1, user_frame_lag=1)
    assert not state.is_bias_open(2, user_frame_lag=1)
    assert not state.is_bias_open(3, user_frame_lag=1)
    assert state.is_bias_open(4, user_frame_lag=1)
    assert state.is_bias_open(7, user_frame_lag=1)
    assert not state.is_bias_open(8, user_frame_lag=1)
    state.mark_answered()
    assert not state.is_bias_open(4, user_frame_lag=1)

    # Windowed yield holds when user speech < min_user_speech_frames and fires once confirmed.
    state.active_reply = ActiveReplyState(reply_id=1, start_frame=2)
    state.frame_index = 4
    fires_held, score_held = state.advance_yield_decision(
        0.06, speaking=True, consumed=False, user_run=1
    )
    assert not fires_held
    assert score_held == pytest.approx(0.06)
    assert state.yield_pending
    assert state.yields_held == 1

    state.frame_index = 5
    fires_confirmed, _ = state.advance_yield_decision(
        0.01, speaking=True, consumed=False, user_run=3
    )
    assert fires_confirmed
    assert not state.yield_pending

    # Replay barge-in collects only open-slot user embeddings from speech onset.
    for frame_idx in range(2, 7):
        state.recent_users.append(
            (frame_idx, torch.full((1, 1, 8), float(frame_idx)), frame_idx == 2)
        )
    replayed = state.collect_barge_frames(6, user_frame_lag=1, reply=state.active_reply)
    assert replayed is not None
    assert len(replayed) == 3
    assert [int(tensor[0, 0, 0].item()) for tensor in replayed] == [4, 5, 6]


def test_adapter_placeholder_avoids_bos_and_slices_fusion_suffix() -> None:
    """Adapter avoids BOS stripping on Qwen3, queues inserts, and aligns fusion history."""
    spec = make_test_spec(hidden_size=32, encoder_dim=16)
    tokenizer = MinimalChatTokenizer(bos_token_id=0)
    layout = make_test_layout(tokenizer)
    model = MinimalBackboneDouble(vocab_size=128, hidden_size=32)
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=spec.open_user_norm,
        yield_audio=spec.yield_audio,
    ).eval()
    adapter = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=spec,
        layout=layout,
        tokenizer=tokenizer,
        context_length=1024,
        default_idle_pause=False,
    )
    assert adapter.placeholder_token_id != tokenizer.bos_token_id

    sid = SessionIdentity("cpu-adapter-test")
    adapter.open(sid, OmniRequest(inputs=None, params={"mode": "qa"}))
    insert_chunk = TimedChunk(
        "text",
        0.0,
        0.0,
        0,
        {"role": "user", "text": "hello"},
        format=AMPHIONLIVE_INSERT_FORMAT,
        eos=False,
    )
    insert_payload = StagePayload(
        "ins-0",
        OmniRequest(inputs=None),
        {
            "encoder_frame": None,
            "insert": {"role": "user", "text": "hello"},
            "frame_index": 0,
            "eos": False,
            "micro_timings": {},
        },
    )
    prep = adapter.prepare_unit(sid, insert_chunk, insert_payload)
    assert prep.bypass_generation
    done_insert = adapter.complete_without_generation(sid, insert_chunk, insert_payload)
    assert done_insert.data["reply_started"] is False

    frame_chunk = TimedChunk("audio", 0.0, 80.0, 1, b"", format="pcm16", eos=False)
    frame_payload = StagePayload(
        "f-0",
        OmniRequest(inputs=None),
        {
            "encoder_frame": torch.zeros(16),
            "block_rms": 0.001,
            "is_listening_speech": False,
            "is_talking_over_speech": False,
            "frame_index": 0,
            "insert": None,
            "eos": False,
            "micro_timings": {"mel_ms": 0.5},
        },
    )
    assert not adapter.prepare_unit(sid, frame_chunk, frame_payload).bypass_generation
    unit_req = adapter.build(sid, frame_chunk, frame_payload)
    materialize_prefill_fusion_batch(
        [unit_req],
        embed_layer=model.get_input_embeddings(),
        heads=heads,
        pad_token_id=spec.pad_token_id,
        fusion_history_len=adapter.fusion_history_len,
    )
    state = adapter.states[sid]
    suffix = slice_fusion_suffix(
        state, cached_positions=0, uncached_positions=state.position_count
    )
    assert sum(int(block.shape[0]) for block in suffix) == state.position_count
    assert unit_req.input_ids.numel() == state.position_count
    assert int(unit_req.input_ids[0].item()) != tokenizer.bos_token_id


def test_duplex_head_weight_filter_skips_all_duplex_head_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-shard checkpoints with duplex_heads.safetensors must filter head keys before backbone load."""
    for prefix in DUPLEX_HEAD_WEIGHT_PREFIXES:
        assert is_duplex_head_weight_name(f"{prefix}weight")
    assert is_duplex_head_weight_name("fusion.up_proj.weight")
    assert not is_duplex_head_weight_name("model.embed_tokens.weight")
    assert not is_duplex_head_weight_name(
        "model.language_model.layers.0.mlp.up_proj.weight"
    )

    sample_weights = [
        ("fusion.up_proj.weight", torch.zeros(4, 4)),
        ("audio_proj.fc1.weight", torch.zeros(4, 4)),
        ("audio_yield_head.readout.0.weight", torch.zeros(4)),
        ("control_embedding.weight", torch.zeros(5, 4)),
        ("control_head.weight", torch.zeros(5, 4)),
        ("model.embed_tokens.weight", torch.zeros(8, 4)),
        ("model.language_model.norm.weight", torch.zeros(4)),
    ]

    seen_qwen3: list[str] = []

    def capture_qwen3(
        model_instance: SGLangQwen3ForCausalLM,
        weights: list[tuple[str, torch.Tensor]],
    ) -> None:
        assert isinstance(model_instance, AmphionLiveQwen3ForCausalLM)
        for name, _ in weights:
            seen_qwen3.append(name)

    monkeypatch.setattr(SGLangQwen3ForCausalLM, "load_weights", capture_qwen3)
    qwen3_shell = AmphionLiveQwen3ForCausalLM.__new__(AmphionLiveQwen3ForCausalLM)
    qwen3_shell.load_weights(sample_weights)
    assert seen_qwen3 == [
        "model.embed_tokens.weight",
        "model.language_model.norm.weight",
    ]

    seen_qwen35: list[str] = []

    def capture_qwen35(
        model_instance: SGLangQwen35ForCausalLM,
        weights: list[tuple[str, torch.Tensor]],
    ) -> set[str]:
        assert isinstance(model_instance, AmphionLiveQwen35ForCausalLM)
        for name, _ in weights:
            seen_qwen35.append(name)
        return set(seen_qwen35)

    monkeypatch.setattr(SGLangQwen35ForCausalLM, "load_weights", capture_qwen35)
    qwen35_shell = AmphionLiveQwen35ForCausalLM.__new__(AmphionLiveQwen35ForCausalLM)
    loaded = qwen35_shell.load_weights(sample_weights)
    assert seen_qwen35 == [
        "model.embed_tokens.weight",
        "model.norm.weight",
    ]
    assert "model.embed_tokens.weight" in loaded


@pytest.mark.parametrize("open_user_norm", [False, True])
@pytest.mark.parametrize("banded", [True, False])
def test_batched_fusion_and_yield_match_sequential_across_mixed_histories(
    open_user_norm: bool,
    banded: bool,
) -> None:
    """Batched UserChannelFusion and CausalAudioYieldHead must match per-session sequential calls with zero leakage."""
    torch.manual_seed(29)
    spec = AmphionLiveSpec(
        model_dir=Path("."),
        model_type="qwen3",
        hidden_size=32,
        vocab_size=128,
        pad_token_id=0,
        im_start_token_id=10,
        im_end_token_id=11,
        tool_open_token_id=12,
        tool_close_token_id=13,
        speech_delay_frames=1,
        user_frame_lag=1,
        encoder_dim=16,
        fusion_dim=16,
        fusion_window_frames=7,
        open_user_norm=open_user_norm,
        yield_audio=YieldAudioSpec(
            audio_dim=16,
            dim=16,
            window_frames=9,
            num_layers=2,
            num_heads=4,
            ffn_mult=2,
            null_hidden=True,
            banded=banded,
        ),
        fused_call_after_reply=True,
        header_frames=0,
        decode_preset=make_test_spec().decode_preset,
    )
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=spec.open_user_norm,
        yield_audio=spec.yield_audio,
    ).eval()
    assert heads.audio_yield_head is not None
    with torch.no_grad():
        heads.fusion.residual_scale.fill_(0.3)
        heads.fusion.open_user_scale.fill_(0.2)
        if open_user_norm:
            heads.fusion.text_rms.fill_(0.75)
        else:
            pass
        heads.audio_yield_head.readout[-1].weight.uniform_(-0.2, 0.2)
        heads.audio_yield_head.readout[-1].bias.fill_(0.05)
        assert heads.audio_yield_head.null_hidden is not None
        heads.audio_yield_head.null_hidden.uniform_(-0.4, 0.4)

        fusion_histories: list[torch.Tensor | None] = [
            None,
            torch.randn(1, 2, 16),
            torch.randn(1, 5, 16),
            torch.randn(1, 6, 16),
        ]
        text_embeds = torch.randn(4, 1, 32)
        user_embeds = torch.randn(4, 1, 32)
        closed_mask = torch.tensor([[True], [False], [True], [False]])

        batched_fused, batched_proj = heads.fusion.forward_batched_histories(
            text_embeds, user_embeds, closed_mask, fusion_histories
        )
        for row_index in range(4):
            seq_fused, seq_proj = heads.fusion(
                text_embeds[row_index : row_index + 1],
                user_embeds[row_index : row_index + 1],
                closed_mask[row_index : row_index + 1],
                history=fusion_histories[row_index],
            )
            assert torch.allclose(
                batched_fused[row_index : row_index + 1],
                seq_fused,
                atol=1e-5,
                rtol=1e-5,
            )
            assert torch.allclose(
                batched_proj[row_index : row_index + 1], seq_proj, atol=1e-5, rtol=1e-5
            )

        # Perturbing another session must not alter session 0 fusion output.
        perturbed_user = user_embeds.clone()
        perturbed_user[1] += 50.0
        perturbed_fused, _ = heads.fusion.forward_batched_histories(
            text_embeds, perturbed_user, closed_mask, fusion_histories
        )
        assert torch.equal(batched_fused[0], perturbed_fused[0])

        yield_histories: list[torch.Tensor | None] = [
            None,
            torch.randn(1, 1, 16),
            torch.randn(1, 4, 16),
            torch.randn(1, 8, 16),
        ]
        hidden_states = torch.randn(4, 32)
        encoder_frames = torch.randn(4, 16)
        is_text_frame = torch.tensor([False, True, True, True])
        readouts = ["real", "null", "either", "null"]
        penalties = [0.0, 0.0, 0.4, 0.0]

        batched_yield = heads.readout_yield_logits_batched(
            hidden_states,
            encoder_frames,
            audio_histories=yield_histories,
            is_text_frame=is_text_frame,
            readouts=readouts,
            null_logit_penalties=penalties,
        )
        for row_index in range(4):
            seq_yield = heads.readout_yield_logits(
                hidden_states[row_index],
                encoder_frames[row_index],
                audio_history=yield_histories[row_index],
                is_text_frame=is_text_frame[row_index],
                readout=readouts[row_index],
                null_logit_penalty=penalties[row_index],
            )
            assert torch.allclose(
                batched_yield.selected_logits[row_index],
                seq_yield.selected_logits,
                atol=1e-5,
                rtol=1e-5,
            )
            assert batched_yield.audio_histories[row_index] is not None
            assert seq_yield.audio_history is not None
            assert (
                batched_yield.audio_histories[row_index].shape
                == seq_yield.audio_history.shape
            )
            assert torch.allclose(
                batched_yield.audio_histories[row_index],
                seq_yield.audio_history,
                atol=1e-5,
                rtol=1e-5,
            )

        # Perturbing another session encoder frame must not alter session 0 yield logit.
        perturbed_encoders = encoder_frames.clone()
        perturbed_encoders[2] += 100.0
        perturbed_yield = heads.readout_yield_logits_batched(
            hidden_states,
            perturbed_encoders,
            audio_histories=yield_histories,
            is_text_frame=is_text_frame,
            readouts=readouts,
            null_logit_penalties=penalties,
        )
        assert torch.equal(
            batched_yield.selected_logits[0], perturbed_yield.selected_logits[0]
        )


def test_materialize_prefill_fusion_batch_matches_single_session() -> None:
    """Batched prefill materialization across active sessions must match per-session execution."""
    torch.manual_seed(37)
    spec = make_test_spec(hidden_size=32, encoder_dim=16)
    tokenizer = MinimalChatTokenizer(bos_token_id=0)
    layout = make_test_layout(tokenizer)
    model = MinimalBackboneDouble(vocab_size=128, hidden_size=32)
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=spec.open_user_norm,
        yield_audio=spec.yield_audio,
    ).eval()
    with torch.no_grad():
        heads.fusion.residual_scale.fill_(0.25)
        heads.fusion.open_user_scale.fill_(0.15)

    adapter_batch = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=spec,
        layout=layout,
        tokenizer=tokenizer,
        context_length=1024,
        default_idle_pause=False,
    )
    adapter_solo = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=spec,
        layout=layout,
        tokenizer=tokenizer,
        context_length=1024,
        default_idle_pause=False,
    )
    sids = [
        SessionIdentity("sess-0"),
        SessionIdentity("sess-1"),
        SessionIdentity("sess-2"),
    ]
    for sid in sids:
        adapter_batch.open(sid, OmniRequest(inputs=None, params={"mode": "qa"}))
        adapter_solo.open(sid, OmniRequest(inputs=None, params={"mode": "qa"}))

    frames = torch.randn(3, 4, 16)
    for step_index in range(4):
        batch_units = []
        for sess_idx, sid in enumerate(sids):
            chunk = TimedChunk(
                "audio",
                step_index * 80.0,
                80.0,
                step_index,
                b"",
                format="pcm16",
                eos=False,
            )
            payload_data = {
                "encoder_frame": frames[sess_idx, step_index],
                "block_rms": 0.001,
                "is_listening_speech": False,
                "is_talking_over_speech": False,
                "frame_index": step_index,
                "insert": None,
                "eos": False,
                "micro_timings": {},
            }
            if step_index == 2 and sess_idx == 1:
                adapter_batch.states[sid].yield_consumed = True
                adapter_solo.states[sid].yield_consumed = True
            else:
                pass
            unit_b = adapter_batch.build(
                sid,
                chunk,
                StagePayload(
                    f"b-{sess_idx}-{step_index}", OmniRequest(None), dict(payload_data)
                ),
            )
            batch_units.append(unit_b)
            unit_s = adapter_solo.build(
                sid,
                chunk,
                StagePayload(
                    f"s-{sess_idx}-{step_index}", OmniRequest(None), dict(payload_data)
                ),
            )
            materialize_prefill_fusion_batch(
                [unit_s],
                embed_layer=model.get_input_embeddings(),
                heads=heads,
                pad_token_id=spec.pad_token_id,
                fusion_history_len=adapter_solo.fusion_history_len,
            )
        materialize_prefill_fusion_batch(
            batch_units,
            embed_layer=model.get_input_embeddings(),
            heads=heads,
            pad_token_id=spec.pad_token_id,
            fusion_history_len=adapter_batch.fusion_history_len,
        )
        for sid in sids:
            state_b = adapter_batch.states[sid]
            state_s = adapter_solo.states[sid]
            assert state_b.position_count == state_s.position_count
            assert torch.allclose(
                torch.cat(state_b.fusion_rows, dim=0),
                torch.cat(state_s.fusion_rows, dim=0),
                atol=1e-5,
                rtol=1e-5,
            )


def test_engine_builder_prefill_cuda_graph_policy() -> None:
    """Engine builder toggles prefill CUDA graph for dense Qwen3 and falls back on hybrid Qwen3.5."""
    dense_spec = make_test_spec()
    hybrid_spec = AmphionLiveSpec(
        model_dir=Path("."),
        model_type="qwen3_5_text",
        hidden_size=32,
        vocab_size=128,
        pad_token_id=0,
        im_start_token_id=10,
        im_end_token_id=11,
        tool_open_token_id=12,
        tool_close_token_id=13,
        speech_delay_frames=1,
        user_frame_lag=1,
        encoder_dim=16,
        fusion_dim=16,
        fusion_window_frames=7,
        open_user_norm=False,
        yield_audio=dense_spec.yield_audio,
        fused_call_after_reply=True,
        header_frames=0,
        decode_preset=dense_spec.decode_preset,
    )
    assert build_prefill_token_buckets(16) == [1, 2, 4, 8, 12, 16]
    assert build_prefill_token_buckets(10) == [1, 2, 4, 8, 10]

    dense_on = AmphionLiveThinkerEngineBuilder(
        dense_spec, max_open_sessions=16, enable_prefill_cuda_graph=True
    ).generation_defaults(dtype="bfloat16")
    assert dense_on["disable_cuda_graph"] is False
    assert dense_on["cuda_graph_backend_prefill"] == "breakable"
    assert dense_on["cuda_graph_bs_prefill"] == [1, 2, 4, 8, 12, 16]

    dense_off = AmphionLiveThinkerEngineBuilder(
        dense_spec, max_open_sessions=16, enable_prefill_cuda_graph=False
    ).generation_defaults(dtype="bfloat16")
    assert dense_off["disable_cuda_graph"] is True
    assert dense_off["cuda_graph_backend_prefill"] == "disabled"

    hybrid_builder = AmphionLiveThinkerEngineBuilder(
        hybrid_spec, max_open_sessions=8, enable_prefill_cuda_graph=True
    )
    hybrid_on = hybrid_builder.generation_defaults(dtype="bfloat16")
    assert hybrid_on["disable_cuda_graph"] is False
    assert hybrid_on["cuda_graph_backend_prefill"] == "disabled"
    assert hybrid_on["max_running_requests"] == 10
    assert hybrid_on["cuda_graph_bs"] == [1, 2, 3, 4, 6, 8, 10]
    assert "cuda_graph_bs_prefill" not in hybrid_on

    # Config raises max_running_requests to max_sessions + 4 (12); adjust_overrides aligns cuda_graph_bs.
    adjusted_overrides: dict[str, object] = {
        "disable_cuda_graph": False,
        "max_running_requests": 12,
        "cuda_graph_max_bs": 12,
        "cuda_graph_bs": list(hybrid_on["cuda_graph_bs"]),
    }
    hybrid_builder.adjust_overrides(adjusted_overrides)
    assert adjusted_overrides["cuda_graph_bs"] == [1, 2, 3, 4, 6, 8, 12]

    from sglang_omni.models.amphionlive.thinker import build_hybrid_decode_cuda_graph_bs

    # High-concurrency (>64 slots) bucket generation and dynamic buffer sizing.
    large_buckets = build_hybrid_decode_cuda_graph_bs(68)
    assert large_buckets[-1] == 68
    assert 64 in large_buckets

    hybrid_off = AmphionLiveThinkerEngineBuilder(
        hybrid_spec, max_open_sessions=8, enable_prefill_cuda_graph=False
    ).generation_defaults(dtype="bfloat16")
    assert hybrid_off["disable_cuda_graph"] is True
    assert hybrid_off["cuda_graph_backend_prefill"] == "disabled"
    assert "cuda_graph_bs" not in hybrid_off


def test_adapter_dynamic_prefill_coalescing_tracks_active_sessions() -> None:
    """Thinker coalescing stays off at N<=1 and tracks active non-paused sessions at N>=2."""
    spec = make_test_spec(hidden_size=32, encoder_dim=16)
    tokenizer = MinimalChatTokenizer(bos_token_id=0)
    layout = make_test_layout(tokenizer)
    model = MinimalBackboneDouble(vocab_size=128, hidden_size=32)
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=spec.open_user_norm,
        yield_audio=spec.yield_audio,
    ).eval()
    adapter = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=spec,
        layout=layout,
        tokenizer=tokenizer,
        context_length=1024,
        default_idle_pause=False,
        prefill_coalesce_wait_ms=10.0,
    )

    class FakeCoalesceScheduler:
        def __init__(self) -> None:
            self.prefill_coalesce_requests: int = 0

    fake_scheduler = FakeCoalesceScheduler()
    adapter.bind_scheduler(fake_scheduler)
    assert fake_scheduler.prefill_coalesce_requests == 0

    sid_a = SessionIdentity("coal-a")
    sid_b = SessionIdentity("coal-b")
    sid_c = SessionIdentity("coal-c")
    adapter.open(sid_a, OmniRequest(inputs=None, params={"mode": "qa"}))
    assert fake_scheduler.prefill_coalesce_requests == 0
    adapter.open(sid_b, OmniRequest(inputs=None, params={"mode": "qa"}))
    assert fake_scheduler.prefill_coalesce_requests == 2
    adapter.open(sid_c, OmniRequest(inputs=None, params={"mode": "qa"}))
    assert fake_scheduler.prefill_coalesce_requests == 3

    adapter.states[sid_c].is_idle_paused = True
    adapter.sync_coalesce_target()
    assert fake_scheduler.prefill_coalesce_requests == 2

    adapter.close(sid_b)
    assert fake_scheduler.prefill_coalesce_requests == 0
    adapter.close(sid_a)
    adapter.close(sid_c)
    assert fake_scheduler.prefill_coalesce_requests == 0


def test_hybrid_single_token_prefill_routes_through_decode_cuda_graph() -> None:
    """1-token hybrid EXTEND steps with prefix > 0 route via DECODE CUDA graph."""
    from types import SimpleNamespace

    from sglang.srt.managers.scheduler import GenerationBatchResult
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    from sglang_omni.models.amphionlive.thinker import (
        AmphionLiveQwen35ForCausalLM,
        build_hybrid_decode_cuda_graph_bs,
    )

    assert build_hybrid_decode_cuda_graph_bs(1) == [1]
    assert build_hybrid_decode_cuda_graph_bs(8) == [1, 2, 3, 4, 6, 8]

    dense_spec = make_test_spec(hidden_size=16, encoder_dim=8)
    spec = AmphionLiveSpec(
        model_dir=Path("."),
        model_type="qwen3_5_text",
        hidden_size=16,
        vocab_size=128,
        pad_token_id=0,
        im_start_token_id=10,
        im_end_token_id=11,
        tool_open_token_id=12,
        tool_close_token_id=13,
        speech_delay_frames=1,
        user_frame_lag=1,
        encoder_dim=8,
        fusion_dim=8,
        fusion_window_frames=7,
        open_user_norm=False,
        yield_audio=dense_spec.yield_audio,
        fused_call_after_reply=True,
        header_frames=0,
        decode_preset=dense_spec.decode_preset,
    )
    assert spec.is_hybrid_backbone

    class StubHybridModel(AmphionLiveQwen35ForCausalLM):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.embed = torch.nn.Embedding(32, 16)
            self.pending_decode_embeds = None
            self.decode_embeds_buffer = None

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.embed

    model = StubHybridModel()
    buf = model.ensure_decode_embeds_buffer(8)
    assert buf.shape == (8, 16)

    captured_batches: list[ForwardBatch] = []

    class StubWorker:
        def __init__(self) -> None:
            self.model_runner = SimpleNamespace(
                model=model,
                decode_cuda_graph_runner=SimpleNamespace(max_bs=8),
            )

        def forward_batch_generation(
            self, forward_batch: ForwardBatch
        ) -> GenerationBatchResult:
            captured_batches.append(forward_batch)
            return GenerationBatchResult(
                logits_output=SimpleNamespace(),
                can_run_cuda_graph=True,
            )

    runner = AmphionLiveThinkerRunner.__new__(AmphionLiveThinkerRunner)
    runner.spec = spec
    runner.tp_worker = StubWorker()
    runner.model = model
    runner.last_prefill_input_embeds = torch.full((2, 16), 3.5)
    runner.hybrid_single_token_graph_hits = 0

    def make_fb(
        *,
        extend_seq_lens_cpu: list[int],
        extend_prefix_lens_cpu: list[int],
        mamba_clear_indices: torch.Tensor | None = None,
    ) -> ForwardBatch:
        bs = len(extend_seq_lens_cpu)
        return ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=bs,
            input_ids=torch.zeros(bs, dtype=torch.int64),
            req_pool_indices=torch.arange(bs, dtype=torch.int64),
            seq_lens=torch.tensor(
                [p + e for p, e in zip(extend_prefix_lens_cpu, extend_seq_lens_cpu)],
                dtype=torch.int64,
            ),
            out_cache_loc=torch.arange(bs, dtype=torch.int64),
            seq_lens_sum=sum(
                p + e for p, e in zip(extend_prefix_lens_cpu, extend_seq_lens_cpu)
            ),
            positions=torch.tensor(extend_prefix_lens_cpu, dtype=torch.int64),
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            extend_prefix_lens_cpu=extend_prefix_lens_cpu,
            mamba_clear_indices=mamba_clear_indices,
        )

    fb_frame0 = make_fb(extend_seq_lens_cpu=[1, 1], extend_prefix_lens_cpu=[0, 5])
    assert runner.custom_prefill_forward(fb_frame0, SimpleNamespace(), []) is None

    fb_multi = make_fb(extend_seq_lens_cpu=[4, 1], extend_prefix_lens_cpu=[10, 5])
    assert runner.custom_prefill_forward(fb_multi, SimpleNamespace(), []) is None

    fb_clear = make_fb(
        extend_seq_lens_cpu=[1, 1],
        extend_prefix_lens_cpu=[10, 5],
        mamba_clear_indices=torch.tensor([0], dtype=torch.int64),
    )
    assert runner.custom_prefill_forward(fb_clear, SimpleNamespace(), []) is None

    fb_ok = make_fb(extend_seq_lens_cpu=[1, 1], extend_prefix_lens_cpu=[10, 5])
    result = runner.custom_prefill_forward(fb_ok, SimpleNamespace(), [])
    assert result is not None
    assert result.can_run_cuda_graph is True
    assert runner.hybrid_single_token_graph_hits == 1
    assert len(captured_batches) == 1
    assert captured_batches[0].forward_mode == ForwardMode.DECODE
    assert captured_batches[0].extend_seq_lens_cpu is None
    assert torch.allclose(model.decode_embeds_buffer[:2], torch.full((2, 16), 3.5))
    assert model.pending_decode_embeds is model.decode_embeds_buffer


def test_post_im_end_talker_speaking_keeps_yield_window_open() -> None:
    """Yield evaluation stays active past im_end while Stage 2 Talker is still speaking."""
    spec = make_test_spec(hidden_size=32, encoder_dim=16)
    tokenizer = MinimalChatTokenizer(bos_token_id=0)
    layout = make_test_layout(tokenizer)
    model = MinimalBackboneDouble(vocab_size=128, hidden_size=32)
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=spec.open_user_norm,
        yield_audio=spec.yield_audio,
    ).eval()
    adapter = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=spec,
        layout=layout,
        tokenizer=tokenizer,
        context_length=1024,
        default_idle_pause=False,
    )
    runner = AmphionLiveThinkerRunner.__new__(AmphionLiveThinkerRunner)
    runner.spec = spec
    runner.heads = heads
    runner.layout = layout
    runner.tokenizer = tokenizer
    runner.header_tail = (
        list(layout.header_ids[1:]) if spec.header_frames in (0, 1) else []
    )
    runner.decision_with_word = spec.header_frames == 0
    runner.header_last_token_id = layout.header_ids[-1]
    runner.fusion_history_len = max(0, spec.fusion_window_frames - 1)
    sid = SessionIdentity("post-im-end-yield")
    adapter.open(sid, OmniRequest(inputs=None, params={"mode": "qa"}))
    state = adapter.states[sid]
    state.active_reply = ActiveReplyState(
        reply_id=1,
        start_frame=2,
        token_ids=[10],
        text_finished=False,
        speech_pending=False,
    )
    state.frame_index = 4
    state.block_listening = [False, False, True, True, True, True, True]
    state.block_talking_over = [False, False, True, True, True, True, True]
    state.block_rms = [0.05 if flag else 0.001 for flag in state.block_talking_over]

    # Protocol layer notifies Stage 1 that Stage 2 Talker started playing reply 1.
    adapter.control(
        sid,
        TimedChunk(
            modality="control",
            t_start_ms=320.0,
            duration_ms=0.0,
            seq=10,
            payload={
                "type": TALKER_SPEAKING_CONTROL_TYPE,
                "talker_speaking": True,
                "reply_id": 1,
            },
            format=TALKER_SPEAKING_CONTROL_FORMAT,
            eos=False,
        ),
    )
    assert state.talker_speaking

    # Thinker finishes text with im_end while Talker is still playing audio.
    im_end_unit = AmphionLiveUnitRequestData(
        session_state=state,
        frame_index=4,
        is_closed_slot=False,
        yield_consumed=False,
    )
    runner.step_frame_phase(im_end_unit, state, spec.im_end_token_id, yield_prob=0.0)
    assert im_end_unit.reply_finished
    assert im_end_unit.reply_done_reason == "eos"
    assert state.active_reply is not None
    assert state.active_reply.text_finished
    assert state.is_reply_speaking()

    # After im_end, user barges in during Talker playback -> yield must fire.
    barge_unit = AmphionLiveUnitRequestData(
        session_state=state,
        frame_index=5,
        is_closed_slot=True,
        yield_consumed=False,
    )
    runner.step_frame_phase(barge_unit, state, spec.pad_token_id, yield_prob=0.08)
    assert barge_unit.yield_fired
    assert barge_unit.reply_id == 1
    assert barge_unit.reply_finished
    assert barge_unit.reply_done_reason == "yield"
    assert state.active_reply is None
    assert state.yield_consumed
    assert not state.talker_speaking
    assert 1 in state.yielded_reply_ids


def test_talker_speaking_false_retires_finished_reply_and_preserves_newer_reply() -> (
    None
):
    """Talker-done control retires only the matching finished reply and keeps Thinker-only parity."""
    spec = make_test_spec(hidden_size=32, encoder_dim=16)
    tokenizer = MinimalChatTokenizer(bos_token_id=0)
    layout = make_test_layout(tokenizer)
    model = MinimalBackboneDouble(vocab_size=128, hidden_size=32)
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=spec.open_user_norm,
        yield_audio=spec.yield_audio,
    ).eval()
    adapter = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=spec,
        layout=layout,
        tokenizer=tokenizer,
        context_length=1024,
        default_idle_pause=False,
    )
    runner = AmphionLiveThinkerRunner.__new__(AmphionLiveThinkerRunner)
    runner.spec = spec
    runner.heads = heads
    runner.layout = layout
    runner.tokenizer = tokenizer
    runner.header_tail = (
        list(layout.header_ids[1:]) if spec.header_frames in (0, 1) else []
    )
    runner.decision_with_word = spec.header_frames == 0
    runner.header_last_token_id = layout.header_ids[-1]
    runner.fusion_history_len = max(0, spec.fusion_window_frames - 1)
    sid = SessionIdentity("talker-speaking-retire")
    adapter.open(sid, OmniRequest(inputs=None, params={"mode": "qa"}))
    state = adapter.states[sid]
    state.block_listening = [True] * 10
    state.block_talking_over = [True] * 10
    state.block_rms = [0.05] * 10

    # Thinker-only mode (talker_speaking never set True): im_end closes active_reply immediately.
    state.active_reply = ActiveReplyState(
        reply_id=1, start_frame=1, token_ids=[10], speech_pending=False
    )
    state.frame_index = 2
    solo_unit = AmphionLiveUnitRequestData(
        session_state=state,
        frame_index=2,
        is_closed_slot=False,
        yield_consumed=False,
    )
    runner.step_frame_phase(solo_unit, state, spec.im_end_token_id, yield_prob=0.0)
    assert state.active_reply is None

    # Full pipeline: talker_speaking=False with matching reply_id retires finished reply.
    state.active_reply = ActiveReplyState(
        reply_id=2,
        start_frame=3,
        token_ids=[10],
        text_finished=True,
        speech_pending=False,
    )
    state.update_talker_speaking(True, reply_id=2)
    assert state.is_reply_speaking()
    # Stale False for reply 1 must not retire reply 2.
    adapter.control(
        sid,
        TimedChunk(
            modality="control",
            t_start_ms=400.0,
            duration_ms=0.0,
            seq=11,
            payload={
                "type": TALKER_SPEAKING_CONTROL_TYPE,
                "talker_speaking": False,
                "reply_id": 1,
            },
            format=TALKER_SPEAKING_CONTROL_FORMAT,
            eos=False,
        ),
    )
    assert state.active_reply is not None
    assert state.active_reply.reply_id == 2
    assert state.talker_speaking
    assert state.is_reply_speaking()
    # Matching False for reply 2 retires it and blocks further yield firing.
    adapter.control(
        sid,
        TimedChunk(
            modality="control",
            t_start_ms=480.0,
            duration_ms=0.0,
            seq=12,
            payload={
                "type": TALKER_SPEAKING_CONTROL_TYPE,
                "talker_speaking": False,
                "reply_id": 2,
            },
            format=TALKER_SPEAKING_CONTROL_FORMAT,
            eos=False,
        ),
    )
    assert state.active_reply is None
    assert not state.is_reply_speaking()
    after_done_unit = AmphionLiveUnitRequestData(
        session_state=state,
        frame_index=5,
        is_closed_slot=True,
        yield_consumed=False,
    )
    runner.step_frame_phase(after_done_unit, state, spec.pad_token_id, yield_prob=0.9)
    assert not after_done_unit.yield_fired


def send_scheduler_request(
    scheduler: OmniScheduler,
    request_id: str,
    payload: StagePayload,
    *,
    timeout_s: float = 90.0,
) -> StagePayload:
    scheduler.inbox.put(IncomingMessage(request_id, "new_request", payload))
    while True:
        message = scheduler.outbox.get(timeout=timeout_s)
        if message.type == "error":
            raise RuntimeError(
                f"Scheduler error for {message.request_id}: {message.data}"
            )
        elif message.request_id == request_id and message.type == "result":
            assert isinstance(message.data, StagePayload)
            return message.data
        else:
            pass


def run_gpu_thinker_session(
    scheduler: OmniScheduler,
    session_id: str,
    *,
    mode: str,
    insert_text: str,
    frames: torch.Tensor,
) -> list[dict[str, object]]:
    sid = SessionIdentity(session_id)
    open_op = SessionOperation(
        operation="open", session_identity=sid, stages=("thinker",)
    )
    open_req = OmniRequest(
        inputs=None,
        params={"mode": mode},
        metadata={SESSION_METADATA_KEY: open_op.to_dict()},
    )
    send_scheduler_request(
        scheduler,
        f"{session_id}-open",
        StagePayload(f"{session_id}-open", open_req, None),
    )

    ins_chunk = TimedChunk(
        "text",
        0.0,
        0.0,
        0,
        {"role": "user", "text": insert_text},
        format=AMPHIONLIVE_INSERT_FORMAT,
        eos=False,
    )
    ins_op = SessionOperation(
        operation="append", session_identity=sid, stages=("thinker",), chunk=ins_chunk
    )
    ins_req = OmniRequest(
        inputs=None,
        params={},
        metadata={SESSION_METADATA_KEY: ins_op.to_dict()},
    )
    send_scheduler_request(
        scheduler,
        f"{session_id}-ins",
        StagePayload(
            f"{session_id}-ins",
            ins_req,
            {
                "encoder_frame": None,
                "insert": {"role": "user", "text": insert_text},
                "frame_index": 0,
                "eos": False,
                "micro_timings": {},
            },
        ),
    )

    frame_outputs: list[dict[str, object]] = []
    for frame_index in range(int(frames.shape[0])):
        audio_chunk = TimedChunk(
            "audio",
            frame_index * 80.0,
            80.0,
            frame_index + 1,
            b"",
            format="pcm16",
            eos=False,
        )
        append_op = SessionOperation(
            operation="append",
            session_identity=sid,
            stages=("thinker",),
            chunk=audio_chunk,
        )
        append_req = OmniRequest(
            inputs=None,
            params={},
            metadata={SESSION_METADATA_KEY: append_op.to_dict()},
        )
        completed = send_scheduler_request(
            scheduler,
            f"{session_id}-f-{frame_index}",
            StagePayload(
                f"{session_id}-f-{frame_index}",
                append_req,
                {
                    "encoder_frame": frames[frame_index],
                    "block_rms": 0.001,
                    "speech_prob": 0.0,
                    "is_listening_speech": False,
                    "is_talking_over_speech": False,
                    "frame_index": frame_index,
                    "insert": None,
                    "eos": False,
                    "micro_timings": {},
                },
            ),
        )
        assert isinstance(completed.data, dict)
        frame_outputs.append(completed.data)

    close_op = SessionOperation(
        operation="close", session_identity=sid, stages=("thinker",)
    )
    close_req = OmniRequest(
        inputs=None,
        params={},
        metadata={SESSION_METADATA_KEY: close_op.to_dict()},
    )
    send_scheduler_request(
        scheduler,
        f"{session_id}-close",
        StagePayload(f"{session_id}-close", close_req, None),
    )
    return frame_outputs


def run_pytorch_reference_session(
    model_dir: str,
    *,
    is_hybrid: bool,
    insert_text: str,
    frames: torch.Tensor,
) -> tuple[list[int | None], list[float]]:
    spec = AmphionLiveSpec.from_model_dir(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    layout = SessionPromptLayout.from_spec(tokenizer, spec)
    if is_hybrid:
        causal_lm: torch.nn.Module = (
            Qwen3_5ForCausalLM.from_pretrained(
                model_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .to("cuda")
            .eval()
        )
    else:
        causal_lm = (
            Qwen3ForCausalLM.from_pretrained(
                model_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .to("cuda")
            .eval()
        )
    heads = DuplexHeads.from_spec(spec, device="cuda")
    embed_layer = causal_lm.get_input_embeddings()
    history_len = spec.fusion_window_frames - 1

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        sys_ids = layout.system_token_ids(layout.system_text("qa"), tools=False)
        ins_ids = layout.message_token_ids("user", insert_text)
        fusion_history: torch.Tensor | None = None
        kv_cache: object = None

        def run_slots(
            text_embeds: torch.Tensor,
            user_embeds: torch.Tensor,
            closed_mask: torch.Tensor,
        ) -> torch.Tensor:
            nonlocal fusion_history, kv_cache
            fused, projected = heads.fusion(
                text_embeds, user_embeds, closed_mask, history=fusion_history
            )
            if fusion_history is None:
                fusion_history = projected[:, -history_len:]
            else:
                fusion_history = torch.cat([fusion_history, projected], dim=1)[
                    :, -history_len:
                ]
            output = causal_lm.model(
                inputs_embeds=fused.to(text_embeds.dtype),
                past_key_values=kv_cache,
                use_cache=True,
            )
            kv_cache = output.past_key_values
            return output.last_hidden_state[0, -1]

        sys_embeds = embed_layer(torch.tensor([sys_ids], device="cuda"))
        run_slots(
            sys_embeds,
            torch.zeros_like(sys_embeds),
            torch.zeros((1, len(sys_ids)), dtype=torch.bool, device="cuda"),
        )
        ins_embeds = embed_layer(torch.tensor([ins_ids], device="cuda"))
        run_slots(
            ins_embeds,
            torch.zeros_like(ins_embeds),
            torch.zeros((1, len(ins_ids)), dtype=torch.bool, device="cuda"),
        )

        prev_token_id = spec.pad_token_id
        is_open = False
        reply_ids: list[int] | None = None
        text_finished = False
        yield_history: torch.Tensor | None = None
        ref_tokens: list[int | None] = []
        ref_yield_probs: list[float] = []
        header_tail = layout.header_ids[1:]

        for frame_index in range(int(frames.shape[0])):
            token_in = prev_token_id
            if token_in == spec.im_start_token_id:
                is_open = True
            else:
                pass
            is_closed = (not is_open) or (token_in == spec.pad_token_id)
            if token_in == spec.im_end_token_id:
                is_open = False
            else:
                pass
            slot_text = embed_layer(torch.tensor([[token_in]], device="cuda"))
            slot_user = heads.project_user(frames[frame_index].to("cuda")[None]).to(
                slot_text.dtype
            )[None]
            hidden = run_slots(
                slot_text, slot_user, torch.tensor([[is_closed]], device="cuda")
            )
            logits = causal_lm.lm_head(hidden)
            token_id = int(logits.argmax().item())
            yield_out = heads.readout_yield_logits(
                hidden,
                frames[frame_index].to("cuda"),
                audio_history=yield_history,
                is_text_frame=torch.tensor(not is_closed, device="cuda"),
                readout=spec.decode_preset.yield_readout,
            )
            yield_history = yield_out.audio_history
            ref_yield_probs.append(float(yield_out.selected_logits.sigmoid().item()))

            emitted_token: int | None = None
            if (
                reply_ids is not None
                and not text_finished
                and token_id not in (spec.pad_token_id, spec.tool_open_token_id)
            ):
                if token_id == spec.im_end_token_id:
                    text_finished = True
                    reply_ids = None
                else:
                    reply_ids.append(token_id)
                    emitted_token = token_id
            else:
                pass

            if token_id == spec.im_start_token_id:
                previous_header = spec.im_start_token_id
                for forced_token in header_tail:
                    header_embed = embed_layer(
                        torch.tensor([[previous_header]], device="cuda")
                    )
                    run_slots(
                        header_embed,
                        torch.zeros_like(header_embed),
                        torch.zeros((1, 1), dtype=torch.bool, device="cuda"),
                    )
                    previous_header = forced_token
                is_open = True
                last_header_embed = embed_layer(
                    torch.tensor([[previous_header]], device="cuda")
                )
                first_hidden = run_slots(
                    last_header_embed,
                    torch.zeros_like(last_header_embed),
                    torch.zeros((1, 1), dtype=torch.bool, device="cuda"),
                )
                first_logits = causal_lm.lm_head(first_hidden).clone()
                first_logits[spec.pad_token_id] = float("-inf")
                first_token = int(first_logits.argmax().item())
                reply_ids = []
                text_finished = False
                if first_token == spec.im_end_token_id:
                    text_finished = True
                    reply_ids = None
                else:
                    reply_ids.append(first_token)
                    emitted_token = first_token
                token_id = first_token
            else:
                pass
            ref_tokens.append(emitted_token)
            prev_token_id = token_id

    return ref_tokens, ref_yield_probs


@pytest.mark.accelerator
@pytest.mark.benchmark
@pytest.mark.serial
@pytest.mark.parametrize(
    ("env_var", "is_hybrid"),
    [
        ("AMPHIONLIVE_9B_MODEL_DIR", True),
        ("AMPHIONLIVE_4B_MODEL_DIR", False),
        ("AMPHIONLIVE_1_7B_MODEL_DIR", False),
    ],
)
def test_gpu_thinker_parity_isolation_and_timings(
    env_var: str, is_hybrid: bool
) -> None:
    """Verify BF16 SGLang Thinker parity vs PyTorch, N=2 isolation, and micro-timings."""
    from tests.unit_test.fixtures.accelerator import require_cuda

    require_cuda()
    model_dir = os.environ.get(env_var)
    if not model_dir or not Path(model_dir).is_dir():
        pytest.skip(f"Set {env_var} to an exported AmphionLive model directory")
    else:
        pass

    torch.manual_seed(42)
    frames_a = torch.randn(32, 1024) * 0.05
    frames_b = torch.randn(32, 1024) * 0.08
    prompt_a = "Say hello in five short words."
    prompt_b = "Count from one to ten."

    scheduler = create_thinker_scheduler(
        model_dir,
        dtype="bfloat16",
        device="cuda",
        gpu_id=0,
        max_open_sessions=4,
        total_gpu_memory_fraction=0.55,
    )
    sgl_runner = scheduler.model_runner.tp_worker.model_runner
    if is_hybrid:
        assert not isinstance(
            sgl_runner.prefill_cuda_graph_runner, PrefillCudaGraphRunner
        )
    else:
        assert isinstance(sgl_runner.prefill_cuda_graph_runner, PrefillCudaGraphRunner)
    scheduler.outbox = queue.Queue()
    loop_thread = threading.Thread(target=scheduler.start, daemon=True)
    loop_thread.start()
    try:
        solo_outputs = run_gpu_thinker_session(
            scheduler, "solo-a", mode="qa", insert_text=prompt_a, frames=frames_a
        )
        # Concurrent N=2 interleaved run verifies hybrid Mamba + KV state isolation.
        sid_a = SessionIdentity("iso-a")
        sid_b = SessionIdentity("iso-b")
        for sid, prompt in ((sid_a, prompt_a), (sid_b, prompt_b)):
            open_op = SessionOperation(
                operation="open", session_identity=sid, stages=("thinker",)
            )
            send_scheduler_request(
                scheduler,
                f"{sid.id}-open",
                StagePayload(
                    f"{sid.id}-open",
                    OmniRequest(
                        None,
                        params={"mode": "qa"},
                        metadata={SESSION_METADATA_KEY: open_op.to_dict()},
                    ),
                    None,
                ),
            )
            ins_chunk = TimedChunk(
                "text",
                0.0,
                0.0,
                0,
                {"role": "user", "text": prompt},
                format=AMPHIONLIVE_INSERT_FORMAT,
                eos=False,
            )
            ins_op = SessionOperation(
                operation="append",
                session_identity=sid,
                stages=("thinker",),
                chunk=ins_chunk,
            )
            send_scheduler_request(
                scheduler,
                f"{sid.id}-ins",
                StagePayload(
                    f"{sid.id}-ins",
                    OmniRequest(
                        None,
                        params={},
                        metadata={SESSION_METADATA_KEY: ins_op.to_dict()},
                    ),
                    {
                        "encoder_frame": None,
                        "insert": {"role": "user", "text": prompt},
                        "frame_index": 0,
                        "eos": False,
                        "micro_timings": {},
                    },
                ),
            )
        interleaved_a: list[dict[str, object]] = []
        for frame_index in range(int(frames_a.shape[0])):
            req_a = f"iso-a-f-{frame_index}"
            req_b = f"iso-b-f-{frame_index}"
            for sid, req_id, frame_tensor in (
                (sid_a, req_a, frames_a[frame_index]),
                (sid_b, req_b, frames_b[frame_index]),
            ):
                audio_chunk = TimedChunk(
                    "audio",
                    frame_index * 80.0,
                    80.0,
                    frame_index + 1,
                    b"",
                    format="pcm16",
                    eos=False,
                )
                append_op = SessionOperation(
                    operation="append",
                    session_identity=sid,
                    stages=("thinker",),
                    chunk=audio_chunk,
                )
                scheduler.inbox.put(
                    IncomingMessage(
                        req_id,
                        "new_request",
                        StagePayload(
                            req_id,
                            OmniRequest(
                                None,
                                params={},
                                metadata={SESSION_METADATA_KEY: append_op.to_dict()},
                            ),
                            {
                                "encoder_frame": frame_tensor,
                                "block_rms": 0.001,
                                "speech_prob": 0.0,
                                "is_listening_speech": False,
                                "is_talking_over_speech": False,
                                "frame_index": frame_index,
                                "insert": None,
                                "eos": False,
                                "micro_timings": {},
                            },
                        ),
                    )
                )
            received: dict[str, dict[str, object]] = {}
            while len(received) < 2:
                message = scheduler.outbox.get(timeout=90.0)
                if message.type == "error":
                    raise RuntimeError(f"Batch error: {message.data}")
                elif message.type == "result":
                    assert isinstance(message.data, StagePayload)
                    assert isinstance(message.data.data, dict)
                    received[message.request_id] = message.data.data
                else:
                    pass
            interleaved_a.append(received[req_a])
        for sid in (sid_a, sid_b):
            close_op = SessionOperation(
                operation="close", session_identity=sid, stages=("thinker",)
            )
            send_scheduler_request(
                scheduler,
                f"{sid.id}-close",
                StagePayload(
                    f"{sid.id}-close",
                    OmniRequest(
                        None,
                        params={},
                        metadata={SESSION_METADATA_KEY: close_op.to_dict()},
                    ),
                    None,
                ),
            )
    finally:
        scheduler.stop()
        loop_thread.join(timeout=15.0)
        del scheduler
        torch.cuda.empty_cache()

    solo_tokens = [entry["reply_token_id"] for entry in solo_outputs]
    solo_yields = [float(entry["yield_prob"]) for entry in solo_outputs]
    iso_tokens = [entry["reply_token_id"] for entry in interleaved_a]
    iso_yields = [float(entry["yield_prob"]) for entry in interleaved_a]

    assert solo_tokens == iso_tokens
    iso_yield_deltas = [abs(a - b) for a, b in zip(solo_yields, iso_yields)]
    assert statistics.fmean(iso_yield_deltas) <= 1e-3
    assert max(iso_yield_deltas) <= 1e-2

    ref_tokens, ref_yields = run_pytorch_reference_session(
        model_dir, is_hybrid=is_hybrid, insert_text=prompt_a, frames=frames_a
    )
    torch.cuda.empty_cache()
    agreement = sum(a == b for a, b in zip(solo_tokens, ref_tokens)) / len(ref_tokens)
    ref_yield_deltas = [abs(a - b) for a, b in zip(solo_yields, ref_yields)]
    # Measured BF16 prefill-CG vs PyTorch SDPA single-frame max delta on seeded inputs is 2.84e-3 (mean <= 1e-3).
    max_ref_yield_limit = 5e-3
    assert agreement >= 0.99
    assert statistics.fmean(ref_yield_deltas) <= 1e-3
    assert max(ref_yield_deltas) <= max_ref_yield_limit

    steady_timings = [entry["micro_timings"] for entry in solo_outputs[4:]]
    for metric_key in (
        "audio_proj_ms",
        "fusion_window_ms",
        "sglang_backbone_ms",
        "yield_head_ms",
        "thinker_step_ms",
    ):
        metric_values = [float(timing[metric_key]) for timing in steady_timings]
        assert statistics.median(metric_values) > 0.0


def test_create_thinker_scheduler_resolves_device_before_loading_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.models.amphionlive import thinker as thinker_module
    from sglang_omni.models.amphionlive.thinker import create_thinker_scheduler

    calls: list[tuple[str | None, int | None]] = []

    class DeviceProbeError(RuntimeError):
        pass

    def fake_resolve(device: str | None, gpu_id: int | None) -> str:
        calls.append((device, gpu_id))
        raise DeviceProbeError("device resolved first")

    monkeypatch.setattr(thinker_module, "resolve_concrete_device", fake_resolve)
    with pytest.raises(DeviceProbeError, match="device resolved first"):
        create_thinker_scheduler("unused", device="cuda", gpu_id=1)
    assert calls == [("cuda", 1)]


def test_create_thinker_scheduler_passes_unindexed_device_to_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_thinker_scheduler must pass unindexed device type + gpu_id to builder.build."""
    from sglang_omni.models.amphionlive import thinker as thinker_module
    from sglang_omni.models.amphionlive.thinker import (
        AmphionLiveThinkerEngineBuilder,
        create_thinker_scheduler,
    )

    recorded: list[tuple[str, int]] = []
    stub_spec = make_test_spec()

    def fake_from_model_dir(model_dir: str) -> AmphionLiveSpec:
        del model_dir
        return stub_spec

    def fake_build(
        self: AmphionLiveThinkerEngineBuilder,
        model_path: str,
        *,
        dtype: str,
        device: str,
        gpu_id: int,
        server_args_overrides: object = None,
        total_gpu_memory_fraction: float | None = None,
    ) -> object:
        del self, model_path, dtype, server_args_overrides, total_gpu_memory_fraction
        recorded.append((device, gpu_id))
        return "fake-scheduler"

    monkeypatch.setattr(AmphionLiveSpec, "from_model_dir", fake_from_model_dir)
    monkeypatch.setattr(AmphionLiveThinkerEngineBuilder, "build", fake_build)
    monkeypatch.setattr(
        thinker_module,
        "resolve_concrete_device",
        lambda device, gpu_id: torch.device(
            f"{device}:{gpu_id}" if gpu_id is not None and device != "cpu" else device
        ),
    )

    assert (
        create_thinker_scheduler("unused", device="cuda", gpu_id=2) == "fake-scheduler"
    )
    assert (
        create_thinker_scheduler("unused", device="cpu", gpu_id=None)
        == "fake-scheduler"
    )
    assert recorded == [("cuda", 2), ("cpu", 0)]


def test_dense_qwen3_decode_reads_static_decode_embeds_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dense Qwen3 decode capture with pending_decode_embeds=None must bind static buffer."""
    from types import SimpleNamespace

    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    from sglang_omni.models.amphionlive.thinker import AmphionLiveQwen3ForCausalLM

    class StubDenseModel(AmphionLiveQwen3ForCausalLM):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.embed = torch.nn.Embedding(32, 16)
            self.pending_decode_embeds = None
            self.decode_embeds_buffer = None

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.embed

    seen_ptrs: list[int] = []
    seen_values: list[torch.Tensor] = []

    def fake_super_forward(
        self: object,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: object,
        input_embeds: torch.Tensor | None = None,
        get_embedding: bool = False,
        pp_proxy_tensors: object = None,
    ) -> torch.Tensor:
        del self, input_ids, positions, forward_batch, get_embedding, pp_proxy_tensors
        assert input_embeds is not None
        seen_ptrs.append(input_embeds.data_ptr())
        seen_values.append(input_embeds.clone())
        return input_embeds

    monkeypatch.setattr(SGLangQwen3ForCausalLM, "forward", fake_super_forward)

    model = StubDenseModel()
    static_buf = model.ensure_decode_embeds_buffer(8)
    decode_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
    input_ids = torch.tensor([1, 2], dtype=torch.long)
    positions = torch.tensor([5, 6], dtype=torch.long)

    # Capture step: pending_decode_embeds is None, must still read from static_buf.
    model.set_decode_input_embeds(None)
    model.forward(input_ids=input_ids, positions=positions, forward_batch=decode_batch)
    assert seen_ptrs[-1] == static_buf.data_ptr()

    # Burst decode replay step: fused residual embeds copied in-place into static_buf.
    fused_burst = torch.randn(2, 16)
    model.set_decode_input_embeds(fused_burst)
    model.forward(input_ids=input_ids, positions=positions, forward_batch=decode_batch)
    assert seen_ptrs[-1] == static_buf.data_ptr()
    assert torch.allclose(seen_values[-1], fused_burst)


@pytest.mark.accelerator
def test_dense_static_decode_embeds_buffer_cuda_graph_replay_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Synthetic-weights CUDA graph test: replay preserves in-place fusion residuals."""
    from tests.unit_test.fixtures.accelerator import require_cuda

    require_cuda()

    from types import SimpleNamespace

    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    from sglang_omni.models.amphionlive.thinker import AmphionLiveQwen3ForCausalLM

    device = torch.device("cuda")

    class StubDenseGraphModel(AmphionLiveQwen3ForCausalLM):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.embed = torch.nn.Embedding(32, 16, device=device, dtype=torch.bfloat16)
            self.head = torch.nn.Linear(
                16, 32, bias=False, device=device, dtype=torch.bfloat16
            )
            self.pending_decode_embeds = None
            self.decode_embeds_buffer = None

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.embed

    def fake_super_forward(
        self: StubDenseGraphModel,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: object,
        input_embeds: torch.Tensor | None = None,
        get_embedding: bool = False,
        pp_proxy_tensors: object = None,
    ) -> torch.Tensor:
        del positions, forward_batch, get_embedding, pp_proxy_tensors
        hidden = input_embeds if input_embeds is not None else self.embed(input_ids)
        return self.head(hidden)

    monkeypatch.setattr(SGLangQwen3ForCausalLM, "forward", fake_super_forward)

    model = StubDenseGraphModel().eval()
    model.ensure_decode_embeds_buffer(4)
    decode_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
    input_ids = torch.tensor([3, 7], dtype=torch.long, device=device)
    positions = torch.tensor([10, 11], dtype=torch.long, device=device)
    output_buf = torch.empty((2, 32), dtype=torch.bfloat16, device=device)

    # Warmup and capture while pending_decode_embeds is None (matches SGLang capture).
    model.set_decode_input_embeds(None)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            out = model.forward(
                input_ids=input_ids, positions=positions, forward_batch=decode_batch
            )
            output_buf.copy_(out)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = model.forward(
            input_ids=input_ids, positions=positions, forward_batch=decode_batch
        )
        output_buf.copy_(captured)

    # Replay with non-zero fusion residual embeddings copied into the static buffer.
    fused_burst = torch.randn((2, 16), device=device, dtype=torch.bfloat16)
    model.set_decode_input_embeds(fused_burst)
    graph.replay()
    torch.cuda.synchronize()

    expected = model.head(fused_burst)
    max_abs = float((output_buf.float() - expected.float()).abs().max().item())
    assert max_abs <= 1e-4
