# SPDX-License-Identifier: Apache-2.0
"""Intel XPU tests for Sophon-Realtime: the thinker's pause on a card shared with the talker, and the audio tower on the device."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel

from sglang_omni import platforms
from sglang_omni.config.schema import ProcessConfig
from sglang_omni.config.topology import compile_logical_processes
from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.models.qwen3_tts import streaming_vocoder
from sglang_omni.models.sophon_realtime import model_runner
from sglang_omni.models.sophon_realtime.config import (
    XPU_SHARED_CARD_SPOKEN_DECODE_PAUSE_MS,
    SophonRealtimeSpeechPipelineConfig,
)
from sglang_omni.models.sophon_realtime.hf_config import DuplexJevConfig
from sglang_omni.models.sophon_realtime.model_runner import SophonThinkerModelRunner
from sglang_omni.models.sophon_realtime.processing import encoder_output_lengths
from sglang_omni.models.sophon_realtime.routing import TALKER, THINKER
from sglang_omni.models.sophon_realtime.stages import SophonThinkerEngineBuilder
from sglang_omni.models.sophon_realtime.thinker import (
    DuplexJevAudioTower,
    DuplexJevForConditionalGeneration,
    DuplexJevProjector,
    audio_encoder_config,
)
from sglang_omni.models.sophon_realtime_v2 import deployment
from sglang_omni.models.sophon_realtime_v2.backend import Piece
from sglang_omni.models.sophon_realtime_v2.config import (
    SophonRealtimeV2PipelineConfig,
    SophonV2Options,
)
from sglang_omni.scheduling.types import SchedulerOutput

PAUSE_SECONDS = 0.04
LAST_STEP_END_SECONDS = 100.0


@pytest.mark.parametrize(
    ("is_xpu", "talker_card", "talker_process", "expected_pause_ms"),
    [
        (True, 0, ProcessConfig(), XPU_SHARED_CARD_SPOKEN_DECODE_PAUSE_MS),
        (True, 1, ProcessConfig(), None),
        (True, 0, ProcessConfig(replica_devices=[1]), None),
        (
            True,
            1,
            ProcessConfig(replica_devices=[0]),
            XPU_SHARED_CARD_SPOKEN_DECODE_PAUSE_MS,
        ),
        (
            True,
            1,
            ProcessConfig(num_replicas=2, replica_devices=[0, 1]),
            XPU_SHARED_CARD_SPOKEN_DECODE_PAUSE_MS,
        ),
        (False, 0, ProcessConfig(), None),
    ],
)
def test_the_thinker_pauses_only_on_an_xpu_card_shared_with_the_talker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    is_xpu: bool,
    talker_card: int,
    talker_process: ProcessConfig,
    expected_pause_ms: float | None,
) -> None:
    monkeypatch.setattr(platforms.current_platform, "is_xpu", lambda: is_xpu)
    config = SophonRealtimeSpeechPipelineConfig(model_path=str(tmp_path))
    config.stage_named(TALKER).gpu = talker_card
    config.processes["talker"] = talker_process

    thinker_kwargs = config.stage_factory_kwargs(THINKER)

    assert thinker_kwargs.get("spoken_decode_pause_ms") == expected_pause_ms


def v2_config_with_the_thinker_on_four_cards(
    model_path: Path, thinker_process: str
) -> SophonRealtimeV2PipelineConfig:
    values = SophonRealtimeV2PipelineConfig(model_path=str(model_path)).model_dump()
    for stage in values["stages"]:
        if stage["name"] == THINKER:
            stage.update(tp_size=4, gpu=[0, 1, 2, 3], process=thinker_process)
        elif stage["gpu"] is not None:
            stage["gpu"] = 4
        else:
            pass
    return SophonRealtimeV2PipelineConfig(**values)


def test_the_v2_thinker_spans_four_cards_without_the_shared_card_pause(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(platforms.current_platform, "is_xpu", lambda: True)
    config = v2_config_with_the_thinker_on_four_cards(tmp_path, "thinker_engine")

    compile_logical_processes(config)
    thinker_kwargs = config.stage_factory_kwargs(THINKER)

    assert "spoken_decode_pause_ms" not in thinker_kwargs
    assert thinker_kwargs["thought_yield_s"] == config.duplex.thought_yield


def test_the_v2_thinker_on_four_cards_needs_a_process_of_its_own(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="cannot be shared with"):
        v2_config_with_the_thinker_on_four_cards(tmp_path, "thinker")


def test_the_thinker_runner_is_built_with_the_stage_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ModelRunner, "__init__", lambda *args: None)
    engine_builder = object.__new__(SophonThinkerEngineBuilder)
    engine_builder.spoken_decode_pause_ms = XPU_SHARED_CARD_SPOKEN_DECODE_PAUSE_MS

    runner = engine_builder.make_model_runner(None, None)

    assert runner.spoken_decode_pause_seconds == pytest.approx(PAUSE_SECONDS)


@pytest.mark.parametrize(
    ("pause_seconds", "forward_mode", "is_spoken", "now_seconds", "expected_sleeps"),
    [
        (PAUSE_SECONDS, ForwardMode.DECODE, True, 100.015, [pytest.approx(0.025)]),
        (PAUSE_SECONDS, ForwardMode.DECODE, True, 100.2, [0.0]),
        (PAUSE_SECONDS, ForwardMode.DECODE, False, 100.015, []),
        (PAUSE_SECONDS, ForwardMode.EXTEND, True, 100.015, []),
        (0.0, ForwardMode.DECODE, True, 100.015, []),
    ],
)
def test_only_a_spoken_decode_step_waits_out_the_pause(
    monkeypatch: pytest.MonkeyPatch,
    pause_seconds: float,
    forward_mode: ForwardMode,
    is_spoken: bool,
    now_seconds: float,
    expected_sleeps: list[float],
) -> None:
    sleeps: list[float] = []
    step_output = object()
    monkeypatch.setattr(model_runner.time, "sleep", sleeps.append)
    monkeypatch.setattr(model_runner.time, "perf_counter", lambda: now_seconds)
    monkeypatch.setattr(ModelRunner, "execute", lambda self, output: step_output)
    runner = object.__new__(SophonThinkerModelRunner)
    runner.spoken_decode_pause_seconds = pause_seconds
    runner.spoken_decode_end_seconds = LAST_STEP_END_SECONDS
    scheduler_output = SchedulerOutput(
        requests=[
            SimpleNamespace(data=SimpleNamespace(is_spoken=False)),
            SimpleNamespace(data=SimpleNamespace(is_spoken=is_spoken)),
        ],
        batch_data=SimpleNamespace(forward_mode=forward_mode),
    )

    assert runner.execute(scheduler_output) is step_output

    assert sleeps == expected_sleeps
    assert runner.spoken_decode_end_seconds == (
        now_seconds if expected_sleeps else LAST_STEP_END_SECONDS
    )


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.xpu.is_available(), reason="needs an Intel XPU")
def test_packed_audio_chunks_embed_on_xpu_as_each_chunk_alone() -> None:
    torch.manual_seed(0)
    config = DuplexJevConfig(
        audio_config={
            "num_mel_bins": 16,
            "d_model": 128,
            "encoder_layers": 2,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": 256,
            "downsample_hidden_size": 16,
            "output_dim": 128,
            "n_window": 50,
            "n_window_infer": 800,
            "max_source_positions": 375,
        },
        text_config={"hidden_size": 24},
        hidden_size=48,
    )
    mel_lengths = [300, 170]
    features = torch.randn(len(mel_lengths), 16, max(mel_lengths))
    with (
        get_context().override_server_args(),
        get_parallel().override(attn_tp_size=1, attn_tp_rank=0, tp_group=None),
        torch.no_grad(),
    ):
        thinker = SimpleNamespace(
            audio_tower=DuplexJevAudioTower(audio_encoder_config(config.audio_config)),
            multi_modal_projector=DuplexJevProjector(config, None, prefix=""),
        )
        for module in (thinker.audio_tower, thinker.multi_modal_projector):
            for parameter in module.parameters():
                if parameter.ndim > 1:
                    parameter.normal_(std=0.1)
                else:
                    parameter.uniform_(0.5, 1.5)
            module.to(device="xpu", dtype=torch.bfloat16).eval()
        token_lengths = [
            -(-int(frames) // config.stack_factor)
            for frames in encoder_output_lengths(
                torch.tensor(mel_lengths), 2 * thinker.audio_tower.n_window
            )
        ]
        packed_embeddings = DuplexJevForConditionalGeneration.embed_audio_chunks(
            thinker, features, mel_lengths, token_lengths
        )
        chunk_embeddings = [
            DuplexJevForConditionalGeneration.embed_audio_chunks(
                thinker, features[i : i + 1], [mel_lengths[i]], [token_lengths[i]]
            )
            for i in range(len(mel_lengths))
        ]

    assert packed_embeddings.device.type == "xpu"
    assert packed_embeddings.shape == (sum(token_lengths), 24)
    assert packed_embeddings.abs().sum() > 0
    torch.testing.assert_close(
        packed_embeddings, torch.cat(chunk_embeddings), rtol=0, atol=1e-3
    )


@pytest.mark.parametrize("is_xpu", [True, False])
def test_v2_deployment_warms_up_only_on_xpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, is_xpu: bool
) -> None:
    monkeypatch.setattr(platforms.current_platform, "is_xpu", lambda: is_xpu)
    monkeypatch.setattr(deployment, "session_capabilities", lambda *args: None)
    monkeypatch.setattr(deployment.SophonV2Prompts, "load", lambda path: None)
    monkeypatch.setattr(deployment, "resolve_checkpoint", lambda path: path)
    config = SophonRealtimeV2PipelineConfig(model_path=str(tmp_path))
    built = deployment.build_realtime_deployment(None, config)
    assert (built.warmup is not None) is is_xpu


def test_v2_warm_up_asks_writes_and_speaks() -> None:
    calls: list[str] = []

    class Brain:
        async def turn_probabilities(self, samples, language, assistant_said, version):
            calls.append(f"ask {language} {version}")
            return [1.0, 0.0, 0.0, 0.0]

        async def write(self, conversation, reasoning, said, max_tokens):
            calls.append("write")
            yield Piece(text="Hello.", is_end=True)

        async def say(self, text, voice, language):
            for index in range(2):
                calls.append(f"say {voice} {index}")
                yield np.zeros(1920, np.float32)

    asyncio.run(
        deployment.warm_up(Brain(), SophonV2Options(turn_question_language="zh"), 10.0)
    )
    assert calls == ["ask zh 1", "write", "say chelsie 0", "say chelsie 1"]


@pytest.mark.parametrize(
    ("device", "async_decode", "expected_widths"),
    [
        ("xpu", False, list(range(1, 17))),
        ("xpu", True, []),
        ("cpu", False, []),
        ("cuda", False, []),
    ],
)
def test_vocoder_builds_every_chunk_width_before_serving(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    async_decode: bool,
    expected_widths: list[int],
) -> None:
    widths: list[int] = []
    codec_states = set()

    def decode(codes, codec_state):
        assert codes.shape[:2] == (1, 16)
        widths.append(codes.shape[2])
        codec_states.add(id(codec_state))

    monkeypatch.setattr(
        streaming_vocoder.torch,
        "zeros",
        lambda shape, **kwargs: torch.empty(shape, device="meta"),
    )
    scheduler = object.__new__(streaming_vocoder.Qwen3TTSStreamingVocoderScheduler)
    scheduler.device = torch.device(device)
    scheduler.async_decode = async_decode
    scheduler.incremental_decoder = SimpleNamespace(decode=decode)
    scheduler.decoder = SimpleNamespace(config=SimpleNamespace(num_quantizers=16))
    scheduler.stream_stride = 16
    scheduler.default_initial_chunk_frames = 1
    scheduler.followup_stride_ramp = (2, 4)
    scheduler.stream_followup_stride = 8

    scheduler.warm_up_serving_thread()

    assert widths == expected_widths
    assert len(codec_states) == bool(expected_widths)
