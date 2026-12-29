# SPDX-License-Identifier: Apache-2.0
"""CPU tests for FireRedTTS3.

These drive CPUOmniPlatform directly, so the CPU contract is checked on
accelerator hosts too.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from sglang_omni.models.firered_tts3 import engine_builder as engine_builder_module
from sglang_omni.models.firered_tts3 import stages as stages_module
from sglang_omni.models.firered_tts3.config import (
    DEFAULT_MAX_RUNNING_REQUESTS,
    FireRedTTS3PipelineConfig,
)
from sglang_omni.models.firered_tts3.engine_builder import FireRedTTS3EngineBuilder
from sglang_omni.models.firered_tts3.hf_config import load_checkpoint_hf_config
from sglang_omni.models.firered_tts3.vocoder_batch import FireRedTTS3BatchVocoder
from sglang_omni.models.firered_tts3.weights import (
    build_redae_decoder,
    drop_embedding_tables,
)
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform
from sglang_omni.scheduling.message import IncomingMessage
from tests.unit_test.fixtures.firered_tts3 import (
    N_TIMESTEPS,
    make_inputs,
    tiny_cpu_dit,
    tiny_runner,
)
from tests.unit_test.fixtures.firered_tts3_vocoder import (
    audio_tensor,
    make_payload,
    run_streams,
)

PATCH_FRAMES = 4
SAMPLES_PER_PATCH = 3840  # 160 ms of 24 kHz audio per 4-frame latent patch
TINY_DECODER_FIELDS = {
    "dec_hidden_size": 16,
    "dec_intermediate_size": 32,
    "dec_num_hidden_layers": 1,
    "dec_num_attention_heads": 2,
    "dec_num_key_value_heads": 1,
}


def factory_parameters(stage_name: str) -> dict[str, object]:
    configuration = FireRedTTS3PipelineConfig(model_path=str(Path(__file__).parent))
    return dict(configuration.stage_factory_kwargs(stage_name))


def talker_builder(max_running_requests: int) -> FireRedTTS3EngineBuilder:
    return FireRedTTS3EngineBuilder(
        max_running_requests=max_running_requests, **factory_parameters("talker")
    )


def tiny_checkpoint(directory: Path) -> Path:
    (directory / "config.json").write_text(json.dumps(TINY_DECODER_FIELDS))
    torch.manual_seed(1234)
    decoder = build_redae_decoder(load_checkpoint_hf_config(str(directory)))
    drop_embedding_tables(decoder)
    (directory / "redae").mkdir()
    save_file(
        {f"decoder.{key}": value for key, value in decoder.state_dict().items()},
        str(directory / "redae" / "model.safetensors"),
    )
    return directory


def test_talker_factory_reaches_the_engine_builder_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[dict[str, object]] = []
    monkeypatch.setattr(
        FireRedTTS3EngineBuilder,
        "build",
        lambda builder, model_path, **kwargs: built.append(kwargs) or builder,
    )

    builder = stages_module.create_talker_executor(
        "unused", device="cpu", gpu_id=0, **factory_parameters("talker")
    )

    assert isinstance(builder, FireRedTTS3EngineBuilder)
    assert [call["device"] for call in built] == ["cpu"]


def test_vocoder_stage_streams_and_releases_requests_on_cpu(tmp_path: Path) -> None:
    cuda_was_initialized = torch.cuda.is_initialized()
    model_path = tiny_checkpoint(tmp_path)

    vocoder = stages_module.create_vocoder_executor(
        str(model_path), device="cpu", gpu_id=0, **factory_parameters("vocoder")
    )

    assert vocoder.graph_runner is None and vocoder.cold_graph_runner is None
    assert vocoder.batch.decode_stream is None
    generator = torch.Generator().manual_seed(7)
    prompt = torch.randn(1, 8, 64, generator=generator)
    generated = {
        request_id: torch.randn(1, 28, 64, generator=generator)
        for request_id in ("first", "second")
    }
    vocoder.handle_streaming_new_request(
        "cancelled", make_payload(prompt, generated["first"], "cancelled")
    )
    vocoder.handle_stream_chunk_batch(
        [
            IncomingMessage(
                "cancelled",
                "stream_chunk",
                StreamItem(
                    0,
                    prompt,
                    "talker",
                    {
                        "modality": "audio_latents",
                        "stream": True,
                        "prompt_chunk": True,
                        "left_context_size": prompt.shape[1],
                    },
                ),
            )
        ]
    )
    cancelled_state = vocoder.stream_states["cancelled"]
    vocoder.abort("cancelled")
    vocoder.handle_stream_chunk_batch(
        [
            IncomingMessage(
                "cancelled",
                "stream_chunk",
                StreamItem(
                    1,
                    generated["first"][:, :4],
                    "talker",
                    {"modality": "audio_latents", "stream": True},
                ),
            )
        ]
    )
    assert "cancelled" not in vocoder.stream_states
    assert cancelled_state.decoder_state is None
    assert cancelled_state.prompt_latents is None
    assert vocoder.outbox.empty()
    streamed = run_streams(
        vocoder, {request_id: prompt for request_id in generated}, generated
    )
    expected = asyncio.run(
        FireRedTTS3BatchVocoder(
            vocoder.batch.decoder,
            redae_scale=load_checkpoint_hf_config(str(model_path)).redae_scale,
            sample_rate=24000,
        ).decode_payloads(
            [
                make_payload(prompt, latents, request_id)
                for request_id, latents in generated.items()
            ]
        )
    )
    for (request_id, latents), full_decode in zip(generated.items(), expected):
        waveform = streamed[request_id]
        assert waveform.numel() == latents.shape[1] // PATCH_FRAMES * SAMPLES_PER_PATCH
        assert torch.isfinite(waveform).all()
        torch.testing.assert_close(
            waveform, audio_tensor(full_decode), rtol=1e-3, atol=1e-3
        )
    assert torch.cuda.is_initialized() == cuda_was_initialized


@pytest.mark.parametrize(
    ("platform", "overrides", "kv_cache_bytes", "expected_max_total_tokens"),
    [
        (CPUOmniPlatform(), {"max_running_requests": 16}, None, 16 * 8192),
        (CPUOmniPlatform(), {"max_running_requests": 4}, None, 4 * 8192),
        (
            CPUOmniPlatform(),
            {"max_running_requests": 16, "max_total_tokens": 4096},
            None,
            4096,
        ),
        (CPUOmniPlatform(), {"max_running_requests": 16}, 2 * 1024**3, None),
        (XPUOmniPlatform(), {"max_running_requests": 16}, None, None),
    ],
    ids=["cpu", "cpu-running-requests", "cpu-token-cap", "cpu-kv-bytes", "xpu"],
)
def test_cpu_overrides_cap_the_host_ram_kv_pool(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | XPUOmniPlatform,
    overrides: dict[str, object],
    kv_cache_bytes: int | None,
    expected_max_total_tokens: int | None,
) -> None:
    monkeypatch.setattr(engine_builder_module, "current_platform", platform)
    monkeypatch.setattr(
        engine_builder_module, "peek_stage_kv_cache_bytes", lambda: kv_cache_bytes
    )
    builder = talker_builder(DEFAULT_MAX_RUNNING_REQUESTS)

    builder.adjust_overrides(overrides)

    assert overrides.get("max_total_tokens") == expected_max_total_tokens
    assert builder.max_running_requests == overrides["max_running_requests"]


def test_cpu_flow_stays_on_the_eager_euler_loop() -> None:
    cpu = torch.device("cpu")
    dit = tiny_cpu_dit()
    builder = talker_builder(DEFAULT_MAX_RUNNING_REQUESTS)

    model = SimpleNamespace(dit=dit, weights_locked=False)

    builder.compile_model(model, None)
    builder.capture_flow_graphs(model)

    assert builder.flow_dit_stack is None and not model.weights_locked
    assert builder.flow_graphs is None
    runner = tiny_runner(dit, cpu)
    history_latents, noise_latents, conditioning = make_inputs(
        cpu, torch.Generator().manual_seed(5), 1
    )
    guidance_scales = torch.full((1, 1, 1), 2.0)
    assert (
        runner.run(
            history_latents, noise_latents, conditioning, guidance_scales, N_TIMESTEPS
        )
        is None
    )
    assert runner.enabled and runner.counters["eager"] == 1
