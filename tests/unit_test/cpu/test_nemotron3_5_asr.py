# SPDX-License-Identifier: Apache-2.0
"""Intel CPU execution of the Nemotron 3.5 ASR runner."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from sglang_omni.models.nemotron3_5_asr import config as config_module
from sglang_omni.models.nemotron3_5_asr.config import (
    CPU_MAX_INTRAOP_THREADS,
    Nemotron3_5ASRPipelineConfig,
)
from sglang_omni.models.nemotron3_5_asr.model_runner import Nemotron3_5ASRModelRunner
from sglang_omni.models.nemotron3_5_asr.request_builders import Nemotron3_5ASRRequest
from sglang_omni.pipeline.stage_workers import (
    StageLaunchConfig,
    StageWorkerProcessSpec,
    patched_spawn_env,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.utils import cpu as cpu_utils
from sglang_omni.vendor.nemotron3_5_asr.configuration_nemotron3_5_asr import (
    Nemotron3_5AsrConfig,
)
from sglang_omni.vendor.nemotron3_5_asr.feature_extraction_nemotron_asr_streaming import (
    NemotronAsrStreamingFeatureExtractor,
)
from sglang_omni.vendor.nemotron3_5_asr.modeling_nemotron3_5_asr import (
    Nemotron3_5AsrForRNNT,
)
from sglang_omni.vendor.nemotron3_5_asr.processing_nemotron3_5_asr import (
    Nemotron3_5AsrProcessor,
    ParakeetTokenizer,
)

MEL_BINS = 8
BLANK_TOKEN_ID = 15


@pytest.fixture
def tiny_checkpoint(tmp_path: Path) -> Path:
    config = Nemotron3_5AsrConfig(
        vocab_size=16,
        decoder_hidden_size=8,
        num_decoder_layers=1,
        blank_token_id=BLANK_TOKEN_ID,
        num_prompts=4,
        prompt_intermediate_size=8,
        default_prompt_id=0,
        encoder_config={
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 2,
            "num_mel_bins": MEL_BINS,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "conv_kernel_size": 3,
            "sliding_window": 5,
            "default_num_lookahead_tokens": 3,
            "supported_num_lookahead_tokens": [3, 0],
        },
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = Nemotron3_5AsrForRNNT(config)
    model.generation_config.decoder_start_token_id = BLANK_TOKEN_ID
    model.save_pretrained(tmp_path)
    vocabulary = {
        "<unk>": 0,
        **{f"word{index}": index for index in range(1, BLANK_TOKEN_ID)},
        "<blank>": BLANK_TOKEN_ID,
    }
    tokenizer = ParakeetTokenizer(
        tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="<unk>")),
        pad_token="<blank>",
        unk_token="<unk>",
    )
    Nemotron3_5AsrProcessor(
        feature_extractor=NemotronAsrStreamingFeatureExtractor(feature_size=MEL_BINS),
        tokenizer=tokenizer,
        supported_num_lookahead_tokens=[3, 0],
        default_num_lookahead_tokens=3,
        prompt_dictionary={"auto": 0, "en-US": 1},
        num_prompts=4,
    ).save_pretrained(tmp_path)
    return tmp_path


def test_cpu_runner_runs_eager_float32_streaming_and_offline_without_an_accelerator(
    tiny_checkpoint: Path,
) -> None:
    cuda_was_initialized = torch.cuda.is_initialized()
    xpu_was_initialized = torch.xpu.is_initialized()
    runner = Nemotron3_5ASRModelRunner(
        str(tiny_checkpoint),
        device="cpu",
        enable_encoder_cuda_graph=True,
        encoder_graph_max_batch_size=2,
    )
    runner.configure_encoder_state_pool(2)

    assert runner.graph_backend is None
    assert runner.enable_encoder_cuda_graph is False
    assert runner.encoder_graph_runner is None
    model_tensors = [*runner.model.parameters(), *runner.model.buffers()]
    assert {tensor.device.type for tensor in model_tensors} == {"cpu"}
    assert {parameter.dtype for parameter in runner.model.parameters()} == {
        torch.float32
    }

    noise = np.random.default_rng(0)
    state = runner.new_streaming_decode_state()
    window_samples = [runner.processor.num_samples_first_audio_chunk] + [
        runner.processor.num_samples_per_audio_chunk
    ] * 3
    for window_index, sample_count in enumerate(window_samples):
        chunk = runner.prepare_streaming_chunk(
            (0.1 * noise.standard_normal(sample_count)).astype(np.float32),
            language="auto",
            is_first=window_index == 0,
        )
        assert chunk.input_features.device.type == "cpu"
        assert chunk.input_features.dtype == torch.float32
        result = runner.run_streaming_batch(
            [state], [chunk], requested_languages=["auto"]
        )
        assert result.errors == [None]
    pool = runner.encoder_state_pool
    slot_id = state.encoder_slot.slot_id
    streaming_state = [
        state.decoder_cache.cache,
        state.decoder_cache.hidden_state,
        state.decoder_cache.cell_state,
        pool.key_states[:, slot_id],
        pool.value_states[:, slot_id],
        *(convolution[slot_id] for convolution in pool.convolution_states.values()),
    ]
    assert state.encoder_frames > 0
    assert all(tensor.device.type == "cpu" for tensor in streaming_state)
    assert all(bool(torch.isfinite(tensor).all()) for tensor in streaming_state)
    state.release_encoder_state()

    waveform = (0.1 * noise.standard_normal(16000)).astype(np.float32)
    processor_inputs = runner.processor(
        [waveform], sampling_rate=16000, language=["auto"], return_tensors="pt"
    ).to(device=runner.device, dtype=runner.dtype)
    with torch.inference_mode():
        encoded = runner.model.get_audio_features(
            input_features=processor_inputs.input_features,
            attention_mask=processor_inputs.attention_mask,
            prompt_ids=processor_inputs.prompt_ids,
        ).pooler_output
    assert encoded.dtype == torch.float32
    assert bool(torch.isfinite(encoded).all())
    payload = StagePayload(
        request_id="offline", request=OmniRequest(inputs=b"audio"), data=None
    )
    [offline] = runner.run_batch(
        [
            Nemotron3_5ASRRequest(
                waveform=waveform,
                duration_s=1.0,
                language="auto",
                stage_payload=payload,
            )
        ]
    )
    assert offline.request_id == "offline"
    assert isinstance(offline.data["text"], str)
    assert offline.data["batch_size"] == 1

    runner.close()
    assert torch.cuda.is_initialized() is cuda_was_initialized
    assert torch.xpu.is_initialized() is xpu_was_initialized


@pytest.mark.parametrize(
    ("is_cpu", "cpu_count", "expected"),
    [
        (True, 512, str(CPU_MAX_INTRAOP_THREADS)),
        (True, 8, "8"),
        (False, 512, None),
    ],
)
def test_cpu_platform_bounds_the_stage_omp_threads(
    monkeypatch: pytest.MonkeyPatch,
    is_cpu: bool,
    cpu_count: int,
    expected: str | None,
) -> None:
    monkeypatch.setattr(config_module.current_platform, "is_cpu", lambda: is_cpu)
    monkeypatch.setattr(cpu_utils, "effective_cpu_count", lambda: cpu_count)
    config = Nemotron3_5ASRPipelineConfig(model_path="dummy")
    assert config.resolved_env_defaults().get("OMP_NUM_THREADS") == expected


def test_written_omp_default_wins_over_the_cpu_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config_module.current_platform, "is_cpu", lambda: True)
    monkeypatch.setattr(cpu_utils, "effective_cpu_count", lambda: 512)
    config = Nemotron3_5ASRPipelineConfig(
        model_path="dummy", env_defaults={"OMP_NUM_THREADS": "64"}
    )
    assert config.resolved_env_defaults()["OMP_NUM_THREADS"] == "64"


def test_spawned_stage_uses_the_cpu_bound_instead_of_the_plan_share_unless_exported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config_module.current_platform, "is_cpu", lambda: True)
    monkeypatch.setattr(cpu_utils, "effective_cpu_count", lambda: 512)
    config = Nemotron3_5ASRPipelineConfig(model_path="dummy")
    worker = StageWorkerProcessSpec(
        process_name="asr",
        stage_specs=[
            StageLaunchConfig(
                stage_name="asr",
                env_defaults=config.resolved_stage_env_defaults("asr"),
                written_env=frozenset(config.env_defaults)
                | frozenset(config.stage_named("asr").env),
            )
        ],
        cpu_threads=512,
    )
    assert worker.stage_specs[0].env_defaults["OMP_NUM_THREADS"] == str(
        CPU_MAX_INTRAOP_THREADS
    )
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("SGLANG_OMNI_OMP_FROM_CPU_PLAN", raising=False)
    with patched_spawn_env(worker):
        assert "SGLANG_OMNI_OMP_FROM_CPU_PLAN" not in os.environ
        assert 1 <= int(os.environ["OMP_NUM_THREADS"]) <= CPU_MAX_INTRAOP_THREADS
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    with patched_spawn_env(worker):
        assert os.environ["OMP_NUM_THREADS"] == "7"
