# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen3-Omni single-node text-only Prefill/Decode disaggregation."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import torch
from sglang.srt.arg_groups.overrides import resolved_view
from sglang.srt.managers.schedule_batch import MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.client.types import CompletionStreamChunk
from sglang_omni.config import (
    EndpointsConfig,
    EngineArgs,
    EngineStageConfig,
    ProcessConfig,
    StagePlacementPlanner,
)
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.topology import (
    compile_logical_processes,
    resolve_coordinator_max_in_flight,
)
from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.models.qwen3_omni import bootstrap as qwen_bootstrap
from sglang_omni.models.qwen3_omni import stages as qwen_stages
from sglang_omni.models.qwen3_omni.components.preprocessor import Qwen3OmniPreprocessor
from sglang_omni.models.qwen3_omni.components.streaming_detokenizer import (
    build_decode_result,
)
from sglang_omni.models.qwen3_omni.config import (
    THINKER_DECODE_STAGE,
    THINKER_PREFILL_STAGE,
    Qwen3OmniSpeechPipelineConfig,
    Qwen3OmniTextPDPipelineConfig,
    Variants,
    build_server_warmup_request,
)
from sglang_omni.models.qwen3_omni.payload_types import Qwen3OmniPipelineState
from sglang_omni.models.qwen3_omni.pd_adapters import (
    QWEN3_OMNI_MROPE_RESUME_SCHEMA,
    QWEN3_OMNI_TEXT_PD_AUDIO_ERROR,
    build_qwen3_omni_pd_state,
    make_qwen3_omni_pd_state_restorer,
    validate_text_pd_output_modalities,
)
from sglang_omni.models.qwen3_omni.placement import Qwen3OmniPlacementPolicy
from sglang_omni.models.qwen3_omni.request_builders import (
    project_thinker_to_decode,
    resolve_preprocessing_next_stages_text_pd,
)
from sglang_omni.pipeline.runtime_config import prepare_pipeline_runtime
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.pd_utils import (
    DecodeContinuation,
    continuation_from_req,
    req_from_continuation,
)
from sglang_omni.serve.openai_api import create_app
from tests.unit_test.fixtures.pd_fakes import ReqPool, prefill_req

REPO_ROOT = Path(__file__).resolve().parents[3]


def validate_pd_config(config: Qwen3OmniTextPDPipelineConfig) -> None:
    compile_logical_processes(config)
    plan = StagePlacementPlanner(config).build()
    Qwen3OmniPlacementPolicy().validate(config, plan)


def make_text_pd_config(**overrides: object) -> Qwen3OmniTextPDPipelineConfig:
    return Qwen3OmniTextPDPipelineConfig(
        model_path="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        **overrides,
    )


def test_text_pd_variant_topology_and_warmup_request() -> None:
    assert Variants["text-pd"] is Qwen3OmniTextPDPipelineConfig
    config = make_text_pd_config()
    stage_names = [stage.name for stage in config.stages]
    assert stage_names == [
        "preprocessing",
        "image_encoder",
        "audio_encoder",
        THINKER_PREFILL_STAGE,
        THINKER_DECODE_STAGE,
        "decode",
    ]
    assert "mm_aggregate" not in stage_names
    assert [stage.process for stage in config.stages] == stage_names

    prefill = config.stage_named(THINKER_PREFILL_STAGE)
    decode = config.stage_named(THINKER_DECODE_STAGE)
    assert isinstance(prefill, EngineStageConfig)
    assert isinstance(decode, EngineStageConfig)
    assert prefill.gpu == 0
    assert decode.gpu == 1
    assert prefill.wait_for == ["preprocessing", "image_encoder", "audio_encoder"]
    assert prefill.next == THINKER_DECODE_STAGE
    assert prefill.stream_to == []
    assert decode.next == "decode"
    assert decode.stream_to == ["decode"]
    assert config.tensor_parallel_disable_custom_all_reduce_stages == ()
    assert config.topology_gated_custom_all_reduce_stages() == set()
    assert config.supported_chat_output_modalities == frozenset({"text"})

    warmup = build_server_warmup_request(config)
    assert warmup.modalities == ["text"]
    validate_pd_config(config)


@pytest.mark.parametrize(
    ("config_filename", "expected_prefill_frac", "expected_prefill_cg_max"),
    [
        ("qwen3_omni_text_pd_h100_bf16.yaml", 0.85, 2048),
        ("qwen3_omni_text_pd_h200_bf16.yaml", 0.90, None),
    ],
)
def test_example_text_pd_yamls_load_and_validate(
    config_filename: str,
    expected_prefill_frac: float,
    expected_prefill_cg_max: int | None,
) -> None:
    yaml_path = REPO_ROOT / "examples" / "configs" / config_filename
    config = ConfigManager.from_file(str(yaml_path)).config
    assert isinstance(config, Qwen3OmniTextPDPipelineConfig)
    prefill = config.stage_named(THINKER_PREFILL_STAGE)
    assert prefill.gpu_memory_fraction == expected_prefill_frac
    actual_cg_max = (
        prefill.engine.overrides().get("cuda_graph_max_bs_prefill")
        if prefill.engine is not None
        else None
    )
    assert actual_cg_max == expected_prefill_cg_max
    validate_pd_config(config)


def test_coordinator_admission_cap_tracks_decode_in_2p1d_and_1p2d(
    tmp_path: Path,
) -> None:
    config_2p1d = make_text_pd_config(
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
        processes={
            THINKER_PREFILL_STAGE: ProcessConfig(
                num_replicas=2, replica_devices=[0, 1]
            ),
        },
    )
    config_2p1d.stage_named("image_encoder").gpu_memory_fraction = 0.02
    config_2p1d.stage_named("audio_encoder").gpu_memory_fraction = 0.02
    config_2p1d.stage_named(THINKER_PREFILL_STAGE).gpu_memory_fraction = 0.90
    config_2p1d.stage_named(THINKER_PREFILL_STAGE).engine = EngineArgs(
        max_running_requests=64, max_queued_requests=0
    )
    config_2p1d.stage_named(THINKER_DECODE_STAGE).gpu = 2
    config_2p1d.stage_named(THINKER_DECODE_STAGE).gpu_memory_fraction = 0.92
    config_2p1d.stage_named(THINKER_DECODE_STAGE).engine = EngineArgs(
        max_running_requests=32, max_queued_requests=0
    )
    prep_2p1d = prepare_pipeline_runtime(config_2p1d)
    try:
        assert (
            resolve_coordinator_max_in_flight(
                config_2p1d, logical_process_plan=prep_2p1d.logical_process_plan
            )
            == 32
        )
        assert len(prep_2p1d.placement_plan.instances_of(THINKER_PREFILL_STAGE)) == 2
        assert len(prep_2p1d.placement_plan.instances_of(THINKER_DECODE_STAGE)) == 1
    finally:
        prep_2p1d.runtime_dir.close()

    config_1p2d = make_text_pd_config(
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
        processes={
            THINKER_DECODE_STAGE: ProcessConfig(num_replicas=2, replica_devices=[1, 2]),
        },
    )
    config_1p2d.stage_named(THINKER_PREFILL_STAGE).engine = EngineArgs(
        max_running_requests=32, max_queued_requests=0
    )
    config_1p2d.stage_named(THINKER_DECODE_STAGE).engine = EngineArgs(
        max_running_requests=64, max_queued_requests=0
    )
    prep_1p2d = prepare_pipeline_runtime(config_1p2d)
    try:
        assert (
            resolve_coordinator_max_in_flight(
                config_1p2d, logical_process_plan=prep_1p2d.logical_process_plan
            )
            == 128
        )
        assert len(prep_1p2d.placement_plan.instances_of(THINKER_PREFILL_STAGE)) == 1
        assert len(prep_1p2d.placement_plan.instances_of(THINKER_DECODE_STAGE)) == 2
    finally:
        prep_1p2d.runtime_dir.close()


def test_speech_coordinator_admission_still_follows_thinker_not_talker() -> None:
    speech_capped = Qwen3OmniSpeechPipelineConfig(model_path="dummy")
    speech_capped.stage_named("thinker").engine = EngineArgs(
        max_running_requests=64, max_queued_requests=0
    )
    speech_capped.stage_named("talker_ar").engine = EngineArgs(
        max_running_requests=32, max_queued_requests=0
    )
    plan_capped, _ = compile_logical_processes(speech_capped)
    assert (
        resolve_coordinator_max_in_flight(
            speech_capped, logical_process_plan=plan_capped
        )
        == 64
    )

    speech_uncapped = Qwen3OmniSpeechPipelineConfig(model_path="dummy")
    speech_uncapped.stage_named("thinker").engine = EngineArgs(max_running_requests=64)
    speech_uncapped.stage_named("talker_ar").engine = EngineArgs(
        max_running_requests=32, max_queued_requests=0
    )
    plan_uncapped, _ = compile_logical_processes(speech_uncapped)
    assert (
        resolve_coordinator_max_in_flight(
            speech_uncapped, logical_process_plan=plan_uncapped
        )
        is None
    )


def test_placement_allows_same_gpu_separate_processes_but_rejects_same_process() -> (
    None
):
    unbudgeted_same_gpu = make_text_pd_config()
    unbudgeted_same_gpu.stage_named(THINKER_DECODE_STAGE).gpu = 0
    with pytest.raises(ValueError, match="explicit gpu_memory_fraction"):
        validate_pd_config(unbudgeted_same_gpu)

    budgeted_same_gpu = make_text_pd_config()
    budgeted_same_gpu.stage_named(THINKER_PREFILL_STAGE).gpu_memory_fraction = 0.45
    budgeted_same_gpu.stage_named(THINKER_DECODE_STAGE).gpu = 0
    budgeted_same_gpu.stage_named(THINKER_DECODE_STAGE).gpu_memory_fraction = 0.45
    validate_pd_config(budgeted_same_gpu)

    same_process = make_text_pd_config()
    same_process.stage_named(THINKER_DECODE_STAGE).process = THINKER_PREFILL_STAGE
    same_process.stage_named(THINKER_DECODE_STAGE).gpu = 0
    with pytest.raises(ValueError, match="separate OS processes"):
        validate_pd_config(same_process)


def test_placement_rejects_invalid_pd_engine_settings() -> None:
    bad_radix = make_text_pd_config()
    bad_radix.stage_named(THINKER_DECODE_STAGE).engine = EngineArgs(
        disable_radix_cache=False
    )
    with pytest.raises(ValueError, match="disable_radix_cache=True"):
        validate_pd_config(bad_radix)

    bad_mixed = make_text_pd_config()
    bad_mixed.stage_named(THINKER_PREFILL_STAGE).engine = EngineArgs(
        enable_mixed_chunk=True
    )
    with pytest.raises(ValueError, match="enable_mixed_chunk=False"):
        validate_pd_config(bad_mixed)

    bad_spec = make_text_pd_config()
    bad_spec.stage_named(THINKER_DECODE_STAGE).engine = EngineArgs(
        speculative_algorithm="EAGLE3"
    )
    with pytest.raises(ValueError, match="speculative decoding"):
        validate_pd_config(bad_spec)

    bad_page_size = make_text_pd_config()
    bad_page_size.stage_named(THINKER_PREFILL_STAGE).engine = EngineArgs(page_size=16)
    bad_page_size.stage_named(THINKER_DECODE_STAGE).engine = EngineArgs(page_size=16)
    with pytest.raises(ValueError, match="page_size == 1"):
        validate_pd_config(bad_page_size)

    mismatched_dtype = make_text_pd_config()
    mismatched_dtype.stage_named(THINKER_PREFILL_STAGE).engine = EngineArgs(
        kv_cache_dtype="fp8_e4m3"
    )
    with pytest.raises(ValueError, match="matching engine.kv_cache_dtype"):
        validate_pd_config(mismatched_dtype)

    dtype_alias_ok = make_text_pd_config()
    dtype_alias_ok.stage_named(THINKER_PREFILL_STAGE).engine = EngineArgs(dtype="bf16")
    dtype_alias_ok.stage_named(THINKER_DECODE_STAGE).engine = EngineArgs(
        dtype="bfloat16"
    )
    validate_pd_config(dtype_alias_ok)

    mismatched_quant = make_text_pd_config()
    mismatched_quant.stage_named(THINKER_PREFILL_STAGE).engine = EngineArgs(
        quantization="fp8"
    )
    with pytest.raises(ValueError, match="matching engine.quantization"):
        validate_pd_config(mismatched_quant)

    mismatched_ctx = make_text_pd_config()
    mismatched_ctx.stage_named(THINKER_PREFILL_STAGE).engine = EngineArgs(
        context_length=8192
    )
    mismatched_ctx.stage_named(THINKER_DECODE_STAGE).engine = EngineArgs(
        context_length=4096
    )
    with pytest.raises(ValueError, match="matching context length"):
        validate_pd_config(mismatched_ctx)

    bad_prefill_decode_graph = make_text_pd_config()
    bad_prefill_decode_graph.stage_named(THINKER_PREFILL_STAGE).engine = EngineArgs(
        disable_decode_cuda_graph=False
    )
    with pytest.raises(ValueError, match="disable_decode_cuda_graph=True"):
        validate_pd_config(bad_prefill_decode_graph)

    bad_stream_to = make_text_pd_config()
    bad_stream_to.stage_named(THINKER_PREFILL_STAGE).stream_to = ["decode"]
    with pytest.raises(ValueError, match="stream_to"):
        validate_pd_config(bad_stream_to)

    bad_decode_next = make_text_pd_config()
    bad_decode_next.stage_named(THINKER_DECODE_STAGE).next = "preprocessing"
    with pytest.raises(ValueError, match="thinker_decode.next"):
        validate_pd_config(bad_decode_next)

    missing_decode_stream = make_text_pd_config()
    missing_decode_stream.stage_named(THINKER_DECODE_STAGE).stream_to = []
    with pytest.raises(ValueError, match="thinker_decode.stream_to"):
        validate_pd_config(missing_decode_stream)

    bad_tp = make_text_pd_config()
    bad_tp.stage_named(THINKER_PREFILL_STAGE).tp_size = 2
    bad_tp.stage_named(THINKER_PREFILL_STAGE).gpu = [0, 1]
    bad_tp.stage_named(THINKER_DECODE_STAGE).gpu = 2
    with pytest.raises(ValueError, match="tp_size == 1"):
        validate_pd_config(bad_tp)


@pytest.mark.parametrize(
    ("encoder_inputs", "expected"),
    [
        ({}, [THINKER_PREFILL_STAGE]),
        (
            {"image_encoder": {"pixel_values": torch.ones(1)}},
            ["image_encoder", THINKER_PREFILL_STAGE],
        ),
        (
            {"audio_encoder": {"input_features": torch.ones(1)}},
            ["audio_encoder", THINKER_PREFILL_STAGE],
        ),
        (
            {
                "image_encoder": {"pixel_values": torch.ones(1)},
                "audio_encoder": {"input_features": torch.ones(1)},
            },
            ["image_encoder", "audio_encoder", THINKER_PREFILL_STAGE],
        ),
    ],
)
def test_preprocessing_routing_for_text_pd(
    encoder_inputs: dict[str, dict[str, object]],
    expected: list[str],
) -> None:
    state = Qwen3OmniPipelineState(encoder_inputs=encoder_inputs)
    payload = StagePayload(
        request_id="req-route",
        request=OmniRequest(inputs="hi"),
        data=state.to_dict(),
    )
    assert resolve_preprocessing_next_stages_text_pd("req-route", payload) == expected


def test_pd_state_builder_and_restorer_mrope_and_zero_tensor_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    req = prefill_req(rid="req-mm", prompt_ids=(11, 999999, 22, 33))
    req.vocab_size = 1000
    mm_inputs = MultimodalInputs(mm_items=[])
    mm_inputs.mrope_positions = torch.arange(12, dtype=torch.long).view(3, 4)
    mm_inputs.mrope_position_delta = torch.tensor([[-120.0]], dtype=torch.float32)
    req.multimodal_inputs = mm_inputs
    req.omni_data.stage_payload = StagePayload(
        request_id="req-mm",
        request=OmniRequest(
            inputs={"messages": [{"role": "user", "content": "base64-image-blob"}]},
            params={"stream": True, "max_new_tokens": 16},
            metadata={"output_modalities": ["text"], "heavy": "drop-me"},
        ),
        data=Qwen3OmniPipelineState(
            prompt={"input_ids": torch.tensor([11, 55, 22, 33], dtype=torch.long)},
            encoder_outs={"image_encoder": {"image_embeds": torch.ones(2, 4)}},
        ).to_dict(),
    )

    continuation = continuation_from_req(req, "t-mm", build_qwen3_omni_pd_state)
    encoded = continuation.encode()
    decoded = DecodeContinuation.decode(encoded)

    assert decoded.origin_input_ids == [11, 55, 22, 33]
    assert decoded.origin_input_ids_unpadded is None
    assert decoded.multimodal_resume == {
        "schema": QWEN3_OMNI_MROPE_RESUME_SCHEMA,
        "mrope_position_delta": -120,
    }
    assert decoded.stage_payload["request"]["inputs"] is None
    assert decoded.stage_payload["request"]["params"] == {
        "stream": True,
        "max_new_tokens": 16,
    }
    assert decoded.stage_payload["request"]["metadata"] == {}
    assert decoded.stage_payload["data"] == {}

    tokenizer = SimpleNamespace(eos_token_id=2, decode=lambda ids, **_: "ok")
    pool = ReqPool()
    restored = req_from_continuation(
        decoded,
        torch.tensor([10, 11, 12, 13], dtype=torch.int64),
        req_to_token_pool=pool,
        state_restorer=make_qwen3_omni_pd_state_restorer(tokenizer=tokenizer),
    )
    assert restored.tokenizer is tokenizer
    assert restored.multimodal_inputs is not None
    assert restored.multimodal_inputs.mrope_positions is None
    assert restored.multimodal_inputs.mrope_position_delta.dtype == torch.long
    assert restored.multimodal_inputs.mrope_position_delta.shape == (1, 1)
    assert int(restored.multimodal_inputs.mrope_position_delta.item()) == -120

    # Positive float delta (e.g. audio-in-video) and text-only (None) round-trip cleanly.
    pos_req = prefill_req(rid="req-pos", prompt_ids=(1, 2, 3, 4))
    pos_req.vocab_size = 1000
    pos_mm = MultimodalInputs(mm_items=[])
    pos_mm.mrope_position_delta = torch.tensor([[15.0]], dtype=torch.float32)
    pos_req.multimodal_inputs = pos_mm
    pos_req.omni_data.stage_payload = StagePayload(
        request_id="req-pos",
        request=OmniRequest(inputs="hi"),
        data=Qwen3OmniPipelineState(prompt={"input_ids": [1, 2, 3, 4]}).to_dict(),
    )
    pos_decoded = DecodeContinuation.decode(
        continuation_from_req(pos_req, "t-pos", build_qwen3_omni_pd_state).encode()
    )
    restored_pos = req_from_continuation(
        pos_decoded,
        torch.tensor([20, 21, 22, 23], dtype=torch.int64),
        req_to_token_pool=pool,
        state_restorer=make_qwen3_omni_pd_state_restorer(tokenizer=tokenizer),
    )

    # Exercise SGLang's decode M-RoPE position calculation on a mixed batch.
    monkeypatch.setattr(
        "sglang.srt.model_executor.forward_batch_info.get_exec",
        lambda: SimpleNamespace(
            deterministic=SimpleNamespace(rl_on_policy_target=None)
        ),
    )
    forward_batch = object.__new__(ForwardBatch)
    forward_batch.seq_lens = torch.tensor([4097, 100, 50], dtype=torch.int32)
    forward_batch.seq_lens_cpu = forward_batch.seq_lens.clone()
    schedule_batch = SimpleNamespace(
        multimodal_inputs=[
            restored.multimodal_inputs,
            restored_pos.multimodal_inputs,
            None,
        ]
    )
    forward_batch._compute_mrope_positions_decode(  # noqa: leading-underscore
        SimpleNamespace(device="cpu"), schedule_batch
    )
    assert forward_batch.mrope_positions.tolist() == [
        [3976, 114, 49],
        [3976, 114, 49],
        [3976, 114, 49],
    ]

    restored_state = Qwen3OmniPipelineState.from_dict(
        restored.omni_data.stage_payload.data
    )
    assert restored_state.prompt["input_ids"].tolist() == [11, 55, 22, 33]


def test_pd_state_builder_omits_zero_delta_and_rejects_invalid_inputs() -> None:
    req = prefill_req(rid="req-text", prompt_ids=(1, 2, 3))
    req.vocab_size = 100
    mm_inputs = MultimodalInputs(mm_items=[])
    mm_inputs.mrope_position_delta = torch.tensor([[0.0]], dtype=torch.float32)
    req.multimodal_inputs = mm_inputs
    req.omni_data.stage_payload = StagePayload(
        request_id="req-text",
        request=OmniRequest(inputs="hi"),
        data=Qwen3OmniPipelineState(prompt={"input_ids": [1, 2, 3]}).to_dict(),
    )
    _, resume, clean_ids = build_qwen3_omni_pd_state(req)
    assert resume is None
    assert clean_ids == [1, 2, 3]

    # Non-integer and NaN float deltas must fail fast.
    for bad_delta in (1.5, float("nan")):
        mm_inputs.mrope_position_delta = torch.tensor(
            [[bad_delta]], dtype=torch.float32
        )
        with pytest.raises(ValueError, match="integer mrope_position_delta"):
            build_qwen3_omni_pd_state(req)
    mm_inputs.mrope_position_delta = torch.tensor([[0]], dtype=torch.long)

    # Length mismatch and out-of-vocab clean IDs must fail fast.
    req.omni_data.stage_payload = StagePayload(
        request_id="req-text",
        request=OmniRequest(inputs="hi"),
        data=Qwen3OmniPipelineState(prompt={"input_ids": [1, 2]}).to_dict(),
    )
    with pytest.raises(ValueError, match="length mismatch"):
        build_qwen3_omni_pd_state(req)

    req.omni_data.stage_payload = StagePayload(
        request_id="req-text",
        request=OmniRequest(inputs="hi"),
        data=Qwen3OmniPipelineState(prompt={"input_ids": [1, 2, 100]}).to_dict(),
    )
    with pytest.raises(ValueError, match="out of vocab range"):
        build_qwen3_omni_pd_state(req)

    req.omni_data.stage_payload = StagePayload(
        request_id="req-text",
        request=OmniRequest(inputs="hi"),
        data={},
    )
    with pytest.raises(ValueError, match="unsalted state.prompt input_ids"):
        build_qwen3_omni_pd_state(req)

    # Restorer rejects unsupported resume schema.
    restorer = make_qwen3_omni_pd_state_restorer(tokenizer=None)
    dummy_payload = StagePayload(
        request_id="req-bad-schema",
        request=OmniRequest(inputs=None),
        data={},
    )
    dummy_data = SimpleNamespace(
        input_ids=torch.tensor([1, 2, 3], dtype=torch.long),
        stage_payload=dummy_payload,
    )
    with pytest.raises(ValueError, match="Unsupported multimodal resume schema"):
        restorer(
            SimpleNamespace(tokenizer=None),
            dummy_data,
            {"schema": "wrong.v1", "mrope_position_delta": -10},
        )


def test_project_and_detokenizer_support_thinker_decode_stage_key() -> None:
    state = Qwen3OmniPipelineState(
        prompt={"input_ids": torch.tensor([1, 2, 3, 4], dtype=torch.long)},
        engine_outputs={
            THINKER_DECODE_STAGE: {
                "output_ids": [10, 11],
                "step": 2,
                "is_final": True,
                "finish_reason": "stop",
                "extra_model_outputs": {"heavy": torch.ones(2)},
            }
        },
    )
    payload = StagePayload(
        request_id="req-detok",
        request=OmniRequest(inputs=None, params={"stream": False}),
        data=state.to_dict(),
    )
    projected = project_thinker_to_decode(payload)
    projected_state = Qwen3OmniPipelineState.from_dict(projected.data)
    assert THINKER_DECODE_STAGE in projected_state.engine_outputs
    assert (
        projected_state.engine_outputs[THINKER_DECODE_STAGE]["extra_model_outputs"]
        == {}
    )

    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "hello")
    result = build_decode_result(
        projected,
        tokenizer=tokenizer,
        eos_token_id=99,
        is_streaming=False,
    )
    assert result["text"] == "hello"
    assert result["usage"] == {
        "prompt_tokens": 4,
        "completion_tokens": 2,
        "total_tokens": 6,
    }


def test_prefill_and_decode_factories_apply_role_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_prefill: dict[str, object] = {}
    captured_decode: dict[str, object] = {}

    def fake_finalize(
        model_path: str,
        *,
        overrides: dict[str, object],
        stage_name: str,
        model_name: str,
        device_type: str,
        max_seq_len: int | None,
        total_gpu_memory_fraction: float | None,
        encoder_mem_reserve: float,
        allowed_prefill_backends: tuple[str, ...] = ("breakable",),
    ) -> tuple[SimpleNamespace, float | None, float]:
        del model_path, model_name, max_seq_len
        effective = (
            round(total_gpu_memory_fraction - encoder_mem_reserve, 3)
            if total_gpu_memory_fraction is not None
            else None
        )
        return (
            SimpleNamespace(
                overrides=dict(overrides),
                device_type=device_type,
                stage_name=stage_name,
                mem_fraction_static=None,
                allowed_prefill_backends=tuple(allowed_prefill_backends),
            ),
            effective,
            encoder_mem_reserve,
        )

    def fake_prefill_sched(server_args: object, gpu_id: int, **kwargs: object) -> str:
        captured_prefill["server_args"] = server_args
        captured_prefill["gpu_id"] = gpu_id
        captured_prefill.update(kwargs)
        return "prefill-scheduler"

    def fake_decode_sched(server_args: object, gpu_id: int, **kwargs: object) -> str:
        captured_decode["server_args"] = server_args
        captured_decode["gpu_id"] = gpu_id
        captured_decode.update(kwargs)
        return "decode-scheduler"

    monkeypatch.setattr(
        qwen_stages,
        "resolve_concrete_device",
        lambda device, gpu_id: torch.device(
            device if device is not None else f"cuda:{gpu_id or 0}"
        ),
    )
    monkeypatch.setattr(qwen_stages, "finalize_thinker_server_args", fake_finalize)
    monkeypatch.setattr(
        qwen_stages, "create_thinker_prefill_scheduler", fake_prefill_sched
    )
    monkeypatch.setattr(
        qwen_stages, "create_thinker_decode_scheduler", fake_decode_sched
    )

    assert (
        qwen_stages.create_sglang_thinker_prefill_executor_from_config(
            "dummy-model",
            device="cuda:0",
            total_gpu_memory_fraction=0.92,
        )
        == "prefill-scheduler"
    )
    prefill_overrides = captured_prefill["server_args"].overrides
    assert prefill_overrides["disable_radix_cache"] is True
    assert prefill_overrides["enable_mixed_chunk"] is False
    assert prefill_overrides["disable_decode_cuda_graph"] is True
    assert captured_prefill["partner_stage"] == THINKER_DECODE_STAGE
    assert captured_prefill["total_gpu_memory_fraction"] == 0.87

    assert (
        qwen_stages.create_sglang_thinker_decode_executor_from_config(
            "dummy-model",
            device="cuda:1",
            total_gpu_memory_fraction=0.92,
        )
        == "decode-scheduler"
    )
    decode_overrides = captured_decode["server_args"].overrides
    assert decode_overrides["disable_radix_cache"] is True
    assert decode_overrides["enable_mixed_chunk"] is False
    assert decode_overrides["cuda_graph_backend_prefill"] == "disabled"
    assert captured_decode["server_args"].allowed_prefill_backends == ()
    assert captured_decode["enable_async_decode"] is True
    assert captured_decode["total_gpu_memory_fraction"] == 0.92

    with pytest.raises(ValueError, match="tp_size == 1"):
        qwen_stages.create_sglang_thinker_prefill_executor_from_config(
            "dummy-model", tp_size=2
        )


def test_prepare_pd_thinker_server_args_validates_real_cuda_graph_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen2ForCausalLM"],
                "model_type": "qwen2",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "vocab_size": 128,
                "max_position_embeddings": 4096,
            }
        )
    )
    monkeypatch.setattr(
        qwen_stages,
        "resolve_concrete_device",
        lambda device, gpu_id: torch.device(
            device if device is not None else f"cuda:{gpu_id or 0}"
        ),
    )
    monkeypatch.setattr(qwen_stages.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        qwen_stages.current_platform, "enable_thinker_decode_graph", lambda: True
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_: SimpleNamespace(total_memory=80 * 1024**3),
    )

    prefill_args, prefill_gpu, prefill_eff, prefill_reserve = (
        qwen_stages.prepare_pd_thinker_server_args(
            str(tmp_path),
            role="prefill",
            stage_name=THINKER_PREFILL_STAGE,
            device="cuda:0",
            gpu_id=None,
            tp_size=1,
            max_seq_len=4096,
            server_args_overrides={"attention_backend": "flashinfer"},
            encoder_mem_reserve=0.05,
            total_gpu_memory_fraction=None,
        )
    )
    prefill_view = resolved_view(prefill_args)
    assert prefill_gpu == 0
    assert prefill_eff is None
    assert prefill_reserve == 0.05
    assert prefill_view.cuda_graph_config.prefill.backend == "breakable"
    assert prefill_view.cuda_graph_config.decode.backend == "disabled"
    assert prefill_view.cuda_graph_config.decode.max_bs == 64

    decode_args, decode_gpu, decode_eff, decode_reserve = (
        qwen_stages.prepare_pd_thinker_server_args(
            str(tmp_path),
            role="decode",
            stage_name=THINKER_DECODE_STAGE,
            device="cuda:1",
            gpu_id=None,
            tp_size=1,
            max_seq_len=4096,
            server_args_overrides={"attention_backend": "flashinfer"},
            encoder_mem_reserve=0.0,
            total_gpu_memory_fraction=None,
        )
    )
    decode_view = resolved_view(decode_args)
    assert decode_gpu == 1
    assert decode_eff is None
    assert decode_reserve == 0.0
    assert decode_view.cuda_graph_config.prefill.backend == "disabled"
    assert decode_view.cuda_graph_config.decode.backend == "full"
    assert decode_view.cuda_graph_config.decode.max_bs == 64

    with pytest.raises(ValueError, match="prefill CUDA graph backend"):
        qwen_stages.prepare_pd_thinker_server_args(
            str(tmp_path),
            role="decode",
            stage_name=THINKER_DECODE_STAGE,
            device="cuda:1",
            gpu_id=None,
            tp_size=1,
            max_seq_len=4096,
            server_args_overrides={
                "attention_backend": "flashinfer",
                "cuda_graph_backend_prefill": "breakable",
            },
            encoder_mem_reserve=0.0,
            total_gpu_memory_fraction=None,
        )

    with pytest.raises(ValueError, match="page_size == 1"):
        qwen_stages.prepare_pd_thinker_server_args(
            str(tmp_path),
            role="prefill",
            stage_name=THINKER_PREFILL_STAGE,
            device="cuda:0",
            gpu_id=None,
            tp_size=1,
            max_seq_len=4096,
            server_args_overrides={"page_size": 16},
            encoder_mem_reserve=0.05,
            total_gpu_memory_fraction=None,
        )

    with pytest.raises(ValueError, match="disable_decode_cuda_graph=True"):
        qwen_stages.prepare_pd_thinker_server_args(
            str(tmp_path),
            role="prefill",
            stage_name=THINKER_PREFILL_STAGE,
            device="cuda:0",
            gpu_id=None,
            tp_size=1,
            max_seq_len=4096,
            server_args_overrides={"disable_decode_cuda_graph": False},
            encoder_mem_reserve=0.05,
            total_gpu_memory_fraction=None,
        )

    # Verify auto-sized PD factory logs resolved mem_fraction_static (not None) and post-load status.
    monkeypatch.setattr(
        qwen_stages,
        "create_thinker_prefill_scheduler",
        lambda *args, **kwargs: "prefill-scheduler",
    )
    caplog.set_level(logging.INFO, logger=qwen_stages.logger.name)
    assert (
        qwen_stages.create_sglang_thinker_prefill_executor_from_config(
            str(tmp_path),
            device="cuda:0",
            server_args_overrides={"attention_backend": "flashinfer"},
        )
        == "prefill-scheduler"
    )
    expected_mem_fraction = resolved_view(prefill_args).mem_fraction_static
    assert expected_mem_fraction is not None
    assert any(
        "sglang_ar_startup" in rec.message
        and f"mem_fraction_static={expected_mem_fraction}" in rec.message
        for rec in caplog.records
    )
    assert any(
        "sglang_ar_started" in rec.message
        and f"mem_fraction_static={expected_mem_fraction}" in rec.message
        for rec in caplog.records
    )


def test_prefill_bootstrap_uses_thinker_model_runner_and_attests_prefill_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeThinkerRunner:
        def __init__(
            self,
            tp_worker: object,
            output_processor: object,
            *,
            capture_prompt_hidden_states: bool,
        ) -> None:
            self.tp_worker = tp_worker
            self.output_processor = output_processor
            self.capture_prompt_hidden_states = capture_prompt_hidden_states

    worker_runner = SimpleNamespace()

    def fake_infra(*args: object, **kwargs: object) -> tuple[object, ...]:
        captured["infra_kwargs"] = kwargs
        return (
            SimpleNamespace(model_runner=worker_runner),
            SimpleNamespace(),
            SimpleNamespace(),
            SimpleNamespace(),
            SimpleNamespace(
                model_path="dummy",
                vocab_size=100,
                hf_config=SimpleNamespace(thinker_config=SimpleNamespace()),
            ),
        )

    def fake_prefill_scheduler(**kwargs: object) -> SimpleNamespace:
        captured["scheduler_kwargs"] = kwargs
        return SimpleNamespace(**kwargs)

    def fake_attest(model_runner: object, **kwargs: object) -> None:
        captured["attested"] = (model_runner, kwargs)

    monkeypatch.setattr(
        "sglang_omni.scheduling.bootstrap.create_sglang_infrastructure", fake_infra
    )
    monkeypatch.setattr(
        "sglang_omni.models.qwen3_omni.thinker_model_runner.Qwen3OmniThinkerModelRunner",
        FakeThinkerRunner,
    )
    monkeypatch.setattr(
        "sglang.srt.utils.hf_transformers_utils.get_tokenizer",
        lambda *args, **kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        "sglang_omni.scheduling.pd_scheduler.OmniPrefillScheduler",
        fake_prefill_scheduler,
    )
    monkeypatch.setattr(
        "sglang_omni.utils.cuda_graph_batch_validator.attest_prefill_cuda_graphs",
        fake_attest,
    )
    monkeypatch.setattr(
        "sglang_omni.scheduling.generation_batch_policy.get_prefill_cuda_graph_backend",
        lambda *_: "breakable",
    )

    qwen_bootstrap.create_thinker_prefill_scheduler(
        SimpleNamespace(disable_cuda_graph=False),
        gpu_id=0,
        stage_name=THINKER_PREFILL_STAGE,
        partner_stage=THINKER_DECODE_STAGE,
        tp_rank=0,
        nccl_port=None,
        total_gpu_memory_fraction=None,
        max_in_flight_handoffs=None,
        prefill_coalesce_requests=0,
        prefill_coalesce_wait_ms=60.0,
        prefill_coalesce_when_idle=False,
        operator_selected_prefill_backend=False,
        continuation_aware_admission=True,
    )
    runner = captured["scheduler_kwargs"]["model_runner"]
    assert type(runner) is FakeThinkerRunner
    assert runner.capture_prompt_hidden_states is False
    assert captured["scheduler_kwargs"]["partner_stage"] == THINKER_DECODE_STAGE
    assert captured["scheduler_kwargs"]["stream_output_builder"] is None
    assert captured["infra_kwargs"]["enable_async_decode"] is False
    assert captured["attested"][0] is worker_runner


def test_decode_bootstrap_uses_plain_base_model_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeModelRunner(ModelRunner):
        def __init__(self, tp_worker: object, output_processor: object) -> None:
            self.tp_worker = tp_worker
            self.output_processor = output_processor

    def fake_infra(*args: object, **kwargs: object) -> tuple[object, ...]:
        captured["infra_kwargs"] = kwargs
        return (
            SimpleNamespace(model_runner=SimpleNamespace()),
            SimpleNamespace(),
            SimpleNamespace(),
            SimpleNamespace(),
            SimpleNamespace(model_path="dummy", vocab_size=100),
        )

    def fake_decode_scheduler(**kwargs: object) -> SimpleNamespace:
        captured["scheduler_kwargs"] = kwargs
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(
        "sglang_omni.scheduling.bootstrap.create_sglang_infrastructure", fake_infra
    )
    monkeypatch.setattr("sglang_omni.model_runner.base.ModelRunner", FakeModelRunner)
    monkeypatch.setattr(
        "sglang.srt.utils.hf_transformers_utils.get_tokenizer",
        lambda *args, **kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        "sglang_omni.scheduling.pd_scheduler.OmniDecodeScheduler",
        fake_decode_scheduler,
    )

    qwen_bootstrap.create_thinker_decode_scheduler(
        SimpleNamespace(),
        gpu_id=1,
        stage_name=THINKER_DECODE_STAGE,
        enable_async_decode=True,
        tp_rank=0,
        nccl_port=None,
        total_gpu_memory_fraction=None,
        async_decode_min_batch_size=1,
        continuation_aware_admission=True,
    )
    assert type(captured["scheduler_kwargs"]["model_runner"]) is FakeModelRunner
    assert captured["scheduler_kwargs"]["emit_transferred_token"] is True
    assert (
        captured["scheduler_kwargs"]["resume_schema"] == QWEN3_OMNI_MROPE_RESUME_SCHEMA
    )
    assert captured["infra_kwargs"]["enable_prefill_input_embeds"] is False
    assert captured["infra_kwargs"]["enable_async_decode"] is True


def test_http_ingress_and_preprocessor_reject_audio_output_modality_400() -> None:
    fake_client = Mock()
    fake_client.completion = Mock(side_effect=AssertionError("must fail before client"))
    fake_client.completion_stream = Mock(
        side_effect=AssertionError("must fail before client")
    )
    app = create_app(
        fake_client,
        model_name="qwen3-omni-text-pd",
        supported_chat_output_modalities=(
            Qwen3OmniTextPDPipelineConfig.supported_chat_output_modalities
        ),
    )

    async def exercise_http() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as http:
            for stream in (False, True):
                resp = await http.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen3-omni-text-pd",
                        "messages": [{"role": "user", "content": "hi"}],
                        "modalities": ["text", "audio"],
                        "stream": stream,
                    },
                )
                assert resp.status_code == 400
                assert "audio" in resp.text.lower()

            case_resp = await http.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3-omni-text-pd",
                    "messages": [{"role": "user", "content": "hi"}],
                    "modalities": [" AUDIO "],
                    "stream": True,
                },
            )
            assert case_resp.status_code == 400

            image_resp = await http.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3-omni-text-pd",
                    "messages": [{"role": "user", "content": "hi"}],
                    "modalities": ["image"],
                    "stream": False,
                },
            )
            assert image_resp.status_code == 400

            empty_resp = await http.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3-omni-text-pd",
                    "messages": [{"role": "user", "content": "hi"}],
                    "modalities": [],
                    "stream": True,
                },
            )
            assert empty_resp.status_code == 400

            gen_resp = await http.post(
                "/generate",
                json={
                    "prompt": "hi",
                    "output_modalities": ["text", "audio"],
                },
            )
            assert gen_resp.status_code == 400

            gen_empty_resp = await http.post(
                "/generate",
                json={
                    "prompt": "hi",
                    "output_modalities": [],
                },
            )
            assert gen_empty_resp.status_code == 400

            speech_resp = await http.post(
                "/v1/audio/speech",
                json={
                    "model": "qwen3-omni-text-pd",
                    "input": "hello",
                    "voice": "alloy",
                },
            )
            assert speech_resp.status_code == 400

    asyncio.run(exercise_http())
    fake_client.completion.assert_not_called()
    fake_client.completion_stream.assert_not_called()

    # Case/whitespace-normalized "TEXT" must stream text deltas without dropping content.
    streaming_client = Mock()

    async def fake_completion_stream(*args: object, **kwargs: object):
        del args, kwargs
        yield CompletionStreamChunk(request_id="r-norm", text="hello", modality="text")
        yield CompletionStreamChunk(
            request_id="r-norm", text="", modality="text", finish_reason="stop"
        )

    streaming_client.completion_stream = Mock(
        side_effect=lambda *a, **kw: fake_completion_stream(*a, **kw)
    )
    streaming_app = create_app(
        streaming_client,
        model_name="qwen3-omni-text-pd",
        supported_chat_output_modalities=(
            Qwen3OmniTextPDPipelineConfig.supported_chat_output_modalities
        ),
    )

    async def exercise_normalized_stream() -> None:
        transport = httpx.ASGITransport(app=streaming_app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as http:
            for requested in (["TEXT"], [" text "]):
                resp = await http.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen3-omni-text-pd",
                        "messages": [{"role": "user", "content": "hi"}],
                        "modalities": requested,
                        "stream": True,
                    },
                )
                assert resp.status_code == 200
                assert '"content": "hello"' in resp.text

    asyncio.run(exercise_normalized_stream())

    # Direct preprocessor guard also enforces the text-only allowlist.
    preprocessor = object.__new__(Qwen3OmniPreprocessor)
    preprocessor.reject_audio_output = True
    for bad_modalities in (
        ["text", "audio"],
        ["image"],
        [" audio "],
        frozenset({"audio"}),
    ):
        bad_payload = StagePayload(
            request_id="direct-bad-modality",
            request=OmniRequest(
                inputs={"messages": [{"role": "user", "content": "hi"}]},
                metadata={"output_modalities": bad_modalities},
            ),
            data=None,
        )
        with pytest.raises(ValueError, match=QWEN3_OMNI_TEXT_PD_AUDIO_ERROR):
            asyncio.run(preprocessor.call_impl(bad_payload))

    # Unspecified output_modalities (None) and explicit text stay allowed on direct calls.
    validate_text_pd_output_modalities(OmniRequest(inputs="hi", metadata={}))
    validate_text_pd_output_modalities(
        OmniRequest(inputs="hi", metadata={"output_modalities": ["text"]})
    )
