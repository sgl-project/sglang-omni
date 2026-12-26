# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for opt-in Whisper shared beam cross-attention."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

import pytest
import torch
from sglang.srt.beam_search.batch_tail import BeamTail, BeamTailEntry
from sglang.srt.environ import envs
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    WrapperDispatch,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_parallel
from transformers import WhisperConfig

import sglang_omni.model_runner.base as model_runner_base
import sglang_omni.models.whisper_asr.shared_cross_attention_descriptors as descriptors_module
import sglang_omni.platforms as omni_platforms
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.models.whisper_asr.config import (
    WhisperASRFactoryArgs,
    WhisperASRPipelineConfig,
)
from sglang_omni.models.whisper_asr.engine_builder import WhisperASREngineBuilder
from sglang_omni.models.whisper_asr.model_runner import WhisperModelRunner
from sglang_omni.models.whisper_asr.sglang_model import (
    WhisperForConditionalGeneration,
    WhisperModel,
)
from sglang_omni.models.whisper_asr.shared_cross_attention import (
    WhisperSharedCrossAttentionController,
    WhisperSharedCrossAttentionIndicesUpdater,
    WhisperSharedCrossAttentionModelRunner,
)
from sglang_omni.models.whisper_asr.shared_cross_attention_descriptors import (
    DecodeGroupDescriptor,
    build_decode_group_descriptors,
    unsupported_shared_cross_attention_reason,
    write_group_descriptors_to_host_buffer,
)
from sglang_omni.models.whisper_asr.shared_cross_attention_kernels import (
    GROUP_METADATA_COLUMNS,
    MAX_SHARED_GROUP_WIDTH,
    METADATA_COLUMN_ENCODER_LENGTH,
    METADATA_COLUMN_GROUP_SIZE,
    METADATA_COLUMN_LEADER_POOL_INDEX,
    METADATA_COLUMN_ROW_INDICES_START,
)
from sglang_omni.models.whisper_asr.stages import create_sglang_whisper_asr_executor


@dataclass
class DummyRequest:
    request_index: int = 0


@dataclass
class DummyOutputProcessor:
    pass


@dataclass
class DummyWrapper:
    name: str


@dataclass
class DummyPlan:
    step_index: int = 0


@dataclass
class DummyGenerationResult:
    step_index: int = 0


@dataclass
class UnsupportedBackend:
    pass


@dataclass
class FakeGenerationConfig:
    no_timestamps_token_id: int
    lang_to_id: dict[str, int]
    suppress_tokens: list[int]


@dataclass
class FakeDecodeGraphConfig:
    max_bs: int | None


@dataclass
class FakeCudaGraphConfig:
    decode: FakeDecodeGraphConfig


@dataclass
class FakeResolvedServerArgs:
    max_running_requests: int | None
    cuda_graph_config: FakeCudaGraphConfig


@dataclass
class FakeScheduleBatch:
    reqs: list[DummyRequest]
    encoder_lens_cpu: list[int] | None
    req_pool_indices_cpu: torch.Tensor | None
    beam_tail: BeamTail | None = None


@dataclass
class FakeForwardBatch:
    forward_mode: ForwardMode
    batch_size: int = 0
    req_pool_indices: torch.Tensor | None = None
    encoder_lens: torch.Tensor | None = None


@dataclass
class FakeModelConfig:
    num_heads: int
    head_dim: int

    def get_max_num_attention_heads(self) -> int:
        return self.num_heads

    def get_num_kv_heads(
        self,
        tensor_parallel_size: int,
        decode_context_parallel_size: int,
    ) -> int:
        del tensor_parallel_size, decode_context_parallel_size
        return self.num_heads


@dataclass
class FakeRunnerIds:
    reads_are_translated: bool = False


class FakeFlashInferBackend(FlashInferAttnBackend):
    def __init__(
        self,
        *,
        dispatch_reason: WrapperDispatch = WrapperDispatch.CROSS_ATTENTION,
        decode_uses_dequant_workspace: bool = False,
        reads_are_translated: bool = False,
    ) -> None:
        self.dispatch_reason = dispatch_reason
        self.decode_uses_dequant_workspace = decode_uses_dequant_workspace
        self.runner_ids = FakeRunnerIds(reads_are_translated=reads_are_translated)
        self.max_kv_len = 1500
        self.use_ragged = False
        self.kv_indptr: list[torch.Tensor] = [
            torch.zeros((17,), dtype=torch.int32),
            torch.zeros((17,), dtype=torch.int32),
        ]
        self.max_bs = 16
        self.skip_cagra = False
        self.flashinfer_kv_cache_dtype = torch.float16
        self.kv_last_page_len = torch.ones((17,), dtype=torch.int32)
        self.data_type = torch.float16
        self._swa_kv_pool = (
            None  # noqa: leading-underscore  # upstream FlashInferAttnBackend attribute
        )
        self._swa_space = (
            None  # noqa: leading-underscore  # upstream FlashInferAttnBackend attribute
        )
        self.decode_cuda_graph_metadata: dict[int, list[DummyWrapper]] = {}
        self.indices_updater_decode: (
            WhisperSharedCrossAttentionIndicesUpdater | None
        ) = None
        self.out_graph_calls: list[tuple[FakeForwardBatch, bool]] = []

    def init_forward_metadata_out_graph(
        self,
        forward_batch: FakeForwardBatch,
        in_capture: bool = False,
    ) -> None:
        self.out_graph_calls.append((forward_batch, in_capture))


class FakeMHATokenToKVPool(MHATokenToKVPool):
    def __init__(
        self,
        *,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        use_hnd: bool = False,
        kv_cache_layout: str = "nhd",
    ) -> None:
        self.key_cache = key_cache
        self.value_cache = value_cache
        self.use_hnd = use_hnd
        self.kv_cache_layout = kv_cache_layout

    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        del layer_id
        return self.key_cache, self.value_cache


@dataclass
class FakeNonMHAPool:
    key_cache: torch.Tensor
    value_cache: torch.Tensor

    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        del layer_id
        return self.key_cache, self.value_cache


@dataclass
class FakeReqToTokenPool:
    req_to_token: torch.Tensor
    size: int


@dataclass
class FakeCrossAttentionLayer:
    layer_id: int
    logit_cap: float = 0.0
    tp_q_head_num: int = 20
    tp_k_head_num: int = 20
    scaling: float = 0.125


@dataclass
class FakeDecodeGraphRunner:
    name: str
    upstream_calls: int = 0

    def can_run_graph(self, forward_batch: FakeForwardBatch) -> bool:
        del forward_batch
        self.upstream_calls += 1
        return True


@dataclass
class FakeSpecServerArgs:
    speculative_eagle_topk: int | None = None
    speculative_num_draft_tokens: int | None = None
    speculative_algorithm: str | None = None
    enable_dp_attention: bool = False


@dataclass
class FakeSGLModelRunner:
    device: str
    dtype: torch.dtype
    kv_cache_dtype: torch.dtype
    attn_backend: FakeFlashInferBackend | UnsupportedBackend
    token_to_kv_pool: FakeMHATokenToKVPool | FakeNonMHAPool
    req_to_token_pool: FakeReqToTokenPool
    model_config: FakeModelConfig
    model: WhisperForConditionalGeneration | None = None
    decode_cuda_graph_runner: FakeDecodeGraphRunner | None = None
    page_size: int = 1
    sliding_window_size: int | None = None
    recapture_runners: list[FakeDecodeGraphRunner] = field(default_factory=list)
    fail_on_recapture: bool = False
    server_args: FakeSpecServerArgs = field(default_factory=FakeSpecServerArgs)

    def init_decode_cuda_graph(self) -> None:
        if self.fail_on_recapture:
            raise RuntimeError("simulated recapture failure")
        else:
            pass
        if self.recapture_runners:
            self.decode_cuda_graph_runner = self.recapture_runners.pop(0)
        else:
            pass


class ForwardBatchHandler(Protocol):
    def __call__(self, forward_batch: FakeForwardBatch) -> DummyGenerationResult: ...


@dataclass
class FakeModelWorker:
    model_runner: FakeSGLModelRunner
    gpu_id: int = 0
    forward_handler: ForwardBatchHandler | None = None

    def forward_batch_generation(
        self, forward_batch: FakeForwardBatch
    ) -> DummyGenerationResult:
        assert self.forward_handler is not None
        return self.forward_handler(forward_batch)


@dataclass
class FakeDecodeServerArgs:
    enable_torch_compile: bool = False
    max_running_requests: int | None = None
    cuda_graph_max_bs: int | None = None


@dataclass(frozen=True, kw_only=True)
class EligibilityRejectionCase:
    expected_substring: str
    has_draft_model: bool = False
    enable_torch_compile: bool = False
    device: str = "cuda:0"
    dtype: torch.dtype = torch.float16
    kv_cache_dtype: torch.dtype = torch.float16
    head_dim: int = 64
    use_flashinfer_backend: bool = True
    dispatch_reason: WrapperDispatch = WrapperDispatch.CROSS_ATTENTION
    decode_uses_dequant_workspace: bool = False
    reads_are_translated: bool = False
    use_mha_pool: bool = True
    use_hnd: bool = False
    kv_cache_layout: str = "nhd"
    empty_layers: bool = False
    logit_cap: float = 0.0
    tp_q_head_num: int = 20
    tp_k_head_num: int = 20
    kv_ndim: int = 3
    wrong_kv_shape: bool = False


def make_schedule_batch(
    *,
    num_base_rows: int,
    request_pool_indices: list[int],
    encoder_lengths: list[int] | None,
    beam_entries: list[tuple[int, int, int]] | None = None,
) -> FakeScheduleBatch:
    beam_tail = None
    if beam_entries is not None:
        beam_tail = BeamTail(
            num_base_rows=num_base_rows,
            entries=[
                BeamTailEntry(DummyRequest(leader_row), leader_row, start, end)
                for leader_row, start, end in beam_entries
            ],
        )
    else:
        pass
    return FakeScheduleBatch(
        reqs=[DummyRequest(index) for index in range(num_base_rows)],
        encoder_lens_cpu=encoder_lengths,
        req_pool_indices_cpu=torch.tensor(request_pool_indices, dtype=torch.int32),
        beam_tail=beam_tail,
    )


def make_eligible_runner(
    *,
    num_heads: int = 20,
    head_dim: int = 64,
    pool_size: int = 64,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.float16,
    kv_cache_dtype: torch.dtype = torch.float16,
    dispatch_reason: WrapperDispatch = WrapperDispatch.CROSS_ATTENTION,
    decode_uses_dequant_workspace: bool = False,
    reads_are_translated: bool = False,
    use_hnd: bool = False,
    kv_cache_layout: str = "nhd",
    key_cache: torch.Tensor | None = None,
    value_cache: torch.Tensor | None = None,
    use_mha_pool: bool = True,
    use_flashinfer_backend: bool = True,
) -> tuple[FakeSGLModelRunner, list[FakeCrossAttentionLayer]]:
    resolved_key_cache = (
        torch.zeros((8, num_heads, head_dim), dtype=kv_cache_dtype)
        if key_cache is None
        else key_cache
    )
    resolved_value_cache = (
        torch.zeros((8, num_heads, head_dim), dtype=kv_cache_dtype)
        if value_cache is None
        else value_cache
    )
    token_to_kv_pool: FakeMHATokenToKVPool | FakeNonMHAPool = (
        FakeMHATokenToKVPool(
            key_cache=resolved_key_cache,
            value_cache=resolved_value_cache,
            use_hnd=use_hnd,
            kv_cache_layout=kv_cache_layout,
        )
        if use_mha_pool
        else FakeNonMHAPool(
            key_cache=resolved_key_cache,
            value_cache=resolved_value_cache,
        )
    )
    attention_backend: FakeFlashInferBackend | UnsupportedBackend = (
        FakeFlashInferBackend(
            dispatch_reason=dispatch_reason,
            decode_uses_dequant_workspace=decode_uses_dequant_workspace,
            reads_are_translated=reads_are_translated,
        )
        if use_flashinfer_backend
        else UnsupportedBackend()
    )
    runner = FakeSGLModelRunner(
        device=device,
        dtype=dtype,
        kv_cache_dtype=kv_cache_dtype,
        attn_backend=attention_backend,
        token_to_kv_pool=token_to_kv_pool,
        req_to_token_pool=FakeReqToTokenPool(
            req_to_token=torch.zeros((pool_size, 16), dtype=torch.int32),
            size=pool_size,
        ),
        model_config=FakeModelConfig(num_heads=num_heads, head_dim=head_dim),
    )
    layers = [
        FakeCrossAttentionLayer(
            layer_id=0,
            logit_cap=0.0,
            tp_q_head_num=num_heads,
            tp_k_head_num=num_heads,
        )
    ]
    return runner, layers


def make_tiny_whisper_model(
    *,
    num_heads: int = 2,
    head_dim: int = 16,
    decoder_layers: int = 2,
) -> WhisperForConditionalGeneration:
    config = WhisperConfig(
        vocab_size=64,
        num_mel_bins=16,
        encoder_layers=1,
        encoder_attention_heads=num_heads,
        decoder_layers=decoder_layers,
        decoder_attention_heads=num_heads,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        d_model=num_heads * head_dim,
        max_source_positions=8,
        max_target_positions=16,
    )
    model = WhisperForConditionalGeneration.__new__(WhisperForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.config = config
    model.model = WhisperModel(config)
    model.start_of_transcript = None
    return model


def test_whisper_modules_import_without_cuda_or_flashinfer() -> None:
    """Whisper ASR modules must import cleanly with CUDA disabled and FlashInfer unavailable."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["SGLANG_IS_FLASHINFER_AVAILABLE"] = "false"
    script = (
        "import importlib.abc, sys; "
        "import sglang_omni.models.whisper_asr.shared_cross_attention; "
        "import sglang_omni.models.whisper_asr.shared_cross_attention_descriptors; "
        "import sglang_omni.models.whisper_asr.shared_cross_attention_kernels; "
        "import sglang_omni.models.whisper_asr.sglang_model; "
        "import sglang_omni.models.whisper_asr.engine_builder; "
        "import sglang_omni.models.whisper_asr.stages; "
        'print("IMPORT_OK")'
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "IMPORT_OK" in result.stdout

    block_script = (
        "import importlib.abc, sys\n"
        "class BlockFlashInfer(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        '        if name == "flashinfer" or name.startswith("flashinfer."):\n'
        '            raise ImportError("blocked flashinfer")\n'
        "        return None\n"
        "sys.meta_path.insert(0, BlockFlashInfer())\n"
        "import sglang_omni.models.whisper_asr.shared_cross_attention_kernels\n"
        "import sglang_omni.models.whisper_asr.stages\n"
        'print("BLOCK_OK")\n'
    )
    blocked = subprocess.run(
        [sys.executable, "-c", block_script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert blocked.returncode == 0, blocked.stderr
    assert "BLOCK_OK" in blocked.stdout


def test_config_defaults_and_stage_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """enable_shared_beam_cross_attention defaults to off and forwards from config through stages.py."""
    assert WhisperASRFactoryArgs().enable_shared_beam_cross_attention is None
    pipeline_config = WhisperASRPipelineConfig(model_path="/tmp/whisper")
    stage_config = pipeline_config.stage_named("asr")
    default_factory_args = resolve_stage_factory_args(stage_config, pipeline_config)
    assert (
        default_factory_args.get("enable_shared_beam_cross_attention", False) is False
    )

    stage_config.factory.enable_shared_beam_cross_attention = True
    enabled_factory_args = resolve_stage_factory_args(stage_config, pipeline_config)
    assert enabled_factory_args["enable_shared_beam_cross_attention"] is True

    captured_flags: list[bool] = []

    def fake_build(
        self: WhisperASREngineBuilder,
        model_path: str,
        *,
        device: str | None = None,
        gpu_id: int | None = None,
        dtype: str = "float16",
        server_args_overrides: (
            Mapping[str, str | int | float | bool | None] | None
        ) = None,
    ) -> WhisperASREngineBuilder:
        del model_path, device, gpu_id, dtype, server_args_overrides
        captured_flags.append(self.enable_shared_beam_cross_attention)
        return self

    monkeypatch.setattr(WhisperASREngineBuilder, "build", fake_build)
    create_sglang_whisper_asr_executor("/tmp/whisper")
    create_sglang_whisper_asr_executor(
        "/tmp/whisper", enable_shared_beam_cross_attention=True
    )
    assert captured_flags == [False, True]


def test_build_decode_group_descriptors_and_host_buffer_packing() -> None:
    """Mixed greedy+beam batches pack exact group rows and zero inactive tail group_size slots."""
    schedule_batch = make_schedule_batch(
        num_base_rows=3,
        request_pool_indices=[10, 20, 30, 20, 20, 30, 30, 30, 30],
        encoder_lengths=[120, 300, 1500, 300, 300, 1500, 1500, 1500, 1500],
        beam_entries=[(1, 0, 2), (2, 2, 6)],
    )
    descriptors = build_decode_group_descriptors(schedule_batch)
    assert descriptors == [
        DecodeGroupDescriptor(
            leader_request_pool_index=10,
            encoder_length=120,
            row_indices=(0,),
        ),
        DecodeGroupDescriptor(
            leader_request_pool_index=20,
            encoder_length=300,
            row_indices=(1, 3, 4),
        ),
        DecodeGroupDescriptor(
            leader_request_pool_index=30,
            encoder_length=1500,
            row_indices=(2, 5, 6, 7, 8),
        ),
    ]

    host_buffer = torch.full((6, GROUP_METADATA_COLUMNS), 99, dtype=torch.int32)
    write_group_descriptors_to_host_buffer(host_buffer, descriptors)
    assert host_buffer[0, METADATA_COLUMN_GROUP_SIZE].item() == 1
    assert host_buffer[0, METADATA_COLUMN_LEADER_POOL_INDEX].item() == 10
    assert host_buffer[0, METADATA_COLUMN_ENCODER_LENGTH].item() == 120
    assert host_buffer[0, METADATA_COLUMN_ROW_INDICES_START].item() == 0
    assert host_buffer[1, METADATA_COLUMN_GROUP_SIZE].item() == 3
    assert host_buffer[
        1, METADATA_COLUMN_ROW_INDICES_START : METADATA_COLUMN_ROW_INDICES_START + 3
    ].tolist() == [1, 3, 4]
    assert host_buffer[2, METADATA_COLUMN_GROUP_SIZE].item() == 5
    assert host_buffer[
        2, METADATA_COLUMN_ROW_INDICES_START : METADATA_COLUMN_ROW_INDICES_START + 5
    ].tolist() == [2, 5, 6, 7, 8]
    assert host_buffer[3:, METADATA_COLUMN_GROUP_SIZE].tolist() == [0, 0, 0]


def test_build_decode_group_descriptors_rejects_invalid_batches() -> None:
    """Missing metadata, zero encoder lengths, width > 16, overlapping rows, and orphan rows return None."""
    assert (
        build_decode_group_descriptors(
            make_schedule_batch(
                num_base_rows=1, request_pool_indices=[0], encoder_lengths=None
            )
        )
        is None
    )
    assert (
        build_decode_group_descriptors(
            make_schedule_batch(
                num_base_rows=1, request_pool_indices=[0], encoder_lengths=[0]
            )
        )
        is None
    )
    too_wide = MAX_SHARED_GROUP_WIDTH + 1
    assert (
        build_decode_group_descriptors(
            make_schedule_batch(
                num_base_rows=1,
                request_pool_indices=[0] * too_wide,
                encoder_lengths=[100] * too_wide,
                beam_entries=[(0, 0, too_wide - 1)],
            )
        )
        is None
    )
    assert (
        build_decode_group_descriptors(
            make_schedule_batch(
                num_base_rows=2,
                request_pool_indices=[0, 1, 0, 1],
                encoder_lengths=[100, 100, 100, 100],
                beam_entries=[(0, 0, 2), (1, 1, 2)],
            )
        )
        is None
    )
    assert (
        build_decode_group_descriptors(
            make_schedule_batch(
                num_base_rows=1,
                request_pool_indices=[0, 0, 0],
                encoder_lengths=[100, 100, 100],
                beam_entries=[(0, 0, 1)],
            )
        )
        is None
    )


def test_unsupported_shared_cross_attention_reason_eligible_and_rejections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Install-time eligibility accepts valid CUDA NHD MHA configs and rejects every unsupported variant."""
    monkeypatch.setattr(descriptors_module, "has_triton_support", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH, "get", lambda: False)

    eligible_runner, eligible_layers = make_eligible_runner()
    assert (
        unsupported_shared_cross_attention_reason(
            eligible_runner,
            num_heads=20,
            head_dim=64,
            cross_attention_layers=eligible_layers,
            has_draft_model=False,
            enable_torch_compile=False,
        )
        is None
    )

    monkeypatch.setattr(descriptors_module, "has_triton_support", lambda: False)
    triton_reason = unsupported_shared_cross_attention_reason(
        eligible_runner,
        num_heads=20,
        head_dim=64,
        cross_attention_layers=eligible_layers,
        has_draft_model=False,
        enable_torch_compile=False,
    )
    assert triton_reason is not None and "triton" in triton_reason
    monkeypatch.setattr(descriptors_module, "has_triton_support", lambda: True)

    monkeypatch.setattr(envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH, "get", lambda: True)
    glue_reason = unsupported_shared_cross_attention_reason(
        eligible_runner,
        num_heads=20,
        head_dim=64,
        cross_attention_layers=eligible_layers,
        has_draft_model=False,
        enable_torch_compile=False,
    )
    assert (
        glue_reason is not None and "SGLANG_ENABLE_METADATA_GLUE_GRAPH" in glue_reason
    )
    monkeypatch.setattr(envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH, "get", lambda: False)

    monkeypatch.setattr(torch.version, "hip", "6.2")
    hip_reason = unsupported_shared_cross_attention_reason(
        eligible_runner,
        num_heads=20,
        head_dim=64,
        cross_attention_layers=eligible_layers,
        has_draft_model=False,
        enable_torch_compile=False,
    )
    assert hip_reason is not None and "NVIDIA CUDA" in hip_reason
    monkeypatch.setattr(torch.version, "hip", None)

    rejection_cases: list[EligibilityRejectionCase] = [
        EligibilityRejectionCase(
            has_draft_model=True, expected_substring="speculative"
        ),
        EligibilityRejectionCase(
            enable_torch_compile=True, expected_substring="torch.compile"
        ),
        EligibilityRejectionCase(device="cpu", expected_substring="NVIDIA CUDA"),
        EligibilityRejectionCase(
            dtype=torch.float32,
            kv_cache_dtype=torch.float32,
            expected_substring="float16 or bfloat16",
        ),
        EligibilityRejectionCase(
            kv_cache_dtype=torch.float8_e4m3fn, expected_substring="does not match"
        ),
        EligibilityRejectionCase(
            head_dim=8, expected_substring="outside supported range"
        ),
        EligibilityRejectionCase(
            head_dim=256, expected_substring="outside supported range"
        ),
        EligibilityRejectionCase(
            use_flashinfer_backend=False, expected_substring="FlashInferAttnBackend"
        ),
        EligibilityRejectionCase(
            dispatch_reason=WrapperDispatch.SLIDING_WINDOW,
            expected_substring="CROSS_ATTENTION",
        ),
        EligibilityRejectionCase(
            decode_uses_dequant_workspace=True, expected_substring="FP4 dequant"
        ),
        EligibilityRejectionCase(
            reads_are_translated=True, expected_substring="translated"
        ),
        EligibilityRejectionCase(
            use_mha_pool=False, expected_substring="MHATokenToKVPool"
        ),
        EligibilityRejectionCase(
            use_hnd=True, kv_cache_layout="hnd", expected_substring="NHD"
        ),
        EligibilityRejectionCase(
            kv_cache_layout="vectorized_5d", expected_substring="NHD"
        ),
        EligibilityRejectionCase(
            empty_layers=True, expected_substring="no cross-attention layers"
        ),
        EligibilityRejectionCase(logit_cap=50.0, expected_substring="logit_cap"),
        EligibilityRejectionCase(
            tp_q_head_num=10, expected_substring="do not match MHA"
        ),
        EligibilityRejectionCase(
            tp_k_head_num=4, expected_substring="do not match MHA"
        ),
        EligibilityRejectionCase(kv_ndim=4, expected_substring="3D MHA layout"),
        EligibilityRejectionCase(
            wrong_kv_shape=True, expected_substring="does not match NHD"
        ),
    ]
    for case in rejection_cases:
        key_cache = None
        if case.kv_ndim == 4:
            key_cache = torch.zeros((4, 2, 20, case.head_dim), dtype=torch.float16)
        elif case.wrong_kv_shape:
            key_cache = torch.zeros((8, 10, case.head_dim), dtype=torch.float16)
        else:
            pass
        runner, layers = make_eligible_runner(
            head_dim=case.head_dim,
            device=case.device,
            dtype=case.dtype,
            kv_cache_dtype=case.kv_cache_dtype,
            dispatch_reason=case.dispatch_reason,
            decode_uses_dequant_workspace=case.decode_uses_dequant_workspace,
            reads_are_translated=case.reads_are_translated,
            use_hnd=case.use_hnd,
            kv_cache_layout=case.kv_cache_layout,
            key_cache=key_cache,
            use_mha_pool=case.use_mha_pool,
            use_flashinfer_backend=case.use_flashinfer_backend,
        )
        if case.empty_layers:
            layers = []
        else:
            layers[0].logit_cap = case.logit_cap
            layers[0].tp_q_head_num = case.tp_q_head_num
            layers[0].tp_k_head_num = case.tp_k_head_num
        reason = unsupported_shared_cross_attention_reason(
            runner,
            num_heads=20,
            head_dim=case.head_dim,
            cross_attention_layers=layers,
            has_draft_model=case.has_draft_model,
            enable_torch_compile=case.enable_torch_compile,
        )
        assert reason is not None and case.expected_substring in reason, (case, reason)


def test_setup_model_installs_or_falls_back_and_sizes_max_groups(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """WhisperASREngineBuilder.setup_model installs when eligible, sizes max_groups, gates initial graphs, and falls back."""
    monkeypatch.setattr(descriptors_module, "has_triton_support", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH, "get", lambda: False)
    monkeypatch.setattr(
        omni_platforms.current_platform,
        "get_device",
        lambda index: "cpu",
        raising=False,
    )
    monkeypatch.setattr(
        model_runner_base.current_platform,
        "get_device",
        lambda index: "cpu",
        raising=False,
    )
    monkeypatch.setattr(
        "sglang_omni.models.whisper_asr.engine_builder.resolved_view",
        lambda server_args: FakeResolvedServerArgs(
            max_running_requests=server_args.max_running_requests,
            cuda_graph_config=FakeCudaGraphConfig(
                decode=FakeDecodeGraphConfig(max_bs=server_args.cuda_graph_max_bs)
            ),
        ),
    )

    def run_setup(
        *,
        enable_shared: bool,
        enable_torch_compile: bool = False,
        max_running_override: int | None = None,
        pool_size: int = 64,
        decode_max_bs: int = 64,
    ) -> tuple[
        WhisperASREngineBuilder,
        WhisperForConditionalGeneration,
        FakeSGLModelRunner,
        FakeDecodeServerArgs,
    ]:
        model = make_tiny_whisper_model(num_heads=2, head_dim=16, decoder_layers=2)
        runner, _ = make_eligible_runner(num_heads=2, head_dim=16, pool_size=pool_size)
        runner.model = model
        runner.decode_cuda_graph_runner = FakeDecodeGraphRunner(name="startup")
        worker = FakeModelWorker(model_runner=runner)
        builder = WhisperASREngineBuilder(
            encoder_attention_backend="auto",
            max_running_requests=64,
            max_new_tokens=256,
            mem_fraction_static=0.85,
            enable_shared_beam_cross_attention=enable_shared,
        )
        builder.generation_config = FakeGenerationConfig(
            no_timestamps_token_id=10, lang_to_id={"en": 2}, suppress_tokens=[7]
        )
        server_args = FakeDecodeServerArgs(
            enable_torch_compile=enable_torch_compile,
            max_running_requests=max_running_override,
            cuda_graph_max_bs=decode_max_bs,
        )
        with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
            builder.setup_model(
                model_worker=worker,
                checkpoint_dir="/tmp/whisper",
                device="cpu",
                gpu_id=0,
                server_args=server_args,
            )
        return builder, model, runner, server_args

    with caplog.at_level(logging.INFO):
        enabled_builder, enabled_model, enabled_runner, enabled_args = run_setup(
            enable_shared=True, max_running_override=256, pool_size=192
        )
    controller = enabled_builder.shared_cross_attention
    assert controller is not None
    assert controller.max_groups == 256
    assert isinstance(
        enabled_runner.attn_backend.indices_updater_decode,
        WhisperSharedCrossAttentionIndicesUpdater,
    )
    assert all(
        layer.encoder_attn.shared_cross_attention is controller
        for layer in enabled_model.model.decoder.layers
    )
    assert "Installed Whisper shared beam cross-attention" in caplog.text
    assert isinstance(
        enabled_builder.make_model_runner(
            FakeModelWorker(model_runner=enabled_runner), DummyOutputProcessor()
        ),
        WhisperSharedCrossAttentionModelRunner,
    )

    # Startup post_cuda_graph_setup clears capture state and gates initial decode_cuda_graph_runner.
    capture_batch = FakeForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
        encoder_lens=torch.tensor([10, 32], dtype=torch.int32),
    )
    controller.prepare_capture(2, capture_batch)
    assert controller.capture_batch_size == 2
    assert controller.active_for_step is False
    # Encoder length 32 is clamped to req_to_token.shape[1] == 16.
    assert controller.group_metadata[1, METADATA_COLUMN_ENCODER_LENGTH].item() == 16
    enabled_builder.post_cuda_graph_setup(enabled_model, enabled_args)
    assert controller.capture_batch_size is None
    startup_graph_runner = enabled_runner.decode_cuda_graph_runner
    assert startup_graph_runner is not None
    decode_batch = FakeForwardBatch(forward_mode=ForwardMode.DECODE, batch_size=2)
    assert startup_graph_runner.can_run_graph(decode_batch) is False
    controller.active_for_step = True
    assert startup_graph_runner.can_run_graph(decode_batch) is True

    pool_sized_builder, _, _, _ = run_setup(
        enable_shared=True, max_running_override=64, pool_size=320, decode_max_bs=64
    )
    assert pool_sized_builder.shared_cross_attention is not None
    assert pool_sized_builder.shared_cross_attention.max_groups == 320

    decode_bs_builder, _, _, _ = run_setup(
        enable_shared=True, max_running_override=64, pool_size=64, decode_max_bs=128
    )
    assert decode_bs_builder.shared_cross_attention is not None
    assert decode_bs_builder.shared_cross_attention.max_groups == 128

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        fallback_builder, fallback_model, fallback_runner, _ = run_setup(
            enable_shared=True, enable_torch_compile=True
        )
    assert fallback_builder.shared_cross_attention is None
    assert all(
        layer.encoder_attn.shared_cross_attention is None
        for layer in fallback_model.model.decoder.layers
    )
    assert "falling back to standard cross-attention" in caplog.text
    assert (
        type(
            fallback_builder.make_model_runner(
                FakeModelWorker(model_runner=fallback_runner), DummyOutputProcessor()
            )
        )
        is WhisperModelRunner
    )

    default_builder, _, default_runner, _ = run_setup(enable_shared=False)
    assert default_builder.shared_cross_attention is None
    assert (
        type(
            default_builder.make_model_runner(
                FakeModelWorker(model_runner=default_runner), DummyOutputProcessor()
            )
        )
        is WhisperModelRunner
    )


def test_flashinfer_updater_idle_fallback_and_runtime_recapture_gate(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Real updater skips wrapper 1 when active, IDLE no-ops, out-of-bounds falls back once, and recapture re-gates."""
    runner, _ = make_eligible_runner(num_heads=4, head_dim=16, pool_size=8)
    initial_graph_runner = FakeDecodeGraphRunner(name="initial")
    recaptured_graph_runner = FakeDecodeGraphRunner(name="recaptured")
    runner.decode_cuda_graph_runner = initial_graph_runner
    runner.recapture_runners = [recaptured_graph_runner]

    controller = WhisperSharedCrossAttentionController(
        req_to_token=runner.req_to_token_pool.req_to_token,
        token_to_kv_pool=runner.token_to_kv_pool,
        num_heads=4,
        head_dim=16,
        max_groups=4,
        device=torch.device("cpu"),
    )
    with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
        controller.install_flashinfer_hooks(runner, runner.attn_backend)
    assert isinstance(runner.attn_backend, FakeFlashInferBackend)
    updater = runner.attn_backend.indices_updater_decode
    assert isinstance(updater, WhisperSharedCrossAttentionIndicesUpdater)

    planned_wrappers: list[DummyWrapper] = []
    wrapper_zero = DummyWrapper(name="self_attention")
    wrapper_one = DummyWrapper(name="cross_attention")

    def record_begin_forward(
        wrapper_paged: DummyWrapper,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        kv_indptr: torch.Tensor,
        kv_start_idx: torch.Tensor | None,
        spec_info: None,
        seq_lens_cpu: torch.Tensor | None = None,
        fixed_split_size: int | None = None,
        disable_split_kv: bool | None = None,
        *,
        plan: DummyPlan,
        req_pool_indices: torch.Tensor,
    ) -> None:
        del (
            paged_kernel_lens,
            paged_kernel_lens_sum,
            kv_indptr,
            kv_start_idx,
            spec_info,
            seq_lens_cpu,
            fixed_split_size,
            disable_split_kv,
            plan,
            req_pool_indices,
        )
        planned_wrappers.append(wrapper_paged)

    monkeypatch.setattr(updater, "call_begin_forward", record_begin_forward)

    controller.active_for_step = True
    updater.update_cross_attention(
        seq_lens=torch.tensor([4], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([4], dtype=torch.int32),
        seq_lens_sum=4,
        decode_wrappers=[wrapper_zero, wrapper_one],
        encoder_lens=torch.tensor([10], dtype=torch.int32),
        spec_info=None,
        plan=DummyPlan(),
        req_pool_indices=torch.tensor([0], dtype=torch.int64),
    )
    assert planned_wrappers == [wrapper_zero]

    planned_wrappers.clear()
    controller.active_for_step = False
    updater.update_cross_attention(
        seq_lens=torch.tensor([4], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([4], dtype=torch.int32),
        seq_lens_sum=4,
        decode_wrappers=[wrapper_zero, wrapper_one],
        encoder_lens=torch.tensor([10], dtype=torch.int32),
        spec_info=None,
        plan=DummyPlan(),
        req_pool_indices=torch.tensor([0], dtype=torch.int64),
    )
    assert planned_wrappers == [wrapper_zero, wrapper_one]

    # ForwardMode.IDLE must not trigger capture or log an eager fallback warning.
    idle_batch = FakeForwardBatch(forward_mode=ForwardMode.IDLE, batch_size=0)
    with caplog.at_level(logging.WARNING):
        runner.attn_backend.init_forward_metadata_out_graph(idle_batch, in_capture=True)
        controller.prepare_decode_step(
            FakeScheduleBatch(
                reqs=[], encoder_lens_cpu=None, req_pool_indices_cpu=None
            ),
            idle_batch,
        )
    assert controller.capture_batch_size is None
    assert controller.logged_eager_fallback is False
    assert caplog.text == ""

    # Runtime fallback logs a warning once when group count exceeds max_groups or bounds fail.
    too_many_groups = make_schedule_batch(
        num_base_rows=5,
        request_pool_indices=[0, 1, 2, 3, 4],
        encoder_lengths=[8, 8, 8, 8, 8],
    )
    decode_five = FakeForwardBatch(forward_mode=ForwardMode.DECODE, batch_size=5)
    oob_encoder = make_schedule_batch(
        num_base_rows=1,
        request_pool_indices=[0],
        encoder_lengths=[32],
    )
    decode_one = FakeForwardBatch(forward_mode=ForwardMode.DECODE, batch_size=1)
    with caplog.at_level(logging.WARNING):
        controller.prepare_decode_step(too_many_groups, decode_five)
        assert controller.active_for_step is False
        assert controller.logged_eager_fallback is True
        first_warning_count = len(caplog.records)
        assert first_warning_count == 1
        controller.prepare_decode_step(oob_encoder, decode_one)
        assert controller.active_for_step is False
        assert len(caplog.records) == first_warning_count

    # Capture + runtime recapture clears capture state and installs the gate on the new runner.
    capture_batch = FakeForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
        encoder_lens=torch.tensor([10, 12], dtype=torch.int32),
    )
    runner.attn_backend.init_forward_metadata_out_graph(capture_batch, in_capture=True)
    assert controller.capture_batch_size == 2
    assert controller.active_for_step is False
    runner.init_decode_cuda_graph()
    assert controller.capture_batch_size is None
    assert runner.decode_cuda_graph_runner is recaptured_graph_runner

    decode_batch = FakeForwardBatch(forward_mode=ForwardMode.DECODE, batch_size=2)
    controller.active_for_step = False
    assert recaptured_graph_runner.can_run_graph(decode_batch) is False
    assert recaptured_graph_runner.upstream_calls == 0
    controller.active_for_step = True
    assert recaptured_graph_runner.can_run_graph(decode_batch) is True
    assert recaptured_graph_runner.upstream_calls == 1

    # Failed recapture still clears capture_batch_size via finally.
    runner.attn_backend.init_forward_metadata_out_graph(capture_batch, in_capture=True)
    runner.fail_on_recapture = True
    with pytest.raises(RuntimeError, match="simulated recapture failure"):
        runner.init_decode_cuda_graph()
    assert controller.capture_batch_size is None


def test_cross_attention_layer_routing_and_runner_exception_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WhisperSGLangCrossAttention routes through controller when active and runner clears state on exception."""
    monkeypatch.setattr(
        omni_platforms.current_platform,
        "get_device",
        lambda index: "cpu",
        raising=False,
    )
    monkeypatch.setattr(
        model_runner_base.current_platform,
        "get_device",
        lambda index: "cpu",
        raising=False,
    )
    layer = (
        make_tiny_whisper_model(num_heads=2, head_dim=16, decoder_layers=1)
        .model.decoder.layers[0]
        .encoder_attn
    )
    hidden_states = torch.randn(3, 32)
    decode_batch = FakeForwardBatch(forward_mode=ForwardMode.DECODE, batch_size=3)

    standard_calls: list[torch.Tensor] = []

    def fake_standard_attn(
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        forward_batch: FakeForwardBatch,
    ) -> torch.Tensor:
        del key, value, forward_batch
        standard_calls.append(query)
        return torch.full_like(query, 2.0)

    monkeypatch.setattr(layer.attn, "forward", fake_standard_attn)

    class StubController:
        def __init__(self, return_tensor: bool) -> None:
            self.return_tensor = return_tensor
            self.calls = 0

        def forward_layer(
            self,
            query: torch.Tensor,
            attention_layer: torch.nn.Module,
            forward_batch: FakeForwardBatch,
        ) -> torch.Tensor | None:
            del attention_layer, forward_batch
            self.calls += 1
            if self.return_tensor:
                return torch.full_like(query, 5.0)
            else:
                return None

    active_stub = StubController(return_tensor=True)
    layer.shared_cross_attention = active_stub
    shared_output = layer(hidden_states, decode_batch)
    assert active_stub.calls == 1
    assert len(standard_calls) == 0
    expected_shared = layer.out_proj(torch.full((3, 32), 5.0))
    torch.testing.assert_close(shared_output, expected_shared)

    inactive_stub = StubController(return_tensor=False)
    layer.shared_cross_attention = inactive_stub
    fallback_output = layer(hidden_states, decode_batch)
    assert inactive_stub.calls == 1
    assert len(standard_calls) == 1
    expected_fallback = layer.out_proj(torch.full((3, 32), 2.0))
    torch.testing.assert_close(fallback_output, expected_fallback)

    runner_backend, _ = make_eligible_runner(num_heads=4, head_dim=16, pool_size=8)
    controller = WhisperSharedCrossAttentionController(
        req_to_token=runner_backend.req_to_token_pool.req_to_token,
        token_to_kv_pool=runner_backend.token_to_kv_pool,
        num_heads=4,
        head_dim=16,
        max_groups=8,
        device=torch.device("cpu"),
    )

    def raise_during_forward(forward_batch: FakeForwardBatch) -> DummyGenerationResult:
        del forward_batch
        assert controller.active_for_step is True
        raise RuntimeError("boom")

    model_runner = WhisperSharedCrossAttentionModelRunner(
        FakeModelWorker(
            model_runner=runner_backend, forward_handler=raise_during_forward
        ),
        DummyOutputProcessor(),
        suppress_index=torch.tensor([7]),
        shared_cross_attention=controller,
    )
    schedule_batch = make_schedule_batch(
        num_base_rows=1,
        request_pool_indices=[0, 0],
        encoder_lengths=[12, 12],
        beam_entries=[(0, 0, 1)],
    )
    decode_two = FakeForwardBatch(forward_mode=ForwardMode.DECODE, batch_size=2)
    with pytest.raises(RuntimeError, match="boom"):
        model_runner.custom_decode_forward(decode_two, schedule_batch, [])
    assert controller.active_for_step is False
    assert controller.active_num_groups == 0
