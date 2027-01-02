# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import multiprocessing
import os
import sys
import threading
import time
import types
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import Future
from multiprocessing.connection import Connection
from pathlib import Path
from queue import Empty, Queue
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pytest
import torch
from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
from sglang.kernels.spec import KernelBackend
from sglang.srt.arg_groups.cuda_graph_hook import (
    generate_prefill_cuda_graph_batch_sizes,
)
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
)
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.managers.scheduler_components.inflight_steps import InflightSteps
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.runtime_context import get_context, override_platform
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.server_args import ServerArgs
from transformers import AutoProcessor

from sglang_omni import platforms
from sglang_omni.comm import stage_io
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.runtime import (
    resolve_stage_factory_args,
    resolve_stage_factory_kwargs,
)
from sglang_omni.config.schema import EngineArgs, FactoryArgs
from sglang_omni.model_runner.prefill_inputs import get_omni_prefill_inputs
from sglang_omni.models.qwen3_omni.components.thinker_model import (
    Qwen3OmniMoeThinkerTextAttention,
)
from sglang_omni.models.qwen3_tts import config as qwen3_tts_config
from sglang_omni.models.qwen3_tts import engine_builder as qwen3_engine_builder
from sglang_omni.models.qwen3_tts import prompt_frontend
from sglang_omni.models.qwen3_tts import request_builders as qwen3_request_builders
from sglang_omni.models.qwen3_tts import stages as qwen3_stages
from sglang_omni.models.qwen3_tts import streaming_vocoder as qwen3_streaming_vocoder
from sglang_omni.models.qwen3_tts.config import Qwen3TTSPipelineConfig
from sglang_omni.models.qwen3_tts.engine_builder import Qwen3TtsEngineBuilder
from sglang_omni.models.qwen3_tts.incremental_codec import (
    PointwiseConv,
    Qwen3TTSIncrementalCodecState,
    Qwen3TTSIncrementalCodecStateSpec,
    Qwen3TTSIncrementalDecoder,
)
from sglang_omni.models.qwen3_tts.incremental_codec_cuda_graph import (
    Qwen3TTSIncrementalCodecCudaGraphRunner,
    split_frames_by_width,
)
from sglang_omni.models.qwen3_tts.model_runner import Qwen3TTSModelRunner
from sglang_omni.models.qwen3_tts.payload_types import Qwen3TTSState
from sglang_omni.models.qwen3_tts.prompt_frontend import Qwen3TTSPromptFrontend
from sglang_omni.models.qwen3_tts.request_builders import (
    Qwen3TTSPreparedRequest,
    Qwen3TTSSGLangRequestData,
    apply_sglang_qwen3_tts_result,
    build_qwen3_tts_state,
    build_sglang_qwen3_tts_request,
    derive_qwen3_tts_sampling_seeds,
)
from sglang_omni.models.qwen3_tts.sglang_model import (
    Qwen3TTSCodecTables,
    Qwen3TTSPromptConstants,
    Qwen3TTSTalker,
)
from sglang_omni.models.qwen3_tts.streaming_vocoder import (
    DEFAULT_QWEN3_TTS_STREAM_FOLLOWUP_STRIDE,
    IncrementalDecodeBatch,
    IncrementalDecodePlan,
    PendingIncrementalGroup,
    Qwen3TTSDecodeHandle,
    Qwen3TTSDecodePlan,
    Qwen3TTSInitialDecodeGraphs,
    Qwen3TTSInvalidCodeRows,
    Qwen3TTSStreamingVocoderScheduler,
    Qwen3TTSStreamState,
    Qwen3TTSWholeRequest,
)
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.preprocessing.cache_key import PromptRowCacheKeys
from sglang_omni.profiler.event_recorder import (
    RequestEventBuffer,
    RequestEventSnapshot,
    get_recorder,
    reset_active_stage,
    set_active_stage,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.sampling import seed as sampling_seed
from sglang_omni.scheduling.engine_factory import GenerationDefaults
from sglang_omni.scheduling.generation_batch_policy import (
    build_default_prefill_cuda_graph_bs,
    build_generation_batch_overrides,
    validate_generation_batch_policy,
)
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.pending_text_queue import PendingTextTensorQueue
from sglang_omni.scheduling.sglang_backend.server_args_builder import (
    build_sglang_server_args,
)
from sglang_omni.scheduling.speaker_cache import (
    SpeakerCacheKey,
    get_speaker_artifact_cache,
)
from sglang_omni.scheduling.streaming_simple_scheduler import StreamingSimpleScheduler
from sglang_omni.scheduling.types import RequestOutput, SchedulerOutput
from sglang_omni.serve.openai_api import extract_model_info_stage_data
from sglang_omni.serve.openai_errors import is_bad_request_error
from sglang_omni.utils import cuda_staging
from sglang_omni.vendor.sglang.layers import RMSNorm
from tests.unit_test.fakes import FakeExecutionBridge
from tests.unit_test.fixtures import qwen3_tts_codec
from tests.unit_test.fixtures.accelerator import fake_gcn_arch_name
from tests.unit_test.fixtures.mini_checkpoint import write_mini_llama_checkpoint
from tests.unit_test.pipeline.helpers import make_stage


def placeholder_prompt_constants(
    custom_voice_speaker_embeds: dict[str, torch.Tensor] | None = None,
) -> Qwen3TTSPromptConstants:
    return Qwen3TTSPromptConstants(
        tts_bos_embed=torch.zeros(1, 1, 4),
        tts_eos_embed=torch.zeros(1, 1, 4),
        tts_pad_embed=torch.zeros(1, 1, 4),
        codec_pad_bos_embed=torch.zeros(1, 2, 4),
        codec_prefill_embeds={None: torch.zeros(1, 3, 4)},
        custom_voice_speaker_embeds=custom_voice_speaker_embeds or {},
        feedback_pad_embed=torch.zeros(4),
    )


def placeholder_prompt_row_cache_keys() -> PromptRowCacheKeys:
    return PromptRowCacheKeys.for_rows(row_bytes=16, device=torch.device("cpu"))


def install_fake_sglang(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        import sglang.srt.managers.schedule_batch  # noqa: F401
        import sglang.srt.managers.scheduler  # noqa: F401
        import sglang.srt.sampling.sampling_params  # noqa: F401

        return
    except ImportError:
        pass

    class FakeReq:
        def __init__(
            self,
            *,
            rid,
            origin_input_text,
            origin_input_ids,
            sampling_params,
            eos_token_ids=None,
            vocab_size=None,
            extra_key=None,
            **kwargs,
        ) -> None:
            del kwargs
            self.rid = rid
            self.origin_input_text = origin_input_text
            self.origin_input_ids = origin_input_ids
            self.sampling_params = sampling_params
            self.eos_token_ids = eos_token_ids
            self.vocab_size = vocab_size
            self.extra_key = extra_key
            self.output_ids = []
            self.prefix_len = 0
            self.extend_end = len(origin_input_ids)

        @property
        def extend_len(self) -> int:
            return self.extend_end - self.prefix_len

        def reset_for_retract(self) -> None:
            self.prefix_len = 0
            self.extend_end = None

    class FakeSamplingParams:
        def __init__(self, **kwargs) -> None:
            self.__dict__.update(kwargs)
            self.min_p = kwargs.get("min_p", 0.0)

        def normalize(self, tokenizer) -> None:
            del tokenizer

        def verify(self, vocab_size) -> None:
            self.vocab_size = vocab_size

    class FakeGenerationBatchResult:
        def __init__(self, *, logits_output=None, can_run_cuda_graph=False) -> None:
            self.logits_output = logits_output
            self.can_run_cuda_graph = can_run_cuda_graph
            self.next_token_ids = None

    class FakeLogitsProcessorOutput:
        def __init__(self, **kwargs) -> None:
            self.__dict__.update(kwargs)

    class FakeSamplingBatchInfo:
        def __init__(self, **kwargs) -> None:
            self.__dict__.update(kwargs)

    def default_weight_loader(*args, **kwargs) -> None:
        del args, kwargs

    def add_prefix(name: str, prefix: str = "") -> str:
        return f"{prefix}.{name}" if prefix else name

    sampler_calls = []

    def multinomial_with_seed(inputs, seed, positions):
        sampler_calls.append(
            {
                "inputs": inputs.detach().clone(),
                "seed": seed.detach().clone(),
                "positions": positions.detach().clone(),
            }
        )
        return torch.zeros((inputs.shape[0], 1), device=inputs.device, dtype=torch.long)

    modules = {
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.managers": types.ModuleType("sglang.srt.managers"),
        "sglang.srt.managers.schedule_batch": types.ModuleType(
            "sglang.srt.managers.schedule_batch"
        ),
        "sglang.srt.managers.scheduler": types.ModuleType(
            "sglang.srt.managers.scheduler"
        ),
        "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
        "sglang.srt.layers.logits_processor": types.ModuleType(
            "sglang.srt.layers.logits_processor"
        ),
        "sglang.srt.layers.sampler": types.ModuleType("sglang.srt.layers.sampler"),
        "sglang.srt.model_executor": types.ModuleType("sglang.srt.model_executor"),
        "sglang.srt.model_executor.runner_backend_utils": types.ModuleType(
            "sglang.srt.model_executor.runner_backend_utils"
        ),
        "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph": (
            types.ModuleType(
                "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph"
            )
        ),
        "sglang.srt.model_loader": types.ModuleType("sglang.srt.model_loader"),
        "sglang.srt.model_loader.weight_utils": types.ModuleType(
            "sglang.srt.model_loader.weight_utils"
        ),
        "sglang.srt.sampling": types.ModuleType("sglang.srt.sampling"),
        "sglang.srt.sampling.sampling_batch_info": types.ModuleType(
            "sglang.srt.sampling.sampling_batch_info"
        ),
        "sglang.srt.sampling.sampling_params": types.ModuleType(
            "sglang.srt.sampling.sampling_params"
        ),
        "sglang.srt.utils": types.ModuleType("sglang.srt.utils"),
        "sgl_kernel": types.ModuleType("sgl_kernel"),
    }
    for package_name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.managers",
        "sglang.srt.layers",
        "sglang.srt.model_executor",
        "sglang.srt.model_executor.runner_backend_utils",
        "sglang.srt.model_loader",
        "sglang.srt.sampling",
    ):
        modules[package_name].__path__ = []
    modules["sglang"].srt = modules["sglang.srt"]
    modules["sglang.srt"].managers = modules["sglang.srt.managers"]
    modules["sglang.srt"].layers = modules["sglang.srt.layers"]
    modules["sglang.srt"].model_executor = modules["sglang.srt.model_executor"]
    modules["sglang.srt"].model_loader = modules["sglang.srt.model_loader"]
    modules["sglang.srt"].sampling = modules["sglang.srt.sampling"]
    modules["sglang.srt"].utils = modules["sglang.srt.utils"]
    modules["sglang.srt.managers"].schedule_batch = modules[
        "sglang.srt.managers.schedule_batch"
    ]
    modules["sglang.srt.managers"].scheduler = modules["sglang.srt.managers.scheduler"]
    modules["sglang.srt.layers"].logits_processor = modules[
        "sglang.srt.layers.logits_processor"
    ]
    modules["sglang.srt.layers"].sampler = modules["sglang.srt.layers.sampler"]
    modules["sglang.srt.model_executor"].runner_backend_utils = modules[
        "sglang.srt.model_executor.runner_backend_utils"
    ]
    modules["sglang.srt.model_executor.runner_backend_utils"].breakable_cuda_graph = (
        modules["sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph"]
    )
    modules["sglang.srt.model_loader"].weight_utils = modules[
        "sglang.srt.model_loader.weight_utils"
    ]
    modules["sglang.srt.sampling"].sampling_batch_info = modules[
        "sglang.srt.sampling.sampling_batch_info"
    ]
    modules["sglang.srt.sampling"].sampling_params = modules[
        "sglang.srt.sampling.sampling_params"
    ]
    modules["sgl_kernel"].fused_qk_norm_rope = lambda *args, **kwargs: None
    modules["sglang.srt.managers.schedule_batch"].Req = FakeReq
    modules["sglang.srt.managers.scheduler"].GenerationBatchResult = (
        FakeGenerationBatchResult
    )
    modules["sglang.srt.layers.logits_processor"].LogitsProcessorOutput = (
        FakeLogitsProcessorOutput
    )
    modules["sglang.srt.layers.sampler"].multinomial_with_seed = multinomial_with_seed
    modules["sglang.srt.layers.sampler"].sampler_calls = sampler_calls
    modules[
        "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph"
    ].eager_on_graph = lambda enabled: lambda function: function
    modules["sglang.srt.model_loader.weight_utils"].default_weight_loader = (
        default_weight_loader
    )
    modules["sglang.srt.sampling.sampling_batch_info"].SamplingBatchInfo = (
        FakeSamplingBatchInfo
    )
    modules["sglang.srt.sampling.sampling_params"].SamplingParams = FakeSamplingParams
    modules["sglang.srt.utils"].add_prefix = add_prefix
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def make_payload(
    *,
    inputs,
    params: dict | None = None,
    tts_params: dict | None = None,
) -> StagePayload:
    return StagePayload(
        request_id="req-qwen3-tts",
        request=OmniRequest(
            inputs=inputs,
            params=params or {},
            metadata={"tts_params": tts_params or {}},
        ),
        data={},
    )


def test_qwen3_tts_config_and_registry_contracts() -> None:
    config = Qwen3TTSPipelineConfig(model_path="model")
    assert [stage.name for stage in config.stages] == [
        "preprocessing",
        "vocoder",
        "tts_engine",
    ]
    stages = {stage.name: stage for stage in config.stages}
    assert config.resolved_entry_stage == "preprocessing"
    assert stages["preprocessing"].next == "tts_engine"
    assert stages["tts_engine"].next == "vocoder"
    assert stages["tts_engine"].factory_path.endswith(
        "create_sglang_tts_engine_executor"
    )
    assert config.terminal_stages == ["vocoder"]
    expected_gpu_map = (
        {} if current_platform.is_cpu() else {"tts_engine": 0, "vocoder": 0}
    )
    assert config.gpu_placement == expected_gpu_map
    assert stages["tts_engine"].factory.device is None
    assert stages["vocoder"].factory.device is None
    assert {stage.process for stage in config.stages} == {"pipeline"}
    assert stages["tts_engine"].stream_to == ["vocoder"]
    assert stages["vocoder"].can_accept_stream_before_payload is True
    assert Qwen3TTSPipelineConfig.stage_config_cls("tts_engine").engine_stage
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config("Qwen3TTSForConditionalGeneration")
        is Qwen3TTSPipelineConfig
    )


def test_qwen3_tts_speech_tokenizer_is_loaded_once_per_process_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads: list[tuple[str, dict[str, object]]] = []

    class FakeQwen3TTSTokenizer:
        model = SimpleNamespace(
            encoder=torch.nn.Module(),
            decoder=qwen3_tts_codec.fake_codec_decoder_with_rotary(),
        )

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            loads.append((path, kwargs))
            return cls()

    qwen_tts_module = types.ModuleType("qwen_tts")
    qwen_tts_module.Qwen3TTSTokenizer = FakeQwen3TTSTokenizer
    monkeypatch.setitem(sys.modules, "qwen_tts", qwen_tts_module)
    monkeypatch.setattr(
        qwen3_stages, "apply_qwen_tts_transformers_compatibility_patches", lambda: None
    )
    monkeypatch.setattr(qwen3_stages, "_resolve_checkpoint", lambda path: path)
    monkeypatch.setattr(qwen3_stages, "_SPEECH_TOKENIZERS", {})

    vocoder_copy = qwen3_stages.load_qwen3_tts_tokenizer(
        "/ckpt",
        device="cuda:0",
        dtype="bfloat16",
        attn_implementation=None,
        float32_encoder=False,
    )
    engine_copy = qwen3_stages.load_qwen3_tts_tokenizer(
        "/ckpt",
        device="cuda:0",
        dtype="bfloat16",
        attn_implementation=None,
        float32_encoder=False,
    )
    other_device = qwen3_stages.load_qwen3_tts_tokenizer(
        "/ckpt",
        device="cuda:1",
        dtype="bfloat16",
        attn_implementation=None,
        float32_encoder=False,
    )
    other_attention = qwen3_stages.load_qwen3_tts_tokenizer(
        "/ckpt",
        device="cuda:0",
        dtype="bfloat16",
        attn_implementation="sdpa",
        float32_encoder=False,
    )
    other_checkpoint = qwen3_stages.load_qwen3_tts_tokenizer(
        "/other",
        device="cuda:0",
        dtype="bfloat16",
        attn_implementation=None,
        float32_encoder=False,
    )

    rotary = vocoder_copy.model.decoder.pre_transformer.rotary_emb
    assert torch.allclose(rotary.inv_freq, torch.tensor([1.0, 0.1, 0.01, 0.001]))
    assert engine_copy is vocoder_copy
    assert len({id(vocoder_copy), id(other_device), id(other_attention)}) == 3
    assert other_checkpoint is not vocoder_copy
    assert loads == [
        ("/ckpt/speech_tokenizer", {"device_map": "cuda:0", "dtype": torch.bfloat16}),
        ("/ckpt/speech_tokenizer", {"device_map": "cuda:1", "dtype": torch.bfloat16}),
        (
            "/ckpt/speech_tokenizer",
            {
                "device_map": "cuda:0",
                "dtype": torch.bfloat16,
                "attn_implementation": "sdpa",
            },
        ),
        ("/other/speech_tokenizer", {"device_map": "cuda:0", "dtype": torch.bfloat16}),
    ]


@pytest.mark.parametrize(
    (
        "disable_cuda_graph",
        "model_type",
        "vocoder_attn_implementation",
        "shares_engine_speech_tokenizer",
        "expect_talker_tokenizer",
    ),
    [
        (False, "base", None, True, True),
        (True, "base", None, True, True),
        (False, "base", "eager", False, True),
        (False, "base", None, False, True),
        (False, "custom_voice", None, True, False),
        (False, "custom_voice", "eager", False, False),
        (False, "voice_design", None, True, False),
        (False, "voice_design", "eager", False, False),
        (False, "future_variant", "eager", False, True),
        (False, None, "eager", False, True),
    ],
)
def test_qwen3_tts_engine_only_attaches_a_tokenizer_for_reference_encoding(
    monkeypatch: pytest.MonkeyPatch,
    disable_cuda_graph: bool,
    model_type: str | None,
    vocoder_attn_implementation: str | None,
    shares_engine_speech_tokenizer: bool,
    expect_talker_tokenizer: bool,
) -> None:
    """CustomVoice and VoiceDesign used to load a second tokenizer with a separate vocoder."""

    loads: list[str] = []
    predictor_captures: list[tuple] = []
    float32_encoders: list[tuple[object, str]] = []

    def record_float32_encoder(tokenizer, checkpoint_dir: str) -> None:
        tokenizer.model.encoder.to(torch.float32)
        float32_encoders.append((tokenizer, checkpoint_dir))

    class FakeQwen3TTSTokenizer:
        feature_extractor = SimpleNamespace(sampling_rate=24000)

        def __init__(self) -> None:
            self.model = fake_speech_tokenizer().model
            self.model.encoder.to(torch.bfloat16)
            self.model.decoder = qwen3_tts_codec.fake_codec_decoder_with_rotary()

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            del kwargs
            loads.append(path)
            return cls()

        def get_encode_downsample_rate(self):
            return 1920

    class FakeQwen3TTSModel:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def _merge_generate_kwargs(self, **kwargs):
            return {**self.kwargs["generate_defaults"], **kwargs}

    class FakeScheduler:
        def __init__(self, tokenizer, **kwargs) -> None:
            del kwargs
            self.tokenizer = tokenizer

        def warmup_now(self) -> None:
            pass

        def log_cuda_graph_coverage(self, max_in_flight: int | None) -> None:
            pass

    class FakeTalker:
        device = torch.device("cpu")
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4))
        speech_tokenizer = None
        speaker_encoder_graph_runner = None
        tts_model_type = model_type

        def build_prompt_constants(self):
            return placeholder_prompt_constants()

        def load_speech_tokenizer(self, tokenizer) -> None:
            self.speech_tokenizer = tokenizer

        def capture_predictor_graphs(
            self, *, do_sample: bool, top_k: int, top_p: float, semantic_top_k: int
        ) -> int:
            predictor_captures.append((do_sample, top_k, top_p, semantic_top_k))
            return 6

    qwen_tts_module = types.ModuleType("qwen_tts")
    qwen_tts_module.Qwen3TTSTokenizer = FakeQwen3TTSTokenizer
    qwen_tts_module.Qwen3TTSModel = FakeQwen3TTSModel
    monkeypatch.setitem(sys.modules, "qwen_tts", qwen_tts_module)
    monkeypatch.setattr(
        qwen3_stages, "apply_qwen_tts_transformers_compatibility_patches", lambda: None
    )
    monkeypatch.setattr(qwen3_stages, "_resolve_checkpoint", lambda path: path)
    monkeypatch.setattr(
        qwen3_stages, "load_qwen3_tts_generate_defaults", lambda path: {}
    )
    monkeypatch.setattr(qwen3_stages, "_SPEECH_TOKENIZERS", {})
    monkeypatch.setattr(
        qwen3_stages, "load_float32_encoder_weights", record_float32_encoder
    )
    monkeypatch.setattr(
        qwen3_stages,
        "load_qwen3_tts_checkpoint_config",
        lambda model_path: {"tts_model_type": model_type},
    )
    monkeypatch.setattr(
        qwen3_stages, "Qwen3TTSStreamingVocoderScheduler", FakeScheduler
    )
    monkeypatch.setattr(
        AutoProcessor,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: object()),
    )
    qwen3_request_builders.clear_qwen3_tts_preprocessing_context()

    vocoder = qwen3_stages.create_vocoder_executor(
        "/ckpt",
        device="cpu",
        attn_implementation=vocoder_attn_implementation,
        codec_state_slots=128,
        max_in_flight=128,
        shares_engine_speech_tokenizer=shares_engine_speech_tokenizer,
    )
    talker = FakeTalker()
    builder = Qwen3TtsEngineBuilder(leading_silence_mask_frames=0, async_decode=False)
    builder.dtype = "bfloat16"
    try:
        builder.before_memory_pool(
            model_worker=SimpleNamespace(model_runner=SimpleNamespace(model=talker)),
            checkpoint_dir="/ckpt",
            device="cpu",
            gpu_id=0,
            server_args=SimpleNamespace(disable_cuda_graph=disable_cuda_graph),
        )
    finally:
        qwen3_request_builders.clear_qwen3_tts_preprocessing_context()

    assert isinstance(vocoder.tokenizer, FakeQwen3TTSTokenizer)
    if expect_talker_tokenizer:
        assert isinstance(talker.speech_tokenizer, FakeQwen3TTSTokenizer)
        assert (talker.speech_tokenizer is vocoder.tokenizer) is (
            vocoder_attn_implementation is None
        )
        assert loads == ["/ckpt/speech_tokenizer"] * (
            1 if vocoder_attn_implementation is None else 2
        )
    else:
        assert talker.speech_tokenizer is None
        assert loads == ["/ckpt/speech_tokenizer"]
    assert float32_encoders == (
        [(talker.speech_tokenizer, "/ckpt")] if model_type == "base" else []
    )
    expected = qwen3_request_builders.resolve_subtalker_sampling({})
    assert predictor_captures == (
        []
        if disable_cuda_graph
        else [(expected.do_sample, expected.top_k, expected.top_p, 50)]
    )


@pytest.mark.parametrize(
    ("tts_model_type", "expected_ids", "expected_frames"),
    [("base", [7, 9], 2), ("custom_voice", [], 0)],
)
def test_qwen3_tts_engine_probes_silence_ids_only_for_base(
    monkeypatch: pytest.MonkeyPatch,
    tts_model_type: str,
    expected_ids: list[int],
    expected_frames: int,
) -> None:
    encoded_batches: list[int] = []

    class FakeSpeechTokenizer:
        def get_input_sample_rate(self) -> int:
            return 100

        def encode(self, waveforms: list[np.ndarray], sr: int) -> SimpleNamespace:
            encoded_batches.append(len(waveforms))
            return SimpleNamespace(
                audio_codes=[torch.tensor([[9, 1], [7, 1]]) for _ in waveforms]
            )

    class FakeTalker:
        device = torch.device("cpu")

        def __init__(self) -> None:
            self.tts_model_type = tts_model_type

        def load_speech_tokenizer(self, tokenizer: FakeSpeechTokenizer) -> None:
            del tokenizer

    qwen_tts_module = types.ModuleType("qwen_tts")
    qwen_tts_module.Qwen3TTSModel = lambda **kwargs: SimpleNamespace()
    monkeypatch.setitem(sys.modules, "qwen_tts", qwen_tts_module)
    monkeypatch.setattr(
        qwen3_stages,
        "load_qwen3_tts_tokenizer",
        lambda *args, **kwargs: FakeSpeechTokenizer(),
    )
    monkeypatch.setattr(
        qwen3_stages, "load_qwen3_tts_generate_defaults", lambda path: {}
    )
    monkeypatch.setattr(
        AutoProcessor, "from_pretrained", staticmethod(lambda *a, **k: object())
    )
    monkeypatch.setattr(
        qwen3_request_builders,
        "set_qwen3_tts_preprocessing_context",
        lambda **kwargs: None,
    )

    builder = Qwen3TtsEngineBuilder(leading_silence_mask_frames=2, async_decode=False)
    builder.dtype = "bfloat16"
    builder.before_memory_pool(
        model_worker=SimpleNamespace(model_runner=SimpleNamespace(model=FakeTalker())),
        checkpoint_dir="/ckpt",
        device="cpu",
        gpu_id=0,
        server_args=SimpleNamespace(disable_cuda_graph=True),
    )

    assert builder.silence_codec_ids.tolist() == expected_ids
    assert builder.leading_silence_mask_frames == expected_frames
    assert bool(encoded_batches) == (tts_model_type == "base")


@pytest.mark.parametrize(
    ("filename", "model_suffix", "mem_fraction_static"),
    [
        ("qwen3_tts_1_7b_npu.yaml", "1.7B-Base", 0.60),
        ("qwen3_tts_0_6b_customvoice_npu.yaml", "0.6B-CustomVoice", 0.70),
        ("qwen3_tts_1_7b_voicedesign_npu.yaml", "1.7B-VoiceDesign", 0.60),
    ],
)
def test_qwen3_tts_npu_configs_use_graph_sdpa_baseline(
    filename: str,
    model_suffix: str,
    mem_fraction_static: float,
) -> None:
    config_path = Path(__file__).parents[3] / "examples" / "configs" / filename
    config = ConfigManager.from_file(str(config_path)).config
    assert config is not None
    stages = {stage.name: stage for stage in config.stages}

    assert config.model_path.endswith(model_suffix)
    assert stages["preprocessing"].factory.max_concurrency == 1
    assert stages["tts_engine"].tp_size == 1
    assert stages["tts_engine"].factory.attn_implementation == "sdpa"
    assert stages["tts_engine"].engine.attention_backend == "ascend"
    assert stages["tts_engine"].engine.disable_cuda_graph is False
    assert stages["tts_engine"].engine.enable_torch_compile is False
    assert stages["tts_engine"].engine.max_running_requests == 1
    assert stages["tts_engine"].engine.max_queued_requests == 8
    assert stages["tts_engine"].engine.mem_fraction_static == mem_fraction_static
    assert stages["vocoder"].factory.attn_implementation == "sdpa"
    assert stages["vocoder"].factory.async_decode is True
    assert stages["vocoder"].factory.incremental_codec_cuda_graph is True


def test_qwen3_tts_0_6b_base_npu_config_uses_conservative_vocoder_defaults() -> None:
    config_path = Path(__file__).parents[3] / "examples/configs/qwen3_tts_0_6b_npu.yaml"
    config = ConfigManager.from_file(str(config_path)).config
    stages = {stage.name: stage for stage in config.stages}
    engine = stages["tts_engine"].engine
    vocoder = stages["vocoder"].factory

    assert engine.disable_cuda_graph is False
    assert engine.max_running_requests == 16
    assert engine.max_queued_requests == 16
    assert vocoder.max_batch_size == 8
    assert vocoder.initial_max_batch_size == 1
    assert vocoder.followup_max_batch_size == 1
    assert vocoder.async_decode is True
    assert vocoder.incremental_codec_cuda_graph is True


@pytest.mark.parametrize(
    ("is_npu", "device", "requested", "expected"),
    [
        (True, "npu:0", None, "sdpa"),
        (True, "npu:0", "eager", "eager"),
        (True, "cuda:0", None, None),
        (False, "cpu", None, None),
        (False, "cpu", "eager", "eager"),
    ],
)
def test_qwen3_tts_tokenizer_attention_policy(
    monkeypatch: pytest.MonkeyPatch,
    is_npu: bool,
    device: str,
    requested: str | None,
    expected: str | None,
) -> None:
    monkeypatch.setattr(qwen3_stages.current_platform, "is_npu", lambda: is_npu)
    assert (
        qwen3_stages.resolve_qwen3_tts_attn_implementation(device, requested)
        == expected
    )


@pytest.mark.parametrize(
    "implementation",
    ["flash_attention_2", "flash_attention_3", "flash_attention_4"],
)
def test_qwen3_tts_tokenizer_rejects_cuda_flash_attention_on_npu(
    monkeypatch: pytest.MonkeyPatch,
    implementation: str,
) -> None:
    monkeypatch.setattr(qwen3_stages.current_platform, "is_npu", lambda: True)
    with pytest.raises(ValueError, match="cannot use.*on NPU"):
        qwen3_stages.resolve_qwen3_tts_attn_implementation("npu:0", implementation)


def test_qwen3_tts_deterministic_inference_configures_pipeline() -> None:
    """Propagate deterministic inference across the pipeline."""
    config = Qwen3TTSPipelineConfig(
        model_path="model",
        enable_deterministic_inference=True,
    )
    stages = {stage.name: stage for stage in config.stages}

    preprocessing = resolve_stage_factory_kwargs(stages["preprocessing"], config)
    tts_engine = resolve_stage_factory_kwargs(stages["tts_engine"], config)
    vocoder = resolve_stage_factory_kwargs(stages["vocoder"], config)

    assert preprocessing["max_concurrency"] == 1
    assert tts_engine["server_args_overrides"]["enable_deterministic_inference"]
    assert tts_engine["async_decode"] is False
    assert vocoder["enable_deterministic_inference"]
    assert vocoder["initial_cuda_graph"] is False
    assert vocoder["followup_cuda_graph"] is False


def test_qwen3_tts_breakable_prefill_enabled_by_default() -> None:
    from sglang_omni.models.qwen3_tts import CAPABILITIES
    from sglang_omni.models.qwen3_tts.engine_builder import Qwen3TtsEngineBuilder
    from sglang_omni.scheduling.generation_batch_policy import (
        CudaGraphBackend,
        build_generation_batch_overrides,
    )

    builder = Qwen3TtsEngineBuilder(mixed_prefill_decode=False)
    defaults = builder.generation_defaults(dtype="bfloat16")
    overrides = build_generation_batch_overrides(**defaults)

    assert CAPABILITIES.supports_breakable_prefill_cuda_graph is True
    assert (
        type(builder).supports_breakable_prefill_cuda_graph
        is CAPABILITIES.supports_breakable_prefill_cuda_graph
    )
    assert CAPABILITIES.supports_full_prefill_cuda_graph is True
    assert (
        type(builder).supports_full_prefill_cuda_graph
        is CAPABILITIES.supports_full_prefill_cuda_graph
    )
    assert overrides["cuda_graph_backend_prefill"] is CudaGraphBackend.BREAKABLE
    assert "cuda_graph_bs_prefill" not in overrides
    assert "cuda_graph_max_bs_prefill" not in overrides
    assert defaults["disable_cuda_graph"] is False
    assert overrides["disable_cuda_graph"] is defaults["disable_cuda_graph"]


@pytest.mark.parametrize("is_npu", [False, True])
def test_allocator_preparation_uses_resolved_pool_and_request_limit(
    monkeypatch: pytest.MonkeyPatch, is_npu: bool
) -> None:
    """Prepare allocator kernels before serving, only for the NPU runtime."""
    allocator = SimpleNamespace(page_size=128)
    prepared: list[tuple[SimpleNamespace, int, int]] = []

    def prepare(
        pool: SimpleNamespace, max_running_requests: int, vocab_size: int
    ) -> None:
        prepared.append((pool, max_running_requests, vocab_size))

    monkeypatch.setattr(qwen3_engine_builder.current_platform, "is_npu", lambda: is_npu)
    monkeypatch.setattr(
        qwen3_engine_builder, "prepare_npu_kernels", prepare, raising=False
    )
    monkeypatch.setattr(
        qwen3_engine_builder,
        "get_schedule",
        lambda: SimpleNamespace(max_running_requests=17, mem_fraction_static=0.6),
    )
    monkeypatch.setattr(
        qwen3_engine_builder, "get_model", lambda: SimpleNamespace(context_length=8192)
    )
    scheduler = SimpleNamespace(
        token_to_kv_pool_allocator=allocator,
        max_total_num_tokens=8192,
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(
                model=SimpleNamespace(vocab_size=3072),
                token_to_kv_pool=SimpleNamespace(
                    get_kv_size_bytes=lambda: (1024, 1024)
                ),
            )
        ),
    )

    Qwen3TtsEngineBuilder().post_scheduler_setup(scheduler, None)

    assert prepared == ([(allocator, 17, 3072)] if is_npu else [])


def resolved_qwen3_tts_server_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, object]
) -> ServerArgs:
    monkeypatch.delenv("SGLANG_OMNI_TORCH_COMPILE_DEFAULT", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    checkpoint = Path(write_mini_llama_checkpoint(tmp_path))
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text())
    config["tts_model_type"] = "base"
    config_path.write_text(json.dumps(config))
    builder = Qwen3TtsEngineBuilder()
    builder.device = "cuda:0"
    builder.checkpoint_dir = str(checkpoint)
    builder.server_args_overrides = {"attention_backend": "fa3", **overrides}
    stage_overrides = build_generation_batch_overrides(
        server_args_overrides=builder.server_args_overrides,
        **builder.generation_defaults(dtype="bfloat16"),
    )
    builder.adjust_overrides(stage_overrides)
    server_args = build_sglang_server_args(
        str(checkpoint), context_length=8192, device="cuda", **stage_overrides
    )
    builder.customize_server_args(server_args)
    return server_args


@pytest.mark.parametrize("backend", ["breakable", "full"])
def test_qwen3_tts_prefill_ladder_starts_at_one_and_reaches_the_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    server_args = resolved_qwen3_tts_server_args(
        tmp_path, monkeypatch, {"cuda_graph_backend_prefill": backend}
    )
    resolved = resolved_view(server_args)
    prefill = resolved.cuda_graph_config.prefill

    validate_generation_batch_policy(
        model_name="Qwen3-TTS",
        server_args=server_args,
        allowed_prefill_backends=("breakable", "full"),
    )
    # A mixed prefill holds whole prompts, so its ladder ends at the prefill budget instead.
    longest_prefill = resolved.chunked_prefill_size or resolved.max_prefill_tokens
    assert prefill.max_bs == longest_prefill
    assert prefill.bs == [1, *generate_prefill_cuda_graph_batch_sizes(longest_prefill)]
    assert prefill.full_prefill_max_req is None


def test_qwen3_tts_mixed_prefill_keeps_whole_prompts_and_needs_the_lookahead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        qwen3_engine_builder.current_platform, "is_cuda", lambda: True, raising=False
    )

    mixed = Qwen3TtsEngineBuilder()
    separate = Qwen3TtsEngineBuilder(async_decode=False)

    assert mixed.generation_defaults(dtype="bfloat16")["chunked_prefill_size"] == 0
    assert mixed.extra_scheduler_kwargs()["mixed_prefill_decode"] is True
    assert "chunked_prefill_size" not in separate.generation_defaults(dtype="bfloat16")
    assert separate.extra_scheduler_kwargs()["mixed_prefill_decode"] is False


@pytest.mark.parametrize(
    ("hopper", "slot_override", "expected_slots"),
    [(True, None, "running"), (False, None, None), (True, 8, 8)],
)
def test_qwen3_tts_full_prefill_on_hopper_runs_fa4_with_a_slot_per_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hopper: bool,
    slot_override: int | None,
    expected_slots: int | str | None,
) -> None:
    overrides: dict[str, object] = {
        "attention_backend": None,
        "decode_attention_backend": "fa3",
    }
    if slot_override is not None:
        overrides["cuda_graph_config"] = {
            "prefill": {"full_prefill_max_req": slot_override}
        }
    else:
        pass
    with override_platform(is_sm90=hopper, is_hopper_with_cuda_12_3=hopper):
        server_args = resolved_qwen3_tts_server_args(tmp_path, monkeypatch, overrides)
    resolved = resolved_view(server_args)

    assert resolved.cuda_graph_config.prefill.backend == "full"
    assert (attention_backends_of(resolved)[0] == "fa4") is hopper
    assert resolved.cuda_graph_config.prefill.full_prefill_max_req == (
        resolved.max_running_requests if expected_slots == "running" else expected_slots
    )


def test_qwen3_tts_fp8_kv_cache_keeps_the_default_prefill_attention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An FP8 KV cache on Hopper keeps the default prefill attention backend."""
    with override_platform(is_sm90=True, is_hopper_with_cuda_12_3=True):
        server_args = resolved_qwen3_tts_server_args(
            tmp_path,
            monkeypatch,
            {
                "attention_backend": None,
                "decode_attention_backend": "fa3",
                "kv_cache_dtype": "fp8_e4m3",
            },
        )
    resolved = resolved_view(server_args)

    validate_generation_batch_policy(
        model_name="Qwen3-TTS",
        server_args=server_args,
        allowed_prefill_backends=("breakable", "full"),
    )
    assert attention_backends_of(resolved)[0] != "fa4"
    assert resolved.cuda_graph_config.prefill.full_prefill_max_req is None


@pytest.mark.parametrize("backend", ["breakable", "full"])
def test_qwen3_tts_operator_prefill_cap_ladder_starts_at_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    server_args = resolved_qwen3_tts_server_args(
        tmp_path,
        monkeypatch,
        {"cuda_graph_backend_prefill": backend, "cuda_graph_max_bs_prefill": 3000},
    )

    token_buckets = resolved_view(server_args).cuda_graph_config.prefill.bs
    assert token_buckets == build_default_prefill_cuda_graph_bs(3000)


@pytest.mark.parametrize("backend", ["breakable", "full"])
@pytest.mark.parametrize("declaration", ["flat", "nested"])
def test_qwen3_tts_keeps_a_declared_prefill_ladder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, declaration: str
) -> None:
    """A ladder the operator declares is served without an added 1 bucket."""
    overrides: dict[str, object] = (
        {
            "cuda_graph_backend_prefill": backend,
            "cuda_graph_bs_prefill": [4, 8],
            "cuda_graph_max_bs_prefill": 8,
        }
        if declaration == "flat"
        else {
            "cuda_graph_config": {
                "prefill": {"backend": backend, "bs": [4, 8], "max_bs": 8}
            }
        }
    )
    server_args = resolved_qwen3_tts_server_args(tmp_path, monkeypatch, overrides)

    assert resolved_view(server_args).cuda_graph_config.prefill.bs == [4, 8]


@pytest.mark.parametrize(
    "overrides",
    [
        {"cuda_graph_backend_prefill": "disabled"},
        {"cuda_graph_bs_prefill": []},
    ],
)
def test_qwen3_tts_disabled_or_empty_prefill_ladder_stays_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, object]
) -> None:
    server_args = resolved_qwen3_tts_server_args(tmp_path, monkeypatch, overrides)

    validate_generation_batch_policy(
        model_name="Qwen3-TTS",
        server_args=server_args,
        allowed_prefill_backends=("breakable", "full"),
    )
    assert 1 not in (resolved_view(server_args).cuda_graph_config.prefill.bs or [])


@pytest.mark.parametrize("backend", ["breakable", "full"])
def test_qwen3_tts_one_token_prefill_cap_stays_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """A one-token prefill cap resolves to a single 1 bucket and passes validation."""
    server_args = resolved_qwen3_tts_server_args(
        tmp_path,
        monkeypatch,
        {"cuda_graph_backend_prefill": backend, "cuda_graph_max_bs_prefill": 1},
    )

    validate_generation_batch_policy(
        model_name="Qwen3-TTS",
        server_args=server_args,
        allowed_prefill_backends=("breakable", "full"),
    )
    assert resolved_view(server_args).cuda_graph_config.prefill.bs == [1]


def qwen3_tts_checkpoint(tmp_path: Path, model_type: str | None) -> str:
    """A checkpoint dir carrying only the config the builder reads."""
    directory = tmp_path / (model_type or "unmarked")
    directory.mkdir(parents=True, exist_ok=True)
    config = {} if model_type is None else {"tts_model_type": model_type}
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return str(directory)


def test_qwen3_tts_full_prefill_is_scoped_to_base_and_custom_voice(
    tmp_path: Path,
) -> None:
    """Cloning and CustomVoice use full graphs; unknown variants stay breakable."""
    from sglang_omni.models.qwen3_tts.engine_builder import Qwen3TtsEngineBuilder
    from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend

    def defaults(model_type: str | None) -> GenerationDefaults:
        builder = Qwen3TtsEngineBuilder()
        builder.checkpoint_dir = qwen3_tts_checkpoint(tmp_path, model_type)
        return builder.generation_defaults(dtype="bfloat16")

    for model_type, backend in (
        ("custom_voice", CudaGraphBackend.FULL),
        ("base", CudaGraphBackend.FULL),
        ("voice_design", CudaGraphBackend.BREAKABLE),
        (None, CudaGraphBackend.BREAKABLE),
    ):
        resolved = defaults(model_type)
        assert resolved["cuda_graph_backend_prefill"] is backend, model_type
        assert "cuda_graph_bs_prefill" not in resolved, model_type


def test_qwen3_tts_talker_config_rotates_as_text_rope() -> None:
    qwen3_stages.register_qwen3_tts_hf_config()
    from qwen_tts.core.models import Qwen3TTSConfig

    config = Qwen3TTSConfig(
        talker_config={
            "rope_scaling": {
                "interleaved": True,
                "mrope_section": [24, 20, 20],
                "rope_type": "default",
                "type": "default",
            },
            "rope_theta": 1_000_000,
        }
    )

    assert config.text_config is config.talker_config
    assert config.text_config.rope_scaling == {
        "rope_type": "default",
        "type": "default",
    }


def test_qwen3_tts_default_config_builds_without_rope_parameters() -> None:
    qwen3_stages.register_qwen3_tts_hf_config()
    from qwen_tts.core.models import Qwen3TTSConfig

    assert Qwen3TTSConfig().text_config.rope_parameters is None


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("backend", [None, KernelBackend.TORCH], ids=["cuda", "torch"])
def test_qwen3_tts_talker_text_rope_stores_kv_only_on_the_cuda_kernel(
    backend: KernelBackend | None,
) -> None:
    device = torch.device("cuda")
    num_heads, num_kv_heads, head_dim = 16, 8, 128
    torch.manual_seed(0)
    attention = SimpleNamespace(
        use_fused_qk_norm_rope=False,
        q_size=num_heads * head_dim,
        kv_size=num_kv_heads * head_dim,
        head_dim=head_dim,
        q_norm=RMSNorm(head_dim, eps=1e-6).to(device, torch.bfloat16),
        k_norm=RMSNorm(head_dim, eps=1e-6).to(device, torch.bfloat16),
        alt_stream=None,
        rotary_emb=RotaryEmbedding(
            head_dim, head_dim, 64, 1_000_000, True, torch.bfloat16
        ).to(device),
        compatible_with_fused_kv_buffer=True,
        attn=SimpleNamespace(layer_id=0, k_scale=None, v_scale=None),
    )
    cache_slots = torch.tensor([3, 7], device=device)
    batch = SimpleNamespace(out_cache_loc=cache_slots, dcp_kv_mask=None)
    positions = torch.tensor([17, 43], device=device)
    qkv = torch.randn(
        2,
        (num_heads + 2 * num_kv_heads) * head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    previous_backend = get_fused_op_backend()
    with get_context().override_server_args(
        cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig(backend=Backend.DISABLED))
    ):
        pool = MHATokenToKVPool(
            size=32,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=num_kv_heads,
            head_dim=head_dim,
            layer_num=1,
            device="cuda",
            enable_memory_saver=False,
        )
        k_before = pool.get_key_buffer(0).clone()
        v_before = pool.get_value_buffer(0).clone()
        set_fused_op_backend(backend)
        try:
            with forward_context(
                ForwardContext(SimpleNamespace(token_to_kv_pool=pool))
            ):
                _, k, v = Qwen3OmniMoeThinkerTextAttention.apply_qk_norm_rope(
                    attention, qkv, positions, batch
                )
        finally:
            set_fused_op_backend(previous_backend)

    if backend is None:
        assert attention.used_fused_set_kv_buffer_last_call is True
        assert torch.equal(
            pool.get_key_buffer(0)[cache_slots], k.reshape(2, num_kv_heads, head_dim)
        )
        assert torch.equal(
            pool.get_value_buffer(0)[cache_slots],
            v.reshape(2, num_kv_heads, head_dim),
        )
    else:
        assert attention.used_fused_set_kv_buffer_last_call is False
        assert torch.equal(pool.get_key_buffer(0), k_before)
        assert torch.equal(pool.get_value_buffer(0), v_before)


def test_qwen3_tts_factory_forwards_coalescing_params_to_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.models.qwen3_tts import engine_builder as engine_builder_mod

    captured: dict[str, object] = {}

    class FakeBuilder:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        def build(self, model_path, **kwargs):
            del model_path, kwargs
            return "engine"

    monkeypatch.setattr(engine_builder_mod, "Qwen3TtsEngineBuilder", FakeBuilder)

    result = qwen3_stages.create_sglang_tts_engine_executor(
        "model",
        prefill_coalesce_requests=4,
        prefill_coalesce_wait_ms=120.0,
    )

    assert result == "engine"
    assert captured["prefill_coalesce_requests"] == 4
    assert captured["prefill_coalesce_wait_ms"] == 120.0


def test_qwen3_tts_extra_scheduler_kwargs_keeps_stream_output_builder() -> None:
    from sglang_omni.models.qwen3_tts.engine_builder import Qwen3TtsEngineBuilder

    builder = Qwen3TtsEngineBuilder(
        prefill_coalesce_requests=4,
        prefill_coalesce_wait_ms=120.0,
    )
    sentinel = object()
    builder.stream_output_builder = sentinel

    kwargs = builder.extra_scheduler_kwargs()

    assert kwargs["stream_output_builder"] is sentinel
    assert kwargs["prefill_coalesce_requests"] == 4
    assert kwargs["prefill_coalesce_wait_ms"] == 120.0


def test_qwen3_tts_coalescing_defaults_leave_gate_disabled() -> None:
    from sglang_omni.models.qwen3_tts.engine_builder import Qwen3TtsEngineBuilder

    kwargs = Qwen3TtsEngineBuilder().extra_scheduler_kwargs()

    assert kwargs["prefill_coalesce_requests"] == 0
    assert kwargs["prefill_coalesce_wait_ms"] == 60.0


@pytest.mark.parametrize(
    ("model_path", "expected"),
    [
        ("Qwen/Qwen3-TTS-12Hz-0.6B-Base", True),
        ("Qwen/Qwen3-TTS-12Hz-1.7B-Base/", True),
        ("/models/Qwen3-TTS-12Hz-0.6B-Base/snapshots/abc123", True),
        ("/models/qwen3_tts_12hz_1_7b_base/checkpoint", True),
        ("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", False),
        ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", False),
        ("/models/Qwen3-TTS-12Hz-0.6B-CustomVoice/snapshots/abc123", False),
        ("/models/qwen3_tts_base/Qwen3-TTS-12Hz-0.6B-CustomVoice", False),
        ("/models/qwen3_tts_base/Qwen3-TTS-12Hz-1.7B-VoiceDesign", False),
        ("model", False),
    ],
)
def test_qwen3_tts_base_path_detection_for_uploaded_voice_requirement(
    model_path: str,
    expected: bool,
) -> None:
    config = Qwen3TTSPipelineConfig(model_path=model_path)

    assert config.requires_uploaded_voice_for_named_voice() is expected
    assert config.supports_uploaded_voice_references() is expected


def test_qwen3_tts_maps_references_and_keeps_upstream_sampling_defaults() -> None:
    payload = make_payload(
        inputs={
            "text": "target",
            "references": [{"audio_path": "voice.wav", "text": "reference"}],
        },
    )

    state = build_qwen3_tts_state(payload)

    assert state.text == "target"
    assert state.task_type == "Base"
    assert state.language == "auto"
    assert state.ref_audio == "voice.wav"
    assert state.ref_text == "reference"
    assert state.x_vector_only_mode is False
    assert state.non_streaming_mode is True
    assert state.stream_codec_output is True
    assert state.generation_kwargs == {}


EMBEDDING_REFERENCE = {"speaker_embedding": [0.5, -0.25]}


@pytest.mark.parametrize(
    "reference",
    [EMBEDDING_REFERENCE, {**EMBEDDING_REFERENCE, "text": "unused in x-vector mode"}],
)
def test_qwen3_tts_embedding_reference_infers_base_x_vector(reference: dict) -> None:
    state = build_qwen3_tts_state(
        make_payload(inputs={"text": "target", "references": [reference]})
    )

    assert state.task_type == "Base"
    assert state.speaker_embedding == [0.5, -0.25]
    assert state.ref_audio is None
    assert state.x_vector_only_mode is True


def test_qwen3_tts_preserves_explicit_default_like_sampling_values() -> None:
    """A set temperature 0.8 or top_k 30 reaches the model instead of being dropped."""
    payload = make_payload(
        inputs={
            "text": "target",
            "references": [{"audio_path": "voice.wav", "text": "reference"}],
        },
        params={"temperature": 0.8, "top_p": 1.0, "top_k": 30},
    )

    state = build_qwen3_tts_state(payload)

    assert state.generation_kwargs == {
        "temperature": 0.8,
        "top_p": 1.0,
        "top_k": 30,
    }


def test_qwen3_tts_forwards_tts_engine_stage_sampling_params() -> None:
    sampled_payload = make_payload(
        inputs="sampled",
        params={
            "subtalker_dosample": False,
            "subtalker_top_k": 1,
            "stage_params": {
                "tts_engine": {
                    "subtalker_dosample": True,
                    "subtalker_temperature": 0.7,
                    "subtalker_top_p": 0.8,
                    "subtalker_top_k": 40,
                }
            },
        },
    )
    greedy_payload = make_payload(
        inputs="greedy",
        params={"stage_params": {"tts_engine": {"subtalker_dosample": False}}},
    )

    sampled_state = build_qwen3_tts_state(sampled_payload)
    greedy_state = build_qwen3_tts_state(greedy_payload)

    assert sampled_state.generation_kwargs == {
        "subtalker_dosample": True,
        "subtalker_temperature": 0.7,
        "subtalker_top_p": 0.8,
        "subtalker_top_k": 40,
    }
    assert greedy_state.generation_kwargs == {"subtalker_dosample": False}


def test_qwen3_tts_maps_ref_audio_form_and_explicit_sampling() -> None:
    payload = make_payload(
        inputs="target",
        params={"temperature": 0.7, "top_k": 40, "max_new_tokens": 256},
        tts_params={
            "ref_audio": "voice.wav",
            "ref_text": "reference",
            "language": "en",
        },
    )

    state = build_qwen3_tts_state(payload)

    assert state.text == "target"
    assert state.language == "en"
    assert state.ref_audio == "voice.wav"
    assert state.generation_kwargs == {
        "max_new_tokens": 256,
        "temperature": 0.7,
        "top_k": 40,
    }


def test_qwen3_tts_accepts_seed_as_request_metadata() -> None:
    payload = make_payload(
        inputs="target",
        tts_params={"ref_audio": "voice.wav", "ref_text": "reference", "seed": 123},
    )

    state = build_qwen3_tts_state(payload)

    assert state.seed == 123
    assert "seed" not in state.generation_kwargs


def test_qwen3_tts_rejects_invalid_seed() -> None:
    payload = make_payload(
        inputs="target",
        tts_params={"ref_audio": "voice.wav", "ref_text": "reference", "seed": True},
    )

    with pytest.raises(ValueError, match="seed must be an integer"):
        build_qwen3_tts_state(payload)


class FakeReferenceEncoder(torch.nn.Module):
    """Codes (1, quantizers, samples // hop), the shape the Mimi encoder returns."""

    def __init__(self, encode, *, quantizers, device):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1, device=device))
        self.encoder = encode
        self.quantizers = quantizers

    def encode(self, values, *, num_quantizers, return_dict):
        assert num_quantizers == self.quantizers
        assert return_dict
        return SimpleNamespace(audio_codes=self.encoder(values))


def fake_speech_tokenizer(encode=None, *, hop=8, quantizers=2, device="cpu"):
    """A speech tokenizer whose encoder runs encode(values (1, 1, T)); ones by default."""

    def default(values):
        return torch.ones(
            (1, quantizers, values.shape[-1] // hop), dtype=torch.long, device=device
        )

    def normalize(waveforms, sr):
        assert sr == 24000
        return [np.asarray(waveform, dtype=np.float32) for waveform in waveforms]

    return SimpleNamespace(
        model=SimpleNamespace(
            encoder=FakeReferenceEncoder(
                encode or default, quantizers=quantizers, device=device
            ),
            encode_downsample_rate=hop,
            encoder_valid_num_quantizers=quantizers,
        ),
        _normalize_audio_inputs=normalize,
    )


def test_qwen3_tts_preprocessing_does_not_mutate_global_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = make_payload(
        inputs="target",
        tts_params={"ref_audio": "voice.wav", "ref_text": "reference"},
    )

    class FakeWrapper:
        def _normalize_audio_inputs(self, ref_audio):
            assert ref_audio == ["voice.wav"]
            return [(np.zeros(32, dtype=np.float32), 24000)]

        def _tokenize_texts(self, texts):
            return [torch.arange(1, len(texts[0]) + 1, dtype=torch.long).unsqueeze(0)]

        def _build_assistant_text(self, text):
            return text

        def _build_ref_text(self, text):
            return text

        def _merge_generate_kwargs(self, **kwargs):
            return kwargs

    class FakeModel:
        device = torch.device("cpu")
        tts_model_type = "base"
        root_config = SimpleNamespace(tts_pad_token_id=0)
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4))
        speech_tokenizer = fake_speech_tokenizer()
        speaker_encoder_sample_rate = 24000

        def extract_speaker_embedding(self, *, audio, sr):
            assert audio.shape == (32,)
            assert sr == 24000
            return torch.ones(4)

        def build_voice_clone_inputs(self, **kwargs):
            del kwargs
            return (
                torch.ones((1, 2, 4)),
                torch.ones((1, 2), dtype=torch.long),
                torch.ones((1, 1, 4)),
                None,
            )

        def get_text_embeddings(self):
            return lambda ids: torch.ones((*ids.shape, 4), device=ids.device)

        def text_projection(self, embeds):
            return embeds

    def fail_manual_seed(seed):
        raise AssertionError(f"global seed mutated: {seed}")

    monkeypatch.setattr(torch, "manual_seed", fail_manual_seed)

    prepared = qwen3_request_builders.prepare_qwen3_tts_request(
        payload,
        model=FakeModel(),
        wrapper=FakeWrapper(),
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )

    assert prepared.state.seed is None


@pytest.mark.parametrize(
    ("params", "max_new_tokens"),
    [
        ({}, qwen3_request_builders.text_length_budget(len("target"))),
        ({"max_new_tokens": 256}, 256),
    ],
    ids=["default", "explicit"],
)
def test_qwen3_tts_budgets_generation_by_the_target_text(
    params: dict[str, object], max_new_tokens: int
) -> None:
    """Without max_new_tokens a request could run to 2048 codec frames, 163.84 s of audio for a one-word text; the default now counts the target text's tokens, not the reference's."""

    class FakeWrapper:
        def _normalize_audio_inputs(self, ref_audio):
            return [(np.zeros(32, dtype=np.float32), 24000)]

        def _tokenize_texts(self, texts):
            return [torch.arange(len(texts[0]), dtype=torch.long).unsqueeze(0)]

        def _build_assistant_text(self, text):
            return text

        def _build_ref_text(self, text):
            return text

        def _merge_generate_kwargs(self, **kwargs):
            return kwargs

    class FakeModel:
        device = torch.device("cpu")
        tts_model_type = "base"
        root_config = SimpleNamespace(tts_pad_token_id=0)
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4))
        speech_tokenizer = fake_speech_tokenizer()
        speaker_encoder_sample_rate = 24000

        def extract_speaker_embedding(self, *, audio, sr):
            return torch.ones(4)

        def build_voice_clone_inputs(self, **kwargs):
            return (
                torch.ones((1, 2, 4)),
                torch.ones((1, 2), dtype=torch.long),
                torch.ones((1, 1, 4)),
                None,
            )

        def get_text_embeddings(self):
            return lambda ids: torch.ones((*ids.shape, 4), device=ids.device)

        def text_projection(self, embeds):
            return embeds

    qwen3_request_builders.clear_qwen3_tts_preprocessing_context()
    prepared = qwen3_request_builders.prepare_qwen3_tts_request(
        make_payload(
            inputs="target",
            params=params,
            tts_params={
                "ref_audio": "voice.wav",
                "ref_text": "a much longer reference",
            },
        ),
        model=FakeModel(),
        wrapper=FakeWrapper(),
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )

    assert prepared.gen_kwargs["max_new_tokens"] == max_new_tokens


@pytest.mark.parametrize(
    ("model_type", "tts_params"),
    [
        ("custom_voice", {"task_type": "CustomVoice", "voice": "Ryan"}),
        (
            "voice_design",
            {"task_type": "VoiceDesign", "instructions": "A slow, calm voice."},
        ),
    ],
)
def test_qwen3_tts_custom_voice_and_voice_design_take_the_checkpoint_limit(
    model_type: str, tts_params: dict[str, object]
) -> None:
    class FakeWrapper:
        def _build_assistant_text(self, text):
            return text

        def _build_instruct_text(self, text):
            return text

        def _tokenize_texts(self, texts):
            return [torch.arange(8, dtype=torch.long).unsqueeze(0) for _ in texts]

        def _merge_generate_kwargs(self, **kwargs):
            return {"max_new_tokens": 8192, **kwargs}

    class FakeModel:
        tts_model_type = model_type
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(4, 4))

        def build_custom_voice_inputs(self, **kwargs):
            return (
                torch.ones(1, 3, 4),
                torch.ones(1, 3, dtype=torch.long),
                torch.ones(1, 1, 4),
                None,
            )

        def build_voice_design_inputs(self, **kwargs):
            return self.build_custom_voice_inputs(**kwargs)

    prepared = qwen3_request_builders.prepare_qwen3_tts_request(
        make_payload(inputs="target", tts_params=tts_params),
        model=FakeModel(),
        wrapper=FakeWrapper(),
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )

    assert prepared.gen_kwargs["max_new_tokens"] == 8192


@pytest.mark.parametrize(
    ("text_tokens", "frames"),
    [(1, 45), (3, 64), (30, 328), (200, 1985), (300, 2048)],
)
def test_the_text_length_budget_is_twice_the_slowest_natural_stop(
    text_tokens: int, frames: int
) -> None:
    assert qwen3_request_builders.text_length_budget(text_tokens) == frames


class EmbeddingPromptWrapper:
    def _normalize_audio_inputs(  # noqa: leading-underscore  # production name
        self, ref_audio
    ):
        raise AssertionError("reference audio must not load for an embedding")

    def _tokenize_texts(self, texts):  # noqa: leading-underscore  # production name
        return [torch.arange(len(texts[0]), dtype=torch.long).unsqueeze(0)]

    def _build_assistant_text(  # noqa: leading-underscore  # production name
        self, text
    ):
        return text

    def _build_ref_text(self, text):  # noqa: leading-underscore  # production name
        return text

    def _merge_generate_kwargs(  # noqa: leading-underscore  # production name
        self, **kwargs
    ):
        return kwargs


class EmbeddingPromptModel:
    device = torch.device("cpu")
    dtype = torch.bfloat16
    tts_model_type = "base"
    root_config = SimpleNamespace(tts_pad_token_id=0)
    model = SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4))
    speaker_encoder_sample_rate = 24000

    def __init__(self) -> None:
        self.speech_tokenizer = fake_speech_tokenizer()
        self.voice_clone_prompts = []

    def extract_speaker_embedding(self, *, audio, sr):
        raise AssertionError("speaker encoder must not run for a provided embedding")

    def build_voice_clone_inputs(self, **kwargs):
        self.voice_clone_prompts.append(kwargs["voice_clone_prompt"])
        return (
            torch.ones((1, 2, 4)),
            torch.ones((1, 2), dtype=torch.long),
            torch.ones((1, 1, 4)),
            None,
        )

    def get_text_embeddings(self):
        return lambda ids: torch.ones((*ids.shape, 4), device=ids.device)

    def text_projection(self, embeds):
        return embeds


def test_qwen3_tts_preprocessing_provided_speaker_embedding() -> None:
    model = EmbeddingPromptModel()
    prepared = qwen3_request_builders.prepare_qwen3_tts_request(
        make_payload(
            inputs={
                "text": "target",
                "references": [{**EMBEDDING_REFERENCE, "text": "unused"}],
            }
        ),
        model=model,
        wrapper=EmbeddingPromptWrapper(),
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )

    (prompt,) = model.voice_clone_prompts
    assert prompt["ref_spk_embedding"][0].tolist() == [0.5, -0.25]
    assert prompt["ref_code"] == [None]
    assert prompt["icl_mode"] == [False]
    assert prepared.state.ref_audio is None
    assert prepared.state.speaker_embedding == [0.5, -0.25]


def test_qwen3_tts_refuses_an_embedding_infinite_in_the_talker_dtype() -> None:
    """A value finite in float32 but past the talker's dtype passed the speech route and
    produced babble to the length cap with a success status."""
    with pytest.raises(ValueError, match="not finite in the talker's torch.bfloat16"):
        qwen3_request_builders.prepare_qwen3_tts_request(
            make_payload(
                inputs={
                    "text": "target",
                    "references": [{"speaker_embedding": [3.4e38, 0.5]}],
                }
            ),
            model=EmbeddingPromptModel(),
            wrapper=EmbeddingPromptWrapper(),
            prompt_constants=placeholder_prompt_constants(),
            prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
        )


def test_qwen3_tts_uploaded_voice_clone_prompt_uses_shared_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = get_speaker_artifact_cache()
    cache.clear()
    qwen3_request_builders.clear_qwen3_tts_preprocessing_context()
    calls = 0

    def encode(values):
        nonlocal calls
        calls += 1
        return torch.ones((1, 2, values.shape[-1] // 8), dtype=torch.long)

    class FakeWrapper:
        def _normalize_audio_inputs(self, ref_audio):
            assert ref_audio == ["voice.wav"]
            return [(np.zeros(32, dtype=np.float32), 24000)]

        def _tokenize_texts(self, texts):
            return [torch.arange(len(texts[0]), dtype=torch.long).unsqueeze(0)]

        def _build_assistant_text(self, text):
            return text

        def _build_ref_text(self, text):
            return text

        def _merge_generate_kwargs(self, **kwargs):
            return kwargs

    class FakeModel:
        device = torch.device("cpu")
        tts_model_type = "base"
        root_config = SimpleNamespace(tts_pad_token_id=0)
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4))
        speech_tokenizer = fake_speech_tokenizer(encode)
        speaker_encoder_sample_rate = 24000

        def extract_speaker_embedding(self, *, audio, sr):
            assert audio.shape == (32,)
            assert sr == 24000
            return torch.ones(4)

        def build_voice_clone_inputs(self, **kwargs):
            assert kwargs["voice_clone_prompt"]["icl_mode"] == [True]
            return (
                torch.ones((1, 2, 4)),
                torch.ones((1, 2), dtype=torch.long),
                torch.ones((1, 1, 4)),
                None,
            )

        def get_text_embeddings(self):
            return lambda ids: torch.ones((*ids.shape, 4), device=ids.device)

        def text_projection(self, embeds):
            return embeds

    model = FakeModel()
    wrapper = FakeWrapper()

    def make_uploaded_payload(created_at: int) -> StagePayload:
        return make_payload(
            inputs="target",
            tts_params={
                "ref_audio": "voice.wav",
                "ref_text": "reference",
                "uploaded_voice_name": "guide",
                "uploaded_voice_created_at": created_at,
            },
        )

    first_prepared = qwen3_request_builders.prepare_qwen3_tts_request(
        make_uploaded_payload(7),
        model=model,
        wrapper=wrapper,
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )
    cached = cache.get(
        SpeakerCacheKey("qwen3_tts_icl", "guide", 7, "voice_clone_prompt")
    )
    assert isinstance(cached, dict)
    assert cached["artifact_type"] == "qwen3_tts_voice_clone_prompt"
    assert cached["ref_text"] == "reference"
    assert cached["ref_spk_embedding"][0].device.type == "cpu"
    assert cached["ref_code"][0].device.type == "cpu"
    assert cached["ref_code"][0].shape == (4, 2)

    cached_prepared = qwen3_request_builders.prepare_qwen3_tts_request(
        make_uploaded_payload(7),
        model=model,
        wrapper=wrapper,
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )
    assert first_prepared.state.speech_input_tokens == 7
    assert cached_prepared.state.speech_input_tokens == 7
    qwen3_request_builders.prepare_qwen3_tts_request(
        make_uploaded_payload(8),
        model=model,
        wrapper=wrapper,
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )
    cache.clear_voice("guide")
    qwen3_request_builders.prepare_qwen3_tts_request(
        make_uploaded_payload(8),
        model=model,
        wrapper=wrapper,
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )

    assert calls == 3
    qwen3_request_builders.clear_qwen3_tts_preprocessing_context()


def test_qwen3_tts_adhoc_voice_clone_prompt_uses_reference_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = get_speaker_artifact_cache()
    cache.clear()
    qwen3_request_builders.clear_qwen3_tts_preprocessing_context()
    calls = 0
    data_uri = "data:audio/wav;base64,AAAA"

    def encode(values):
        nonlocal calls
        calls += 1
        return torch.ones((1, 2, values.shape[-1] // 8), dtype=torch.long)

    class FakeWrapper:
        def _normalize_audio_inputs(self, ref_audio):
            assert ref_audio == [data_uri]
            return [(np.zeros(32, dtype=np.float32), 24000)]

        def _tokenize_texts(self, texts):
            return [torch.arange(len(texts[0]), dtype=torch.long).unsqueeze(0)]

        def _build_assistant_text(self, text):
            return text

        def _build_ref_text(self, text):
            return text

        def _merge_generate_kwargs(self, **kwargs):
            return kwargs

    class FakeModel:
        device = torch.device("cpu")
        tts_model_type = "base"
        root_config = SimpleNamespace(tts_pad_token_id=0)
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4))
        speech_tokenizer = fake_speech_tokenizer(encode)
        speaker_encoder_sample_rate = 24000

        def extract_speaker_embedding(self, *, audio, sr):
            assert audio.shape == (32,)
            assert sr == 24000
            return torch.ones(4)

        def build_voice_clone_inputs(self, **kwargs):
            assert kwargs["voice_clone_prompt"]["icl_mode"] in ([True], [False])
            return (
                torch.ones((1, 2, 4)),
                torch.ones((1, 2), dtype=torch.long),
                torch.ones((1, 1, 4)),
                None,
            )

        def get_text_embeddings(self):
            return lambda ids: torch.ones((*ids.shape, 4), device=ids.device)

        def text_projection(self, embeds):
            return embeds

    model = FakeModel()
    wrapper = FakeWrapper()

    def make_adhoc_payload(**tts_params) -> StagePayload:
        params = {
            "ref_audio": data_uri,
            "ref_text": "reference",
        }
        params.update(tts_params)
        return make_payload(inputs="target", tts_params=params)

    first_prepared = qwen3_request_builders.prepare_qwen3_tts_request(
        make_adhoc_payload(),
        model=model,
        wrapper=wrapper,
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )
    cached_prepared = qwen3_request_builders.prepare_qwen3_tts_request(
        make_adhoc_payload(),
        model=model,
        wrapper=wrapper,
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )
    assert calls == 1
    assert cache.stats()["entries"] == 0
    assert first_prepared.state.speech_input_tokens == 7
    assert cached_prepared.state.speech_input_tokens == 7

    qwen3_request_builders.prepare_qwen3_tts_request(
        make_adhoc_payload(ref_text="different"),
        model=model,
        wrapper=wrapper,
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )
    assert calls == 2
    x_vector_prepared = qwen3_request_builders.prepare_qwen3_tts_request(
        make_adhoc_payload(x_vector_only_mode=True),
        model=model,
        wrapper=wrapper,
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )
    assert calls == 2
    assert x_vector_prepared.state.speech_input_tokens == 6
    qwen3_request_builders.clear_qwen3_tts_preprocessing_context()


def test_qwen3_tts_reference_codes_batch_across_requests() -> None:
    batch_sizes: list[int] = []
    encodes = 0

    def encode(values):
        nonlocal encodes
        assert torch.is_inference_mode_enabled()
        encodes += 1
        return torch.full((1, 2, values.shape[-1] // 8), encodes - 1, dtype=torch.long)

    class DrainRecordingBatcher(qwen3_request_builders.Qwen3TTSRefCodeBatcher):
        def drain(self):
            batch, shutdown = super().drain()
            if batch:
                batch_sizes.append(len(batch))
            return batch, shutdown

    batcher = DrainRecordingBatcher(
        fake_speech_tokenizer(encode),
        max_batch_size=2,
        max_batch_wait_ms=50.0,
    )
    barrier = threading.Barrier(3)
    results: list[torch.Tensor | None] = [None, None]

    def encode(index: int) -> None:
        barrier.wait()
        results[index] = batcher.encode(np.zeros(16, dtype=np.float32), 24000)

    threads = [threading.Thread(target=encode, args=(index,)) for index in range(2)]
    try:
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join(timeout=2.0)
    finally:
        batcher.close()

    assert all(not thread.is_alive() for thread in threads)
    assert batch_sizes == [2]
    assert all(result is not None and result.shape == (2, 2) for result in results)
    assert sorted(int(result[0, 0]) for result in results) == [0, 1]


def test_qwen3_tts_preprocessing_executor_admits_concurrent_requests() -> None:
    executor = qwen3_stages.create_preprocessing_executor("unused-model-path")
    assert executor.max_concurrency > 1


def test_qwen3_tts_preprocess_payload_batches_reference_codes_across_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = get_speaker_artifact_cache()
    cache.clear()
    qwen3_request_builders.clear_qwen3_tts_preprocessing_context()
    batch_sizes: list[int] = []
    both_normalizing = threading.Barrier(2)

    class PatientRefCodeBatcher(qwen3_request_builders.Qwen3TTSRefCodeBatcher):
        def __init__(self, speech_tokenizer, **kwargs):
            kwargs["max_batch_wait_ms"] = 500.0
            super().__init__(speech_tokenizer, **kwargs)

        def drain(self):
            batch, shutdown = super().drain()
            if batch:
                batch_sizes.append(len(batch))
            return batch, shutdown

    monkeypatch.setattr(
        qwen3_request_builders,
        "Qwen3TTSRefCodeBatcher",
        PatientRefCodeBatcher,
    )

    class FakeWrapper:
        def _normalize_audio_inputs(self, ref_audio):
            both_normalizing.wait(timeout=5.0)
            return [(np.zeros(32, dtype=np.float32), 24000)]

        def _tokenize_texts(self, texts):
            return [torch.arange(len(texts[0]), dtype=torch.long).unsqueeze(0)]

        def _build_assistant_text(self, text):
            return text

        def _build_ref_text(self, text):
            return text

        def _merge_generate_kwargs(self, **kwargs):
            return kwargs

    class FakeModel:
        device = torch.device("cpu")
        tts_model_type = "base"
        root_config = SimpleNamespace(tts_pad_token_id=0)
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4))
        speech_tokenizer = fake_speech_tokenizer()
        speaker_encoder_sample_rate = 24000

        def extract_speaker_embedding(self, *, audio, sr):
            return torch.ones(4)

        def build_prompt_constants(self):
            return placeholder_prompt_constants()

        def build_voice_clone_inputs(self, **kwargs):
            del kwargs
            return (
                torch.ones((1, 2, 4)),
                torch.ones((1, 2), dtype=torch.long),
                torch.ones((1, 1, 4)),
                None,
            )

        def get_text_embeddings(self):
            return lambda ids: torch.ones((*ids.shape, 4), device=ids.device)

        def text_projection(self, embeds):
            return embeds

    qwen3_request_builders.set_qwen3_tts_preprocessing_context(
        model=FakeModel(),
        wrapper=FakeWrapper(),
    )

    def make_distinct_payload(index: int) -> StagePayload:
        return StagePayload(
            request_id=f"req-qwen3-tts-batch-{index}",
            request=OmniRequest(
                inputs=f"target-{index}",
                params={},
                metadata={
                    "tts_params": {
                        "ref_audio": f"data:audio/wav;base64,AAA{index}",
                        "ref_text": f"reference-{index}",
                    }
                },
            ),
            data={},
        )

    errors: list[Exception] = []

    def preprocess(index: int) -> None:
        try:
            qwen3_request_builders.preprocess_qwen3_tts_payload(
                make_distinct_payload(index)
            )
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=preprocess, args=(index,)) for index in range(2)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10.0)
        assert not errors
        assert all(not thread.is_alive() for thread in threads)
        with (
            qwen3_request_builders._PREPARED_REQUESTS_LOCK
        ):  # noqa: leading-underscore  # production name
            prepared_count = len(
                qwen3_request_builders._PREPARED_REQUESTS
            )  # noqa: leading-underscore  # production name
    finally:
        qwen3_request_builders.clear_qwen3_tts_preprocessing_context()

    assert prepared_count == 2
    assert batch_sizes == [2]


def test_qwen3_tts_reference_code_overlaps_speaker_embedding() -> None:
    tokenizer_started = threading.Event()
    speaker_started = threading.Event()

    def encode(values):
        tokenizer_started.set()
        assert speaker_started.wait(timeout=1.0)
        return torch.ones((1, 2, values.shape[-1] // 8), dtype=torch.long)

    class FakeWrapper:
        def _normalize_audio_inputs(self, ref_audio):
            return [(np.zeros(32, dtype=np.float32), 24000)]

    class FakeModel:
        device = torch.device("cpu")
        speech_tokenizer = fake_speech_tokenizer(encode)
        speaker_encoder_sample_rate = 24000

        def extract_speaker_embedding(self, *, audio, sr):
            assert tokenizer_started.wait(timeout=1.0)
            speaker_started.set()
            return torch.ones(4)

    hook = qwen3_request_builders.Qwen3TTSAdhocReferenceHook(
        model=FakeModel(),
        wrapper=FakeWrapper(),
    )
    item = qwen3_request_builders.Qwen3TTSAdhocReferenceInput(
        ref_audio="data:audio/wav;base64,AAAA",
        ref_text="reference",
        x_vector_only_mode=False,
    )
    try:
        prompt, ref_text = hook.encode_one(item)
    finally:
        hook.close()

    assert ref_text == "reference"
    assert prompt["icl_mode"] == [True]


def test_qwen3_tts_x_vector_reference_runs_only_the_speaker_encoder() -> None:
    speaker_inputs: list[tuple[int, int]] = []

    def encode(values):
        raise AssertionError("x vector only mode must not encode the clip")

    class FakeWrapper:
        def _normalize_audio_inputs(self, ref_audio):
            return [(np.zeros(1_000_000, dtype=np.float32), 24000)]

    class FakeModel:
        device = torch.device("cpu")
        speech_tokenizer = fake_speech_tokenizer(encode)
        speaker_encoder_sample_rate = 24000

        def extract_speaker_embedding(self, *, audio, sr):
            speaker_inputs.append((len(audio), sr))
            return torch.ones(4)

    hook = qwen3_request_builders.Qwen3TTSAdhocReferenceHook(
        model=FakeModel(),
        wrapper=FakeWrapper(),
    )
    item = qwen3_request_builders.Qwen3TTSAdhocReferenceInput(
        ref_audio="voice.wav",
        ref_text=None,
        x_vector_only_mode=True,
    )
    try:
        prompt, ref_text = hook.encode_one(item)
    finally:
        hook.close()

    assert speaker_inputs == [(1_000_000, 24000)]
    assert prompt["ref_code"] == [None]
    assert prompt["icl_mode"] == [False]
    assert prompt["x_vector_only_mode"] == [True]
    assert ref_text is None


def test_qwen3_tts_reference_code_batcher_synchronizes_cuda_fallback_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[object] = []
    code = SimpleNamespace(is_cuda=True, device=torch.device("cuda"))

    class FakeCurrentStream:
        def synchronize(self):
            events.append("synchronize")

    monkeypatch.setattr(
        qwen3_request_builders.torch,
        "get_device_module",
        lambda device: SimpleNamespace(
            current_stream=lambda current: FakeCurrentStream()
        ),
    )
    owner = SimpleNamespace(encode_stream=None)
    qwen3_request_builders.Qwen3TTSRefCodeBatcher.synchronize_outcomes(owner, {0: code})

    assert events == ["synchronize"]


def test_qwen3_tts_reference_code_batcher_synchronizes_npu_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeNpuDevice:
        type = "npu"

    device = FakeNpuDevice()
    code = SimpleNamespace(is_cuda=False, device=device)
    synchronized: list[object] = []
    stream = SimpleNamespace(synchronize=lambda: synchronized.append(device))
    monkeypatch.setattr(
        qwen3_request_builders.torch,
        "get_device_module",
        lambda selected: SimpleNamespace(current_stream=lambda current: stream),
    )
    owner = SimpleNamespace(encode_stream=None)

    qwen3_request_builders.Qwen3TTSRefCodeBatcher.synchronize_outcomes(owner, {0: code})

    assert synchronized == [device]


def test_qwen3_tts_reference_code_batcher_has_no_stream_for_cpu_device(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger=qwen3_request_builders.__name__):
        batcher = qwen3_request_builders.Qwen3TTSRefCodeBatcher(
            fake_speech_tokenizer(),
            graph_bucket_frames=(4, 8),
        )
    try:
        assert batcher.encode_stream is None
        assert batcher.graph_runner is None
    finally:
        batcher.close()

    # A device with no stream of its own never reaches the capture, so it has no
    # resolution to report.
    assert "qwen3_tts_reference_encoder_graph" not in caplog.text


def test_qwen3_tts_reference_code_batcher_allocates_a_musa_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[object] = []
    expected = object()
    monkeypatch.setattr(
        qwen3_request_builders.torch,
        "get_device_module",
        lambda selected: SimpleNamespace(
            Stream=lambda *, device: created.append(device) or expected
        ),
    )

    device = SimpleNamespace(type="musa")
    assert qwen3_request_builders.new_encode_stream(device) is expected
    assert created == [device]


def test_qwen3_tts_reference_code_batcher_declines_a_graph_without_host_reads(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The Mimi encoder reads a padding tensor on the host mid-forward, so a platform
    that cannot capture that runs eager however many buckets it was handed."""
    monkeypatch.setattr(
        qwen3_request_builders.current_platform,
        "supports_graph_captured_host_read",
        lambda: False,
        raising=False,
    )
    monkeypatch.setattr(
        qwen3_request_builders,
        "new_encode_stream",
        lambda device: SimpleNamespace(),
    )

    with caplog.at_level(logging.INFO, logger=qwen3_request_builders.__name__):
        batcher = qwen3_request_builders.Qwen3TTSRefCodeBatcher(
            fake_speech_tokenizer(),
            graph_bucket_frames=(4, 8),
        )
    try:
        assert batcher.graph_runner is None
    finally:
        batcher.close()

    assert "qwen3_tts_reference_encoder_graph resolved=eager" in caplog.text


def test_qwen3_tts_reference_code_batcher_pads_to_whole_frames() -> None:
    shapes: list[tuple[int, ...]] = []

    def encode(values):
        shapes.append(tuple(values.shape))
        return torch.arange(values.shape[-1] // 8).view(1, 1, -1).expand(1, 2, -1)

    batcher = qwen3_request_builders.Qwen3TTSRefCodeBatcher(
        fake_speech_tokenizer(encode), max_batch_wait_ms=0
    )
    try:
        codes = batcher.encode(np.zeros(21, dtype=np.float32), 24000)
    finally:
        batcher.close()

    assert shapes == [(1, 1, 24)]
    assert codes.shape == (3, 2)
    assert torch.equal(codes[:, 0], torch.tensor([0, 1, 2]))


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_reference_code_batcher_encodes_on_dedicated_cuda_stream() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    encode_streams: list[object] = []

    def encode(values):
        encode_streams.append(torch.cuda.current_stream(device))
        return torch.zeros(
            (1, 2, values.shape[-1] // 8), dtype=torch.long, device=device
        )

    batcher = qwen3_request_builders.Qwen3TTSRefCodeBatcher(
        fake_speech_tokenizer(encode, device=device),
    )
    try:
        assert batcher.encode_stream is not None
        assert batcher.encode_stream != torch.cuda.default_stream(device)
        result = batcher.encode(np.zeros(16, dtype=np.float32), 24000)
    finally:
        batcher.close()

    assert encode_streams == [batcher.encode_stream]
    assert result.is_cuda
    assert torch.equal(result.cpu(), torch.zeros((2, 2), dtype=torch.long))


@pytest.mark.accelerator
@pytest.mark.multi_gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires two visible CUDA devices",
)
def test_qwen3_tts_preprocessing_pool_thread_stays_on_the_stream_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A preprocessing pool thread stays on its stream's card after leaving the stream, so a stage on a second card opens no context on card 0."""

    class FakeModel:
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4))
        tts_model_type = "base"
        speech_tokenizer = fake_speech_tokenizer()

        def build_prompt_constants(self) -> Qwen3TTSPromptConstants:
            return placeholder_prompt_constants()

    monkeypatch.setattr(
        qwen3_request_builders,
        "get_qwen3_tts_adhoc_reference_service_locked",
        lambda model, wrapper, *, graph_bucket_frames: None,
    )
    device = torch.device("cuda", 1)
    stream = torch.cuda.Stream(device=device)

    def leave_stream() -> int:
        with torch.cuda.stream(stream):
            pass
        return torch.cuda.current_device()

    qwen3_request_builders.set_qwen3_tts_preprocessing_context(
        model=FakeModel(), wrapper=SimpleNamespace(), device=device
    )
    scheduler = qwen3_stages.create_preprocessing_executor("unused", max_concurrency=1)
    try:
        thread_device_index = scheduler.executor.submit(leave_stream).result(timeout=10)
    finally:
        scheduler.executor.shutdown(wait=True)
        qwen3_request_builders.clear_qwen3_tts_preprocessing_context()

    assert thread_device_index == 1


@pytest.mark.accelerator
@pytest.mark.multi_gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires two visible CUDA devices",
)
def test_qwen3_tts_reference_code_batcher_thread_stays_on_the_encoder_card() -> None:
    """The reference-code batcher thread stays on its encoder's card after leaving the encode stream, so a stage on a second card opens no context on card 0."""
    device = torch.device("cuda", 1)
    callback_added = threading.Event()

    def encode(values: torch.Tensor) -> torch.Tensor:
        callback_added.wait()
        return torch.zeros(
            (1, 2, values.shape[-1] // 8), dtype=torch.long, device=device
        )

    completing_thread_device_indices: list[int] = []

    def record_completing_thread_device(completed_future: Future[torch.Tensor]) -> None:
        completing_thread_device_indices.append(torch.cuda.current_device())

    batcher = qwen3_request_builders.Qwen3TTSRefCodeBatcher(
        fake_speech_tokenizer(encode, device=device),
    )
    try:
        future = batcher.submit(np.zeros(16, dtype=np.float32), 24000)
        future.add_done_callback(record_completing_thread_device)
        callback_added.set()
        future.result(timeout=10)
    finally:
        callback_added.set()
        batcher.close()

    assert completing_thread_device_indices == [1]


def test_qwen3_tts_uploaded_voice_x_vector_cache_omits_ref_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = get_speaker_artifact_cache()
    cache.clear()
    qwen3_request_builders.clear_qwen3_tts_preprocessing_context()
    calls = 0

    def encode(values):
        raise AssertionError("x vector only mode must not encode the clip")

    class FakeWrapper:
        def _normalize_audio_inputs(self, ref_audio):
            assert ref_audio == ["voice.wav"]
            return [(np.zeros(32, dtype=np.float32), 24000)]

        def _tokenize_texts(self, texts):
            return [torch.arange(len(texts[0]), dtype=torch.long).unsqueeze(0)]

        def _build_assistant_text(self, text):
            return text

        def _merge_generate_kwargs(self, **kwargs):
            return kwargs

    class FakeModel:
        device = torch.device("cpu")
        tts_model_type = "base"
        root_config = SimpleNamespace(tts_pad_token_id=0)
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4))
        speech_tokenizer = fake_speech_tokenizer(encode)
        speaker_encoder_sample_rate = 24000

        def extract_speaker_embedding(self, *, audio, sr):
            nonlocal calls
            calls += 1
            return torch.ones(4)

        def build_voice_clone_inputs(self, **kwargs):
            assert kwargs["voice_clone_prompt"]["icl_mode"] == [False]
            assert kwargs["voice_clone_prompt"].get("ref_code") in (None, [None])
            return (
                torch.ones((1, 2, 4)),
                torch.ones((1, 2), dtype=torch.long),
                torch.ones((1, 1, 4)),
                None,
            )

        def get_text_embeddings(self):
            return lambda ids: torch.ones((*ids.shape, 4), device=ids.device)

        def text_projection(self, embeds):
            return embeds

    payload = make_payload(
        inputs="target",
        tts_params={
            "ref_audio": "voice.wav",
            "uploaded_voice_name": "guide",
            "uploaded_voice_created_at": 9,
            "x_vector_only_mode": True,
        },
    )

    model = FakeModel()
    wrapper = FakeWrapper()
    qwen3_request_builders.prepare_qwen3_tts_request(
        payload,
        model=model,
        wrapper=wrapper,
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )
    cached = cache.get(
        SpeakerCacheKey("qwen3_tts_xvec", "guide", 9, "voice_clone_prompt")
    )
    assert isinstance(cached, dict)
    assert "ref_code" not in cached
    assert cached["icl_mode"] == (False,)

    qwen3_request_builders.prepare_qwen3_tts_request(
        payload,
        model=model,
        wrapper=wrapper,
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )

    assert calls == 1
    qwen3_request_builders.clear_qwen3_tts_preprocessing_context()


def test_qwen3_tts_public_seed_derivation_is_stable() -> None:
    first = derive_qwen3_tts_sampling_seeds(123)
    second = derive_qwen3_tts_sampling_seeds(123)
    different = derive_qwen3_tts_sampling_seeds(124)

    assert first == second
    assert first != different
    assert first[0] != first[1]
    assert all(0 <= seed <= 0x7FFFFFFF for seed in first)
    assert derive_qwen3_tts_sampling_seeds(123456) == (709979716, 2088621061)


def test_qwen3_tts_text_only_defaults_to_custom_voice() -> None:
    payload = make_payload(inputs="target", tts_params={"voice": "default"})

    state = build_qwen3_tts_state(payload)

    assert state.task_type == "CustomVoice"
    assert state.task_type_explicit is False
    assert state.voice == "Vivian"
    assert state.ref_audio is None
    assert state.ref_text is None
    assert state.non_streaming_mode is True
    assert state.stream_codec_output is True


@pytest.mark.parametrize("source", ["params", "tts_params"])
def test_qwen3_tts_stream_codec_output_request_override_disables_streaming(
    source: str,
) -> None:
    overrides = {"stream_codec_output": False}
    payload = make_payload(
        inputs="target",
        params=overrides if source == "params" else None,
        tts_params={
            "task_type": "CustomVoice",
            **(overrides if source == "tts_params" else {}),
        },
    )

    state = build_qwen3_tts_state(payload)

    assert state.task_type == "CustomVoice"
    assert state.non_streaming_mode is True
    assert state.stream_codec_output is False


def test_qwen3_tts_stream_codec_output_honors_explicit_non_streaming_mode() -> None:
    payload = make_payload(
        inputs={"text": "target", "references": [{"audio_path": "v.wav", "text": "r"}]},
        params={"non_streaming_mode": True},
    )

    state = build_qwen3_tts_state(payload)

    assert state.task_type == "Base"
    assert state.non_streaming_mode is True
    assert state.stream_codec_output is False


def test_qwen3_tts_stream_codec_output_factory_default_disables_streaming() -> None:
    payload = make_payload(inputs="target", tts_params={"task_type": "CustomVoice"})

    state = build_qwen3_tts_state(payload, default_stream_codec_output=False)

    assert state.stream_codec_output is False

    explicit = make_payload(
        inputs="target",
        tts_params={"task_type": "CustomVoice", "stream_codec_output": True},
    )

    assert (
        build_qwen3_tts_state(
            explicit, default_stream_codec_output=False
        ).stream_codec_output
        is True
    )


def bootstrap_eligible_payload(**overrides: dict[str, object]):
    tts_params = {
        "task_type": "CustomVoice",
        "voice": "Ryan",
        "language": "English",
    }
    tts_params.update(overrides.pop("tts_params", {}))
    return make_payload(
        inputs="target",
        params=overrides.pop("params", None),
        tts_params=tts_params,
    )


def test_qwen3_tts_bootstrap_silence_eligible_on_allowlisted_custom_voice() -> None:
    state = build_qwen3_tts_state(bootstrap_eligible_payload())

    assert state.task_type == "CustomVoice"
    assert state.stream_codec_output is True
    assert state.suppress_bootstrap_silence is True


@pytest.mark.parametrize(
    "tts_params",
    [
        {"voice": "Vivian"},
        {"language": "Chinese"},
        {"instructions": "Whisper softly."},
        {"stream_codec_output": False},
        {"suppress_bootstrap_silence": False},
    ],
)
def test_qwen3_tts_bootstrap_silence_ineligible_variants(
    tts_params: dict[str, object],
) -> None:
    state = build_qwen3_tts_state(bootstrap_eligible_payload(tts_params=tts_params))

    assert state.suppress_bootstrap_silence is False


@pytest.mark.parametrize(
    "params",
    [
        {"temperature": 0.8},
        {"stage_params": {"tts_engine": {"temperature": 0.8}}},
    ],
)
def test_qwen3_tts_bootstrap_silence_ineligible_when_sampling_is_set(
    params: dict[str, object],
) -> None:
    """A sampling field set at the top level or under tts_engine, even at a former placeholder value, disables bootstrap silence."""
    state = build_qwen3_tts_state(bootstrap_eligible_payload(params=params))

    assert state.suppress_bootstrap_silence is False


@pytest.mark.parametrize(
    "params",
    [
        {"max_new_tokens": 512},
        {"seed": 7},
        {"stage_params": {"tts_engine": {"max_new_tokens": 512}}},
    ],
)
def test_qwen3_tts_bootstrap_silence_ignores_length_and_seed(
    params: dict[str, object],
) -> None:
    state = build_qwen3_tts_state(bootstrap_eligible_payload(params=params))

    assert state.suppress_bootstrap_silence is True


def test_qwen3_tts_bootstrap_silence_not_offered_on_base() -> None:
    payload = make_payload(
        inputs={"text": "target", "references": [{"audio_path": "v.wav", "text": "r"}]},
    )

    state = build_qwen3_tts_state(payload)

    assert state.task_type == "Base"
    assert state.suppress_bootstrap_silence is False


def test_qwen3_tts_custom_voice_rejects_base_only_fields() -> None:
    payload = make_payload(
        inputs="target",
        tts_params={"task_type": "CustomVoice", "ref_text": "reference"},
    )

    with pytest.raises(ValueError, match="CustomVoice does not accept ref_text"):
        build_qwen3_tts_state(payload)


@pytest.mark.parametrize(
    ("task_type", "extra_tts_params", "match"),
    [
        ("CustomVoice", {}, "CustomVoice does not accept ref_audio"),
        (
            "VoiceDesign",
            {"instructions": "A warm adult voice."},
            "VoiceDesign does not accept ref_audio",
        ),
    ],
)
@pytest.mark.parametrize(
    ("inputs", "tts_params"),
    [
        ("target", {"ref_audio": "voice.wav"}),
        ({"text": "target", "references": [{"audio_path": "voice.wav"}]}, {}),
        ({"text": "target", "references": [{"ref_audio": "voice.wav"}]}, {}),
        ({"text": "target", "references": [{"audio": "voice.wav"}]}, {}),
    ],
)
def test_qwen3_tts_non_base_tasks_reject_audio_references(
    task_type: str,
    extra_tts_params: dict[str, str],
    match: str,
    inputs: object,
    tts_params: dict[str, str],
) -> None:
    payload = make_payload(
        inputs=inputs,
        tts_params={
            "task_type": task_type,
            **extra_tts_params,
            **tts_params,
        },
    )

    with pytest.raises(ValueError, match=match):
        build_qwen3_tts_state(payload)


def test_qwen3_tts_voice_design_requires_instructions() -> None:
    payload = make_payload(
        inputs="target",
        tts_params={"task_type": "VoiceDesign"},
    )

    with pytest.raises(ValueError, match="VoiceDesign requires instructions"):
        build_qwen3_tts_state(payload)


def test_qwen3_tts_voice_design_keeps_non_streaming_prompt_and_streams_codec() -> None:
    payload = make_payload(
        inputs="target",
        tts_params={
            "task_type": "VoiceDesign",
            "instructions": "A warm adult voice.",
        },
    )

    state = build_qwen3_tts_state(payload)

    assert state.task_type == "VoiceDesign"
    assert state.instructions == "A warm adult voice."
    assert state.voice is None
    assert state.non_streaming_mode is True
    assert state.stream_codec_output is True


def test_qwen3_tts_uses_x_vector_only_when_ref_text_is_missing() -> None:
    payload = make_payload(
        inputs={"text": "target", "references": [{"audio_path": "voice.wav"}]},
    )

    state = build_qwen3_tts_state(payload)

    assert state.ref_audio == "voice.wav"
    assert state.ref_text is None
    assert state.x_vector_only_mode is True


def test_qwen3_tts_rejects_missing_reference_audio() -> None:
    payload = make_payload(inputs="target", tts_params={"task_type": "Base"})

    with pytest.raises(ValueError, match="requires reference audio"):
        build_qwen3_tts_state(payload)


def test_qwen3_tts_predictor_codec_embeddings_use_talker_hidden_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Protects 1.7B loading where talker and predictor hidden sizes differ."""
    install_fake_sglang(monkeypatch)
    from torch import nn

    from sglang_omni.models.qwen3_tts import sglang_model

    class FakeDecoderLayer(nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()

    class FakeReplicatedLinear(nn.Module):
        def __init__(
            self,
            in_features: int,
            out_features: int,
            *,
            bias: bool = False,
            **kwargs,
        ) -> None:
            super().__init__()
            self.linear = nn.Linear(in_features, out_features, bias=bias)

        def forward(self, x):
            return self.linear(x), None

    monkeypatch.setattr(sglang_model, "Qwen3TTSTalkerDecoderLayer", FakeDecoderLayer)
    monkeypatch.setattr(sglang_model, "ReplicatedLinear", FakeReplicatedLinear)
    monkeypatch.setattr(
        sglang_model,
        "RMSNorm",
        lambda hidden_size, eps=1e-6: nn.LayerNorm(hidden_size, eps=eps),
    )

    predictor_config = SimpleNamespace(
        vocab_size=2048,
        hidden_size=1024,
        num_hidden_layers=1,
        rms_norm_eps=1e-6,
    )
    talker_config = SimpleNamespace(
        hidden_size=2048,
        num_code_groups=16,
        code_predictor_config=predictor_config,
    )

    predictor = sglang_model.Qwen3TTSCodePredictor(talker_config)

    assert predictor.model.codec_embedding.weight.shape == (15, 2048, 2048)
    assert predictor.small_to_mtp_projection.weight.shape == (1024, 2048)


def test_qwen3_tts_codec_tables_embed_each_codebook_from_its_own_table() -> None:
    codec_tables = Qwen3TTSCodecTables(3, 5, 4)
    codes = torch.cat(
        [torch.tensor([[0, 4, 4], [4, 0, 1]]), torch.randint(0, 5, (6, 3))]
    )

    rows = codec_tables(codes)

    assert torch.equal(
        rows,
        torch.stack(
            [
                torch.nn.functional.embedding(codes[:, codebook_index], table)
                for codebook_index, table in enumerate(codec_tables.weight)
            ],
            dim=1,
        ),
    )


def test_qwen3_tts_talker_loads_each_codec_table_into_its_codebook() -> None:
    talker = object.__new__(Qwen3TTSTalker)
    torch.nn.Module.__init__(talker)
    talker.code_predictor = torch.nn.Module()
    talker.code_predictor.model = torch.nn.Module()
    talker.code_predictor.model.codec_embedding = Qwen3TTSCodecTables(3, 5, 4)
    talker.codec_table_params_mapping = Qwen3TTSCodecTables.make_params_mapping(3)
    talker.cached_params_dict = dict(talker.named_parameters())
    talker.predictor_projected_embeddings = None
    tables = [torch.randn(5, 4) for _ in range(3)]

    talker.load_weights(
        (f"talker.code_predictor.model.codec_embedding.{codebook_index}.weight", table)
        for codebook_index, table in reversed(list(enumerate(tables)))
    )

    for codebook_index, table in enumerate(tables):
        assert torch.equal(
            talker.code_predictor.model.codec_embedding.weight[codebook_index], table
        )


def test_qwen3_tts_cpu_seeded_sampling_skips_npu_sampler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts import sglang_model

    monkeypatch.setattr(
        sglang_model,
        "sample_from_logprobs_with_seed_npu",
        lambda *args: (_ for _ in ()).throw(
            AssertionError("non-NPU tensors must not call the NPU sampler")
        ),
    )
    monkeypatch.setattr(
        sglang_model,
        "multinomial_with_seed",
        lambda logprobs, seeds, positions: torch.ones(
            (logprobs.shape[0], 1), dtype=torch.long
        ),
    )

    sampled = sglang_model.sample_seeded_categorical(
        torch.zeros((2, 3)),
        torch.tensor([1, 2]),
        torch.tensor([0, 0]),
    )

    assert sampled.tolist() == [1, 1]


def test_qwen3_tts_predictor_graph_is_cuda_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts import sglang_model

    for bag in ("get_parallel", "get_exec"):
        monkeypatch.setattr(
            sglang_model,
            bag,
            lambda: (_ for _ in ()).throw(AssertionError("must not read config")),
        )
    talker = sglang_model.Qwen3TTSTalker.__new__(sglang_model.Qwen3TTSTalker)
    talker.predictor_device = torch.empty(1).device

    assert sglang_model.Qwen3TTSTalker.resolve_predictor_graph_enabled(talker) is False


def test_qwen3_tts_custom_voice_requires_speaker_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = Qwen3TTSTalker.__new__(Qwen3TTSTalker)
    talker.config = SimpleNamespace(spk_id={})

    with pytest.raises(ValueError, match="configured spk_id"):
        Qwen3TTSTalker.build_custom_voice_inputs(
            talker,
            input_id=torch.arange(8, dtype=torch.long).unsqueeze(0),
            voice="Vivian",
            language="auto",
            non_streaming_mode=True,
            prompt_constants=placeholder_prompt_constants(),
        )


def test_qwen3_tts_custom_voice_rejects_invalid_speaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = Qwen3TTSTalker.__new__(Qwen3TTSTalker)
    talker.config = SimpleNamespace(spk_id={"Vivian": 3065})

    with pytest.raises(
        ValueError, match="Unsupported Qwen3-TTS CustomVoice speaker"
    ) as raised:
        Qwen3TTSTalker.build_custom_voice_inputs(
            talker,
            input_id=torch.arange(8, dtype=torch.long).unsqueeze(0),
            voice="Missing",
            language="auto",
            non_streaming_mode=True,
            prompt_constants=placeholder_prompt_constants(
                {"vivian": torch.zeros(1, 1, 4)}
            ),
        )

    assert is_bad_request_error(raised.value)


def test_qwen3_tts_vocoder_batches_decode_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Protects Qwen3-TTS vocoder throughput from regressing to serial decode."""
    from sglang_omni.models.qwen3_tts import stages

    decode_batch_sizes: list[int] = []

    class FakeTokenizer:
        model = SimpleNamespace(decoder=FakeQwen3TTSDecoder())

        def get_output_sample_rate(self):
            return 24000

        def decode(self, encoded):
            decode_batch_sizes.append(len(encoded))
            return [
                torch.arange(6, dtype=torch.float32),
                torch.arange(8, dtype=torch.float32),
            ], 24000

    monkeypatch.setattr(
        stages,
        "load_qwen3_tts_tokenizer",
        lambda *args, **kwargs: FakeTokenizer(),
    )
    monkeypatch.setattr(
        stages,
        "load_qwen3_tts_checkpoint_config",
        lambda model_path: {"tts_model_type": "base"},
    )
    warmed_schedulers: list[Qwen3TTSStreamingVocoderScheduler] = []
    monkeypatch.setattr(
        Qwen3TTSStreamingVocoderScheduler,
        "warmup_now",
        lambda scheduler: warmed_schedulers.append(scheduler),
    )

    scheduler = stages.create_vocoder_executor(
        "model",
        device="cpu",
        max_batch_size=2,
        max_batch_wait_ms=3,
        enable_stateful_codec_decoder=False,
        codec_state_slots=128,
        max_in_flight=128,
        shares_engine_speech_tokenizer=False,
    )
    assert warmed_schedulers == [scheduler]
    assert scheduler.create_stream_state("request").initial_chunk_frames == 1
    assert scheduler.stream_left_context_frames == 16
    assert scheduler.stream_followup_stride == 8
    assert scheduler.followup_stride_ramp == (2, 4)
    assert scheduler.initial_max_batch_size == 32
    assert scheduler.initial_batch_wait_s == pytest.approx(0.002)
    assert scheduler.followup_max_batch_size == 8
    assert scheduler.followup_batch_wait_s == pytest.approx(0.004)
    first = make_payload(inputs="first")
    first.data = Qwen3TTSState(
        audio_codes=torch.tensor([[1, 2], [3, 4]]),
        ref_code_len=1,
    ).to_dict()
    second = make_payload(inputs="second")
    second.data = Qwen3TTSState(
        audio_codes=torch.tensor([[5, 6], [7, 8]]),
    ).to_dict()

    results = asyncio.run(scheduler.batch_fn([first, second]))

    assert scheduler.max_batch_size == 2
    assert scheduler.max_batch_wait_s == pytest.approx(0.003)
    assert decode_batch_sizes == [2]
    assert results[0].data["sample_rate"] == 24000
    first_audio = np.frombuffer(results[0].data["audio_waveform"], dtype=np.float32)
    assert first_audio.tolist() == [3.0, 4.0, 5.0]
    assert results[0].data["audio_waveform_shape"] == [3]
    assert results[0].data["audio_waveform_dtype"] == "float32"
    assert "audio_codes" not in results[0].data
    second_audio = np.frombuffer(results[1].data["audio_waveform"], dtype=np.float32)
    assert second_audio.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]


def test_qwen3_tts_vocoder_factory_forwards_incremental_graph_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    tokenizer = object()

    class FakeScheduler:
        def __init__(self, actual_tokenizer, **kwargs) -> None:
            assert actual_tokenizer is tokenizer
            captured.update(kwargs)

        def warmup_now(self) -> None:
            captured["warmed"] = True

        def log_cuda_graph_coverage(self, max_in_flight: int | None) -> None:
            captured["max_in_flight"] = max_in_flight

    monkeypatch.setattr(
        qwen3_stages,
        "load_qwen3_tts_tokenizer",
        lambda *args, **kwargs: tokenizer,
    )
    monkeypatch.setattr(
        qwen3_stages,
        "Qwen3TTSStreamingVocoderScheduler",
        FakeScheduler,
    )
    monkeypatch.setattr(
        qwen3_stages,
        "load_qwen3_tts_checkpoint_config",
        lambda model_path: {"tts_model_type": "base"},
    )

    scheduler = qwen3_stages.create_vocoder_executor(
        "model",
        device="cpu",
        enable_stateful_codec_decoder=True,
        codec_state_slots=12,
        incremental_codec_cuda_graph=True,
        incremental_codec_cuda_graph_cold_frames=(24, 32),
        incremental_codec_cuda_graph_window_frames=(8, 16),
        incremental_codec_cuda_graph_min_free_gb=1.5,
        max_in_flight=128,
        shares_engine_speech_tokenizer=False,
    )

    assert isinstance(scheduler, FakeScheduler)
    assert captured["enable_stateful_codec_decoder"] is True
    assert captured["codec_state_slots"] == 12
    assert captured["incremental_codec_cuda_graph"] is True
    assert captured["incremental_codec_cuda_graph_cold_frames"] == (24, 32)
    assert captured["incremental_codec_cuda_graph_window_frames"] == (8, 16)
    assert captured["incremental_codec_cuda_graph_min_free_gb"] == 1.5
    assert captured["warmed"] is True


def vocoder_factory_capture(
    monkeypatch: pytest.MonkeyPatch,
    *,
    tts_model_type: str = "base",
    tts_model_size: str | None = None,
    device: str = "cpu",
    codec_state_slots: int | None = 128,
    max_in_flight: int | None = 128,
    **factory_kwargs,
) -> dict[str, object]:
    """Build the vocoder stage against a stand-in scheduler and return its kwargs."""
    captured: dict[str, object] = {}
    tokenizer = object()

    class FakeScheduler:
        def __init__(self, actual_tokenizer, **kwargs) -> None:
            assert actual_tokenizer is tokenizer
            captured.update(kwargs)

        def warmup_now(self) -> None:
            captured["warmed"] = True

        def log_cuda_graph_coverage(self, max_in_flight: int | None) -> None:
            captured["max_in_flight"] = max_in_flight

    monkeypatch.setattr(
        qwen3_stages,
        "load_qwen3_tts_tokenizer",
        lambda *args, **kwargs: tokenizer,
    )
    monkeypatch.setattr(
        qwen3_stages, "Qwen3TTSStreamingVocoderScheduler", FakeScheduler
    )
    monkeypatch.setattr(
        qwen3_stages,
        "load_qwen3_tts_checkpoint_config",
        lambda model_path: {
            "tts_model_type": tts_model_type,
            "tts_model_size": tts_model_size,
        },
    )
    qwen3_stages.create_vocoder_executor(
        "model",
        device=device,
        codec_state_slots=codec_state_slots,
        max_in_flight=max_in_flight,
        shares_engine_speech_tokenizer=False,
        **factory_kwargs,
    )
    return captured


@pytest.mark.parametrize(
    (
        "device",
        "async_decode",
        "codec_graph",
        "deterministic",
        "initial_internal_format",
        "capture_internal_format",
        "warmup_raises",
    ),
    [
        ("npu", True, True, False, True, False, False),
        ("npu", None, True, False, True, False, False),
        ("npu", True, True, False, False, False, False),
        ("npu", True, True, False, True, False, True),
        ("npu", False, True, False, True, False, False),
        ("npu", True, False, False, True, False, False),
        ("npu", True, True, True, True, False, False),
        ("cuda", True, True, False, True, True, False),
        ("cpu", True, True, False, True, True, False),
    ],
)
def test_vocoder_factory_scopes_npu_internal_format_to_capture(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    async_decode: bool | None,
    codec_graph: bool,
    deterministic: bool,
    initial_internal_format: bool,
    capture_internal_format: bool,
    warmup_raises: bool,
) -> None:
    """Codec capture must not leave internal formats disabled for the Talker."""
    configuration = SimpleNamespace(allow_internal_format=initial_internal_format)
    observed_internal_formats: list[bool] = []

    class FakeScheduler:
        def __init__(
            self, tokenizer: None, **kwargs: str | int | float | bool | None
        ) -> None:
            observed_internal_formats.append(configuration.allow_internal_format)

        def warmup_now(self) -> None:
            observed_internal_formats.append(configuration.allow_internal_format)
            if warmup_raises:
                raise RuntimeError("capture failed")
            else:
                pass

        def log_cuda_graph_coverage(self, max_in_flight: int | None) -> None:
            pass

    def set_option(options: dict[str, str]) -> None:
        configuration.allow_internal_format = (
            options["ALLOW_INTERNAL_FORMAT"] == "enable"
        )

    monkeypatch.setattr(
        qwen3_stages,
        "torch_npu",
        SimpleNamespace(
            _C=SimpleNamespace(
                _npu_getOption=lambda name: (
                    b"enable" if configuration.allow_internal_format else b"disable"
                )
            )
        ),
    )
    monkeypatch.setattr(
        qwen3_stages,
        "torch",
        SimpleNamespace(
            device=lambda value: SimpleNamespace(type=value.partition(":")[0]),
            npu=SimpleNamespace(config=configuration, set_option=set_option),
        ),
    )
    monkeypatch.setattr(
        qwen3_stages, "resolve_concrete_device", lambda value, gpu_id: value
    )
    monkeypatch.setattr(
        qwen3_stages, "load_qwen3_tts_tokenizer", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        qwen3_stages, "load_qwen3_tts_checkpoint_config", lambda path: {}
    )
    monkeypatch.setattr(
        qwen3_stages, "Qwen3TTSStreamingVocoderScheduler", FakeScheduler
    )

    with (
        pytest.raises(RuntimeError, match="capture failed")
        if warmup_raises
        else contextlib.nullcontext()
    ):
        qwen3_stages.create_vocoder_executor(
            "model",
            device=device,
            async_decode=async_decode,
            incremental_codec_cuda_graph=codec_graph,
            enable_deterministic_inference=deterministic,
            codec_state_slots=128,
            max_in_flight=128,
            shares_engine_speech_tokenizer=False,
        )

    assert observed_internal_formats == [
        initial_internal_format,
        capture_internal_format,
    ]
    assert configuration.allow_internal_format is initial_internal_format


def test_qwen3_tts_config_starts_a_declining_platform_decoding_synchronously(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The platform default lives in the stage defaults: no asynchronous decode, so
    the warmup captures no decode graph. The encoder bucket lengths are left alone --
    the speaker encoder shares that ladder, and the reference encoder opts out through
    its own capability hook."""
    config = Qwen3TTSPipelineConfig(model_path="model")
    monkeypatch.setattr(
        qwen3_tts_config.current_platform,
        "enable_tts_vocoder_fast_path",
        lambda: False,
        raising=False,
    )

    max_in_flight = sum(config.generation_admission_defaults().values())
    assert config.stage_factory_kwargs("vocoder") == {
        "async_decode": False,
        "max_in_flight": max_in_flight,
        "codec_state_slots": max_in_flight,
        "shares_engine_speech_tokenizer": True,
    }
    assert config.stage_factory_kwargs("tts_engine") == {"shares_vocoder_process": True}


def test_qwen3_tts_config_leaves_a_measured_platform_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = Qwen3TTSPipelineConfig(model_path="model")
    monkeypatch.setattr(
        qwen3_tts_config.current_platform,
        "enable_tts_vocoder_fast_path",
        lambda: True,
        raising=False,
    )

    max_in_flight = sum(config.generation_admission_defaults().values())
    assert config.stage_factory_kwargs("vocoder") == {
        "max_in_flight": max_in_flight,
        "codec_state_slots": max_in_flight,
        "shares_engine_speech_tokenizer": True,
    }
    assert config.stage_factory_kwargs("tts_engine") == {"shares_vocoder_process": True}


def test_qwen3_tts_vocoder_factory_leaves_the_decode_policy_to_its_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The factory resolves the switches that follow the stateful decoder and passes
    async_decode through, so the pipeline config owns the platform default."""
    captured = vocoder_factory_capture(monkeypatch)

    assert captured["initial_cuda_graph"] is True
    assert captured["followup_cuda_graph"] is True
    assert captured["incremental_codec_cuda_graph"] is True
    assert captured["async_decode"] is None


def test_qwen3_tts_vocoder_factory_forwards_an_async_decode_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = vocoder_factory_capture(monkeypatch, async_decode=False)

    assert captured["async_decode"] is False


@pytest.mark.parametrize(
    ("tts_model_type", "has_reference_prefixed_first_chunks"),
    [("base", True), ("custom_voice", False), ("voice_design", False)],
)
def test_qwen3_tts_vocoder_factory_expects_reference_codes_only_from_base(
    monkeypatch: pytest.MonkeyPatch,
    tts_model_type: str,
    has_reference_prefixed_first_chunks: bool,
) -> None:
    captured = vocoder_factory_capture(monkeypatch, tts_model_type=tts_model_type)

    assert (
        captured["has_reference_prefixed_first_chunks"]
        is has_reference_prefixed_first_chunks
    )


class FakeQwen3TTSDecoder(torch.nn.Module):
    total_upsample = 4

    def __init__(self) -> None:
        super().__init__()
        self.decode_inputs: list[torch.Tensor] = []

    def chunked_decode(self, codes: torch.Tensor) -> torch.Tensor:
        self.decode_inputs.append(codes.detach().clone())
        return (
            codes[:, :1]
            .to(torch.float32)
            .repeat_interleave(self.total_upsample, dim=-1)
        )

    def __call__(self, codes: torch.Tensor) -> torch.Tensor:
        return self.chunked_decode(codes)


class FakeQwen3TTSSpeechTokenizer:
    def __init__(self) -> None:
        self.model = SimpleNamespace(decoder=FakeQwen3TTSDecoder())

    def get_output_sample_rate(self) -> int:
        return 24000

    def decode(self, encoded):
        waveforms = [
            item["audio_codes"][:, 0]
            .to(torch.float32)
            .repeat_interleave(self.model.decoder.total_upsample)
            .numpy()
            for item in encoded
        ]
        return waveforms, self.get_output_sample_rate()


class FakeIncrementalQwen3TTSDecoder:
    def __init__(
        self,
        decoder,
        *,
        fail_on_call: int | None = None,
        pointwise_conv: PointwiseConv | None = None,
    ) -> None:
        self.decoder = decoder
        self.pointwise_conv = pointwise_conv
        self.channels_last_weights = None
        self.fused_transformer = None
        self.fail_on_call = fail_on_call
        self.first_chunk_reach = 64
        self.decode_inputs: list[torch.Tensor] = []
        self.decode_positions: list[list[int]] = []

    def first_chunk_reference_frames(self, emit_frames: int) -> int:
        return self.first_chunk_reach

    def state_spec(self) -> Qwen3TTSIncrementalCodecStateSpec:
        return Qwen3TTSIncrementalCodecStateSpec(
            conv_histories=(("fake", 1, 2),),
            transconv_overlaps=(),
            num_layers=1,
            num_key_value_heads=1,
            head_dim=1,
            retained_context=2,
        )

    def init_state(
        self, batch_size: int, *, device, dtype, has_key_value_buffers: bool = True
    ) -> Qwen3TTSIncrementalCodecState:
        spec = self.state_spec()
        state = Qwen3TTSIncrementalCodecState(
            frame_positions=torch.zeros(batch_size, device=device, dtype=torch.long),
            transformer_context_length=spec.retained_context,
        )
        for key, channels, length in spec.conv_histories:
            state.conv_histories[key] = torch.zeros(
                batch_size, channels, length, device=device, dtype=dtype
            )
        if has_key_value_buffers:
            shape = (batch_size, spec.num_key_value_heads, spec.retained_context, 1)
            state.transformer_keys[0] = torch.zeros(shape, device=device, dtype=dtype)
            state.transformer_values[0] = torch.zeros(shape, device=device, dtype=dtype)
        else:
            pass
        return state

    def decode(
        self,
        codes: torch.Tensor,
        state: Qwen3TTSIncrementalCodecState,
    ) -> torch.Tensor:
        self.decode_inputs.append(codes.detach().clone())
        if state.frame_positions is not None:
            self.decode_positions.append(state.frame_positions.tolist())
        if len(self.decode_inputs) == self.fail_on_call:
            raise RuntimeError("injected incremental decode failure")
        state.advance(int(codes.shape[-1]))
        return (
            codes[:, :1]
            .to(torch.float32)
            .repeat_interleave(self.decoder.total_upsample, dim=-1)
        )

    def tail_frames(self, emit_frames: int) -> int:
        return emit_frames + 1

    def decode_tail(
        self,
        codes: torch.Tensor,
        valid_frames: torch.Tensor,
        state: Qwen3TTSIncrementalCodecState,
        emit_frames: int,
    ) -> torch.Tensor:
        self.decode_inputs.append(codes.detach().clone())
        self.decode_positions.append(state.frame_positions.tolist())
        rows = [
            codes[row, :1, width - emit_frames : width]
            for row, width in enumerate(valid_frames.tolist())
        ]
        state.frame_positions = state.frame_positions + valid_frames
        return (
            torch.stack(rows)
            .to(torch.float32)
            .repeat_interleave(self.decoder.total_upsample, dim=-1)
        )


def test_aborted_vocoder_does_not_retain_late_stream_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A late completion left the cancelled request waiting for a payload forever."""
    scheduler, _ = stateful_qwen3_tts_scheduler(monkeypatch)
    scheduler.abort("cancelled")
    scheduler.handle_stream_done("cancelled")
    scheduler.handle_stream_done("live")
    assert scheduler.pending_done == {"live"}


def stateful_qwen3_tts_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_on_call: int | None = None,
    stream_left_context_frames: int = 1,
    stream_followup_stride: int = DEFAULT_QWEN3_TTS_STREAM_FOLLOWUP_STRIDE,
    stream_chunk_ramp: tuple[int, ...] | None = None,
) -> tuple[Qwen3TTSStreamingVocoderScheduler, FakeIncrementalQwen3TTSDecoder]:
    created = []

    def make_incremental(decoder, *, pointwise_conv: PointwiseConv | None = None):
        incremental = FakeIncrementalQwen3TTSDecoder(
            decoder, fail_on_call=fail_on_call, pointwise_conv=pointwise_conv
        )
        created.append(incremental)
        return incremental

    monkeypatch.setattr(
        qwen3_streaming_vocoder,
        "Qwen3TTSIncrementalDecoder",
        make_incremental,
    )
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        async_decode=True,
        initial_cuda_graph=True,
        stream_left_context_frames=stream_left_context_frames,
        stream_followup_stride=stream_followup_stride,
        stream_chunk_ramp=stream_chunk_ramp,
        enable_stateful_codec_decoder=True,
        codec_state_slots=64,
    )
    return scheduler, created[0]


def test_qwen3_tts_stateful_codec_graph_shapes_follow_chunk_ramp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _ = stateful_qwen3_tts_scheduler(
        monkeypatch,
        stream_chunk_ramp=(2, 4, 6),
    )

    assert scheduler.followup_incremental_graph_holders[0].fresh_frames == tuple(
        range(1, 9)
    )
    assert scheduler.initial_incremental_decode_graphs.fresh_frames == (2, 3)
    assert scheduler.initial_window_decode_graphs.fresh_frames == (
        1,
        2,
        4,
        8,
        16,
        32,
        64,
    )
    assert (
        scheduler.initial_window_decode_graphs.batch_sizes
        == scheduler.initial_incremental_decode_graphs.batch_sizes
    )


def test_qwen3_tts_window_frames_build_the_window_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        qwen3_streaming_vocoder,
        "Qwen3TTSIncrementalDecoder",
        FakeIncrementalQwen3TTSDecoder,
    )
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        async_decode=True,
        enable_stateful_codec_decoder=True,
        codec_state_slots=64,
        incremental_codec_cuda_graph_window_frames=(12, 3),
    )

    assert scheduler.initial_window_decode_graphs.fresh_frames == (3, 12)
    assert (
        scheduler.initial_window_decode_graphs.batch_sizes
        == scheduler.initial_incremental_decode_graphs.batch_sizes
    )
    assert scheduler.initial_window_decode_graphs.compile_fresh_frames == frozenset()
    assert scheduler.initial_incremental_decode_graphs.fresh_frames == (1, 2)
    assert (
        scheduler.codec_state_stats()["cuda_graphs"]["window"]["binding"]["mode"]
        == "window"
    )

    compiled = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        async_decode=True,
        enable_stateful_codec_decoder=True,
        codec_state_slots=64,
        incremental_codec_compile=True,
        incremental_codec_cuda_graph_window_frames=(1, 2, 4, 8, 16, 32),
    )

    assert compiled.initial_window_decode_graphs.compile_fresh_frames == frozenset(
        {1, 2, 4, 8}
    )
    assert compiled.followup_incremental_graph_holders[
        0
    ].compile_fresh_frames == frozenset(range(1, 9))
    assert compiled.initial_incremental_decode_graphs.compile_fresh_frames == (
        frozenset({1, 2})
    )
    assert scheduler.initial_incremental_decode_graphs.compile_fresh_frames == (
        frozenset()
    )


def test_qwen3_tts_empty_window_frames_disable_the_window_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        qwen3_streaming_vocoder,
        "Qwen3TTSIncrementalDecoder",
        FakeIncrementalQwen3TTSDecoder,
    )
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        async_decode=True,
        enable_stateful_codec_decoder=True,
        codec_state_slots=64,
        incremental_codec_cuda_graph_window_frames=(),
    )

    assert scheduler.initial_window_decode_graphs is None
    assert scheduler.codec_state_stats()["cuda_graphs"]["window"] == {"enabled": False}


def test_qwen3_tts_initial_worker_graph_runners_share_one_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        qwen3_streaming_vocoder,
        "Qwen3TTSIncrementalDecoder",
        FakeIncrementalQwen3TTSDecoder,
    )
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        async_decode=True,
        enable_stateful_codec_decoder=True,
        codec_state_slots=64,
        has_reference_prefixed_first_chunks=True,
    )

    initial_pool = scheduler.initial_incremental_decode_graphs.graph_pool
    assert scheduler.initial_window_decode_graphs.graph_pool is initial_pool
    assert scheduler.initial_tail_decode_graphs.graph_pool is initial_pool
    followup_pools = [
        runner.graph_pool for runner in scheduler.followup_incremental_graph_holders
    ]
    assert len({id(pool) for pool in (initial_pool, *followup_pools)}) == (
        1 + len(followup_pools)
    )


def test_qwen3_tts_tail_graphs_need_reference_prefixed_first_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        qwen3_streaming_vocoder,
        "Qwen3TTSIncrementalDecoder",
        FakeIncrementalQwen3TTSDecoder,
    )
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        async_decode=True,
        enable_stateful_codec_decoder=True,
        codec_state_slots=64,
        has_reference_prefixed_first_chunks=False,
    )

    assert scheduler.initial_tail_decode_graphs is None
    assert scheduler.codec_state_stats()["cuda_graphs"]["tail"] == {"enabled": False}


def test_qwen3_tts_window_frames_must_be_positive() -> None:
    with pytest.raises(ValueError, match="window_frames must be positive"):
        Qwen3TTSStreamingVocoderScheduler(
            FakeQwen3TTSSpeechTokenizer(),
            device="cpu",
            incremental_codec_cuda_graph_window_frames=(4, 0),
        )


class FakeWindowRunner:
    """A captured shape set that decodes against the real arena on the CPU."""

    def __init__(
        self,
        scheduler: Qwen3TTSStreamingVocoderScheduler,
        decoder: FakeIncrementalQwen3TTSDecoder,
        *,
        widths: tuple[int, ...],
        bucket: int,
        miss_on_call: int | None = None,
        fail_on_call: int | None = None,
    ) -> None:
        self.arena = scheduler.codec_arena
        self.decoder = decoder
        self.mode = "window"
        self.fresh_frames = widths
        self.batch_sizes = (bucket,)
        self.bucket = bucket
        self.miss_on_call = miss_on_call
        self.fail_on_call = fail_on_call
        self.enabled = True
        self.calls: list[tuple[tuple[int, ...], list[int]]] = []

    def split_frames(self, total_frames: int) -> tuple[int, ...] | None:
        return split_frames_by_width(total_frames, self.fresh_frames)

    def largest_batch_bucket(self) -> int:
        return self.bucket

    def available_batch_sizes(self, fresh_frames: int) -> tuple[int, ...]:
        return (self.bucket, 1) if fresh_frames in self.fresh_frames else ()

    def stats(self) -> dict:
        return {
            "enabled": True,
            "runtime": {"replays": len(self.calls), "fallback_counts": {}},
        }

    def decode_slots(self, codes: torch.Tensor, slots) -> torch.Tensor | None:
        if not self.enabled:
            return None
        else:
            pass
        self.calls.append((tuple(codes.shape), list(slots)))
        if len(self.calls) == self.miss_on_call:
            return None
        elif len(self.calls) == self.fail_on_call:
            raise RuntimeError("injected replay failure")
        else:
            pass
        state = self.arena.gather(list(slots))
        waveform = self.decoder.decode(codes, state)
        self.arena.scatter(list(slots), state)
        return waveform


def windowed_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    *,
    widths: tuple[int, ...] = (1, 2),
    bucket: int = 4,
    miss_on_call: int | None = None,
    fail_on_call: int | None = None,
    cold_widths: tuple[int, ...] | None = None,
) -> tuple[
    Qwen3TTSStreamingVocoderScheduler,
    FakeIncrementalQwen3TTSDecoder,
    FakeWindowRunner,
]:
    scheduler, incremental = stateful_qwen3_tts_scheduler(monkeypatch)
    runner = FakeWindowRunner(
        scheduler,
        incremental,
        widths=widths,
        bucket=bucket,
        miss_on_call=miss_on_call,
        fail_on_call=fail_on_call,
    )
    scheduler.initial_window_decode_graphs = runner
    if cold_widths is not None:
        scheduler.initial_incremental_decode_graphs = FakeWindowRunner(
            scheduler, incremental, widths=cold_widths, bucket=bucket
        )
    scheduler.initial_worker = object()
    return scheduler, incremental, runner


def admit_reference_stream(
    scheduler: Qwen3TTSStreamingVocoderScheduler,
    request_id: str,
    codes: torch.Tensor,
    *,
    ref_code_len: int,
) -> Qwen3TTSStreamState:
    state = scheduler.create_stream_state(request_id)
    scheduler.stream_states[request_id] = state
    scheduler.latch_stream_contract(
        request_id,
        state,
        {"num_quantizers": int(codes.shape[1]), "ref_code_len": ref_code_len},
        origin="stream metadata",
    )
    scheduler.ingest(
        request_id, state, scheduler.validate_chunk(request_id, state, codes)
    )
    state.initial_pending = True
    return state


WHOLE_REQUEST_SLOTS = 8


def chunk_samples(message) -> list[float]:
    return np.frombuffer(message.data["audio_waveform"], dtype=np.float32).tolist()


def whole_request_scheduler(
    monkeypatch: pytest.MonkeyPatch, *, fail_on_call: int | None = None
) -> tuple[
    Qwen3TTSStreamingVocoderScheduler,
    FakeIncrementalQwen3TTSDecoder,
    FakeWindowRunner,
]:
    scheduler, incremental, runner = windowed_scheduler(
        monkeypatch, widths=(1, 2, 4), fail_on_call=fail_on_call
    )
    scheduler.decodes_whole_requests = True
    scheduler.idle_whole_request_slots = [
        scheduler.codec_arena.acquire() for _ in range(WHOLE_REQUEST_SLOTS)
    ]
    return scheduler, incremental, runner


def whole_request_message(
    request_id: str,
    generated_frames: int,
    *,
    ref_code_len: int = 0,
    codebook: int = 1,
) -> IncomingMessage:
    frames = ref_code_len + generated_frames
    payload = make_payload(inputs=request_id)
    payload.request_id = request_id
    payload.data = Qwen3TTSState(
        audio_codes=torch.stack(
            (torch.arange(1, frames + 1), torch.full((frames,), codebook)), dim=1
        ),
        ref_code_len=ref_code_len,
        prompt_tokens=ref_code_len,
        completion_tokens=generated_frames,
    ).to_dict()
    return IncomingMessage(request_id, "new_request", payload)


def expected_whole_samples(
    scheduler: Qwen3TTSStreamingVocoderScheduler,
    generated_frames: int,
    ref_code_len: int = 0,
) -> list[float]:
    return [
        float(frame)
        for frame in range(ref_code_len + 1, ref_code_len + generated_frames + 1)
        for _ in range(scheduler.samples_per_frame)
    ]


def run_whole_requests(
    scheduler: Qwen3TTSStreamingVocoderScheduler,
) -> dict[str, OutgoingMessage]:
    while not scheduler.initial_queue.empty() or scheduler.whole_requests:
        scheduler.run_initial_pass()
    messages = {}
    while not scheduler.outbox.empty():
        message = scheduler.outbox.get_nowait()
        messages[message.request_id] = message
    assert len(scheduler.idle_whole_request_slots) == WHOLE_REQUEST_SLOTS
    return messages


@pytest.mark.parametrize(
    "generated_frames,ref_code_len,replayed_widths",
    [
        (5, 3, [4, 4]),
        (6, 3, [4, 4, 1]),
        (1, 3, [4]),
        (5, 0, [4, 1]),
        (3, 0, [4]),
        (2, 0, [2]),
    ],
)
def test_qwen3_tts_whole_request_decodes_every_frame(
    monkeypatch: pytest.MonkeyPatch,
    generated_frames: int,
    ref_code_len: int,
    replayed_widths: list[int],
) -> None:
    scheduler, _, runner = whole_request_scheduler(monkeypatch)
    message = whole_request_message(
        "whole", generated_frames, ref_code_len=ref_code_len
    )

    scheduler.run_non_streaming_batch([message], asyncio.new_event_loop())
    results = run_whole_requests(scheduler)

    assert [call[0][2] for call in runner.calls] == replayed_widths
    assert results["whole"].type == "result"
    assert chunk_samples(results["whole"].data) == expected_whole_samples(
        scheduler, generated_frames, ref_code_len
    )
    assert results["whole"].data.data["usage"] == {
        "prompt_tokens": ref_code_len,
        "completion_tokens": generated_frames,
        "total_tokens": ref_code_len + generated_frames,
    }
    assert not scheduler.stream_states
    assert not scheduler.stream_payloads


def test_qwen3_tts_whole_requests_share_every_window_of_one_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = whole_request_scheduler(monkeypatch)
    messages = [
        whole_request_message("five", 5),
        whole_request_message("eight", 8),
        whole_request_message("six", 6),
        whole_request_message("two", 2),
    ]

    scheduler.run_non_streaming_batch(messages, asyncio.new_event_loop())
    results = run_whole_requests(scheduler)

    assert [(call[0][0], call[0][2]) for call in runner.calls] == [
        (3, 4),
        (2, 2),
        (1, 1),
        (1, 4),
    ]
    for name, frames in (("five", 5), ("eight", 8), ("six", 6), ("two", 2)):
        assert chunk_samples(results[name].data) == expected_whole_samples(
            scheduler, frames
        )


def test_qwen3_tts_long_whole_request_replays_one_window_between_first_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = whole_request_scheduler(monkeypatch)
    message = whole_request_message("whole", 10)

    scheduler.run_non_streaming_batch([message], asyncio.new_event_loop())
    scheduler.run_initial_pass()

    assert [call[0][2] for call in runner.calls] == [4]
    assert scheduler.outbox.empty()
    first_chunks = []
    monkeypatch.setattr(scheduler, "run_initial_batch", first_chunks.append)
    stream = ("stream", scheduler.create_stream_state("stream"))
    scheduler.initial_queue.put(stream)
    scheduler.run_initial_pass()

    assert first_chunks == [[stream]]
    assert [call[0][2] for call in runner.calls] == [4, 4]
    results = run_whole_requests(scheduler)
    assert [call[0][2] for call in runner.calls] == [4, 4, 2]
    assert chunk_samples(results["whole"].data) == expected_whole_samples(scheduler, 10)


def test_qwen3_tts_first_chunk_behind_more_whole_requests_than_a_batch_runs_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = whole_request_scheduler(monkeypatch)
    scheduler.run_non_streaming_batch(
        [
            whole_request_message(f"whole-{index}", 4)
            for index in range(2 * scheduler.initial_max_batch_size)
        ],
        asyncio.new_event_loop(),
    )
    stream = ("stream", scheduler.create_stream_state("stream"))
    scheduler.initial_queue.put(stream)
    replays_before_first_chunks = []
    monkeypatch.setattr(
        scheduler,
        "run_initial_batch",
        lambda batch: replays_before_first_chunks.append((batch, len(runner.calls))),
    )

    scheduler.run_initial_pass()

    assert replays_before_first_chunks == [([stream], 0)]
    assert len(runner.calls) == 1


def test_qwen3_tts_first_chunks_queued_when_a_replay_is_due_run_before_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = whole_request_scheduler(monkeypatch)
    scheduler.initial_max_batch_size = 2
    streams = [
        (name, scheduler.create_stream_state(name))
        for name in ("first", "second", "third", "fourth", "fifth")
    ]
    scheduler.initial_queue.put(streams[0])
    scheduler.run_non_streaming_batch(
        [whole_request_message("whole", 4)], asyncio.new_event_loop()
    )
    for stream in streams[1:]:
        scheduler.initial_queue.put(stream)
    dispatched = []
    monkeypatch.setattr(
        scheduler,
        "run_initial_batch",
        lambda batch: dispatched.append((batch, len(runner.calls))),
    )

    scheduler.run_initial_pass()

    assert dispatched == [(streams[:1], 0), (streams[1:3], 0), (streams[3:], 0)]
    assert len(runner.calls) == 1


def test_qwen3_tts_whole_request_window_of_only_reference_frames_keeps_no_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = whole_request_scheduler(monkeypatch)
    message = whole_request_message("whole", 2, ref_code_len=6)

    scheduler.run_non_streaming_batch([message], asyncio.new_event_loop())
    results = run_whole_requests(scheduler)

    assert [call[0][2] for call in runner.calls] == [4, 4]
    assert chunk_samples(results["whole"].data) == expected_whole_samples(
        scheduler, 2, 6
    )


def test_qwen3_tts_whole_requests_past_their_slots_wait_for_one_to_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, incremental, runner = whole_request_scheduler(monkeypatch)
    held_slots = scheduler.idle_whole_request_slots[1:]
    scheduler.idle_whole_request_slots = scheduler.idle_whole_request_slots[:1]
    messages = [whole_request_message("long", 8), whole_request_message("next", 8)]

    scheduler.run_non_streaming_batch(messages, asyncio.new_event_loop())
    scheduler.run_initial_pass()

    assert [call[0][0] for call in runner.calls] == [1]
    assert not scheduler.idle_whole_request_slots
    while scheduler.whole_requests:
        scheduler.run_initial_pass()
    scheduler.idle_whole_request_slots.extend(held_slots)
    results = run_whole_requests(scheduler)
    assert [call[0][0] for call in runner.calls] == [1, 1, 1, 1]
    assert incremental.decode_positions == [[0], [4], [0], [4]]
    assert chunk_samples(results["next"].data) == expected_whole_samples(scheduler, 8)


def test_qwen3_tts_streams_and_whole_requests_keep_to_their_own_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With one set of rows for both, a stream that started while a whole request waited for a row decoded on the left-context path, and the whole request waited for rows streams held."""
    scheduler, _, _ = whole_request_scheduler(monkeypatch)
    scheduler.followup_worker = scheduler.initial_worker
    arena = scheduler.codec_arena
    for _ in range(arena.num_slots - WHOLE_REQUEST_SLOTS - 1):
        arena.acquire()
    held_whole_slots = scheduler.idle_whole_request_slots[1:]
    scheduler.idle_whole_request_slots = scheduler.idle_whole_request_slots[:1]
    scheduler.run_non_streaming_batch(
        [whole_request_message("first", 8), whole_request_message("waiting", 4)],
        asyncio.new_event_loop(),
    )
    scheduler.run_initial_pass()
    codes = torch.arange(1, 65).view(-1, 1).repeat(1, 2)
    stream = admit_reference_stream(scheduler, "stream", codes, ref_code_len=0)
    scheduler.initial_queue.put(("stream", stream))

    scheduler.run_initial_pass()

    assert stream.codec_slot is not None
    assert stream.incremental_codec_fallback is False
    assert [request.request_id for request in scheduler.whole_requests] == ["waiting"]
    scheduler.idle_whole_request_slots.extend(held_whole_slots)
    results = run_whole_requests(scheduler)
    assert chunk_samples(results["first"].data) == expected_whole_samples(scheduler, 8)
    assert chunk_samples(results["waiting"].data) == expected_whole_samples(
        scheduler, 4
    )


@pytest.mark.parametrize("codec_state_slots", [128, 2])
def test_qwen3_tts_whole_requests_keep_as_many_rows_as_streams(
    monkeypatch: pytest.MonkeyPatch, codec_state_slots: int
) -> None:
    """Whole requests kept only one replay's batch of rows, so long requests holding them all made shorter ones wait behind every long window."""
    scheduler, _ = stateful_qwen3_tts_scheduler(monkeypatch)
    scheduler.decodes_whole_requests = True

    arena = scheduler.build_codec_arena(
        codec_state_slots, dtype=torch.float32, in_place_frames=0
    )

    assert arena.num_slots == codec_state_slots
    assert len(arena.reserved_slots) == codec_state_slots


def test_qwen3_tts_whole_request_after_a_failed_capture_keeps_the_batch_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = whole_request_scheduler(monkeypatch)
    runner.enabled = False
    message = whole_request_message("whole", 4)
    batched = []
    monkeypatch.setattr(
        StreamingSimpleScheduler,
        "run_non_streaming_batch",
        lambda _, batch, loop: batched.extend(batch),
    )

    scheduler.run_non_streaming_batch([message], asyncio.new_event_loop())

    assert batched == [message]
    assert scheduler.initial_queue.empty()


def test_qwen3_tts_whole_request_first_decode_takes_the_tail_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, incremental, window = whole_request_scheduler(monkeypatch)
    tail = FakeTailRunner(scheduler, incremental, widths=(4, 6), bucket=2)
    scheduler.initial_tail_decode_graphs = tail
    incremental.first_chunk_reach = 2
    messages = [
        whole_request_message("long", 5, ref_code_len=5),
        whole_request_message("short", 1, ref_code_len=1),
    ]

    scheduler.run_non_streaming_batch(messages, asyncio.new_event_loop())
    results = run_whole_requests(scheduler)

    assert [call[2] for call in tail.calls] == [[3, 2]]
    assert [call[0][2] for call in window.calls] == [4]
    assert incremental.decode_positions == [[3, 0], [6]]
    assert chunk_samples(results["long"].data) == expected_whole_samples(
        scheduler, 5, 5
    )
    assert chunk_samples(results["short"].data) == expected_whole_samples(
        scheduler, 1, 1
    )


def test_qwen3_tts_whole_request_reference_under_the_tail_uses_the_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, incremental, window = whole_request_scheduler(monkeypatch)
    tail = FakeTailRunner(scheduler, incremental, widths=(4, 6), bucket=2)
    tail.tail_frames = 4
    scheduler.initial_tail_decode_graphs = tail
    message = whole_request_message("whole", 2, ref_code_len=2)

    scheduler.run_non_streaming_batch([message], asyncio.new_event_loop())
    results = run_whole_requests(scheduler)

    assert tail.calls == []
    assert [call[0][2] for call in window.calls] == [4]
    assert chunk_samples(results["whole"].data) == expected_whole_samples(
        scheduler, 2, 2
    )


def test_qwen3_tts_whole_request_planned_on_lost_tail_graphs_fails_only_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, incremental, _ = whole_request_scheduler(monkeypatch)
    scheduler.initial_tail_decode_graphs = FakeTailRunner(
        scheduler, incremental, widths=(4, 6), bucket=2, miss=True
    )
    incremental.first_chunk_reach = 2
    messages = [
        whole_request_message("tail", 5, ref_code_len=5),
        whole_request_message("windows", 4),
    ]

    scheduler.run_non_streaming_batch(messages, asyncio.new_event_loop())
    results = run_whole_requests(scheduler)

    assert results["tail"].type == "error"
    assert chunk_samples(results["windows"].data) == expected_whole_samples(
        scheduler, 4
    )


def test_qwen3_tts_whole_request_failed_replay_fails_only_its_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = whole_request_scheduler(monkeypatch, fail_on_call=3)
    messages = [
        whole_request_message("first", 8),
        whole_request_message("second", 8),
        whole_request_message("short", 2),
    ]

    scheduler.run_non_streaming_batch(messages, asyncio.new_event_loop())
    results = run_whole_requests(scheduler)

    assert results["first"].type == "error"
    assert results["second"].type == "error"
    assert chunk_samples(results["short"].data) == expected_whole_samples(scheduler, 2)
    assert [call[0][2] for call in runner.calls] == [4, 2, 4]


def test_qwen3_tts_whole_request_device_fault_on_its_slot_fails_only_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = whole_request_scheduler(monkeypatch)
    zero_slot = scheduler.codec_arena.zero_slot
    faulted = []

    def fail_first_zero_slot(slot: int) -> None:
        if faulted:
            zero_slot(slot)
        else:
            faulted.append(slot)
            raise RuntimeError("device fault")

    monkeypatch.setattr(scheduler.codec_arena, "zero_slot", fail_first_zero_slot)
    messages = [whole_request_message("faulted", 4), whole_request_message("next", 4)]

    scheduler.run_non_streaming_batch(messages, asyncio.new_event_loop())
    results = run_whole_requests(scheduler)

    assert results["faulted"].type == "error"
    assert chunk_samples(results["next"].data) == expected_whole_samples(scheduler, 4)
    assert len(runner.calls) == 1


def test_qwen3_tts_whole_request_never_reuses_a_retired_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, _ = whole_request_scheduler(monkeypatch)

    def retire_and_fail(
        plans: Sequence[IncrementalDecodePlan],
        *,
        stream: torch.Stream | None,
        incremental: IncrementalDecodeBatch | None = None,
    ) -> Qwen3TTSDecodeHandle:
        for slot in incremental.slots:
            scheduler.codec_arena.retire(slot)
        raise RuntimeError("decode completion not proven")

    monkeypatch.setattr(scheduler, "launch_decode_plans", retire_and_fail)

    scheduler.run_non_streaming_batch(
        [whole_request_message("whole", 4)], asyncio.new_event_loop()
    )
    scheduler.run_initial_pass()

    assert scheduler.outbox.get_nowait().type == "error"
    assert len(scheduler.idle_whole_request_slots) == WHOLE_REQUEST_SLOTS - 1
    assert not scheduler.codec_arena.retired & set(scheduler.idle_whole_request_slots)


def test_qwen3_tts_whole_requests_waiting_for_a_slot_fail_once_cuda_decode_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replay that disabled CUDA decode and retired every whole-request slot left the requests waiting for a slot unanswered."""
    scheduler, _, runner = whole_request_scheduler(monkeypatch)
    scheduler.idle_whole_request_slots = scheduler.idle_whole_request_slots[
        : runner.bucket
    ]

    def disable_and_retire(
        plans: Sequence[IncrementalDecodePlan],
        *,
        stream: torch.Stream | None,
        incremental: IncrementalDecodeBatch | None = None,
    ) -> Qwen3TTSDecodeHandle:
        scheduler.cuda_decode_failed = True
        for slot in incremental.slots:
            scheduler.codec_arena.retire(slot)
        raise RuntimeError("decode completion not proven")

    monkeypatch.setattr(scheduler, "launch_decode_plans", disable_and_retire)
    request_ids = [f"whole-{index}" for index in range(runner.bucket + 2)]

    scheduler.run_non_streaming_batch(
        [whole_request_message(request_id, 4) for request_id in request_ids],
        asyncio.new_event_loop(),
    )
    scheduler.run_initial_pass()
    scheduler.run_initial_pass()

    results = {}
    while not scheduler.outbox.empty():
        message = scheduler.outbox.get_nowait()
        results[message.request_id] = message.type
    assert results == {request_id: "error" for request_id in request_ids}
    assert not scheduler.whole_requests


def test_qwen3_tts_whole_requests_finish_on_the_stateful_decoder_without_window_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = whole_request_scheduler(monkeypatch)
    message = whole_request_message("whole", 8)

    scheduler.run_non_streaming_batch([message], asyncio.new_event_loop())
    scheduler.run_initial_pass()
    runner.enabled = False
    results = run_whole_requests(scheduler)

    assert len(runner.calls) == 1
    assert chunk_samples(results["whole"].data) == expected_whole_samples(scheduler, 8)


def test_qwen3_tts_whole_request_that_cannot_start_fails_only_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, _ = whole_request_scheduler(monkeypatch)
    build_whole_request = scheduler.build_whole_request

    def fail_one(
        request_id: str, payload: StagePayload, state: Qwen3TTSState
    ) -> Qwen3TTSWholeRequest:
        if request_id == "faulted":
            raise RuntimeError("device fault")
        else:
            return build_whole_request(request_id, payload, state)

    monkeypatch.setattr(scheduler, "build_whole_request", fail_one)
    messages = [whole_request_message("faulted", 4), whole_request_message("next", 4)]

    scheduler.run_non_streaming_batch(messages, asyncio.new_event_loop())
    results = run_whole_requests(scheduler)

    assert results["faulted"].type == "error"
    assert chunk_samples(results["next"].data) == expected_whole_samples(scheduler, 4)


def test_qwen3_tts_whole_request_invalid_codes_fail_only_their_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, _ = whole_request_scheduler(monkeypatch)
    samples = 4 * scheduler.samples_per_frame
    monkeypatch.setattr(
        scheduler,
        "launch_decode_plans",
        lambda plans, **_: Qwen3TTSDecodeHandle(
            [torch.ones(samples), torch.ones(samples)],
            bad_rows=torch.tensor([False, True]),
        ),
    )
    messages = [whole_request_message("good", 4), whole_request_message("bad", 4)]

    scheduler.run_non_streaming_batch(messages, asyncio.new_event_loop())
    results = run_whole_requests(scheduler)

    assert results["bad"].type == "error"
    assert chunk_samples(results["good"].data) == [1.0] * samples


def test_qwen3_tts_whole_request_aborted_while_queued_publishes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = whole_request_scheduler(monkeypatch)
    message = whole_request_message("whole", 4)

    scheduler.run_non_streaming_batch([message], asyncio.new_event_loop())
    scheduler.abort("whole")

    assert run_whole_requests(scheduler) == {}
    assert runner.calls == []


def test_qwen3_tts_whole_request_aborted_in_flight_publishes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = whole_request_scheduler(monkeypatch)
    message = whole_request_message("whole", 8)
    launch_decode_plans = scheduler.launch_decode_plans

    def launch_then_abort(
        plans: Sequence[IncrementalDecodePlan],
        *,
        stream: torch.Stream | None,
        incremental: IncrementalDecodeBatch | None = None,
    ) -> Qwen3TTSDecodeHandle:
        handle = launch_decode_plans(plans, stream=stream, incremental=incremental)
        scheduler.abort("whole")
        return handle

    monkeypatch.setattr(scheduler, "launch_decode_plans", launch_then_abort)

    scheduler.run_non_streaming_batch([message], asyncio.new_event_loop())

    assert run_whole_requests(scheduler) == {}
    assert len(runner.calls) == 1


def test_qwen3_tts_whole_request_aborted_between_replays_frees_its_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = whole_request_scheduler(monkeypatch)
    message = whole_request_message("whole", 8)

    scheduler.run_non_streaming_batch([message], asyncio.new_event_loop())
    scheduler.run_initial_pass()
    assert len(scheduler.idle_whole_request_slots) == WHOLE_REQUEST_SLOTS - 1
    scheduler.abort("whole")

    assert run_whole_requests(scheduler) == {}
    assert len(runner.calls) == 1


def test_qwen3_tts_whole_request_aborted_before_it_starts_queues_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, _ = whole_request_scheduler(monkeypatch)
    message = whole_request_message("whole", 4)

    scheduler.abort("whole")
    scheduler.run_non_streaming_batch([message], asyncio.new_event_loop())

    assert scheduler.initial_queue.empty()


def test_qwen3_tts_whole_request_ignores_stream_done_in_any_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, _ = whole_request_scheduler(monkeypatch)
    message = whole_request_message("whole", 4)

    scheduler.handle_stream_done("whole")
    scheduler.run_non_streaming_batch([message], asyncio.new_event_loop())
    assert not scheduler.pending_done
    scheduler.handle_stream_done("whole")
    assert "whole" in run_whole_requests(scheduler)
    scheduler.handle_stream_done("whole")

    assert not scheduler.pending_done
    assert scheduler.outbox.empty()
    assert scheduler.followup_queue.empty()


def test_qwen3_tts_whole_request_without_generated_frames_keeps_the_batch_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = whole_request_scheduler(monkeypatch)
    message = whole_request_message("whole", 0, ref_code_len=3)

    scheduler.run_non_streaming_batch([message], asyncio.new_event_loop())

    assert runner.calls == []
    assert scheduler.initial_queue.empty()
    result = scheduler.outbox.get_nowait()
    assert (result.type, chunk_samples(result.data)) == ("result", [])


def test_qwen3_tts_reference_bootstraps_replay_windows_across_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, incremental, runner = windowed_scheduler(monkeypatch)
    long = admit_reference_stream(
        scheduler,
        "long",
        torch.tensor([[10, 1], [20, 2], [30, 3], [40, 4]], dtype=torch.long),
        ref_code_len=3,
    )
    short = admit_reference_stream(
        scheduler,
        "short",
        torch.tensor([[50, 5], [60, 6], [70, 7], [80, 8]], dtype=torch.long),
        ref_code_len=3,
    )

    scheduler.run_initial_batch([("long", long), ("short", short)])

    assert runner.calls == [
        ((2, 2, 2), [long.codec_slot, short.codec_slot]),
        ((2, 2, 2), [long.codec_slot, short.codec_slot]),
    ]
    assert incremental.decode_positions == [[0, 0], [2, 2]]
    assert [item[:, 0].tolist() for item in incremental.decode_inputs] == [
        [[10, 20], [50, 60]],
        [[30, 40], [70, 80]],
    ]
    messages = {}
    while not scheduler.outbox.empty():
        message = scheduler.outbox.get_nowait()
        messages[message.request_id] = message
    assert chunk_samples(messages["long"]) == [40.0] * 4
    assert chunk_samples(messages["short"]) == [80.0] * 4
    positions = scheduler.codec_arena.storage.frame_positions
    assert int(positions[long.codec_slot]) == 4
    assert int(positions[short.codec_slot]) == 4
    assert long.codec_frame_position == 4
    assert long.emitted_generated_frames == 1
    assert short.emitted_generated_frames == 1
    assert scheduler.codec_state_stats()["left_context_fallbacks"] == 0


def test_qwen3_tts_long_reference_first_chunk_starts_at_its_reach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, incremental, runner = windowed_scheduler(monkeypatch)
    incremental.first_chunk_reach = 2
    state = admit_reference_stream(
        scheduler,
        "request",
        torch.tensor([[10, 1], [20, 2], [30, 3], [40, 4], [50, 5]], dtype=torch.long),
        ref_code_len=4,
    )

    scheduler.run_initial_batch([("request", state)])

    assert runner.calls == [
        ((1, 2, 2), [state.codec_slot]),
        ((1, 2, 1), [state.codec_slot]),
    ]
    assert incremental.decode_positions == [[2], [4]]
    assert [item[:, 0].tolist() for item in incremental.decode_inputs] == [
        [[30, 40]],
        [[50]],
    ]
    assert int(scheduler.codec_arena.storage.frame_positions[state.codec_slot]) == 5
    assert state.codec_frame_position == 5
    assert state.emitted_generated_frames == 1


def test_qwen3_tts_window_remainder_carries_the_emitted_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, incremental, runner = windowed_scheduler(monkeypatch)
    state = admit_reference_stream(
        scheduler,
        "request",
        torch.tensor([[10, 1], [20, 2], [30, 3]], dtype=torch.long),
        ref_code_len=2,
    )

    scheduler.run_initial_batch([("request", state)])

    assert runner.calls == [
        ((1, 2, 2), [state.codec_slot]),
        ((1, 2, 1), [state.codec_slot]),
    ]
    assert incremental.decode_positions == [[0], [2]]
    assert chunk_samples(scheduler.outbox.get_nowait()) == [30.0] * 4
    assert state.codec_frame_position == 3


def test_qwen3_tts_captured_bootstrap_width_replays_on_the_cold_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, incremental, runner = windowed_scheduler(
        monkeypatch, widths=(1, 2, 4), cold_widths=(1, 2)
    )
    cold = scheduler.initial_incremental_decode_graphs
    first = admit_reference_stream(
        scheduler,
        "first",
        torch.tensor([[10, 1], [20, 2]], dtype=torch.long),
        ref_code_len=1,
    )
    second = admit_reference_stream(
        scheduler,
        "second",
        torch.tensor([[30, 3], [40, 4]], dtype=torch.long),
        ref_code_len=1,
    )

    scheduler.run_initial_batch([("first", first), ("second", second)])

    assert cold.calls == [((2, 2, 2), [first.codec_slot, second.codec_slot])]
    assert runner.calls == []
    samples = sorted(chunk_samples(scheduler.outbox.get_nowait()) for _ in range(2))
    assert samples == [[20.0] * 4, [40.0] * 4]


def test_qwen3_tts_initial_cohorts_overlap_and_commit_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, _ = windowed_scheduler(monkeypatch, bucket=1)
    batch = [
        (
            str(index),
            admit_reference_stream(
                scheduler,
                str(index),
                torch.tensor([[index + 1, 1], [index + 10, 2]]),
                ref_code_len=1,
            ),
        )
        for index in range(3)
    ]
    events: list[tuple[str, str]] = []
    launch = scheduler.launch_incremental_group
    finish = scheduler.finish_incremental_group

    def record_launch(
        decode_entries: list[tuple[str, Qwen3TTSStreamState, IncrementalDecodePlan]],
        *,
        stream: torch.Stream | None,
        tail_runner: Qwen3TTSIncrementalCodecCudaGraphRunner | None = None,
    ) -> PendingIncrementalGroup | None:
        events.append(("launch", decode_entries[0][0]))
        return launch(decode_entries, stream=stream, tail_runner=tail_runner)

    def record_finish(
        pending: PendingIncrementalGroup,
    ) -> (
        tuple[
            list[tuple[str, Qwen3TTSStreamState, IncrementalDecodePlan]],
            list[torch.Tensor],
        ]
        | None
    ):
        events.append(("finish", pending.group[0][0]))
        return finish(pending)

    monkeypatch.setattr(scheduler, "launch_incremental_group", record_launch)
    monkeypatch.setattr(scheduler, "finish_incremental_group", record_finish)
    scheduler.run_initial_batch(batch)

    assert events == [
        ("launch", "0"),
        ("launch", "1"),
        ("finish", "0"),
        ("launch", "2"),
        ("finish", "1"),
        ("finish", "2"),
    ]
    messages = [scheduler.outbox.get_nowait() for _ in range(3)]
    assert [chunk_samples(message) for message in messages] == [
        [float(index + 10)] * 4 for index in range(3)
    ]
    assert scheduler.outbox.empty()
    assert not scheduler.codec_slots_in_flight


def test_qwen3_tts_initial_cohort_interrupt_releases_all_claims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, _ = windowed_scheduler(monkeypatch, bucket=1)
    batch = [
        (
            str(index),
            admit_reference_stream(
                scheduler,
                str(index),
                torch.tensor([[index + 1, 1], [index + 10, 2]]),
                ref_code_len=1,
            ),
        )
        for index in range(3)
    ]
    launch = scheduler.launch_incremental_group

    def interrupted_launch(
        decode_entries: list[tuple[str, Qwen3TTSStreamState, IncrementalDecodePlan]],
        *,
        stream: torch.Stream | None,
        tail_runner: Qwen3TTSIncrementalCodecCudaGraphRunner | None = None,
    ) -> PendingIncrementalGroup | None:
        if decode_entries[0][0] == "1":
            raise KeyboardInterrupt
        else:
            return launch(decode_entries, stream=stream, tail_runner=tail_runner)

    monkeypatch.setattr(scheduler, "launch_incremental_group", interrupted_launch)
    with pytest.raises(KeyboardInterrupt):
        scheduler.run_initial_batch(batch)
    assert not scheduler.codec_slots_in_flight
    assert scheduler.outbox.qsize() == 1


def test_qwen3_tts_window_miss_degrades_the_cohort_to_left_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = windowed_scheduler(monkeypatch, miss_on_call=2)
    long = admit_reference_stream(
        scheduler,
        "long",
        torch.tensor([[10, 1], [20, 2], [30, 3], [40, 4]], dtype=torch.long),
        ref_code_len=3,
    )
    short = admit_reference_stream(
        scheduler,
        "short",
        torch.tensor([[50, 5], [60, 6], [70, 7], [80, 8]], dtype=torch.long),
        ref_code_len=3,
    )

    scheduler.run_initial_batch([("long", long), ("short", short)])

    assert len(runner.calls) == 2
    assert scheduler.outbox.empty()
    assert long.incremental_codec_fallback is True
    assert short.incremental_codec_fallback is True
    assert long.codec_slot is None
    assert short.codec_slot is None
    assert scheduler.codec_arena.active_slots() == 0
    assert scheduler.initial_queue.qsize() == 2
    assert scheduler.codec_state_stats()["left_context_fallbacks"] == 2


def test_qwen3_tts_windowed_cohorts_split_at_the_window_runner_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _, runner = windowed_scheduler(
        monkeypatch, widths=(1, 2, 4), bucket=2, cold_widths=(1, 2)
    )
    cold = scheduler.initial_incremental_decode_graphs

    def plan(fresh_frames: int, slot: int) -> IncrementalDecodePlan:
        return IncrementalDecodePlan(
            decoder_input=torch.zeros(1, 2, fresh_frames, dtype=torch.long),
            slot=slot,
            fresh_frames=fresh_frames,
            reference_trim_frames=fresh_frames - 1,
            generated_frames=1,
            emitted_generated_frames=0,
        )

    windowed = [(name, None, plan(7, slot)) for slot, name in enumerate("abc")]
    split = scheduler.split_incremental_group_for_graph(
        windowed, runner=cold, window_runner=runner
    )
    assert [[entry[0] for entry in group] for group in split] == [["a", "b"], ["c"]]

    direct = [(name, None, plan(2, slot)) for slot, name in enumerate("abc")]
    split = scheduler.split_incremental_group_for_graph(
        direct, runner=cold, window_runner=runner
    )
    assert [[entry[0] for entry in group] for group in split] == [["a", "b"], ["c"]]

    uncovered = [(name, None, plan(7, slot)) for slot, name in enumerate("abc")]
    runner.fresh_frames = (2, 4)
    assert scheduler.split_incremental_group_for_graph(
        uncovered, runner=cold, window_runner=runner
    ) == [uncovered]
    assert scheduler.split_incremental_group_for_graph(
        uncovered, runner=cold, window_runner=None
    ) == [uncovered]


class FakeTailRunner:
    def __init__(
        self,
        scheduler: Qwen3TTSStreamingVocoderScheduler,
        decoder: FakeIncrementalQwen3TTSDecoder,
        *,
        widths: tuple[int, ...],
        bucket: int,
        miss: bool = False,
    ) -> None:
        self.arena = scheduler.codec_arena
        self.decoder = decoder
        self.mode = "tail"
        self.enabled = True
        self.fresh_frames = widths
        self.batch_sizes = (bucket,)
        self.bucket = bucket
        self.emit_frames = 1
        self.tail_frames = decoder.tail_frames(1)
        self.miss = miss
        self.calls: list[tuple[tuple[int, ...], list[int], list[int]]] = []

    def largest_batch_bucket(self) -> int:
        return self.bucket

    def stats(self) -> dict[str, bool]:
        return {"enabled": True}

    def decode_slots(
        self, codes: torch.Tensor, slots: list[int], valid_frames: list[int]
    ) -> torch.Tensor | None:
        self.calls.append((tuple(codes.shape), list(slots), list(valid_frames)))
        if self.miss:
            return None
        else:
            pass
        state = self.arena.gather(list(slots))
        waveform = self.decoder.decode_tail(
            codes, torch.tensor(valid_frames), state, self.emit_frames
        )
        self.arena.scatter(list(slots), state)
        return waveform


def test_qwen3_tts_reference_first_chunks_of_different_widths_share_tail_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, incremental, window = windowed_scheduler(
        monkeypatch, widths=(1, 2, 4, 8)
    )
    tail = FakeTailRunner(scheduler, incremental, widths=(4, 6), bucket=2)
    scheduler.initial_tail_decode_graphs = tail
    first = admit_reference_stream(
        scheduler,
        "first",
        torch.tensor([[10, 1], [20, 2], [30, 3], [40, 4]], dtype=torch.long),
        ref_code_len=3,
    )
    second = admit_reference_stream(
        scheduler,
        "second",
        torch.tensor([[50, 5], [60, 6], [70, 7]], dtype=torch.long),
        ref_code_len=2,
    )
    third = admit_reference_stream(
        scheduler,
        "third",
        torch.tensor([[80, 8], [90, 9]], dtype=torch.long),
        ref_code_len=1,
    )
    wide = admit_reference_stream(
        scheduler,
        "wide",
        torch.arange(100, 180, 10).repeat_interleave(2).view(8, 2),
        ref_code_len=7,
    )

    scheduler.run_initial_batch(
        [("first", first), ("second", second), ("third", third), ("wide", wide)]
    )

    assert tail.calls == [
        ((2, 2, 4), [first.codec_slot, second.codec_slot], [4, 3]),
        ((1, 2, 2), [third.codec_slot], [2]),
    ]
    assert incremental.decode_inputs[0][:, 0].tolist() == [
        [10, 20, 30, 40],
        [50, 60, 70, 0],
    ]
    assert window.calls == [((1, 2, 8), [wide.codec_slot])]
    messages = {}
    while not scheduler.outbox.empty():
        message = scheduler.outbox.get_nowait()
        messages[message.request_id] = message
    assert chunk_samples(messages["first"]) == [40.0] * 4
    assert chunk_samples(messages["second"]) == [70.0] * 4
    assert chunk_samples(messages["third"]) == [90.0] * 4
    assert chunk_samples(messages["wide"]) == [170.0] * 4
    positions = scheduler.codec_arena.storage.frame_positions
    for state, width in ((first, 4), (second, 3), (third, 2), (wide, 8)):
        assert int(positions[state.codec_slot]) == width
        assert state.codec_frame_position == width
        assert state.emitted_generated_frames == 1


def test_qwen3_tts_tail_miss_degrades_the_cohort_to_left_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, incremental, _ = windowed_scheduler(monkeypatch)
    scheduler.initial_tail_decode_graphs = FakeTailRunner(
        scheduler, incremental, widths=(4,), bucket=2, miss=True
    )
    first = admit_reference_stream(
        scheduler,
        "first",
        torch.tensor([[10, 1], [20, 2], [30, 3], [40, 4]], dtype=torch.long),
        ref_code_len=3,
    )
    second = admit_reference_stream(
        scheduler,
        "second",
        torch.tensor([[50, 5], [60, 6], [70, 7]], dtype=torch.long),
        ref_code_len=2,
    )

    scheduler.run_initial_batch([("first", first), ("second", second)])

    assert scheduler.outbox.empty()
    assert first.incremental_codec_fallback is True
    assert second.incremental_codec_fallback is True
    assert first.codec_slot is None and second.codec_slot is None
    assert scheduler.codec_arena.active_slots() == 0
    assert scheduler.initial_queue.qsize() == 2
    assert scheduler.codec_state_stats()["left_context_fallbacks"] == 2


def test_qwen3_tts_stateful_codec_uses_reference_once_then_fresh_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, incremental = stateful_qwen3_tts_scheduler(monkeypatch)
    state = scheduler.create_stream_state("request")
    state.ref_frames = 2
    state.code_chunks.append(
        torch.tensor([[10, 1], [20, 2], [30, 3]], dtype=torch.long)
    )
    state.total_frames = 3

    first = scheduler.decode_delta("request", state, is_final=False)
    state.code_chunks.append(torch.tensor([[40, 4], [50, 5]], dtype=torch.long))
    state.total_frames = 5
    second = scheduler.decode_delta("request", state, is_final=False)

    # Note (Qihao Liu): enabling the stateful Codec keeps the async workers;
    # only deterministic inference forces synchronous decoding.
    assert scheduler.async_decode is True
    assert scheduler.initial_decode_graphs.enabled is False
    assert first is not None
    assert first.tolist() == [30.0] * 4
    assert second is not None
    assert second.tolist() == [40.0] * 4 + [50.0] * 4
    assert [tuple(item.shape) for item in incremental.decode_inputs] == [
        (1, 2, 3),
        (1, 2, 2),
    ]
    assert state.incremental_codec_state is not None
    assert state.incremental_codec_state.frame_position == 5
    assert state.emitted_generated_frames == 3
    assert state.pruned_frames == 3


def test_qwen3_tts_stateful_codec_failure_falls_back_without_committing_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, incremental = stateful_qwen3_tts_scheduler(
        monkeypatch, fail_on_call=2, stream_followup_stride=1
    )
    state = scheduler.create_stream_state("request")
    state.code_chunks.append(torch.tensor([[10, 1]], dtype=torch.long))
    state.total_frames = 1
    first = scheduler.decode_delta("request", state, is_final=False)
    state.code_chunks.append(torch.tensor([[20, 2]], dtype=torch.long))
    state.total_frames = 2

    second = scheduler.decode_delta("request", state, is_final=False)

    assert first is not None
    assert first.tolist() == [10.0] * 4
    assert second is not None
    assert second.tolist() == [20.0] * 4
    assert state.incremental_codec_fallback is True
    assert state.incremental_codec_state is not None
    assert state.incremental_codec_state.frame_position == 1
    assert state.emitted_generated_frames == 2
    assert len(incremental.decode_inputs) == 2
    assert len(scheduler.decoder.decode_inputs) == 1

    state.code_chunks.append(torch.tensor([[30, 3]], dtype=torch.long))
    state.total_frames = 3
    third = scheduler.decode_delta("request", state, is_final=True)

    assert third is not None
    assert third.tolist() == [30.0] * 4
    assert len(incremental.decode_inputs) == 2


def test_qwen3_tts_stateful_codec_terminal_without_fresh_frames_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, incremental = stateful_qwen3_tts_scheduler(monkeypatch)
    state = scheduler.create_stream_state("request")
    state.code_chunks.append(torch.tensor([[10, 1]], dtype=torch.long))
    state.total_frames = 1

    delta = scheduler.decode_delta("request", state, is_final=True)
    terminal = scheduler.decode_delta("request", state, is_final=True)

    assert delta is not None
    assert delta.numel() == scheduler.samples_per_frame
    assert terminal is None
    assert len(incremental.decode_inputs) == 1


class FakeDecodeStream:
    """Stand-in for the decode CUDA stream; logs waits and syncs."""

    def __init__(
        self, events: list[str], *, sync_error: BaseException | None = None
    ) -> None:
        self.events = events
        self.sync_error = sync_error

    def wait_stream(self, stream) -> None:
        self.events.append("wait")

    def synchronize(self) -> None:
        self.events.append("stream_synchronize")
        if self.sync_error is not None:
            raise self.sync_error


class FakeCudaEvent:
    """Stand-in for torch.cuda.Event with injectable record/sync failures."""

    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.record_error: BaseException | None = None
        self.sync_error: BaseException | None = None

    def record(self, stream) -> None:
        self.events.append("record")
        if self.record_error is not None:
            raise self.record_error

    def synchronize(self) -> None:
        self.events.append("event_synchronize")
        if self.sync_error is not None:
            raise self.sync_error


class FakeCudaGraph:
    """Stand-in for torch.cuda.CUDAGraph that counts replays."""

    def __init__(self) -> None:
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1


def fake_allocate_pinned(numel: int, dtype: torch.dtype) -> torch.Tensor:
    # Mirror the real allocator: an ordinary (non-inference) tensor even when
    # the slot grows under torch.inference_mode(), just not pinned.
    with torch.inference_mode(False):
        return torch.empty(numel, dtype=dtype)


def force_pinned_cpu_decode(
    scheduler: Qwen3TTSStreamingVocoderScheduler,
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
) -> list[FakeCudaEvent]:
    """Route a CPU scheduler through the pinned async path with device stand-ins.

    Returns the list of events created through the device module so tests can
    assert event reuse.
    """
    created: list[FakeCudaEvent] = []

    class StreamContext:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, traceback):
            return False

    def make_event(
        device: torch.device | None = None, *, blocking: bool = False
    ) -> FakeCudaEvent:
        event = FakeCudaEvent(events)
        created.append(event)
        return event

    monkeypatch.setattr(
        scheduler,
        "device_module",
        SimpleNamespace(
            current_stream=lambda device: object(),
            stream=lambda stream: StreamContext(),
            set_stream=lambda stream: None,
            Event=make_event,
        ),
    )
    monkeypatch.setattr(cuda_staging, "new_device_event", make_event)
    monkeypatch.setattr(cuda_staging, "allocate_pinned", fake_allocate_pinned)
    scheduler.pinned_staging_disabled = False
    return created


def qwen3_tts_single_frame_plan(code: int) -> Qwen3TTSDecodePlan:
    return Qwen3TTSDecodePlan(
        decoder_input=torch.tensor([[[code]]], dtype=torch.long),
        absolute_emitted_frames=0,
        generated_frames=1,
        window_start=0,
        emitted_generated_frames=0,
    )


def qwen3_tts_two_frame_plan(
    scheduler: Qwen3TTSStreamingVocoderScheduler,
) -> Qwen3TTSDecodePlan:
    state = scheduler.create_stream_state("request")
    state.code_chunks.append(torch.ones((2, 2), dtype=torch.long))
    state.total_frames = 2
    plan = scheduler.build_decode_plan(state, is_final=True)
    assert plan is not None
    return plan


def test_qwen3_tts_initial_decode_graphs_noop_on_cpu() -> None:
    decoder = FakeQwen3TTSDecoder()
    graphs = Qwen3TTSInitialDecodeGraphs(
        decoder,
        device=torch.device("cpu"),
        num_quantizers=2,
        input_frames=17,
    )

    graphs.capture()

    assert graphs.decode(torch.zeros((1, 2, 17), dtype=torch.long)) is None
    assert decoder.decode_inputs == []


def test_qwen3_tts_decode_graphs_key_by_frames_and_batch_bucket() -> None:
    decoder = FakeQwen3TTSDecoder()
    graphs = Qwen3TTSInitialDecodeGraphs(
        decoder,
        device=torch.device("cpu"),
        num_quantizers=2,
        input_frames=(24, 32, 24),
        batch_sizes=(4, 1),
    )

    assert graphs.input_frames == (24, 32)
    assert graphs.batch_sizes == (1, 4)
    graphs.capture()
    assert graphs.decode(torch.zeros((1, 2, 24), dtype=torch.long)) is None


@pytest.mark.parametrize("input_frames,pad_frames", [(24, False), (17, True)])
def test_qwen3_tts_decode_graphs_replay_pads_batch_and_slices_output(
    input_frames: int, pad_frames: bool
) -> None:
    decoder = FakeQwen3TTSDecoder()
    graphs = Qwen3TTSInitialDecodeGraphs(
        decoder,
        device=torch.device("cpu"),
        num_quantizers=2,
        input_frames=(24, 32),
        batch_sizes=(1, 4),
        pad_frames=pad_frames,
    )
    for frames, batch in ((24, 1), (24, 4), (32, 1)):
        graphs.graphs[(frames, batch)] = FakeCudaGraph()
        graphs.inputs[(frames, batch)] = torch.full(
            (batch, 2, frames), -1, dtype=torch.long
        )
        graphs.outputs[(frames, batch)] = torch.arange(
            batch * frames * 4, dtype=torch.float32
        ).view(batch, 1, frames * 4)

    codes = (
        torch.arange(3 * 2 * input_frames, dtype=torch.long).view(3, 2, input_frames)
        + 1
    )
    waveform = graphs.decode(codes)

    assert graphs.graphs[(24, 4)].replays == 1
    assert graphs.graphs[(24, 1)].replays == 0
    assert graphs.graphs[(32, 1)].replays == 0
    static_input = graphs.inputs[(24, 4)]
    assert torch.equal(static_input[:3, :, :input_frames], codes)
    assert torch.count_nonzero(static_input[:3, :, input_frames:]) == 0
    assert torch.equal(static_input[3], torch.zeros((2, 24), dtype=torch.long))
    assert waveform is not None
    assert waveform.shape == (3, 1, input_frames * 4)
    assert torch.equal(waveform, graphs.outputs[(24, 4)][:3, :, : input_frames * 4])
    assert (
        waveform.untyped_storage().data_ptr()
        != graphs.outputs[(24, 4)].untyped_storage().data_ptr()
    )

    waveform = graphs.decode(torch.ones((1, 2, 32), dtype=torch.long))
    assert waveform is not None
    assert waveform.shape == (1, 1, 128)
    assert graphs.graphs[(32, 1)].replays == 1
    assert graphs.graphs[(24, 4)].replays == 1

    assert graphs.decode(torch.zeros((3, 2, 32), dtype=torch.long)) is None
    assert graphs.decode(torch.zeros((5, 2, 24), dtype=torch.long)) is None
    assert graphs.decode(torch.zeros((1, 2, 33), dtype=torch.long)) is None
    if not pad_frames:
        assert graphs.decode(torch.zeros((1, 2, 20), dtype=torch.long)) is None
    else:
        pass
    assert graphs.decode(torch.zeros((1, 3, 24), dtype=torch.long)) is None
    assert graphs.decode(torch.zeros((2, 24), dtype=torch.long)) is None
    assert graphs.graphs[(24, 4)].replays == 1
    assert graphs.graphs[(32, 1)].replays == 1
    assert decoder.decode_inputs == []


def test_qwen3_tts_streaming_vocoder_followup_graphs_can_be_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Followup capture can be disabled independently of initial capture."""
    enabled_requests_by_graph_holder_id: dict[int, bool] = {}
    holder_cls = qwen3_streaming_vocoder.Qwen3TTSInitialDecodeGraphs

    def recording_holder(*args, enabled: bool, **kwargs):
        graph_holder = holder_cls(*args, enabled=enabled, **kwargs)
        enabled_requests_by_graph_holder_id[id(graph_holder)] = enabled
        return graph_holder

    monkeypatch.setattr(
        qwen3_streaming_vocoder, "Qwen3TTSInitialDecodeGraphs", recording_holder
    )
    tokenizer = FakeQwen3TTSSpeechTokenizer()
    tokenizer.model.config = SimpleNamespace(num_quantizers=2)
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cpu",
        followup_cuda_graph=False,
    )

    assert scheduler.followup_decode_graphs.enabled is False
    assert scheduler.initial_decode_graphs is not scheduler.followup_decode_graphs
    assert (
        enabled_requests_by_graph_holder_id[id(scheduler.initial_decode_graphs)] is True
    )
    assert all(
        enabled_requests_by_graph_holder_id[id(graph_holder)] is False
        for graph_holder in scheduler.followup_graph_holders
    )


def test_qwen3_tts_vocoder_warms_graphs_before_serving_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        async_decode=True,
    )
    captures: list[str] = []
    monkeypatch.setattr(
        scheduler.initial_decode_graphs,
        "capture",
        lambda: captures.append("initial"),
    )
    monkeypatch.setattr(
        scheduler.followup_decode_graphs,
        "capture",
        lambda: captures.append("followup"),
    )

    scheduler.warmup_now()
    scheduler.on_serving_start()
    try:
        assert captures == ["initial", "followup"]
    finally:
        scheduler.stop()


def test_qwen3_tts_vocoder_workers_have_distinct_native_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_names = {"tts-voc-init", "tts-voc-fup-0", "tts-voc-fup-1"}
    worker_names: Queue[tuple[str, str]] = Queue()
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(), device="cpu", async_decode=True
    )
    activate_worker = scheduler.activate_decode_worker

    def record_worker_name(stream: torch.Stream | None) -> None:
        activate_worker(stream)
        worker = threading.current_thread()
        if sys.platform == "linux":
            native_name = (
                Path(f"/proc/self/task/{worker.native_id}/comm").read_text().strip()
            )
        else:
            native_name = worker.name
        worker_names.put((worker.name, native_name))

    monkeypatch.setattr(scheduler, "activate_decode_worker", record_worker_name)

    scheduler.on_serving_start()
    try:
        observed_names = [
            worker_names.get(timeout=5.0) for _ in range(len(expected_names))
        ]
    finally:
        scheduler.stop()

    assert {name for name, _ in observed_names} == expected_names
    assert {native_name for _, native_name in observed_names} == expected_names


def test_qwen3_tts_async_vocoder_ingests_queued_chunks_as_one_batch() -> None:
    """Every stream the batch made due is queued once, and a bad chunk fails only its own request."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        async_decode=True,
        initial_chunk_frames=2,
    )
    # The workers are not started, so the queued decodes stay readable.
    scheduler.initial_worker = threading.current_thread()
    request_ids = ("ready", "invalid", "early")
    for request_id in request_ids:
        payload = make_payload(inputs="target", params={"stream": True})
        payload.request_id = request_id
        scheduler.handle_streaming_new_request(request_id, payload)

    def message(request_id: str, chunk_id: int, code: int) -> IncomingMessage:
        return IncomingMessage(
            request_id=request_id,
            type="stream_chunk",
            data=qwen3_tts_stream_item(
                torch.full((2,), code, dtype=torch.long),
                chunk_id=chunk_id,
                ref_code_len=0 if chunk_id == 0 else None,
            ),
        )

    scheduler.handle_stream_chunk_batch(
        [
            message("ready", 0, 1),
            message("invalid", 0, 2048),
            message("early", 0, 3),
            message("ready", 1, 2),
            message("ready", 2, 3),
        ]
    )

    assert scheduler.can_batch_stream_chunks
    queued = [
        scheduler.initial_queue.get_nowait()
        for _ in range(scheduler.initial_queue.qsize())
    ]
    assert [request_id for request_id, _ in queued] == ["ready"]
    assert set(scheduler.stream_states) == {"ready", "early"}
    failures = [scheduler.outbox.get_nowait() for _ in range(scheduler.outbox.qsize())]
    assert [(failure.request_id, failure.type) for failure in failures] == [
        ("invalid", "error")
    ]


def test_qwen3_tts_deterministic_streaming_vocoder_decodes_each_plan_at_b1() -> None:
    """Match each streaming row to its independent batch-one decode."""
    tokenizer = FakeQwen3TTSSpeechTokenizer()
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cpu",
        enable_deterministic_inference=True,
    )
    plans = [
        Qwen3TTSDecodePlan(
            decoder_input=torch.full((1, 2, 3), value, dtype=torch.long),
            absolute_emitted_frames=0,
            generated_frames=3,
            window_start=0,
            emitted_generated_frames=0,
        )
        for value in (1, 2, 3)
    ]

    deltas = scheduler.launch_decode_plans(plans, stream=None).resolve()

    assert [tuple(item.shape) for item in tokenizer.model.decoder.decode_inputs] == [
        (1, 2, 3),
        (1, 2, 3),
        (1, 2, 3),
    ]
    assert [item.tolist() for item in deltas] == [
        [float(value)] * 12 for value in (1, 2, 3)
    ]
    assert scheduler.initial_decode_graphs.batch_sizes == (1,)


def test_qwen3_tts_deterministic_vocoder_decodes_each_payload_at_b1() -> None:
    """Match each non-streaming row to its independent batch-one decode."""
    decode_batch_sizes = []

    class Tokenizer(FakeQwen3TTSSpeechTokenizer):
        def decode(self, encoded):
            decode_batch_sizes.append(len(encoded))
            return super().decode(encoded)

    scheduler = Qwen3TTSStreamingVocoderScheduler(
        Tokenizer(),
        device="cpu",
        enable_deterministic_inference=True,
    )
    payloads = []
    for index in range(3):
        payload = make_payload(inputs=str(index))
        payload.data = Qwen3TTSState(
            audio_codes=torch.tensor([[index + 1, index + 2]]),
        ).to_dict()
        payloads.append(payload)

    results = asyncio.run(scheduler.vocode_payloads(payloads))

    assert decode_batch_sizes == [1, 1, 1]
    assert [
        np.frombuffer(result.data["audio_waveform"], dtype=np.float32).tolist()
        for result in results
    ] == [
        [1.0] * 4,
        [2.0] * 4,
        [3.0] * 4,
    ]


@pytest.mark.parametrize("frame_lengths", [(3,), (2, 3), (1, 2, 3), (1, 2, 3, 2)])
def test_qwen3_tts_whole_utterance_graph_keeps_waveform_and_reference_trim(
    frame_lengths: tuple[int, ...],
) -> None:
    tokenizer = FakeQwen3TTSSpeechTokenizer()
    tokenizer.model.decode_upsample_rate = tokenizer.model.decoder.total_upsample
    tokenizer.model.config = SimpleNamespace(
        decoder_config=SimpleNamespace(num_quantizers=2)
    )
    scheduler = Qwen3TTSStreamingVocoderScheduler(tokenizer, device="cpu")
    payloads = []
    for index, frames in enumerate(frame_lengths):
        payload = make_payload(inputs=str(index))
        payload.data = Qwen3TTSState(
            audio_codes=torch.arange(frames * 2).view(frames, 2) + index,
            ref_code_len=1 if frames > 1 else 0,
        ).to_dict()
        payloads.append(payload)
    graph_payloads = [
        StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data=dict(payload.data),
        )
        for payload in payloads
    ]
    expected = asyncio.run(scheduler.vocode_payloads(payloads))
    shape = (max(frame_lengths), len(frame_lengths))
    graph = scheduler.full_decode_graphs
    static_input = torch.zeros(
        (len(frame_lengths), 2, max(frame_lengths)), dtype=torch.long
    )
    static_output = torch.zeros((len(frame_lengths), 1, max(frame_lengths) * 4))

    class Replay:
        def replay(self) -> None:
            static_output.copy_(tokenizer.model.decoder(static_input))

    graph.graphs[shape] = Replay()
    graph.inputs[shape] = static_input
    graph.outputs[shape] = static_output
    actual = asyncio.run(scheduler.vocode_payloads(graph_payloads))
    assert [result.data["audio_waveform"] for result in actual] == [
        result.data["audio_waveform"] for result in expected
    ]
    assert all(result.data["sample_rate"] == 24000 for result in actual)
    static_output.fill_(-100)
    assert [result.data["audio_waveform"] for result in actual] == [
        result.data["audio_waveform"] for result in expected
    ]


@pytest.mark.parametrize("request_count,frames", [(5, 2), (1, 257), (2, 2)])
def test_qwen3_tts_whole_utterance_graph_miss_keeps_tokenizer_fallback(
    request_count: int,
    frames: int,
) -> None:
    tokenizer = FakeQwen3TTSSpeechTokenizer()
    scheduler = Qwen3TTSStreamingVocoderScheduler(tokenizer, device="cpu")
    payloads = []
    for index in range(request_count):
        payload = make_payload(inputs=str(index))
        payload.data = Qwen3TTSState(
            audio_codes=torch.full((frames, 2), index + 1),
        ).to_dict()
        payloads.append(payload)
    results = asyncio.run(scheduler.vocode_payloads(payloads))
    assert len(results) == request_count
    assert [
        np.frombuffer(result.data["audio_waveform"], dtype=np.float32).tolist()
        for result in results
    ] == [[float(index + 1)] * (frames * 4) for index in range(request_count)]


def test_qwen3_tts_vocoder_deterministic_mode_keeps_one_followup_worker() -> None:
    """Deterministic byte identity is qualified against serialized decoding."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        followup_worker_count=4,
        enable_deterministic_inference=True,
    )

    assert scheduler.followup_worker_count == 1
    assert len(scheduler.followup_graph_holders) == 1

    parallel = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        followup_worker_count=4,
    )
    assert parallel.followup_worker_count == 4


def test_qwen3_tts_vocoder_serializes_followup_batch_collection() -> None:
    """One collector at a time, so workers do not split a batch in half."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        followup_worker_count=2,
    )

    held = threading.Event()
    released = threading.Event()

    def blocking_collect(**kwargs):
        held.set()
        released.wait(5)
        return None

    scheduler.collect_followup_batch = blocking_collect
    first = threading.Thread(target=scheduler.run_followup_worker, args=(0,))
    first.start()
    assert held.wait(5)

    # The second worker must not enter collection while the first holds it.
    assert scheduler.followup_collect_lock.locked()
    second_entered = scheduler.followup_collect_lock.acquire(timeout=0.2)
    assert not second_entered

    released.set()
    first.join(5)
    assert not first.is_alive()


def test_qwen3_tts_streaming_vocoder_default_chunk_ramp() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    left = scheduler.stream_left_context_frames

    # Shipped ramp is 1 -> 2 -> 4 before the steady stride, so first audio
    # leaves after a single AR step.
    assert scheduler.create_stream_state("request").initial_chunk_frames == 1
    assert scheduler.followup_stride_ramp == (2, 4)
    # Drive the real stride selection instead of re-deriving it: the shipped
    # ramp has to be cursored like a configured one, otherwise the legacy
    # branch runs 1, 2, 8 and the third window is never captured.
    state = scheduler.create_stream_state("request")
    strides, emitted = [], 0
    for index in range(6):
        stride = (
            state.initial_chunk_frames
            if index == 0
            else scheduler.next_followup_stride(state)
        )
        strides.append(stride)
        emitted += stride
        state.emitted_generated_frames = emitted
        state.decoded_chunks = index + 1
    assert strides == [1, 2, 4, 8, 8, 8]

    captured = set(scheduler.initial_decode_graphs.input_frames)
    windows, emitted = [], 0
    for stride in strides:
        generated = emitted + stride
        windows.append(generated - max(0, emitted - left))
        emitted = generated
    assert not set(windows) - captured, (
        f"uncaptured decode windows {sorted(set(windows) - captured)} "
        f"for schedule {strides}"
    )
    assert scheduler.followup_decode_graphs.input_frames == (
        scheduler.initial_decode_graphs.input_frames
    )


def test_qwen3_tts_stream_initial_followup_stride_keeps_legacy_first_chunk() -> None:
    """Setting only the follow-up stride must not inherit the ramp's first chunk."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        stream_initial_followup_stride=4,
    )

    assert scheduler.create_stream_state("request").initial_chunk_frames == 8
    assert scheduler.followup_stride_ramp == (4,)
    assert scheduler.chunk_ramp_configured is False


def test_qwen3_tts_explicit_initial_chunk_frames_keeps_legacy_ramp() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        initial_chunk_frames=8,
    )

    left = scheduler.stream_left_context_frames
    assert scheduler.create_stream_state("request").initial_chunk_frames == 8
    assert scheduler.followup_stride_ramp == (8,)

    # Replay the real window arithmetic rather than restating the formula. A
    # suppressed stream runs a 9-frame first chunk, and CustomVoice carries no
    # reference codes, so its first window is 9 rather than left + 9.
    captured = set(scheduler.initial_decode_graphs.input_frames)

    def windows(ref_frames: int, first_chunk: int) -> list[int]:
        emitted, out = 0, []
        for index in range(6):
            stride = first_chunk if index == 0 else 8
            generated = emitted + stride
            out.append((ref_frames + generated) - max(0, ref_frames + emitted - left))
            emitted = generated
        return out

    for ref_frames, first_chunk in ((0, 8), (0, 9), (120, 8), (120, 9)):
        produced = windows(ref_frames, first_chunk)
        assert not set(produced) - captured, (
            f"uncaptured windows for ref={ref_frames} first={first_chunk}: "
            f"{sorted(set(produced) - captured)}"
        )
    assert 9 in captured
    assert scheduler.followup_decode_graphs.input_frames == (
        scheduler.initial_decode_graphs.input_frames
    )


def qwen3_tts_stream_item(
    codes: torch.Tensor,
    *,
    chunk_id: int,
    ref_code_len: int | None = None,
    initial_codec_chunk_frames: int | None = None,
) -> StreamItem:
    metadata: dict[str, object] = {
        "modality": "audio_codes",
        "stream": True,
        "num_quantizers": int(codes.shape[-1]),
    }
    if ref_code_len is not None:
        metadata["ref_code_len"] = ref_code_len
    if initial_codec_chunk_frames is not None:
        metadata["initial_codec_chunk_frames"] = initial_codec_chunk_frames
    else:
        pass
    return StreamItem(
        chunk_id=chunk_id,
        data=codes,
        from_stage="tts_engine",
        metadata=metadata,
    )


def test_qwen3_tts_initial_chunk_override_is_message_order_independent() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        stream_stride=16,
    )
    payload = make_payload(
        inputs="target",
        params={"stream": True, "initial_codec_chunk_frames": 32},
    )
    payload.request_id = "payload-first"
    scheduler.handle_streaming_new_request(payload.request_id, payload)
    for request_id in ("payload-first", "chunk-first"):
        scheduler.handle_stream_chunk(
            request_id,
            qwen3_tts_stream_item(
                torch.ones((1, 2), dtype=torch.long),
                chunk_id=0,
                ref_code_len=0,
                initial_codec_chunk_frames=32,
            ),
        )

    assert scheduler.stream_states["payload-first"].initial_chunk_frames == 16
    assert scheduler.stream_states["chunk-first"].initial_chunk_frames == 16


def test_qwen3_tts_configured_initial_chunk_is_message_order_independent() -> None:
    """A payload landing before the first chunk clamped the configured first chunk width to the stride, while a stream whose chunk landed first kept the configured width, so the first chunk size depended on message order."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        initial_chunk_frames=6,
        stream_stride=4,
    )
    payload = make_payload(inputs="target", params={"stream": True})
    payload.request_id = "payload-first"
    scheduler.handle_streaming_new_request(payload.request_id, payload)
    scheduler.handle_stream_chunk(
        "chunk-first",
        qwen3_tts_stream_item(
            torch.ones((1, 2), dtype=torch.long), chunk_id=0, ref_code_len=0
        ),
    )

    assert scheduler.stream_states["payload-first"].initial_chunk_frames == 6
    assert scheduler.stream_states["chunk-first"].initial_chunk_frames == 6


def test_qwen3_tts_streaming_vocoder_keeps_codec_chunks_on_source_device() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    state = scheduler.create_stream_state("request")
    state.num_quantizers = 2
    transfers: list[dict[str, object]] = []

    class DeviceTrackingCodes:
        dtype = torch.int32

        def to(self, **kwargs):
            transfers.append(kwargs)
            return torch.ones((1, 2), dtype=torch.long)

    scheduler.validate_chunk("request", state, DeviceTrackingCodes())

    assert transfers == [{"dtype": torch.long}]


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_qwen3_tts_streaming_vocoder_avoids_accelerator_value_sync(
    device_type: str,
) -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    state = scheduler.create_stream_state("request")
    state.num_quantizers = 2

    class AcceleratorChunk:
        ndim = 2
        shape = (1, 2)
        dtype = torch.long
        device = SimpleNamespace(type=device_type)

        def numpy(self):
            raise AssertionError("accelerator codec validation must not read here")

    chunk = AcceleratorChunk()

    assert scheduler.validate_chunk("request", state, chunk) is chunk


def test_qwen3_tts_decode_plan_waits_for_the_talker_chunk_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Planning orders the worker's stream after the newest chunk's event only."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    state = scheduler.create_stream_state("request")
    state.code_chunks.append(torch.ones((1, 2), dtype=torch.long))
    state.total_frames = 1
    ready = object()
    state.codes_ready = ready

    waited: list[object] = []

    class WorkerStream:
        def wait_event(self, event):
            waited.append(event)

    worker_stream = WorkerStream()
    monkeypatch.setattr(
        scheduler,
        "device_module",
        SimpleNamespace(current_stream=lambda device: worker_stream),
    )
    plan = scheduler.build_decode_plan(state, is_final=True)
    assert plan is not None
    assert waited == [ready]
    # note (luojiaxuan): the plan keeps every retained chunk alive until it is
    # committed, so the talker cannot reuse their storage under a queued read.
    assert plan.chunks == tuple(state.code_chunks)

    state.codes_ready = None
    waited.clear()
    assert scheduler.build_decode_plan(state, is_final=True) is not None
    assert waited == []


def test_qwen3_tts_ingest_keeps_the_newest_chunk_event() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    state = scheduler.create_stream_state("request")
    state.num_quantizers = 2
    first, second = object(), object()
    scheduler.latch_stream_contract(
        "request",
        state,
        {"num_quantizers": 2, "codes_ready_event": first},
        origin="stream metadata",
    )
    scheduler.ingest("request", state, torch.ones((1, 2), dtype=torch.long))
    assert state.codes_ready is first
    scheduler.latch_stream_contract(
        "request",
        state,
        {"num_quantizers": 2, "codes_ready_event": second},
        origin="stream metadata",
    )
    scheduler.ingest("request", state, torch.ones((1, 2), dtype=torch.long))
    assert state.codes_ready is second
    scheduler.latch_stream_contract(
        "request", state, {"num_quantizers": 2}, origin="stream metadata"
    )
    scheduler.ingest("request", state, torch.ones((1, 2), dtype=torch.long))
    assert state.codes_ready is None


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_ingest_joins_frames_after_a_first_chunk_on_the_gpu() -> None:
    """A stream decodes its first chunk from the GPU and joins the later frames on the host."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(), device="cuda"
    )
    state = scheduler.create_stream_state("request")
    first_chunk = torch.tensor([[1, 2], [3, 4]])
    for codes, metadata in (
        (first_chunk.cuda(), {"num_quantizers": 2, "ref_code_len": 1}),
        (
            torch.tensor([[5, 6]]),
            {"num_quantizers": 2, "first_chunk_on_host": first_chunk},
        ),
    ):
        scheduler.latch_stream_contract("request", state, metadata, origin="metadata")
        scheduler.ingest("request", state, codes)
        plan = scheduler.build_decode_plan(state, is_final=True)
        assert plan is not None
        assert plan.decoder_input.device == codes.device

    assert plan.decoder_input.tolist() == [[[1, 3, 5], [2, 4, 6]]]
    joined = scheduler.join_decoder_inputs(
        [plan.decoder_input, plan.decoder_input.cuda()]
    )
    assert joined.is_cuda
    assert joined[0].tolist() == joined[1].tolist()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_ingest_records_readiness_for_a_device_chunk_without_an_event() -> (
    None
):
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    state = scheduler.create_stream_state("request")
    state.num_quantizers = 2
    scheduler.latch_stream_contract(
        "request", state, {"num_quantizers": 2}, origin="stream metadata"
    )
    producer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        codes = torch.ones((1, 2), dtype=torch.long, device="cuda")
    torch.cuda.current_stream().wait_stream(producer)

    scheduler.ingest("request", state, codes)

    assert isinstance(state.codes_ready, torch.cuda.Event)
    worker = torch.cuda.Stream()
    worker.wait_event(state.codes_ready)
    worker.synchronize()
    assert state.codes_ready.query()
    assert state.code_chunks == [codes]


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_worker_plan_reads_a_device_chunk_after_the_producer_wrote_it() -> (
    None
):
    """A worker stream must see the producer's finished write, not the memory it
    found before that write landed. The producer's write is held back on its own
    stream, the ingesting stream is ordered after the producer the way the CUDA
    IPC import orders it, and the plan is built on a separate worker stream."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cuda",
        enable_stateful_codec_decoder=False,
    )
    state = scheduler.create_stream_state("request")
    state.num_quantizers = 2
    scheduler.latch_stream_contract(
        "request", state, {"num_quantizers": 2}, origin="stream metadata"
    )
    codes = torch.full((4, 2), 4095, dtype=torch.long, device="cuda")
    torch.cuda.synchronize()
    producer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        torch.cuda._sleep(400_000_000)  # noqa: leading-underscore  # upstream name
        codes.fill_(7)
    torch.cuda.current_stream().wait_stream(producer)

    scheduler.ingest("request", state, codes)
    worker = torch.cuda.Stream()
    with torch.cuda.stream(worker):
        plan = scheduler.build_decode_plan(state, is_final=True)
    worker.synchronize()

    assert plan is not None
    assert plan.decoder_input.shape == (1, 2, 4)
    assert plan.decoder_input.eq(7).all().item()


def test_qwen3_tts_pageable_fallback_syncs_with_empty_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty .cpu() copies enqueue no D2H work, so fallback synchronizes explicitly."""

    class ShortDecoder(FakeQwen3TTSDecoder):
        def chunked_decode(self, codes: torch.Tensor) -> torch.Tensor:
            return torch.zeros((codes.shape[0], 1, 8), dtype=torch.float32)

    tokenizer = FakeQwen3TTSSpeechTokenizer()
    tokenizer.model.decoder = ShortDecoder()
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cpu",
    )
    state = scheduler.create_stream_state("request")
    state.num_quantizers = 2
    state.code_chunks.append(torch.ones((5, 2), dtype=torch.long))
    state.total_frames = 5
    state.emitted_generated_frames = 4
    state.next_decode_generated_frames = 5
    plan = scheduler.build_decode_plan(state, is_final=True)
    assert plan is not None

    events: list[str] = []

    class DecodeStream:
        def wait_stream(self, stream):
            events.append("wait")

        def synchronize(self):
            events.append("stream_synchronize")

    class StreamContext:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, traceback):
            return False

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: object())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: StreamContext())

    handle = scheduler.launch_decode_plans([plan], stream=DecodeStream())

    assert (
        "stream_synchronize" in events
    ), "all-empty batch must wait for the decode stream"
    assert handle.slot is None
    delta = handle.resolve()[0]
    assert delta.numel() == 0
    with pytest.raises(RuntimeError, match="empty delta"):
        scheduler.commit_decode_plan(state, plan, delta)


def test_qwen3_tts_decode_launch_defers_resolve_to_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Launch records the slot event on the worker's own stream; resolve() waits on it."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    state = scheduler.create_stream_state("request")
    state.code_chunks.append(torch.ones((2, 2), dtype=torch.long))
    state.total_frames = 2
    plan = scheduler.build_decode_plan(state, is_final=True)
    assert plan is not None

    events: list[str] = []
    created = force_pinned_cpu_decode(scheduler, monkeypatch, events)
    stream = FakeDecodeStream(events)
    slot = scheduler.thread_decode_slot()

    handle = scheduler.launch_decode_plans([plan], stream=stream)

    assert events == ["record"], events
    assert handle.slot is slot and slot.busy, "a pending handle owns the slot"
    assert (
        handle.decoder_input_keepalive is not None
    ), "handle must keep the decode input alive until resolve"

    deltas = handle.resolve()
    assert events[-1] == "event_synchronize"
    assert (
        handle.decoder_input_keepalive is None
    ), "resolve must release the decode input reference"
    assert handle.slot is None and not slot.busy, "resolve must release the slot"
    expected = torch.ones(2 * 4, dtype=torch.float32)
    assert torch.equal(deltas[0], expected)
    assert handle.resolve()[0] is deltas[0], "resolve must be idempotent"
    slot.output_transfer.view(8).zero_()
    assert torch.equal(deltas[0], expected), "resolved deltas must not alias the slot"

    second = scheduler.launch_decode_plans([plan], stream=stream)
    assert torch.equal(second.resolve()[0], expected)
    assert len(created) == 1, "the slot must reuse one event across launches"
    assert events.count("record") == 2 and events.count("event_synchronize") == 2


def test_qwen3_tts_decode_launch_syncs_when_event_record_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Event-record failure synchronizes queued decode work and retires the slot."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    state = scheduler.create_stream_state("request")
    state.code_chunks.append(torch.ones((2, 2), dtype=torch.long))
    state.total_frames = 2
    plan = scheduler.build_decode_plan(state, is_final=True)
    assert plan is not None

    events: list[str] = []
    created = force_pinned_cpu_decode(scheduler, monkeypatch, events)

    def make_exploding_event(
        device: torch.device | None = None, *, blocking: bool = False
    ) -> FakeCudaEvent:
        event = FakeCudaEvent(events)
        event.record_error = RuntimeError("event init failed")
        created.append(event)
        return event

    monkeypatch.setattr(cuda_staging, "new_device_event", make_exploding_event)
    slot = scheduler.thread_decode_slot()
    stream = FakeDecodeStream(events)

    with pytest.raises(RuntimeError, match="event init failed"):
        scheduler.launch_decode_plans([plan], stream=stream)

    assert (
        "stream_synchronize" in events
    ), "failed record must synchronize the decode stream"
    assert (
        slot.broken and not slot.busy
    ), "a slot whose event failed is released but never reused"
    assert not scheduler.cuda_decode_failed

    events.clear()
    # note (luojiaxuan): the other pinned slot breaks the same way, and only
    # then does the launch fall back to pageable transfers.
    with pytest.raises(RuntimeError, match="event init failed"):
        scheduler.launch_decode_plans([plan], stream=stream)
    assert all(each.broken for each in scheduler.decode_staging.value)

    events.clear()
    handle = scheduler.launch_decode_plans([plan], stream=stream)
    assert (
        handle.slot is None and "record" not in events
    ), "with both slots broken the launch uses pageable transfers"
    assert "stream_synchronize" in events
    assert torch.equal(handle.resolve()[0], torch.ones(8))


def test_qwen3_tts_short_request_final_flush_decodes_synchronously() -> None:
    """A request that ends before the initial threshold flushes in stream-done."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        async_decode=True,
        # note (luojiaxuan): the threshold is pinned so the two frames below
        # stay short of it whatever the shipped first-chunk size is.
        initial_chunk_frames=8,
    )
    payload = make_payload(inputs="short", params={"stream": True})
    scheduler.handle_streaming_new_request(payload.request_id, payload)
    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(
            torch.ones((2, 2), dtype=torch.long),
            chunk_id=0,
            ref_code_len=0,
        ),
    )
    assert scheduler.outbox.qsize() == 0, "below the threshold nothing is scheduled"

    scheduler.handle_stream_done(payload.request_id)

    chunk = scheduler.outbox.get_nowait()
    assert chunk.type == "stream"
    assert len(chunk.data["audio_waveform"]) == 2 * 4 * 4
    assert scheduler.outbox.get_nowait().type == "result"


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_handle_retains_exact_decode_input_until_resolve() -> None:
    """The handle keeps the decoder's exact input alive until resolve()."""
    import gc
    import weakref

    class SlowEchoDecoder:
        # Reuse output storage to avoid allocation after delayed CUDA work
        # begins.
        total_upsample = 1

        def __init__(self) -> None:
            self.seen = None
            self.out = torch.empty((1, 1, 256), dtype=torch.float32, device="cuda")

        def chunked_decode(self, codes: torch.Tensor) -> torch.Tensor:
            torch.cuda._sleep(300_000_000)  # noqa: leading-underscore  # upstream name
            self.seen = weakref.ref(codes)
            self.out.copy_(codes[:, :1])
            return self.out

    tokenizer = FakeQwen3TTSSpeechTokenizer()
    decoder = SlowEchoDecoder()
    tokenizer.model.decoder = decoder
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cuda",
        initial_cuda_graph=False,
    )
    codes = torch.randint(0, 2048, (256, 2), dtype=torch.long, device="cuda")
    state = scheduler.create_stream_state("request")
    state.num_quantizers = 2
    scheduler.ingest("request", state, codes)
    plan = scheduler.build_decode_plan(state, is_final=True)
    assert plan is not None
    expected = plan.decoder_input[0, 0].to(torch.float32).cpu().clone()
    # Allocate buffers before launch so allocator synchronization cannot
    # affect the in-flight assertions.
    with torch.cuda.stream(scheduler.decode_stream):
        warm = torch.empty(1024, device="cuda")
    del warm
    slot = scheduler.thread_decode_slot()
    slot.input_codes.ensure_capacity(4096)
    slot.output_transfer.ensure_capacity(4096)
    torch.cuda.synchronize()

    handle = scheduler.launch_decode_plans([plan], stream=scheduler.decode_stream)

    assert handle.slot is not None
    assert handle.decoder_input_keepalive is not None
    assert decoder.seen is not None
    assert (
        decoder.seen() is handle.decoder_input_keepalive
    ), "the handle must retain the exact tensor consumed by the decoder"
    del plan
    state.code_chunks.clear()

    deltas = handle.resolve()
    assert handle.slot is None and handle.decoder_input_keepalive is None
    assert torch.equal(deltas[0], expected)
    del codes
    gc.collect()
    assert decoder.seen() is None, "resolve must release the decode input reference"


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_pageable_fallback_synchronizes_stream_for_empty_delta_on_cuda() -> (
    None
):
    """The pageable fallback waits for delayed CUDA work when the delta is empty."""
    done_event = torch.cuda.Event()

    class SleepyShortDecoder:
        # Reuse output storage to avoid allocation after delayed CUDA work
        # begins.
        total_upsample = 4

        def __init__(self) -> None:
            self.out = torch.zeros((1, 1, 8), dtype=torch.float32, device="cuda")

        def chunked_decode(self, codes: torch.Tensor) -> torch.Tensor:
            torch.cuda._sleep(300_000_000)  # noqa: leading-underscore  # upstream name
            done_event.record()
            return self.out

    tokenizer = FakeQwen3TTSSpeechTokenizer()
    tokenizer.model.decoder = SleepyShortDecoder()
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cuda",
        initial_cuda_graph=False,
    )
    scheduler.pinned_staging_disabled = True
    state = scheduler.create_stream_state("request")
    state.num_quantizers = 2
    state.code_chunks.append(torch.ones((5, 2), dtype=torch.long))
    state.total_frames = 5
    state.emitted_generated_frames = 4
    plan = scheduler.build_decode_plan(state, is_final=True)
    assert plan is not None
    # Prime the allocator before starting delayed work.
    warm = torch.empty(1024, device="cuda")
    del warm
    torch.cuda.synchronize()

    handle = scheduler.launch_decode_plans([plan], stream=scheduler.decode_stream)

    assert handle.slot is None
    assert done_event.query(), "fallback launch must wait for the decode stream"
    assert handle.resolve()[0].numel() == 0


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_decode_input_stays_correct_under_allocator_pressure() -> None:
    """Caller-stream allocation pressure must not change an in-flight decode input."""

    class SlowEchoDecoder:
        total_upsample = 1

        def chunked_decode(self, codes: torch.Tensor) -> torch.Tensor:
            torch.cuda._sleep(200_000_000)  # noqa: leading-underscore  # upstream name
            return codes[:, :1].to(torch.float32)

    tokenizer = FakeQwen3TTSSpeechTokenizer()
    tokenizer.model.decoder = SlowEchoDecoder()
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cuda",
        initial_cuda_graph=False,
    )
    frames = 4096
    codes = torch.randint(0, 2048, (frames, 2), dtype=torch.long, device="cuda")
    state = scheduler.create_stream_state("request")
    state.num_quantizers = 2
    scheduler.ingest("request", state, codes)
    plan = scheduler.build_decode_plan(state, is_final=True)
    assert plan is not None
    expected = plan.decoder_input[0, 0].to(torch.float32).cpu().clone()

    handle = scheduler.launch_decode_plans([plan], stream=scheduler.decode_stream)
    del plan
    state.code_chunks.clear()
    assert handle.slot is not None
    # Apply allocation pressure; this does not guarantee reuse of the input
    # block. Retaining the tensors forces fresh blocks instead of recycling
    # one spare.
    pressure = [
        torch.full((2, frames), 2047, dtype=torch.long, device="cuda")
        for _ in range(64)
    ]
    delta = handle.resolve()[0]
    del pressure
    assert torch.equal(delta, expected)


def test_qwen3_tts_decode_group_isolates_async_bad_rows_in_resolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Async bad rows raise from resolve() after the slot is freed; survivors rerun."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    seen: list[torch.Tensor] = []

    def decode(x):
        seen.append(x.clone())
        return torch.zeros(x.shape[0], 1, 16, dtype=torch.float32)

    scheduler.decoder = SimpleNamespace(chunked_decode=decode)
    events: list[str] = []
    created = force_pinned_cpu_decode(scheduler, monkeypatch, events)
    stream = FakeDecodeStream(events)
    failures: list[tuple[str, BaseException]] = []
    monkeypatch.setattr(
        scheduler,
        "fail_async_stream",
        lambda request_id, state, exc: failures.append((request_id, exc)),
    )
    group = [
        (
            "good",
            scheduler.create_stream_state("good"),
            qwen3_tts_single_frame_plan(7),
        ),
        (
            "bad",
            scheduler.create_stream_state("bad"),
            qwen3_tts_single_frame_plan(2150),
        ),
    ]

    decoded = scheduler.decode_group(group, stream=stream)

    assert decoded is not None
    survivors, deltas = decoded
    assert [entry[0] for entry in survivors] == ["good"]
    assert len(deltas) == 1
    assert [request_id for request_id, _ in failures] == ["bad"]
    assert isinstance(failures[0][1], Qwen3TTSInvalidCodeRows)
    assert failures[0][1].indices == (1,)
    assert [int(x.shape[0]) for x in seen] == [
        2,
        1,
    ], "the group decodes once, then only the survivors rerun"
    assert int(seen[0].max()) == 2047, "bad rows are clamped before the decoder runs"
    assert events.count("record") == 2 and events.count("event_synchronize") == 2
    assert len(created) == 1, "the survivor rerun reuses the slot and its event"
    slot = scheduler.thread_decode_slot()
    assert not slot.busy and not slot.broken


def test_qwen3_tts_pageable_handle_raises_bad_rows_in_resolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A complete (pageable) handle still reports bad rows from resolve()."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    events: list[str] = []
    force_pinned_cpu_decode(scheduler, monkeypatch, events)
    scheduler.pinned_staging_disabled = True
    stream = FakeDecodeStream(events)

    handle = scheduler.launch_decode_plans(
        [qwen3_tts_single_frame_plan(7), qwen3_tts_single_frame_plan(2150)],
        stream=stream,
    )

    assert handle.slot is None and "stream_synchronize" in events
    with pytest.raises(Qwen3TTSInvalidCodeRows) as excinfo:
        handle.resolve()
    assert excinfo.value.indices == (1,)
    assert handle.bad_rows is None and handle.deltas == []
    with pytest.raises(Qwen3TTSInvalidCodeRows) as again:
        handle.resolve()
    assert again.value.indices == (1,)


def test_qwen3_tts_pinned_grow_failure_falls_back_to_pageable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed pinned allocation disables staging for good and decodes pageably."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    plan = qwen3_tts_two_frame_plan(scheduler)
    events: list[str] = []
    created = force_pinned_cpu_decode(scheduler, monkeypatch, events)

    def no_pinned_memory(numel, dtype):
        raise RuntimeError("pinned allocation failed")

    monkeypatch.setattr(cuda_staging, "allocate_pinned", no_pinned_memory)
    stream = FakeDecodeStream(events)
    slot = scheduler.thread_decode_slot()

    handle = scheduler.launch_decode_plans([plan], stream=stream)

    assert scheduler.pinned_staging_disabled is True
    assert handle.slot is None
    assert "record" not in events and "stream_synchronize" in events
    assert created == []
    assert not slot.busy and not slot.broken
    assert torch.equal(handle.resolve()[0], torch.ones(8))

    monkeypatch.setattr(cuda_staging, "allocate_pinned", fake_allocate_pinned)
    events.clear()
    second = scheduler.launch_decode_plans([plan], stream=stream)
    assert second.slot is None and "record" not in events, "fallback is sticky"


def test_qwen3_tts_launch_failure_with_proven_completion_breaks_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launch failure whose stream drains releases the slot but never reuses it."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    plan = qwen3_tts_two_frame_plan(scheduler)
    events: list[str] = []
    force_pinned_cpu_decode(scheduler, monkeypatch, events)
    retained: list = []
    monkeypatch.setattr(qwen3_streaming_vocoder, "_CONTEXT_FATAL_RETAINED", retained)

    def boom(x):
        raise RuntimeError("decoder exploded")

    working_decoder = scheduler.decoder
    scheduler.decoder = SimpleNamespace(chunked_decode=boom)
    stream = FakeDecodeStream(events)
    slot = scheduler.thread_decode_slot()

    with pytest.raises(RuntimeError, match="decoder exploded"):
        scheduler.launch_decode_plans([plan], stream=stream)

    assert "stream_synchronize" in events
    assert slot.broken and not slot.busy
    assert retained == [] and scheduler.cuda_decode_failed is False

    scheduler.decoder = working_decoder
    events.clear()
    handle = scheduler.launch_decode_plans([plan], stream=stream)
    # note (luojiaxuan): the thread's other pinned slot takes over; the broken
    # one is never picked again.
    used = handle.slot
    assert used is not None and used is not slot
    assert not used.broken and "record" in events
    assert torch.equal(handle.resolve()[0], torch.ones(8))
    assert scheduler.thread_decode_slot() is used


def test_qwen3_tts_resolve_clone_failure_releases_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A host-copy failure after the event completed releases the slot intact."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    plan = qwen3_tts_two_frame_plan(scheduler)
    events: list[str] = []
    force_pinned_cpu_decode(scheduler, monkeypatch, events)
    stream = FakeDecodeStream(events)
    slot = scheduler.thread_decode_slot()

    class BoomClone:
        def clone(self):
            raise RuntimeError("host copy failed")

    handle = scheduler.launch_decode_plans([plan], stream=stream)
    handle.deltas = [BoomClone()]

    with pytest.raises(RuntimeError, match="host copy failed"):
        handle.resolve()

    assert events.count("event_synchronize") == 1
    assert handle.slot is None and not slot.busy and not slot.broken
    assert handle.decoder_input_keepalive is None and handle.deltas == []
    with pytest.raises(RuntimeError, match="previously failed"):
        handle.resolve()
    assert events.count("event_synchronize") == 1, "a terminal handle never waits again"


@pytest.mark.parametrize("failure_point", ["resolve", "launch"])
def test_qwen3_tts_unproven_completion_retains_resources_and_disables_cuda_decode(
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
) -> None:
    """Unproven completion: nothing is freed and CUDA decode is disabled."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    plan = qwen3_tts_two_frame_plan(scheduler)
    events: list[str] = []
    created = force_pinned_cpu_decode(scheduler, monkeypatch, events)
    retained: list = []
    monkeypatch.setattr(qwen3_streaming_vocoder, "_CONTEXT_FATAL_RETAINED", retained)
    stream = FakeDecodeStream(events)
    slot = scheduler.thread_decode_slot()

    if failure_point == "launch":

        def make_exploding_event(
            device: torch.device | None = None, *, blocking: bool = False
        ) -> FakeCudaEvent:
            event = FakeCudaEvent(events)
            event.record_error = RuntimeError("record failed")
            created.append(event)
            return event

        monkeypatch.setattr(cuda_staging, "new_device_event", make_exploding_event)
        stream.sync_error = RuntimeError("stream dead")
        with pytest.raises(RuntimeError, match="record failed"):
            scheduler.launch_decode_plans([plan], stream=stream)
    else:
        handle = scheduler.launch_decode_plans([plan], stream=stream)
        created[0].sync_error = RuntimeError("event dead")
        stream.sync_error = RuntimeError("stream dead")
        with pytest.raises(RuntimeError, match="event dead"):
            handle.resolve()
        assert handle.slot is slot, "an unproven handle keeps its slot"
        assert handle.decoder_input_keepalive is not None
        with pytest.raises(RuntimeError, match="previously failed"):
            handle.resolve()

    assert slot.busy and slot.broken
    assert scheduler.cuda_decode_failed is True
    assert len(retained) == 1
    bundle = retained[0]
    assert bundle.owner is scheduler and bundle.stream is stream
    assert bundle.slot is slot
    assert bundle.decoder_input is not None
    shapes = sorted(tuple(item.shape) for item in bundle.keepalives)
    assert any(
        item.dtype == torch.bool for item in bundle.keepalives
    ), "the invalid-row mask must stay referenced"
    if failure_point == "launch":
        assert shapes == sorted([(1, 1, 8), (8,), (1,), (1, 2, 2)]), shapes
    else:
        assert shapes == sorted([(1, 1, 8), (8,), (1,), (8,)]), shapes
        assert any(
            item.data_ptr() == slot.output_transfer.view(8).data_ptr()
            for item in bundle.keepalives
        ), "the pinned output view must stay referenced"

    stream.sync_error = None
    with pytest.raises(RuntimeError, match="disabled after an unrecoverable"):
        scheduler.launch_decode_plans([plan], stream=stream)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_decode_slot_reuses_event_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two real launches share one event; an empty batch still records and resolves."""

    class EchoOrShortDecoder:
        total_upsample = 4

        def chunked_decode(self, codes: torch.Tensor) -> torch.Tensor:
            if codes.shape[-1] == 5:
                return torch.zeros(
                    (codes.shape[0], 1, 8), dtype=torch.float32, device=codes.device
                )
            return codes[:, :1].to(torch.float32).repeat_interleave(4, dim=-1)

    tokenizer = FakeQwen3TTSSpeechTokenizer()
    tokenizer.model.decoder = EchoOrShortDecoder()
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cuda",
        initial_cuda_graph=False,
    )
    real_event = torch.cuda.Event
    created: list = []

    def counting_event(*args, **kwargs):
        event = real_event(*args, **kwargs)
        created.append(event)
        return event

    monkeypatch.setattr(torch.cuda, "Event", counting_event)
    slot = scheduler.thread_decode_slot()

    first_plan = qwen3_tts_two_frame_plan(scheduler)
    first = scheduler.launch_decode_plans([first_plan], stream=scheduler.decode_stream)
    assert first.slot is slot and slot.busy
    assert torch.equal(first.resolve()[0], torch.ones(8))
    assert first.slot is None and first.decoder_input_keepalive is None

    state = scheduler.create_stream_state("short")
    state.num_quantizers = 2
    state.code_chunks.append(torch.ones((5, 2), dtype=torch.long))
    state.total_frames = 5
    state.emitted_generated_frames = 4
    second_plan = scheduler.build_decode_plan(state, is_final=True)
    assert second_plan is not None
    second = scheduler.launch_decode_plans(
        [second_plan], stream=scheduler.decode_stream
    )
    assert second.slot is slot, "an all-empty batch still goes through the slot"
    assert second.resolve()[0].numel() == 0
    assert second.slot is None and second.decoder_input_keepalive is None

    assert len(created) == 1, "both launches must record the same event"
    assert not slot.busy and not slot.broken


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_pending_decode_resolves_from_its_own_event_on_cuda() -> None:
    """Resolving a pending decode waits on its own event and synchronizes nothing else."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(), device="cuda", initial_cuda_graph=False
    )
    sync_debug_mode = torch.cuda.get_sync_debug_mode()
    with torch.cuda.stream(scheduler.decode_stream):
        batches = [
            [
                Qwen3TTSDecodePlan(
                    decoder_input=torch.full(
                        (1, 1, 1), code, dtype=torch.long, device="cuda"
                    ),
                    absolute_emitted_frames=0,
                    generated_frames=1,
                    window_start=0,
                    emitted_generated_frames=0,
                )
                for code in codes
            ]
            for codes in ((-1, 7, 2048), (8, -1, 9), (11,))
        ]
        first = scheduler.launch_decode_plans(
            batches[0], stream=scheduler.decode_stream
        )
        second = scheduler.launch_decode_plans(
            batches[1], stream=scheduler.decode_stream
        )
        torch.cuda.set_sync_debug_mode("error")
        try:
            first_audio, first_invalid = first.resolve_partial()
        finally:
            torch.cuda.set_sync_debug_mode(sync_debug_mode)
        third = scheduler.launch_decode_plans(
            batches[2], stream=scheduler.decode_stream
        )
        torch.cuda.set_sync_debug_mode("error")
        try:
            second_audio, second_invalid = second.resolve_partial()
            third_audio, third_invalid = third.resolve_partial()
            repeated_first_invalid = first.resolve_partial()[1]
        finally:
            torch.cuda.set_sync_debug_mode(sync_debug_mode)

    assert first_invalid == (0, 2)
    assert second_invalid == (1,)
    assert third_invalid == ()
    assert repeated_first_invalid == (0, 2)
    for audio, expected in (
        (first_audio[1], 7),
        (second_audio[0], 8),
        (second_audio[2], 9),
        (third_audio[0], 11),
    ):
        assert torch.equal(audio, torch.full((4,), expected, dtype=torch.float32))


def test_qwen3_tts_streaming_vocoder_decodes_initial_chunk_early() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        stream_followup_stride=2,
    )
    payload = make_payload(inputs="target", params={"stream": True})
    scheduler.handle_streaming_new_request(payload.request_id, payload)

    # note (akazaakane): derived from the shipped default instead of hardcoded.
    # This test asserted a 1-frame emit and broke silently when the default moved
    # to 8; the property under test is that the initial threshold stays below the
    # steady stride, not any particular frame count.
    initial_frames = scheduler.default_initial_chunk_frames
    assert initial_frames < scheduler.stream_stride

    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(
            torch.ones((initial_frames, 2), dtype=torch.long),
            chunk_id=0,
            ref_code_len=0,
        ),
    )
    assert scheduler.outbox.qsize() == 1

    first = scheduler.outbox.get_nowait()
    assert len(first.data["audio_waveform"]) == initial_frames * 4 * 4

    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(torch.ones((1, 2), dtype=torch.long), chunk_id=1),
    )
    assert scheduler.outbox.qsize() == 0
    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(torch.ones((1, 2), dtype=torch.long), chunk_id=2),
    )
    assert scheduler.outbox.qsize() == 1
    assert len(scheduler.decoder.decode_inputs) == 2


def test_qwen3_tts_streaming_vocoder_uses_steady_followup_stride() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        # note (luojiaxuan): a single-entry ramp leaves no ramp strides, so
        # follow-ups go straight to the steady stride this test is about.
        stream_chunk_ramp=(8,),
    )
    payload = make_payload(inputs="target", params={"stream": True})
    scheduler.handle_streaming_new_request(payload.request_id, payload)

    initial_frames = scheduler.default_initial_chunk_frames
    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(
            torch.ones((initial_frames, 2), dtype=torch.long),
            chunk_id=0,
            ref_code_len=0,
        ),
    )
    state = scheduler.stream_states[payload.request_id]
    assert state.next_decode_generated_frames == initial_frames + 8

    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(torch.ones((8, 2), dtype=torch.long), chunk_id=1),
    )
    assert state.next_decode_generated_frames == initial_frames + 16
    assert len(scheduler.decoder.decode_inputs) == 2


@pytest.mark.parametrize("ramp", [(2, 4, 8), (1, 2, 2, 2, 4, 4)])
def test_qwen3_tts_streaming_vocoder_chunk_ramp_schedules_early_chunks(
    ramp: tuple[int, ...],
) -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        stream_chunk_ramp=ramp,
    )
    payload = make_payload(inputs="target", params={"stream": True})
    scheduler.handle_streaming_new_request(payload.request_id, payload)

    emitted_frames: list[int] = []
    chunk_id = 0

    def feed(frames: int) -> None:
        nonlocal chunk_id
        scheduler.handle_stream_chunk(
            payload.request_id,
            qwen3_tts_stream_item(
                torch.ones((frames, 2), dtype=torch.long),
                chunk_id=chunk_id,
                ref_code_len=0 if chunk_id == 0 else None,
            ),
        )
        chunk_id += 1
        while not scheduler.outbox.empty():
            message = scheduler.outbox.get_nowait()
            emitted_frames.append(len(message.data["audio_waveform"]) // (4 * 4))

    # note (Junnan Li): each schedule point is locked behaviorally by feeding
    # one frame short of it (must not emit) and then the last frame (must).
    for index, frames in enumerate(ramp):
        if frames > 1:
            feed(frames - 1)
            assert emitted_frames == list(ramp[:index])
        feed(1)
        assert emitted_frames == list(ramp[: index + 1])
    feed(8)
    assert emitted_frames == [*ramp, 8], "past the ramp the steady stride rules"


def test_decode_graph_frame_counts_cover_startup_and_steady() -> None:
    from sglang_omni.models.qwen3_tts.streaming_vocoder import decode_graph_frame_counts

    counts = decode_graph_frame_counts(
        left_context=16,
        initial_chunk_frames=2,
        followup_stride_ramp=(4, 8),
        steady_stride=8,
    )
    # Startup prefix sums 2, 2+4=6, 6+8=14, capped; steady band 17..24.
    assert counts == (2, 6, 14, 17, 18, 19, 20, 21, 22, 23, 24)
    # Every steady fresh-frame count from 1..stride is covered.
    assert all((16 + f) in counts for f in range(1, 9))
    # Non-positive strides are ignored, no zero window is captured.
    assert 0 not in counts
    assert decode_graph_frame_counts(
        left_context=16,
        initial_chunk_frames=8,
        followup_stride_ramp=(),
        steady_stride=8,
    ) == (8, 16, 17, 18, 19, 20, 21, 22, 23, 24)
    # A stride wider than the steady stride still saturates at left_context +
    # that stride, so its full-context window has to stay captured.
    assert 32 in decode_graph_frame_counts(
        left_context=16,
        initial_chunk_frames=16,
        followup_stride_ramp=(),
        steady_stride=8,
    )
    assert 32 in decode_graph_frame_counts(
        left_context=16,
        initial_chunk_frames=8,
        followup_stride_ramp=(16,),
        steady_stride=8,
    )


def test_qwen3_tts_streaming_vocoder_chunk_ramp_covers_graph_shapes() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        stream_chunk_ramp=(2, 4, 8),
    )
    left = scheduler.stream_left_context_frames
    # A suppressed stream runs the bumped ramp 3 -> 4 -> 8, and CustomVoice has
    # no reference codes, so its startup windows are that schedule's running
    # sums. Replay the real arithmetic instead of restating the formula.
    captured = set(scheduler.initial_decode_graphs.input_frames)

    def windows(ref_frames: int, first_chunk: int) -> list[int]:
        emitted, out = 0, []
        for index, stride in enumerate((first_chunk, 4, 8, 8, 8, 8)):
            generated = emitted + stride
            out.append((ref_frames + generated) - max(0, ref_frames + emitted - left))
            emitted = generated
        return out

    for ref_frames, first_chunk in ((0, 2), (0, 3), (120, 2), (120, 3)):
        produced = windows(ref_frames, first_chunk)
        assert not set(produced) - captured, (
            f"uncaptured windows for ref={ref_frames} first={first_chunk}: "
            f"{sorted(set(produced) - captured)}"
        )
    assert scheduler.followup_decode_graphs.input_frames == (
        scheduler.initial_decode_graphs.input_frames
    )

    payload = make_payload(inputs="target", params={"stream": True})
    scheduler.handle_streaming_new_request(payload.request_id, payload)
    covered = (
        scheduler.initial_decode_graphs.input_frames
        + scheduler.followup_decode_graphs.input_frames
    )
    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(
            torch.ones((left + 2, 2), dtype=torch.long),
            chunk_id=0,
            ref_code_len=left,
        ),
    )
    for chunk_id, frames in enumerate((4, 8, 8), start=1):
        scheduler.handle_stream_chunk(
            payload.request_id,
            qwen3_tts_stream_item(
                torch.ones((frames, 2), dtype=torch.long), chunk_id=chunk_id
            ),
        )
    decode_shapes = [int(codes.shape[-1]) for codes in scheduler.decoder.decode_inputs]
    assert len(decode_shapes) == 4
    assert all(shape in covered for shape in decode_shapes), decode_shapes


def test_qwen3_tts_streaming_vocoder_chunk_ramp_splits_backlogged_first_decode() -> (
    None
):
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        stream_chunk_ramp=(2, 4, 8),
    )
    payload = make_payload(inputs="target", params={"stream": True})
    scheduler.handle_streaming_new_request(payload.request_id, payload)

    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(
            torch.ones((20, 2), dtype=torch.long),
            chunk_id=0,
            ref_code_len=0,
        ),
    )
    emitted_frames = []
    while not scheduler.outbox.empty():
        message = scheduler.outbox.get_nowait()
        emitted_frames.append(len(message.data["audio_waveform"]) // (4 * 4))
    assert emitted_frames == [2, 4, 8, 6]

    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(torch.ones((4, 2), dtype=torch.long), chunk_id=1),
    )
    assert scheduler.outbox.qsize() == 0
    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(torch.ones((4, 2), dtype=torch.long), chunk_id=2),
    )
    steady = scheduler.outbox.get_nowait()
    assert len(steady.data["audio_waveform"]) == 8 * 4 * 4


def test_qwen3_tts_streaming_vocoder_request_override_resizes_only_first_chunk() -> (
    None
):
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        stream_chunk_ramp=(2, 4, 8),
    )
    payload = make_payload(
        inputs="target",
        params={"stream": True, "initial_codec_chunk_frames": 1},
    )
    scheduler.handle_streaming_new_request(payload.request_id, payload)
    emitted_frames: list[int] = []
    for chunk_id, frames in enumerate((1, 4, 8)):
        scheduler.handle_stream_chunk(
            payload.request_id,
            qwen3_tts_stream_item(
                torch.ones((frames, 2), dtype=torch.long),
                chunk_id=chunk_id,
                ref_code_len=0 if chunk_id == 0 else None,
                initial_codec_chunk_frames=1 if chunk_id == 0 else None,
            ),
        )
        while not scheduler.outbox.empty():
            message = scheduler.outbox.get_nowait()
            emitted_frames.append(len(message.data["audio_waveform"]) // (4 * 4))
    assert emitted_frames == [1, 4, 8], "override resizes only the first chunk"


def test_qwen3_tts_streaming_vocoder_zero_override_with_ramp() -> None:
    # note (Junnan Li): a zero override disables the early chunk (legacy
    # semantics), so the first decode waits for the steady stride; the ramp
    # tail still schedules the following chunks.
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        stream_chunk_ramp=(2, 4, 8),
    )
    payload = make_payload(
        inputs="target",
        params={"stream": True, "initial_codec_chunk_frames": 0},
    )
    scheduler.handle_streaming_new_request(payload.request_id, payload)
    emitted_frames: list[int] = []
    for chunk_id, frames in enumerate((16, 4, 8)):
        scheduler.handle_stream_chunk(
            payload.request_id,
            qwen3_tts_stream_item(
                torch.ones((frames, 2), dtype=torch.long),
                chunk_id=chunk_id,
                ref_code_len=0 if chunk_id == 0 else None,
                initial_codec_chunk_frames=0 if chunk_id == 0 else None,
            ),
        )
        while not scheduler.outbox.empty():
            message = scheduler.outbox.get_nowait()
            emitted_frames.append(len(message.data["audio_waveform"]) // (4 * 4))
    assert emitted_frames == [16, 4, 8]


def test_qwen3_tts_streaming_vocoder_singleton_ramp_goes_straight_to_steady() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        stream_chunk_ramp=(2,),
    )
    payload = make_payload(inputs="target", params={"stream": True})
    scheduler.handle_streaming_new_request(payload.request_id, payload)
    emitted_frames: list[int] = []
    for chunk_id, frames in enumerate((2, 8, 8)):
        scheduler.handle_stream_chunk(
            payload.request_id,
            qwen3_tts_stream_item(
                torch.ones((frames, 2), dtype=torch.long),
                chunk_id=chunk_id,
                ref_code_len=0 if chunk_id == 0 else None,
            ),
        )
        while not scheduler.outbox.empty():
            message = scheduler.outbox.get_nowait()
            emitted_frames.append(len(message.data["audio_waveform"]) // (4 * 4))
    assert emitted_frames == [2, 8, 8]


def test_qwen3_tts_vocoder_factory_forwards_chunk_ramp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.models.qwen3_tts import stages

    monkeypatch.setattr(
        stages,
        "load_qwen3_tts_tokenizer",
        lambda *args, **kwargs: FakeQwen3TTSSpeechTokenizer(),
    )
    monkeypatch.setattr(
        stages,
        "load_qwen3_tts_checkpoint_config",
        lambda model_path: {"tts_model_type": "base"},
    )
    monkeypatch.setattr(
        Qwen3TTSStreamingVocoderScheduler, "warmup_now", lambda scheduler: None
    )

    scheduler = stages.create_vocoder_executor(
        "model",
        device="cpu",
        stream_chunk_ramp=[2, 4, 8],
        enable_stateful_codec_decoder=False,
        codec_state_slots=128,
        max_in_flight=128,
        shares_engine_speech_tokenizer=False,
    )
    payload = make_payload(inputs="target", params={"stream": True})
    scheduler.handle_streaming_new_request(payload.request_id, payload)
    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(
            torch.ones((2, 2), dtype=torch.long), chunk_id=0, ref_code_len=0
        ),
    )
    first = scheduler.outbox.get_nowait()
    assert len(first.data["audio_waveform"]) == 2 * 4 * 4


def test_qwen3_tts_streaming_vocoder_chunk_ramp_rejects_mixed_config() -> None:
    with pytest.raises(ValueError, match="set only one form"):
        Qwen3TTSStreamingVocoderScheduler(
            FakeQwen3TTSSpeechTokenizer(),
            device="cpu",
            stream_chunk_ramp=(2, 4, 8),
            stream_initial_followup_stride=4,
        )
    # note (Junnan Li): an explicit legacy value is refused even at its
    # default: None is the only "not set" spelling.
    for legacy_frames in (4, 8):
        with pytest.raises(ValueError, match="set only one form"):
            Qwen3TTSStreamingVocoderScheduler(
                FakeQwen3TTSSpeechTokenizer(),
                device="cpu",
                stream_chunk_ramp=(2, 4, 8),
                initial_chunk_frames=legacy_frames,
            )
    with pytest.raises(ValueError, match="must be <= stream_stride"):
        Qwen3TTSStreamingVocoderScheduler(
            FakeQwen3TTSSpeechTokenizer(),
            device="cpu",
            stream_stride=16,
            stream_chunk_ramp=(20, 4),
        )
    with pytest.raises(ValueError, match="at least one entry"):
        Qwen3TTSStreamingVocoderScheduler(
            FakeQwen3TTSSpeechTokenizer(),
            device="cpu",
            stream_chunk_ramp=(),
        )
    for bad_ramp in ((0, 4), (2, -4)):
        with pytest.raises(ValueError, match="stream_chunk_ramp entries must be > 0"):
            Qwen3TTSStreamingVocoderScheduler(
                FakeQwen3TTSSpeechTokenizer(),
                device="cpu",
                stream_chunk_ramp=bad_ramp,
            )
    for non_int_ramp in ("248", 8, (2, 4.0), (True, 4), (2, "4")):
        with pytest.raises(TypeError):
            Qwen3TTSStreamingVocoderScheduler(
                FakeQwen3TTSSpeechTokenizer(),
                device="cpu",
                stream_chunk_ramp=non_int_ramp,
            )


def test_qwen3_tts_streaming_vocoder_zero_initial_chunk_uses_steady_stride() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    payload = make_payload(
        inputs="target",
        params={"stream": True, "initial_codec_chunk_frames": 0},
    )
    scheduler.handle_streaming_new_request(payload.request_id, payload)

    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(
            torch.ones((15, 2), dtype=torch.long),
            chunk_id=0,
            ref_code_len=0,
            initial_codec_chunk_frames=0,
        ),
    )
    assert scheduler.outbox.qsize() == 0
    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(torch.ones((1, 2), dtype=torch.long), chunk_id=1),
    )
    assert scheduler.outbox.qsize() == 1


def test_qwen3_tts_streaming_vocoder_short_utterance_flushes_complete_audio() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        # note (luojiaxuan): the utterance has to sit below the first chunk to
        # reach the final-flush path, which needs a first chunk wider than one
        # frame to be expressible.
        stream_chunk_ramp=(8,),
    )
    generated_frames = scheduler.default_initial_chunk_frames - 1
    assert generated_frames > 0
    ref_frames = 2
    total_frames = ref_frames + generated_frames
    all_codes = torch.arange(1, total_frames * 2 + 1, dtype=torch.long).reshape(
        total_frames, 2
    )

    payload = make_payload(inputs="target", params={"stream": True})
    payload.data = Qwen3TTSState(
        audio_codes=all_codes,
        ref_code_len=ref_frames,
        prompt_tokens=2,
        completion_tokens=generated_frames,
    ).to_dict()

    scheduler.handle_streaming_new_request(payload.request_id, payload)
    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(all_codes, chunk_id=0, ref_code_len=ref_frames),
    )
    # note (akazaakane): emitting nothing here is the contract, not a stall.
    # Below initial_chunk_frames the stream stays single-chunk until the final
    # flush, which is also why these requests are N/A for C50/C100/C200.
    assert scheduler.outbox.qsize() == 0

    scheduler.handle_stream_done(payload.request_id)
    messages = []
    while not scheduler.outbox.empty():
        messages.append(scheduler.outbox.get_nowait())

    stream_messages = [message for message in messages if message.type == "stream"]
    assert len(stream_messages) == 1
    stream_audio = np.frombuffer(
        stream_messages[0].data["audio_waveform"],
        dtype=np.float32,
    )
    expected = all_codes[ref_frames:, 0].to(torch.float32).repeat_interleave(4).numpy()
    np.testing.assert_array_equal(stream_audio, expected)
    assert any(message.type == "result" for message in messages)
    assert payload.request_id not in scheduler.stream_states


@pytest.mark.parametrize(
    "device_type",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.accelerator),
        pytest.param("npu", marks=pytest.mark.accelerator),
    ],
)
def test_qwen3_tts_stream_output_prepends_reference_once(device_type: str) -> None:
    from sglang_omni.models.qwen3_tts.request_builders import (
        make_qwen3_tts_scheduler_adapters,
    )

    if device_type == "npu":
        pytest.importorskip("torch_npu")
    elif device_type == "cuda" and not (torch.version.cuda or torch.version.hip):
        pytest.skip("CUDA/ROCm is unavailable")
    device_module = torch.get_device_module(device_type)
    if device_type != "cpu" and not device_module.is_available():
        pytest.skip(f"{device_type} is unavailable")
    payload = make_payload(inputs="target", params={"stream": True})
    _, _, stream_output_builder = make_qwen3_tts_scheduler_adapters(
        model=None,
        wrapper=None,
        samples_on_device=False,
    )
    data = Qwen3TTSSGLangRequestData(
        ref_code=torch.tensor([[10, 11], [12, 13]]),
        latest_stream_code_chunk=torch.tensor([1, 2], device=device_type),
        stream_codec_output=True,
        stage_payload=payload,
    )

    previous_event = None
    if device_type != "cpu":
        previous_event = device_module.Event()
        previous_event.record()
        data.codes_ready_event = previous_event
    first = stream_output_builder(payload.request_id, data, None)
    assert len(first) == 1
    if device_type != "cpu":
        ready = first[0].metadata["codes_ready_event"]
        assert ready is not previous_event
        consumer = device_module.Stream()
        with device_module.stream(consumer):
            consumer.wait_event(ready)
            actual = first[0].data.cpu().tolist()
    else:
        actual = first[0].data.tolist()
    assert actual == [[10, 11], [12, 13], [1, 2]]
    assert first[0].data.device.type == device_type
    assert first[0].metadata["ref_code_len"] == 2
    assert first[0].metadata["num_quantizers"] == 2

    data.latest_stream_code_chunk = torch.tensor([3, 4], device=device_type)
    if device_type != "cpu":
        data.codes_ready_event = device_module.Event()
        data.codes_ready_event.record()
    second = stream_output_builder(payload.request_id, data, None)
    assert second[0].data.tolist() == [[3, 4]]
    assert "ref_code_len" not in second[0].metadata
    if device_type != "cpu":
        assert second[0].metadata["codes_ready_event"] is data.codes_ready_event


def test_qwen3_tts_stream_output_replaces_a_launched_first_chunk_on_the_host() -> None:
    """The first chunk leaves on the GPU before the host has it; the second brings its host copy, once."""
    payload = make_payload(inputs="target", params={"stream": True})
    _, _, stream_output_builder = (
        qwen3_request_builders.make_qwen3_tts_scheduler_adapters(
            model=None, wrapper=None, samples_on_device=True
        )
    )
    launched_reference = torch.tensor([[10, 11], [12, 13]])
    data = Qwen3TTSSGLangRequestData(
        ref_code=torch.zeros_like(launched_reference),
        launched_ref_code=launched_reference,
        latest_stream_code_chunk=torch.tensor([1, 2]),
        is_first_frame_launched=True,
        stream_codec_output=True,
        stage_payload=payload,
    )

    first = stream_output_builder(payload.request_id, data, None)

    assert first[0].data.tolist() == [[10, 11], [12, 13], [1, 2]]
    assert data.launched_ref_code is None

    data.ref_code = launched_reference.clone()
    chunks = []
    for frame in ([1, 2], [3, 4], [5, 6]):
        data.output_codes.append(torch.tensor(frame))
        if len(data.output_codes) > 1:
            data.latest_stream_code_chunk = data.output_codes[-1]
        chunks += stream_output_builder(payload.request_id, data, None)

    assert [chunk.data.tolist() for chunk in chunks] == [[[3, 4]], [[5, 6]]]
    assert chunks[0].metadata["first_chunk_on_host"].tolist() == [
        [10, 11],
        [12, 13],
        [1, 2],
    ]
    assert "first_chunk_on_host" not in chunks[1].metadata


def test_qwen3_tts_stream_output_marks_bootstrap_silence_suppression() -> None:
    from sglang_omni.models.qwen3_tts.request_builders import (
        make_qwen3_tts_scheduler_adapters,
    )

    payload = make_payload(inputs="target", params={"stream": True})
    _, _, stream_output_builder = make_qwen3_tts_scheduler_adapters(
        model=None,
        wrapper=None,
        samples_on_device=False,
    )
    data = Qwen3TTSSGLangRequestData(
        latest_stream_code_chunk=torch.tensor([1, 2]),
        stream_codec_output=True,
        suppress_bootstrap_silence=True,
        stage_payload=payload,
    )

    first = stream_output_builder(payload.request_id, data, None)
    assert first[0].metadata["bootstrap_silence_suppression"] is True

    data.latest_stream_code_chunk = torch.tensor([3, 4])
    second = stream_output_builder(payload.request_id, data, None)
    assert "bootstrap_silence_suppression" not in second[0].metadata


def test_qwen3_tts_vocoder_latches_bootstrap_suppression_contract() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    state = scheduler.create_stream_state("request")
    scheduler.latch_stream_contract(
        "request",
        state,
        {"num_quantizers": 2, "bootstrap_silence_suppression": True},
        origin="metadata",
    )
    assert state.suppress_bootstrap is True

    disabled = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        suppress_bootstrap_silence=False,
    )
    state = disabled.create_stream_state("request")
    disabled.latch_stream_contract(
        "request",
        state,
        {"num_quantizers": 2, "bootstrap_silence_suppression": True},
        origin="metadata",
    )
    assert state.suppress_bootstrap is False


def test_qwen3_tts_bootstrap_suppression_extends_first_chunk_by_one_frame() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    # CustomVoice carries no reference codes, so the suppressed first window is
    # the bumped chunk itself, not left_context + chunk. Replay the real window
    # arithmetic from _build_decode_plan rather than re-deriving it.
    left = scheduler.stream_left_context_frames
    captured = set(scheduler.initial_decode_graphs.input_frames)

    # Derived from the scheduler, not hardcoded: the shipped first chunk moves
    # with the chunk-ramp default, and only the bump of one frame is fixed.
    plain = scheduler.create_stream_state("request").initial_chunk_frames
    bumped = plain + 1
    ramp = (*scheduler.followup_stride_ramp, scheduler.stream_followup_stride)

    def windows(ref_frames: int, first_chunk: int) -> list[int]:
        emitted, out = 0, []
        for index in range(6):
            stride = first_chunk if index == 0 else ramp[min(index - 1, len(ramp) - 1)]
            generated = emitted + stride
            out.append((ref_frames + generated) - max(0, ref_frames + emitted - left))
            emitted = generated
        return out

    for ref_frames, first_chunk in (
        (0, bumped),
        (0, plain),
        (120, bumped),
        (120, plain),
    ):
        produced = windows(ref_frames, first_chunk)
        assert not set(produced) - captured, (
            f"uncaptured decode windows for ref={ref_frames} "
            f"first_chunk={first_chunk}: {sorted(set(produced) - captured)}"
        )
    assert bumped in captured

    state = scheduler.create_stream_state("request")
    scheduler.latch_stream_contract(
        "request",
        state,
        {"num_quantizers": 2, "bootstrap_silence_suppression": True},
        origin="metadata",
    )
    assert state.initial_chunk_frames == bumped

    disabled = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        suppress_bootstrap_silence=False,
    )
    assert bumped not in disabled.initial_decode_graphs.input_frames
    state = disabled.create_stream_state("request")
    disabled.latch_stream_contract(
        "request",
        state,
        {"num_quantizers": 2, "bootstrap_silence_suppression": True},
        origin="metadata",
    )
    assert state.initial_chunk_frames == plain


def test_qwen3_tts_bootstrap_suppression_first_chunk_clamps_to_stride() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        stream_chunk_ramp=[16, 8],
    )
    state = scheduler.create_stream_state("request")
    assert state.initial_chunk_frames == 16
    scheduler.latch_stream_contract(
        "request",
        state,
        {"num_quantizers": 2, "bootstrap_silence_suppression": True},
        origin="metadata",
    )
    assert state.initial_chunk_frames == 16
    # The lead compensation could not apply, so nothing may be stripped either.
    assert state.suppress_bootstrap is False


def test_qwen3_tts_bootstrap_suppression_off_when_first_chunk_is_zero() -> None:
    """A stream that cannot take the compensating frame keeps its full lead."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        initial_chunk_frames=0,
    )
    state = scheduler.create_stream_state("request")
    scheduler.latch_stream_contract(
        "request",
        state,
        {"num_quantizers": 2, "bootstrap_silence_suppression": True},
        origin="metadata",
    )
    assert state.suppress_bootstrap is False


def test_qwen3_tts_bootstrap_suppression_credits_only_emitted_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The withheld frame must not be charged to the playback deadline."""
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    state = scheduler.create_stream_state("request")
    scheduler.latch_stream_contract(
        "request",
        state,
        {"num_quantizers": 2, "bootstrap_silence_suppression": True},
        origin="metadata",
    )
    assert state.suppress_bootstrap is True

    frame = scheduler.samples_per_frame
    plan = Qwen3TTSDecodePlan(
        decoder_input=torch.zeros(1, 2, state.initial_chunk_frames),
        absolute_emitted_frames=0,
        generated_frames=state.initial_chunk_frames,
        window_start=0,
        emitted_generated_frames=0,
    )
    delta = torch.zeros(1, frame * state.initial_chunk_frames)
    emitted = scheduler.commit_decode_plan(state, plan, delta)

    assert int(emitted.shape[-1]) == frame * (state.initial_chunk_frames - 1)
    credited = state.playback_deadline_s - time.monotonic()
    assert credited == pytest.approx(
        float(emitted.numel()) / scheduler.sample_rate, abs=0.05
    )
    assert state.playback_deadline_s == 100.0 + float(
        frame * (state.initial_chunk_frames - 1)
    ) / float(scheduler.sample_rate)


def test_qwen3_tts_bootstrap_suppression_skips_at_high_concurrency() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        suppress_bootstrap_max_streams=2,
    )
    metadata = {"num_quantizers": 2, "bootstrap_silence_suppression": True}

    under = scheduler.create_stream_state("a")
    scheduler.stream_states["a"] = under
    scheduler.latch_stream_contract("a", under, metadata, origin="metadata")
    assert under.suppress_bootstrap is True

    # A third live stream puts the vocoder past the gate, so the extra
    # first-chunk frame is not spent and the silence is left in place.
    for rid in ("b", "c"):
        scheduler.stream_states[rid] = scheduler.create_stream_state(rid)
    over = scheduler.create_stream_state("d")
    scheduler.stream_states["d"] = over
    scheduler.latch_stream_contract("d", over, metadata, origin="metadata")
    assert over.suppress_bootstrap is False
    assert (
        over.initial_chunk_frames
        == scheduler.create_stream_state("probe").initial_chunk_frames
    )


def test_qwen3_tts_bootstrap_suppression_keeps_the_extra_frame_when_the_payload_lands_before_the_first_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A payload landing after the first chunk and before the first decode reset the first chunk to the requested width, which dropped the trim's extra frame, so the first message came out one frame short."""
    scheduler, _ = stateful_qwen3_tts_scheduler(monkeypatch)
    scheduler.initial_worker = object()
    scheduler.followup_worker = object()
    payload = make_payload(
        inputs="target", params={"stream": True, "initial_codec_chunk_frames": 4}
    )
    payload.request_id = "request"
    _, _, stream_output_builder = (
        qwen3_request_builders.make_qwen3_tts_scheduler_adapters(
            model=None,
            wrapper=None,
            samples_on_device=False,
        )
    )
    data = Qwen3TTSSGLangRequestData(
        stream_codec_output=True,
        suppress_bootstrap_silence=True,
        stage_payload=payload,
    )
    for chunk_id, code in enumerate((0, 10, 11, 12, 13)):
        data.latest_stream_code_chunk = torch.tensor([code, 1])
        (message,) = stream_output_builder("request", data, None)
        scheduler.handle_stream_chunk(
            "request",
            StreamItem(
                chunk_id=chunk_id,
                data=message.data,
                from_stage="tts_engine",
                metadata=message.metadata,
            ),
        )
    scheduler.handle_stream_done("request")
    scheduler.handle_streaming_new_request("request", payload)

    scheduler.run_initial_batch([scheduler.initial_queue.get_nowait()])

    first = scheduler.outbox.get_nowait()
    assert first.type == "stream"
    assert chunk_samples(first) == [10.0] * 4 + [11.0] * 4 + [12.0] * 4 + [13.0] * 4


def test_qwen3_tts_bootstrap_suppression_trims_one_silent_frame_once() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    state = scheduler.create_stream_state("request")
    frame = scheduler.samples_per_frame
    silent_head = torch.zeros(frame)
    speech = torch.full((2 * frame,), 0.5)
    delta = torch.cat((silent_head, speech))

    state.suppress_bootstrap = True
    trimmed = scheduler.apply_bootstrap_suppression(state, delta)

    assert state.suppress_bootstrap is False
    assert torch.equal(trimmed, delta[frame:])

    untouched = scheduler.apply_bootstrap_suppression(state, delta)
    assert torch.equal(untouched, delta)


def test_qwen3_tts_bootstrap_suppression_fails_closed_on_audible_frame() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    state = scheduler.create_stream_state("request")
    frame = scheduler.samples_per_frame
    delta = torch.full((3 * frame,), 0.5)

    state.suppress_bootstrap = True
    kept = scheduler.apply_bootstrap_suppression(state, delta)

    assert state.suppress_bootstrap is False
    assert torch.equal(kept, delta)


def test_qwen3_tts_bootstrap_suppression_keeps_single_frame_delta() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
    )
    state = scheduler.create_stream_state("request")
    frame = scheduler.samples_per_frame
    delta = torch.zeros(frame)

    state.suppress_bootstrap = True
    kept = scheduler.apply_bootstrap_suppression(state, delta)

    assert torch.equal(kept, delta)


def test_qwen3_tts_bootstrap_suppression_applies_through_decode_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _ = stateful_qwen3_tts_scheduler(monkeypatch)
    state = scheduler.create_stream_state("request")
    state.suppress_bootstrap = True
    state.code_chunks.append(torch.tensor([[0, 0], [10, 1], [20, 2]], dtype=torch.long))
    state.total_frames = 3

    first = scheduler.decode_delta("request", state, is_final=False)

    assert first is not None
    assert first.tolist() == [10.0] * 4 + [20.0] * 4
    assert state.suppress_bootstrap is False


def test_qwen3_tts_stream_output_skips_when_codec_streaming_is_disabled() -> None:
    from sglang_omni.models.qwen3_tts.request_builders import (
        make_qwen3_tts_scheduler_adapters,
    )

    payload = make_payload(inputs="target", params={"stream": True})
    _, _, stream_output_builder = make_qwen3_tts_scheduler_adapters(
        model=None,
        wrapper=None,
        samples_on_device=False,
    )
    data = Qwen3TTSSGLangRequestData(
        latest_stream_code_chunk=torch.tensor([1, 2]),
        stage_payload=payload,
    )
    data.stream_codec_output = False

    assert stream_output_builder(payload.request_id, data, None) == []


def test_qwen3_tts_streaming_vocoder_matches_full_decode() -> None:
    tokenizer = FakeQwen3TTSSpeechTokenizer()
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cpu",
        stream_stride=1,
        stream_followup_stride=2,
        initial_chunk_frames=1,
        stream_left_context_frames=2,
    )
    all_codes = torch.tensor(
        [[10, 11], [12, 13], [1, 2], [3, 4], [5, 6]],
        dtype=torch.long,
    )
    payload = make_payload(inputs="target", params={"stream": True})
    payload.data = Qwen3TTSState(
        audio_codes=all_codes,
        ref_code_len=2,
        prompt_tokens=2,
        completion_tokens=3,
    ).to_dict()

    scheduler.handle_streaming_new_request(payload.request_id, payload)
    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(
            all_codes[:3],
            chunk_id=0,
            ref_code_len=2,
        ),
    )
    first_messages = []
    while not scheduler.outbox.empty():
        first_messages.append(scheduler.outbox.get_nowait())
    assert len(first_messages) == 1
    first_audio = np.frombuffer(
        first_messages[0].data["audio_waveform"],
        dtype=np.float32,
    )
    assert first_audio.size == 4

    scheduler.handle_stream_chunk(
        payload.request_id,
        qwen3_tts_stream_item(all_codes[3:], chunk_id=1),
    )
    scheduler.handle_stream_done(payload.request_id)
    messages = first_messages
    while not scheduler.outbox.empty():
        messages.append(scheduler.outbox.get_nowait())

    stream_audio = np.concatenate(
        [
            np.frombuffer(message.data["audio_waveform"], dtype=np.float32)
            for message in messages
            if message.type == "stream"
        ]
    )
    expected = all_codes[2:, 0].to(torch.float32).repeat_interleave(4).numpy()
    np.testing.assert_array_equal(stream_audio, expected)
    result = next(message for message in messages if message.type == "result")
    assert result.data.data == {
        "modality": "audio",
        "sample_rate": 24000,
        "usage": {
            "prompt_tokens": 2,
            "completion_tokens": 3,
            "total_tokens": 5,
        },
    }
    assert payload.request_id not in scheduler.stream_states


def test_qwen3_tts_streaming_fallback_matches_full_decode_reference_trim() -> None:
    class UnevenTokenizer(FakeQwen3TTSSpeechTokenizer):
        def decode(self, encoded):
            return [np.arange(11, dtype=np.float32)], self.get_output_sample_rate()

    scheduler = Qwen3TTSStreamingVocoderScheduler(
        UnevenTokenizer(),
        device="cpu",
    )
    state = Qwen3TTSState(
        audio_codes=torch.ones((5, 2), dtype=torch.long),
        ref_code_len=2,
    )

    waveform = scheduler.decode_state_audio(state)

    assert waveform is not None
    np.testing.assert_array_equal(waveform.numpy(), np.arange(4, 11))


def test_qwen3_tts_async_followup_flushes_before_result() -> None:
    tokenizer = FakeQwen3TTSSpeechTokenizer()
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cpu",
        stream_stride=1,
        stream_followup_stride=2,
        initial_chunk_frames=1,
        stream_left_context_frames=2,
        async_decode=True,
    )
    all_codes = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.long)
    payload = make_payload(inputs="target", params={"stream": True})
    payload.data = Qwen3TTSState(
        audio_codes=all_codes,
        completion_tokens=3,
    ).to_dict()

    scheduler.on_serving_start()
    try:
        scheduler.handle_streaming_new_request(payload.request_id, payload)
        scheduler.handle_stream_chunk(
            payload.request_id,
            qwen3_tts_stream_item(
                all_codes[:1],
                chunk_id=0,
                ref_code_len=0,
            ),
        )
        first = scheduler.outbox.get(timeout=1)
        scheduler.handle_stream_chunk(
            payload.request_id,
            qwen3_tts_stream_item(all_codes[1:], chunk_id=1),
        )
        scheduler.handle_stream_done(payload.request_id)

        followup = scheduler.outbox.get(timeout=1)
        result = scheduler.outbox.get(timeout=1)
    finally:
        scheduler.stop()

    assert first.type == "stream"
    assert followup.type == "stream"
    assert result.type == "result"
    streamed = np.concatenate(
        [
            np.frombuffer(message.data["audio_waveform"], dtype=np.float32)
            for message in (first, followup)
        ]
    )
    expected = all_codes[:, 0].to(torch.float32).repeat_interleave(4).numpy()
    np.testing.assert_array_equal(streamed, expected)
    assert payload.request_id not in scheduler.stream_states


class TrackedStateLock:
    """Reentrant lock that knows whether the calling thread holds it."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.depth_by_thread: dict[int, int] = {}

    def __enter__(self) -> TrackedStateLock:
        self.lock.acquire()
        thread_id = threading.get_ident()
        self.depth_by_thread[thread_id] = self.depth_by_thread.get(thread_id, 0) + 1
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        self.depth_by_thread[threading.get_ident()] -= 1
        self.lock.release()

    def is_held_by_current_thread(self) -> bool:
        return self.depth_by_thread.get(threading.get_ident(), 0) > 0


@pytest.mark.parametrize("stateful", [False, True])
@pytest.mark.parametrize("recording", [False, True])
def test_qwen3_tts_async_decode_records_request_events(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stateful: bool,
    recording: bool,
) -> None:
    state_lock = TrackedStateLock()
    flush_under_state_lock: list[bool] = []
    recorder = get_recorder()
    original_flush = RequestEventBuffer.flush
    original_snapshots = qwen3_streaming_vocoder.decode_event_snapshots
    snapshot_calls: list[bool] = []

    def capture_snapshots(
        streams: Iterable[tuple[str, Qwen3TTSStreamState]],
    ) -> Iterator[RequestEventSnapshot]:
        snapshot_calls.append(True)
        return original_snapshots(streams)

    monkeypatch.setattr(
        qwen3_streaming_vocoder, "decode_event_snapshots", capture_snapshots
    )

    def flush_events(event_buffer: RequestEventBuffer, *, stage: str | None) -> None:
        flush_under_state_lock.append(state_lock.is_held_by_current_thread())
        original_flush(event_buffer, stage=stage)

    monkeypatch.setattr(RequestEventBuffer, "flush", flush_events)
    monkeypatch.setattr(
        qwen3_streaming_vocoder,
        "Qwen3TTSIncrementalDecoder",
        FakeIncrementalQwen3TTSDecoder,
    )
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        stream_stride=1,
        stream_followup_stride=2,
        initial_chunk_frames=1,
        stream_left_context_frames=2,
        async_decode=True,
        enable_stateful_codec_decoder=stateful,
        codec_state_slots=64,
    )
    scheduler.state_lock = state_lock
    all_codes = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.long)
    payload = make_payload(inputs="target", params={"stream": True})
    payload.data = Qwen3TTSState(audio_codes=all_codes, completion_tokens=3).to_dict()
    request_id = payload.request_id

    path = recorder.start(run_id="decode", event_dir=str(tmp_path), stage="thinker")
    if not recording:
        recorder.stop(wait=True)
    else:
        pass
    loop = asyncio.new_event_loop()
    try:
        stage_token = set_active_stage("vocoder")
        try:
            scheduler.on_serving_start()
        finally:
            reset_active_stage(stage_token)
        scheduler.handle_message(
            IncomingMessage(request_id=request_id, type="new_request", data=payload),
            loop,
        )
        scheduler.handle_message(
            IncomingMessage(
                request_id=request_id,
                type="stream_chunk",
                data=qwen3_tts_stream_item(all_codes[:1], chunk_id=0, ref_code_len=0),
            ),
            loop,
        )
        first = scheduler.outbox.get(timeout=1)
        assert first.type == "stream"
        scheduler.handle_message(
            IncomingMessage(
                request_id=request_id,
                type="stream_chunk",
                data=qwen3_tts_stream_item(all_codes[1:], chunk_id=1),
            ),
            loop,
        )
        scheduler.handle_message(
            IncomingMessage(request_id=request_id, type="stream_done"), loop
        )
        followup = scheduler.outbox.get(timeout=1)
        assert followup.type == "stream"
        assert scheduler.outbox.get(timeout=1).type == "result"
    finally:
        scheduler.stop()
        recorder.stop(wait=True)
        loop.close()

    events = [json.loads(line) for line in Path(path).read_text().splitlines()]
    streamed = np.concatenate(
        [
            np.frombuffer(message.data["audio_waveform"], dtype=np.float32)
            for message in (first, followup)
        ]
    )
    expected = all_codes[:, 0].to(torch.float32).repeat_interleave(4).numpy()
    np.testing.assert_array_equal(streamed, expected)
    if not recording:
        assert events == []
        assert snapshot_calls == []
        return
    else:
        assert snapshot_calls
    decode_steps = (
        "qwen3_tts_vocoder_decode_enqueued",
        "qwen3_tts_vocoder_decode_dispatched",
        "qwen3_tts_vocoder_decode_launched",
        "qwen3_tts_vocoder_decode_resolved",
        "qwen3_tts_vocoder_decode_committed",
    )
    assert {event["request_id"] for event in events} == {request_id}
    assert {event["stage"] for event in events} == {"vocoder"}
    assert not any(flush_under_state_lock)
    assert all(event["timestamp_ns"] > 0 for event in events)
    # The post-stop writer emits producer buffers, so file order is not global
    # chronology; sort by the captured timestamp.
    ordered = sorted(events, key=lambda event: event["timestamp_ns"])
    assert [event["event_name"] for event in ordered] == [
        *decode_steps,
        *decode_steps,
    ]
    committed = [
        event["metadata"]
        for event in ordered
        if event["event_name"] == "qwen3_tts_vocoder_decode_committed"
    ]
    assert [metadata["emitted_generated_frames"] for metadata in committed] == [1, 3]
    assert [metadata["samples"] for metadata in committed] == [4, 8]


def test_qwen3_tts_async_initial_batches_ready_requests() -> None:
    tokenizer = FakeQwen3TTSSpeechTokenizer()
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cpu",
        stream_stride=1,
        initial_chunk_frames=1,
        async_decode=True,
        initial_batch_wait_ms=20,
    )
    payloads = [
        make_payload(inputs="first", params={"stream": True}),
        make_payload(inputs="second", params={"stream": True}),
    ]
    payloads[0].request_id = "req-first"
    payloads[1].request_id = "req-second"

    scheduler.on_serving_start()
    try:
        for payload in payloads:
            scheduler.handle_streaming_new_request(payload.request_id, payload)
            scheduler.handle_stream_chunk(
                payload.request_id,
                qwen3_tts_stream_item(
                    torch.ones((1, 2), dtype=torch.long),
                    chunk_id=0,
                    ref_code_len=0,
                ),
            )

        assert scheduler.outbox.get(timeout=1).type == "stream"
        assert scheduler.outbox.get(timeout=1).type == "stream"
    finally:
        for payload in payloads:
            scheduler.abort(payload.request_id)
        scheduler.stop()

    assert [int(codes.shape[0]) for codes in tokenizer.model.decoder.decode_inputs] == [
        2
    ]


def test_qwen3_tts_async_initial_flushes_before_result() -> None:
    tokenizer = FakeQwen3TTSSpeechTokenizer()
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cpu",
        stream_stride=1,
        initial_chunk_frames=1,
        async_decode=True,
    )
    payload = make_payload(inputs="target", params={"stream": True})
    payload.data = Qwen3TTSState(
        audio_codes=torch.ones((1, 2), dtype=torch.long),
        completion_tokens=1,
    ).to_dict()

    scheduler.on_serving_start()
    try:
        scheduler.handle_streaming_new_request(payload.request_id, payload)
        scheduler.handle_stream_chunk(
            payload.request_id,
            qwen3_tts_stream_item(
                torch.ones((1, 2), dtype=torch.long),
                chunk_id=0,
                ref_code_len=0,
            ),
        )
        scheduler.handle_stream_done(payload.request_id)
        stream = scheduler.outbox.get(timeout=1)
        result = scheduler.outbox.get(timeout=1)
    finally:
        scheduler.stop()

    assert stream.type == "stream"
    assert result.type == "result"
    assert payload.request_id not in scheduler.stream_states


def test_qwen3_tts_async_followup_round_robins_backlog() -> None:
    tokenizer = FakeQwen3TTSSpeechTokenizer()
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cpu",
        stream_stride=1,
        stream_followup_stride=2,
        initial_chunk_frames=1,
        stream_left_context_frames=2,
        async_decode=True,
    )
    all_codes = torch.arange(1, 15, dtype=torch.long).reshape(7, 2)
    payload = make_payload(inputs="target", params={"stream": True})
    payload.data = Qwen3TTSState(
        audio_codes=all_codes,
        completion_tokens=7,
    ).to_dict()

    scheduler.on_serving_start()
    try:
        scheduler.handle_streaming_new_request(payload.request_id, payload)
        scheduler.handle_stream_chunk(
            payload.request_id,
            qwen3_tts_stream_item(
                all_codes[:1],
                chunk_id=0,
                ref_code_len=0,
            ),
        )
        messages = [scheduler.outbox.get(timeout=1)]
        scheduler.handle_stream_chunk(
            payload.request_id,
            qwen3_tts_stream_item(all_codes[1:], chunk_id=1),
        )
        scheduler.handle_stream_done(payload.request_id)
        messages.extend(scheduler.outbox.get(timeout=1) for _ in range(4))
    finally:
        scheduler.stop()

    assert [message.type for message in messages] == [
        "stream",
        "stream",
        "stream",
        "stream",
        "result",
    ]
    assert [
        int(codes.shape[-1]) for codes in tokenizer.model.decoder.decode_inputs
    ] == [1, 3, 4, 4]
    streamed = np.concatenate(
        [
            np.frombuffer(message.data["audio_waveform"], dtype=np.float32)
            for message in messages[:-1]
        ]
    )
    expected = all_codes[:, 0].to(torch.float32).repeat_interleave(4).numpy()
    np.testing.assert_array_equal(streamed, expected)


def test_qwen3_tts_async_followup_batches_ready_requests() -> None:
    tokenizer = FakeQwen3TTSSpeechTokenizer()
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cpu",
        stream_stride=1,
        stream_followup_stride=2,
        initial_chunk_frames=1,
        async_decode=True,
        followup_batch_wait_ms=20,
    )
    payloads = [
        make_payload(inputs="first", params={"stream": True}),
        make_payload(inputs="second", params={"stream": True}),
    ]
    payloads[0].request_id = "req-first"
    payloads[1].request_id = "req-second"

    scheduler.on_serving_start()
    try:
        for payload in payloads:
            scheduler.handle_streaming_new_request(payload.request_id, payload)
            scheduler.handle_stream_chunk(
                payload.request_id,
                qwen3_tts_stream_item(
                    torch.ones((1, 2), dtype=torch.long),
                    chunk_id=0,
                    ref_code_len=0,
                ),
            )
            assert scheduler.outbox.get(timeout=1).type == "stream"

        for payload in payloads:
            scheduler.handle_stream_chunk(
                payload.request_id,
                qwen3_tts_stream_item(
                    torch.ones((2, 2), dtype=torch.long),
                    chunk_id=1,
                ),
            )

        assert scheduler.outbox.get(timeout=1).type == "stream"
        assert scheduler.outbox.get(timeout=1).type == "stream"
    finally:
        for payload in payloads:
            scheduler.abort(payload.request_id)
        scheduler.stop()

    batch_sizes = [
        int(codes.shape[0]) for codes in tokenizer.model.decoder.decode_inputs
    ]
    assert batch_sizes == [1, 1, 2]


def test_qwen3_tts_async_worker_binds_accelerator_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        async_decode=True,
    )
    device = SimpleNamespace(type="npu", index=3)
    scheduler.device = device
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        "sglang_omni.models.qwen3_tts.streaming_vocoder.current_platform.set_device",
        lambda device: calls.append(("device", device)),
    )

    scheduler.activate_decode_worker(None)

    assert calls == [("device", device)]


def test_qwen3_tts_async_worker_keeps_cuda_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        async_decode=True,
    )
    scheduler.device = SimpleNamespace(type="cuda", index=0)
    stream = object()
    calls: list[object] = []
    scheduler.device_module = SimpleNamespace(set_stream=calls.append)

    scheduler.activate_decode_worker(stream)

    assert calls == [stream]


@pytest.mark.parametrize("worker", ["initial", "followup"])
def test_qwen3_tts_async_worker_entry_activates_device(
    monkeypatch: pytest.MonkeyPatch,
    worker: str,
) -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        async_decode=True,
    )
    calls: list[object] = []
    monkeypatch.setattr(scheduler, "activate_decode_worker", calls.append)

    if worker == "initial":
        scheduler.initial_queue.put(None)
        scheduler.run_initial_worker()
    else:
        scheduler.followup_queue.put((float("inf"), 0, "", None))
        scheduler.run_followup_worker()

    assert calls == [None]


def test_qwen3_tts_followup_queue_prioritizes_playback_deadline() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        async_decode=True,
        followup_batch_wait_ms=0,
    )
    later = scheduler.create_stream_state("later")
    later.playback_deadline_s = 20.0
    earlier = scheduler.create_stream_state("earlier")
    earlier.playback_deadline_s = 10.0
    scheduler.enqueue_followup("later", later)
    scheduler.enqueue_followup("earlier", earlier)

    assert scheduler.collect_followup_batch() == [("earlier", earlier)]


def admit_followup_stream(
    scheduler: Qwen3TTSStreamingVocoderScheduler,
    request_id: str,
    codes: torch.Tensor,
    *,
    followup_chunks: int,
) -> Qwen3TTSStreamState:
    """Decode first audio and followup_chunks follow-ups; the next one stays queued."""
    state = admit_reference_stream(scheduler, request_id, codes, ref_code_len=0)
    scheduler.run_initial_batch([(request_id, state)])
    for _ in range(followup_chunks):
        scheduler.run_followup_batch([(request_id, state)])
        scheduler.drain_pending_incremental(keep=0)
    return state


def record_decode_steps(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Enable event capture and collect decode steps in capture order."""

    class ActiveRecorder:
        def is_active(self) -> bool:
            return True

    decode_steps: list[tuple[str, str]] = []

    def record_capture(
        self: RequestEventBuffer,
        event_name: str,
        snapshots: Iterable[RequestEventSnapshot],
        metadata: dict[str, object],
    ) -> None:
        for snapshot in snapshots:
            decode_steps.append(
                (
                    snapshot.request_id,
                    event_name.removeprefix("qwen3_tts_vocoder_decode_"),
                )
            )

    monkeypatch.setattr(qwen3_streaming_vocoder, "get_recorder", ActiveRecorder)
    monkeypatch.setattr(RequestEventBuffer, "capture", record_capture)
    return decode_steps


def run_followup_deadline_scenario(
    monkeypatch: pytest.MonkeyPatch,
    *,
    in_flight: bool,
    one_batch: bool,
) -> tuple[
    Qwen3TTSStreamingVocoderScheduler,
    list[tuple[str, str]],
    dict[str, list[list[float]]],
]:
    """Launch a relaxed width-4 and an urgent width-2 follow-up, together or apart."""

    decode_steps = record_decode_steps(monkeypatch)
    scheduler, _ = stateful_qwen3_tts_scheduler(monkeypatch)
    scheduler.initial_worker = object()
    scheduler.followup_worker = object()
    three_frames = torch.arange(6, dtype=torch.long).reshape(3, 2)
    seven_frames = torch.arange(100, 114, dtype=torch.long).reshape(7, 2)
    urgent = admit_followup_stream(scheduler, "urgent", three_frames, followup_chunks=0)
    relaxed = admit_followup_stream(
        scheduler, "relaxed", seven_frames, followup_chunks=1
    )
    earlier_batch = [
        (
            "earlier-a",
            admit_followup_stream(
                scheduler, "earlier-a", three_frames + 10, followup_chunks=0
            ),
        ),
        (
            "earlier-b",
            admit_followup_stream(
                scheduler, "earlier-b", seven_frames + 10, followup_chunks=1
            ),
        ),
    ]
    while not scheduler.followup_queue.empty():
        scheduler.followup_queue.get_nowait()
    while not scheduler.outbox.empty():
        scheduler.outbox.get_nowait()
    decode_steps.clear()
    for _, state in earlier_batch:
        state.playback_deadline_s = time.monotonic() + 10.0
    if in_flight:
        # note (Haoling Pu): an earlier batch leaves a cohort in flight on this worker.
        scheduler.run_followup_batch(earlier_batch)
    else:
        pass
    urgent.playback_deadline_s = time.monotonic()
    relaxed.playback_deadline_s = time.monotonic() + 10.0

    if one_batch:
        scheduler.run_followup_batch([("relaxed", relaxed), ("urgent", urgent)])
    else:
        scheduler.run_followup_batch([("relaxed", relaxed)])
        scheduler.run_followup_batch([("urgent", urgent)])
    scheduler.drain_pending_incremental(keep=0)

    audio: dict[str, list[list[float]]] = {"urgent": [], "relaxed": []}
    while not scheduler.outbox.empty():
        message = scheduler.outbox.get_nowait()
        audio.setdefault(message.request_id, []).append(chunk_samples(message))
    return scheduler, decode_steps, audio


@pytest.mark.parametrize(
    ("in_flight", "expected_order"),
    [
        (
            False,
            [
                ("urgent", "launched"),
                ("urgent", "resolved"),
                ("urgent", "committed"),
                ("relaxed", "launched"),
            ],
        ),
        (
            True,
            [
                ("earlier-a", "committed"),
                ("earlier-b", "committed"),
                ("urgent", "launched"),
                ("urgent", "committed"),
                ("relaxed", "launched"),
            ],
        ),
    ],
)
def test_qwen3_tts_followup_launches_earliest_deadline_first_and_commits_once_decoded(
    monkeypatch: pytest.MonkeyPatch,
    in_flight: bool,
    expected_order: list[tuple[str, str]],
) -> None:
    scheduler, decode_steps, audio = run_followup_deadline_scenario(
        monkeypatch, in_flight=in_flight, one_batch=True
    )
    _, _, separate_audio = run_followup_deadline_scenario(
        monkeypatch, in_flight=in_flight, one_batch=False
    )

    positions = [decode_steps.index(step) for step in expected_order]
    assert positions == sorted(positions)
    assert decode_steps.count(("urgent", "committed")) == 1
    assert decode_steps.count(("relaxed", "committed")) == 1
    assert audio == separate_audio
    assert audio["urgent"] and audio["relaxed"]
    assert scheduler.pending_incremental() == []
    assert scheduler.codec_slots_in_flight == set()


def test_qwen3_tts_followup_launches_cohorts_and_streams_by_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decode_steps = record_decode_steps(monkeypatch)
    scheduler, _ = stateful_qwen3_tts_scheduler(monkeypatch)
    scheduler.initial_worker = object()
    scheduler.followup_worker = object()
    three_frames = torch.arange(6, dtype=torch.long).reshape(3, 2)
    streams = {
        "relaxed-same": admit_followup_stream(
            scheduler, "relaxed-same", three_frames + 20, followup_chunks=0
        ),
        "relaxed-four": admit_followup_stream(
            scheduler,
            "relaxed-four",
            torch.arange(100, 114, dtype=torch.long).reshape(7, 2),
            followup_chunks=1,
        ),
        "relaxed-eight": admit_followup_stream(
            scheduler,
            "relaxed-eight",
            torch.arange(200, 230, dtype=torch.long).reshape(15, 2),
            followup_chunks=2,
        ),
        "urgent": admit_followup_stream(
            scheduler, "urgent", three_frames, followup_chunks=0
        ),
    }
    while not scheduler.followup_queue.empty():
        scheduler.followup_queue.get_nowait()
    now_s = time.monotonic()
    playback_offset_s = {
        "urgent": 0.0,
        "relaxed-four": 10.0,
        "relaxed-eight": 11.0,
        "relaxed-same": 12.0,
    }
    for request_id, state in streams.items():
        state.playback_deadline_s = now_s + playback_offset_s[request_id]
    decode_steps.clear()

    # note (Haoling Pu): urgent is listed after relaxed-same to test the in-cohort sort.
    scheduler.run_followup_batch(
        [
            ("relaxed-same", streams["relaxed-same"]),
            ("relaxed-four", streams["relaxed-four"]),
            ("relaxed-eight", streams["relaxed-eight"]),
            ("urgent", streams["urgent"]),
        ]
    )
    scheduler.drain_pending_incremental(keep=0)

    launched = [request_id for request_id, step in decode_steps if step == "launched"]
    assert launched == ["urgent", "relaxed-same", "relaxed-four", "relaxed-eight"]
    assert scheduler.pending_incremental() == []
    assert scheduler.codec_slots_in_flight == set()


@pytest.mark.parametrize(
    ("event_states", "expected_finished", "failed_queries"),
    [
        (("decoded", "running", "decoded"), 1, 0),
        (("running", "decoded"), 0, 0),
        (("query fails", "running"), 1, 1),
        (("no event", "decoded"), 2, 0),
    ],
)
def test_qwen3_tts_followup_commits_ready_groups_oldest_first(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    event_states: tuple[str, ...],
    expected_finished: int,
    failed_queries: int,
) -> None:
    class FakeTransfer:
        def __init__(self, event_state: str) -> None:
            self.event_state = event_state

        def query(self) -> bool:
            if self.event_state == "query fails":
                raise RuntimeError("event query failed")
            else:
                return self.event_state == "decoded"

    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(), device="cpu"
    )
    in_flight: list[qwen3_streaming_vocoder.PendingIncrementalGroup] = []
    for event_state in event_states:
        if event_state == "no event":
            slot = None
        else:
            slot = SimpleNamespace(output_transfer=FakeTransfer(event_state))
        in_flight.append(
            qwen3_streaming_vocoder.PendingIncrementalGroup(
                group=[], handle=SimpleNamespace(slot=slot), claimed_slots=[]
            )
        )
    scheduler.pending_incremental().extend(in_flight)
    finished: list[qwen3_streaming_vocoder.PendingIncrementalGroup] = []

    def record_finish(
        pending: qwen3_streaming_vocoder.PendingIncrementalGroup,
    ) -> None:
        finished.append(pending)

    monkeypatch.setattr(scheduler, "finish_incremental_group", record_finish)

    with caplog.at_level(logging.WARNING, logger=qwen3_streaming_vocoder.__name__):
        scheduler.commit_decoded_incremental()

    assert finished == in_flight[:expected_finished]
    assert scheduler.pending_incremental() == in_flight[expected_finished:]
    warnings = [
        record
        for record in caplog.records
        if record.name == qwen3_streaming_vocoder.__name__
    ]
    assert [type(record.exc_info[1]) for record in warnings] == [
        RuntimeError
    ] * failed_queries


def test_qwen3_tts_followup_worker_commits_a_decoded_group_before_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _ = stateful_qwen3_tts_scheduler(monkeypatch)
    scheduler.initial_worker = object()
    scheduler.followup_worker = object()
    three_frames = torch.arange(6, dtype=torch.long).reshape(3, 2)
    state = admit_followup_stream(scheduler, "decoded", three_frames, followup_chunks=0)
    while not scheduler.followup_queue.empty():
        scheduler.followup_queue.get_nowait()
    while not scheduler.outbox.empty():
        scheduler.outbox.get_nowait()
    scheduler.run_followup_batch([("decoded", state)])
    outbox_size_at_wait: list[int] = []

    def collect_after_recording_outbox(
        *, first_timeout: float | None = None
    ) -> list[tuple[str, Qwen3TTSStreamState]] | None:
        outbox_size_at_wait.append(scheduler.outbox.qsize())
        return None

    monkeypatch.setattr(
        scheduler, "collect_followup_batch", collect_after_recording_outbox
    )
    scheduler.run_followup_worker()

    assert outbox_size_at_wait == [scheduler.outbox.qsize()]
    assert scheduler.outbox.qsize() > 0


@pytest.mark.parametrize("worker", ["initial", "followup"])
def test_qwen3_tts_async_worker_propagates_process_exit(
    monkeypatch: pytest.MonkeyPatch,
    worker: str,
) -> None:
    # note (akazaakane): initial_chunk_frames is pinned alongside the strides so
    # this stays an error-propagation test. On the shipped default of 8 the
    # single frame below never reaches the decode threshold, so no plan is built
    # and the interrupt never fires.
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        stream_stride=1,
        stream_followup_stride=1,
        initial_chunk_frames=1,
    )
    state = scheduler.create_stream_state("request")
    state.num_quantizers = 2
    state.code_chunks.append(torch.ones((1, 2), dtype=torch.long))
    state.total_frames = 1
    if worker == "followup":
        state.decoded_chunks = 1
    scheduler.stream_states["request"] = state

    def interrupt(*args, **kwargs):
        del args, kwargs
        raise KeyboardInterrupt

    monkeypatch.setattr(scheduler, "launch_decode_plans", interrupt)

    with pytest.raises(KeyboardInterrupt):
        if worker == "initial":
            scheduler.run_initial_batch([("request", state)])
        else:
            scheduler.run_followup_batch([("request", state)])


@pytest.mark.parametrize("commit", ["initial", "followup"])
def test_qwen3_tts_async_commit_propagates_process_exit(
    monkeypatch: pytest.MonkeyPatch,
    commit: str,
) -> None:
    # note (akazaakane): initial_chunk_frames is pinned alongside the stride for
    # the same reason as the worker test above. On the shipped default of 8 the
    # single frame below never reaches the decode threshold, so
    # _build_decode_plan returns None and the assertion under it cannot hold.
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        stream_stride=1,
        initial_chunk_frames=1,
    )
    state = scheduler.create_stream_state("request")
    state.num_quantizers = 2
    state.code_chunks.append(torch.ones((1, 2), dtype=torch.long))
    state.total_frames = 1
    scheduler.stream_states["request"] = state
    plan = scheduler.build_decode_plan(state, is_final=False)
    assert plan is not None

    def interrupt(*args, **kwargs):
        del args, kwargs
        raise KeyboardInterrupt

    monkeypatch.setattr(scheduler, "commit_decode_plan", interrupt)

    with pytest.raises(KeyboardInterrupt):
        if commit == "initial":
            scheduler.commit_initial("request", state, plan, torch.ones(4))
        else:
            scheduler.commit_followup("request", state, plan, torch.ones(4))


def test_qwen3_tts_async_followup_drops_late_audio_after_abort() -> None:
    entered = threading.Event()
    release = threading.Event()

    class BlockingDecoder(FakeQwen3TTSDecoder):
        def chunked_decode(self, codes: torch.Tensor) -> torch.Tensor:
            if self.decode_inputs:
                entered.set()
                assert release.wait(timeout=2)
            return super().chunked_decode(codes)

    tokenizer = FakeQwen3TTSSpeechTokenizer()
    tokenizer.model.decoder = BlockingDecoder()
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cpu",
        stream_stride=1,
        stream_followup_stride=2,
        initial_chunk_frames=1,
        async_decode=True,
    )
    payload = make_payload(inputs="target", params={"stream": True})

    scheduler.on_serving_start()
    try:
        scheduler.handle_streaming_new_request(payload.request_id, payload)
        scheduler.handle_stream_chunk(
            payload.request_id,
            qwen3_tts_stream_item(
                torch.ones((1, 2), dtype=torch.long),
                chunk_id=0,
                ref_code_len=0,
            ),
        )
        scheduler.outbox.get(timeout=1)
        scheduler.handle_stream_chunk(
            payload.request_id,
            qwen3_tts_stream_item(
                torch.ones((2, 2), dtype=torch.long),
                chunk_id=1,
            ),
        )
        assert entered.wait(timeout=1)
        scheduler.abort(payload.request_id)
        release.set()
        with pytest.raises(Empty):
            scheduler.outbox.get(timeout=0.1)
    finally:
        release.set()
        scheduler.stop()

    assert payload.request_id not in scheduler.stream_states


def test_qwen3_tts_async_initial_drops_late_audio_after_abort() -> None:
    entered = threading.Event()
    release = threading.Event()

    class BlockingDecoder(FakeQwen3TTSDecoder):
        def chunked_decode(self, codes: torch.Tensor) -> torch.Tensor:
            entered.set()
            assert release.wait(timeout=2)
            return super().chunked_decode(codes)

    tokenizer = FakeQwen3TTSSpeechTokenizer()
    tokenizer.model.decoder = BlockingDecoder()
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device="cpu",
        stream_stride=1,
        initial_chunk_frames=1,
        async_decode=True,
    )
    payload = make_payload(inputs="target", params={"stream": True})

    scheduler.on_serving_start()
    try:
        scheduler.handle_streaming_new_request(payload.request_id, payload)
        scheduler.handle_stream_chunk(
            payload.request_id,
            qwen3_tts_stream_item(
                torch.ones((1, 2), dtype=torch.long),
                chunk_id=0,
                ref_code_len=0,
            ),
        )
        assert entered.wait(timeout=1)
        scheduler.abort(payload.request_id)
        release.set()
        with pytest.raises(Empty):
            scheduler.outbox.get(timeout=0.1)
    finally:
        release.set()
        scheduler.stop()

    assert payload.request_id not in scheduler.stream_states


def test_qwen3_tts_result_adapter_keeps_code_handoff_tensor_native() -> None:
    """Avoids list serialization between the AR stage and vocoder stage."""
    payload = make_payload(inputs="target")
    data = Qwen3TTSSGLangRequestData(
        req=SimpleNamespace(output_ids=[]),
        output_codes=[torch.tensor([1, 2]), torch.tensor([3, 4])],
        ref_code=torch.tensor([[9, 9]]),
        ref_code_len=1,
        speech_input_tokens=9,
        speech_output_tokens=3,
        stage_payload=payload,
    )

    result = apply_sglang_qwen3_tts_result(payload, data)

    assert isinstance(result.data["audio_codes"], torch.Tensor)
    assert result.data["audio_codes"].tolist() == [[9, 9], [1, 2], [3, 4]]
    assert result.data["completion_tokens"] == 2
    assert result.data["prompt_tokens"] == 1
    assert result.data["speech_input_tokens"] == 9
    assert result.data["speech_output_tokens"] == 3
    assert result.data["finish_reason"] == "stop"


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_result_adapter_leaves_device_codes_on_the_device() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    payload = make_payload(inputs="target")
    data = Qwen3TTSSGLangRequestData(
        req=SimpleNamespace(output_ids=[]),
        output_codes=[
            torch.tensor([1, 2], device=device),
            torch.tensor([3, 4], device=device),
        ],
        ref_code=torch.tensor([[9, 9]], device=device),
        ref_code_len=1,
        stage_payload=payload,
    )

    result = apply_sglang_qwen3_tts_result(payload, data)

    assert result.data["audio_codes"].device == device
    assert result.data["audio_codes"].tolist() == [[9, 9], [1, 2], [3, 4]]


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_vocoder_reads_final_codes_finished_on_the_talker_stream() -> None:
    device = torch.device("cuda", torch.cuda.current_device())

    class Tokenizer(FakeQwen3TTSSpeechTokenizer):
        def decode(self, encoded):
            return super().decode(
                [{"audio_codes": item["audio_codes"].cpu()} for item in encoded]
            )

    scheduler = Qwen3TTSStreamingVocoderScheduler(Tokenizer(), device=device)
    talker_stream = torch.cuda.Stream(device)
    payload = make_payload(inputs="target")
    talker_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(talker_stream):
        warm_codes = [torch.ones(2, dtype=torch.long, device=device) for _ in range(3)]
        torch.cat([torch.stack(warm_codes, dim=0)], dim=0)
        torch.cuda.synchronize(device)
        torch.cuda._sleep(1_000_000_000)  # noqa: leading-underscore  # upstream name
        talker_result = apply_sglang_qwen3_tts_result(
            payload,
            Qwen3TTSSGLangRequestData(
                req=SimpleNamespace(output_ids=[]),
                output_codes=[
                    torch.full((2,), 7, dtype=torch.long, device=device)
                    for _ in range(3)
                ],
                stage_payload=payload,
            ),
        )

    (vocoder_result,) = asyncio.run(scheduler.vocode_payloads([talker_result]))

    waveform = np.frombuffer(vocoder_result.data["audio_waveform"], dtype=np.float32)
    assert waveform.size > 0
    assert set(waveform.tolist()) == {7.0}


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_default_stream_reads_complete_stream_codes() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    payload = make_payload(inputs="target", params={"stream": True})
    _, _, stream_output_builder = (
        qwen3_request_builders.make_qwen3_tts_scheduler_adapters(
            model=None,
            wrapper=None,
            samples_on_device=False,
        )
    )
    talker_stream = torch.cuda.Stream(device)
    talker_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(talker_stream):
        torch.ones((2, 2), dtype=torch.long, device=device)
        torch.cuda.synchronize(device)
        torch.cuda._sleep(1_000_000_000)  # noqa: leading-underscore  # upstream name
        step_codes = torch.full((2, 2), 7, dtype=torch.long, device=device)
        codes_ready = torch.cuda.Event()
        codes_ready.record()
        messages = [
            stream_output_builder(
                payload.request_id,
                Qwen3TTSSGLangRequestData(
                    latest_stream_code_chunk=step_codes[row],
                    codes_ready_event=codes_ready,
                    stream_codec_output=True,
                    stream_ref_sent=True,
                    stage_payload=payload,
                ),
                None,
            )[0]
            for row in range(2)
        ]

    assert [message.data.cpu().tolist() for message in messages] == [
        [[7, 7]],
        [[7, 7]],
    ]


def read_final_codes_in_another_process(
    connection: Connection, device_index: int
) -> None:
    torch.cuda.set_device(device_index)
    torch.ones(1, device="cuda").cpu()
    connection.send(None)
    payload = stage_io.deserialize_direct_cuda_ipc_payload(connection.recv())
    connection.send(payload.data["audio_codes"].cpu().tolist())
    connection.close()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_another_process_reads_complete_final_codes() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    context = multiprocessing.get_context("spawn")
    connection, reader_connection = context.Pipe()
    reader = context.Process(
        target=read_final_codes_in_another_process,
        args=(reader_connection, device.index),
    )
    reader.start()
    reader_connection.close()
    payload = make_payload(inputs="target")
    talker_stream = torch.cuda.Stream(device)
    talker_stream.wait_stream(torch.cuda.current_stream(device))
    try:
        assert connection.poll(120)
        connection.recv()
        with torch.cuda.stream(talker_stream):
            warm_codes = [
                torch.ones(2, dtype=torch.long, device=device) for _ in range(3)
            ]
            torch.cat([torch.stack(warm_codes, dim=0)], dim=0)
            torch.cuda.synchronize(device)
            torch.cuda._sleep(10**9)  # noqa: leading-underscore  # upstream name
            result = apply_sglang_qwen3_tts_result(
                payload,
                Qwen3TTSSGLangRequestData(
                    req=SimpleNamespace(output_ids=[]),
                    output_codes=[
                        torch.full((2,), 7, dtype=torch.long, device=device)
                        for _ in range(3)
                    ],
                    stage_payload=payload,
                ),
            )
        connection.send(stage_io.serialize_direct_cuda_ipc_payload(result))
        assert connection.poll(120)
        codes = connection.recv()
        reader.join(120)
    finally:
        if reader.is_alive():
            reader.kill()
            reader.join()
        else:
            pass
        connection.close()

    assert codes == [[7, 7]] * 3
    assert reader.exitcode == 0


def test_qwen3_tts_result_adapter_preserves_length_finish_reason(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A capped request must return codec frames and report the budget stop to operators."""
    payload = make_payload(inputs="target")
    request_data = Qwen3TTSSGLangRequestData(
        req=SimpleNamespace(output_ids=[]),
        output_codes=[torch.tensor([1, 2])],
        stage_payload=payload,
        finish_reason="length",
    )

    with caplog.at_level(logging.INFO, logger=qwen3_request_builders.__name__):
        result = apply_sglang_qwen3_tts_result(payload, request_data)

    assert result.data["finish_reason"] == "length"
    torch.testing.assert_close(result.data["audio_codes"], torch.tensor([[1, 2]]))
    assert caplog.messages == [
        f"qwen3_tts_codec_budget_exhausted request_id={payload.request_id} "
        "finish_reason=length completion_frames=1"
    ]


def test_qwen3_tts_result_adapter_normalizes_scheduler_stop_reason() -> None:
    payload = make_payload(inputs="target")
    data = Qwen3TTSSGLangRequestData(
        req=SimpleNamespace(
            output_ids=[],
            finished_reason=SimpleNamespace(
                to_json=lambda: {"type": "stop", "matched": 2150}
            ),
        ),
        output_codes=[torch.tensor([1, 2])],
        stage_payload=payload,
    )

    result = apply_sglang_qwen3_tts_result(payload, data)

    assert result.data["finish_reason"] == "stop"


def test_qwen3_tts_result_adapter_infers_length_at_generation_budget() -> None:
    """Without a scheduler reason, reaching the budget is still a length stop."""
    payload = make_payload(inputs="target")
    data = Qwen3TTSSGLangRequestData(
        req=SimpleNamespace(output_ids=[]),
        output_codes=[torch.tensor([1, 2]), torch.tensor([3, 4])],
        stage_payload=payload,
        max_new_tokens=2,
    )

    result = apply_sglang_qwen3_tts_result(payload, data)

    assert result.data["finish_reason"] == "length"


def test_qwen3_tts_state_round_trips_finish_reason() -> None:
    """The reason must survive the stage-payload state round trip."""
    state = Qwen3TTSState.from_dict({"finish_reason": "length"})

    assert state.finish_reason == "length"
    assert state.to_dict()["finish_reason"] == "length"


def test_qwen3_tts_vocoder_result_keeps_the_talker_finish_reason() -> None:
    """The non-streaming vocoder result is what the client reads the reason from."""
    payload = make_payload(inputs="target")
    talker_result = apply_sglang_qwen3_tts_result(
        payload,
        Qwen3TTSSGLangRequestData(
            req=SimpleNamespace(output_ids=[]),
            output_codes=[torch.tensor([1, 2]), torch.tensor([3, 4])],
            stage_payload=payload,
            finish_reason="length",
        ),
    )
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(), device="cpu"
    )

    (vocoder_result,) = asyncio.run(scheduler.vocode_payloads([talker_result]))

    assert vocoder_result.data["finish_reason"] == "length"


def test_qwen3_tts_streaming_vocoder_result_keeps_the_talker_finish_reason() -> None:
    """The streaming terminal result is what the client reads the reason from."""
    payload = make_payload(inputs="target", params={"stream": True})
    talker_result = apply_sglang_qwen3_tts_result(
        payload,
        Qwen3TTSSGLangRequestData(
            req=SimpleNamespace(output_ids=[]),
            output_codes=[torch.tensor([1, 2]), torch.tensor([3, 4])],
            stage_payload=payload,
            finish_reason="length",
        ),
    )
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(), device="cpu", initial_chunk_frames=8
    )
    scheduler.handle_streaming_new_request(talker_result.request_id, talker_result)
    scheduler.handle_stream_chunk(
        talker_result.request_id,
        qwen3_tts_stream_item(
            torch.ones((2, 2), dtype=torch.long), chunk_id=0, ref_code_len=0
        ),
    )

    scheduler.handle_stream_done(talker_result.request_id)

    assert scheduler.outbox.get_nowait().type == "stream"
    terminal_message = scheduler.outbox.get_nowait()
    assert terminal_message.type == "result"
    assert terminal_message.data.data["finish_reason"] == "length"


def test_qwen3_tts_request_data_keeps_decode_tensors_on_prepared_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    dtype = torch.float64
    payload = make_payload(inputs="target")
    payload.data = {
        qwen3_request_builders._QWEN3_TTS_PREPARED_MARKER: payload.request_id  # noqa: leading-underscore  # production name
    }
    prepared = Qwen3TTSPreparedRequest(
        state=Qwen3TTSState(),
        input_ids_list=[11, 12, 13],
        input_ids=torch.tensor([11, 12, 13], dtype=torch.long),
        attention_mask=torch.ones((1, 3), dtype=torch.long),
        trailing_text_hidden=torch.randn(2, 4, dtype=dtype),
        ref_code=torch.tensor([[9, 9]], dtype=torch.long),
        prompt_input_embeds=torch.randn(3, 4, dtype=dtype),
        tts_pad_embed=torch.randn(4, dtype=dtype),
        gen_kwargs={
            "max_new_tokens": 16,
            "temperature": 0.8,
            "top_k": 30,
            "repetition_penalty": 1.1,
        },
    )
    with (
        qwen3_request_builders._PREPARED_REQUESTS_LOCK
    ):  # noqa: leading-underscore  # production name
        qwen3_request_builders._PREPARED_REQUESTS[payload.request_id] = (
            prepared  # noqa: leading-underscore  # production name
        )

    data = build_sglang_qwen3_tts_request(
        payload,
        model=SimpleNamespace(
            config=SimpleNamespace(codec_eos_token_id=42, vocab_size=1200)
        ),
        wrapper=object(),
        samples_on_device=False,
    )

    assert data.prompt_input_embeds is prepared.prompt_input_embeds
    assert data.prefill_input_embeds is prepared.prompt_input_embeds
    assert data.ref_code is prepared.ref_code
    assert data.tts_pad_embed is prepared.tts_pad_embed
    assert data.stream_codec_output is True
    assert isinstance(data.pending_text_queue, PendingTextTensorQueue)
    assert data.pending_text_queue.rows is not None
    assert data.pending_text_queue.rows.device == prepared.trailing_text_hidden.device
    assert data.pending_text_queue.rows.dtype == prepared.trailing_text_hidden.dtype
    assert isinstance(data.semantic_sampling_seed, int)
    assert 0 <= data.semantic_sampling_seed <= 0x7FFFFFFF
    assert data.req.sampling_params.sampling_seed is None
    assert data.req.sampling_params.repetition_penalty == 1.1
    assert isinstance(data.subtalker_sampling_seed, int)
    assert 0 <= data.subtalker_sampling_seed <= 0x7FFFFFFF


def test_qwen3_tts_request_data_uses_private_sampling_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    urandom_values = iter([b"\x39\x30\x00\x00", b"\x32\x09\x01\x00"])
    monkeypatch.setattr(
        sampling_seed.os,
        "urandom",
        lambda size: next(urandom_values) if size == 4 else b"\x00" * size,
    )
    payload = make_payload(inputs="target")
    payload.data = {
        qwen3_request_builders._QWEN3_TTS_PREPARED_MARKER: payload.request_id  # noqa: leading-underscore  # production name
    }
    prepared = Qwen3TTSPreparedRequest(
        state=Qwen3TTSState(),
        input_ids_list=[11, 12],
        input_ids=torch.tensor([11, 12], dtype=torch.long),
        attention_mask=torch.ones((1, 2), dtype=torch.long),
        trailing_text_hidden=torch.randn(1, 4),
        ref_code=None,
        prompt_input_embeds=torch.randn(2, 4),
        tts_pad_embed=torch.randn(4),
        gen_kwargs={"max_new_tokens": 16},
    )
    with (
        qwen3_request_builders._PREPARED_REQUESTS_LOCK
    ):  # noqa: leading-underscore  # production name
        qwen3_request_builders._PREPARED_REQUESTS[payload.request_id] = (
            prepared  # noqa: leading-underscore  # production name
        )

    data = build_sglang_qwen3_tts_request(
        payload,
        model=SimpleNamespace(
            config=SimpleNamespace(codec_eos_token_id=42, vocab_size=1200)
        ),
        wrapper=object(),
        samples_on_device=False,
    )

    assert data.semantic_sampling_seed == 12345
    assert data.subtalker_sampling_seed == 67890
    assert data.req.sampling_params.sampling_seed is None


def test_qwen3_tts_request_data_uses_public_seed_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    payload = make_payload(inputs="target")
    payload.data = {
        qwen3_request_builders._QWEN3_TTS_PREPARED_MARKER: payload.request_id  # noqa: leading-underscore  # production name
    }
    prepared = Qwen3TTSPreparedRequest(
        state=Qwen3TTSState(seed=123),
        input_ids_list=[11, 12],
        input_ids=torch.tensor([11, 12], dtype=torch.long),
        attention_mask=torch.ones((1, 2), dtype=torch.long),
        trailing_text_hidden=torch.randn(1, 4),
        ref_code=None,
        prompt_input_embeds=torch.randn(2, 4),
        tts_pad_embed=torch.randn(4),
        gen_kwargs={"max_new_tokens": 16},
    )
    with (
        qwen3_request_builders._PREPARED_REQUESTS_LOCK
    ):  # noqa: leading-underscore  # production name
        qwen3_request_builders._PREPARED_REQUESTS[payload.request_id] = (
            prepared  # noqa: leading-underscore  # production name
        )

    data = build_sglang_qwen3_tts_request(
        payload,
        model=SimpleNamespace(
            config=SimpleNamespace(codec_eos_token_id=42, vocab_size=1200)
        ),
        wrapper=object(),
        samples_on_device=False,
    )
    expected_semantic_seed, expected_subtalker_seed = derive_qwen3_tts_sampling_seeds(
        123
    )

    assert data.semantic_sampling_seed == expected_semantic_seed
    assert data.subtalker_sampling_seed == expected_subtalker_seed
    assert data.req.sampling_params.sampling_seed == expected_semantic_seed


def stage_qwen3_tts_prepared(payload: StagePayload) -> None:
    prepared = Qwen3TTSPreparedRequest(
        state=Qwen3TTSState(),
        input_ids_list=[11, 12, 13],
        input_ids=torch.tensor([11, 12, 13], dtype=torch.long),
        attention_mask=torch.ones((1, 3), dtype=torch.long),
        trailing_text_hidden=torch.randn(1, 4),
        ref_code=None,
        prompt_input_embeds=torch.randn(3, 4),
        tts_pad_embed=torch.randn(4),
        gen_kwargs={"max_new_tokens": 16},
    )
    payload.data = {
        qwen3_request_builders._QWEN3_TTS_PREPARED_MARKER: payload.request_id  # noqa: leading-underscore  # production name
    }
    with (
        qwen3_request_builders._PREPARED_REQUESTS_LOCK
    ):  # noqa: leading-underscore  # production name
        qwen3_request_builders._PREPARED_REQUESTS[payload.request_id] = (
            prepared  # noqa: leading-underscore  # production name
        )


def build_qwen3_tts_sglang_request(monkeypatch: pytest.MonkeyPatch):
    install_fake_sglang(monkeypatch)
    payload = make_payload(inputs="target")
    stage_qwen3_tts_prepared(payload)
    return build_sglang_qwen3_tts_request(
        payload,
        model=SimpleNamespace(
            config=SimpleNamespace(codec_eos_token_id=42, vocab_size=1200)
        ),
        wrapper=object(),
        samples_on_device=False,
    )


def test_qwen3_tts_prompt_key_and_tail_guard_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.scheduling import omni_scheduler as scheduler_module

    first = build_qwen3_tts_sglang_request(monkeypatch)
    second = build_qwen3_tts_sglang_request(monkeypatch)

    assert first.req.rid == second.req.rid
    assert list(first.req.origin_input_ids) == list(second.req.origin_input_ids)
    assert first.req.extra_key == second.req.extra_key == "qwen3_tts:prompt:v1"
    assert (
        first.req._omni_prompt_cache_key == second.req._omni_prompt_cache_key
    )  # noqa: leading-underscore  # production name

    seen = []
    emit = iter([False, True, True])

    def process_result(_, batch, __):
        seen.append(
            [getattr(req, "skip_radix_cache_insert", False) for req in batch.reqs]
        )
        if next(emit):
            for req in batch.reqs:
                req.output_ids.append(7)

    monkeypatch.setattr(
        scheduler_module._Upstream,
        "process_batch_result",
        process_result,  # noqa: leading-underscore  # production name
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.enable_overlap = False
    plain = SimpleNamespace(output_ids=[])
    batch = SimpleNamespace(reqs=[first.req, second.req, plain])
    scheduler.process_batch_result(batch, None)
    assert seen == [[False, False, False]]
    assert not any(getattr(req, "skip_radix_cache_insert", False) for req in batch.reqs)
    scheduler.process_batch_result(batch, None)
    assert [getattr(req, "skip_radix_cache_insert", False) for req in batch.reqs] == [
        True,
        True,
        False,
    ]
    scheduler.process_batch_result(batch, None)

    assert seen == [
        [False, False, False],
        [False, False, False],
        [True, True, False],
    ]

    first.req.reset_for_retract()
    assert first.req.extra_key == "qwen3_tts:prompt:v1"
    assert first.req.skip_radix_cache_insert


def test_qwen3_tts_prepared_payload_missing_state_fails_without_rebuild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    payload = make_payload(inputs="target")
    payload.data = {
        qwen3_request_builders._QWEN3_TTS_PREPARED_MARKER: "missing"
    }  # noqa: leading-underscore  # production name

    with pytest.raises(RuntimeError, match="must not rebuild"):
        build_sglang_qwen3_tts_request(
            payload,
            model=SimpleNamespace(
                config=SimpleNamespace(codec_eos_token_id=42, vocab_size=1200)
            ),
            wrapper=object(),
            samples_on_device=False,
        )


@pytest.mark.parametrize(
    ("instructions", "speech_input_tokens"),
    [
        ("  calm  ", 14),
        ("   ", 6),
        (None, 6),
    ],
)
def test_qwen3_tts_prepare_custom_voice_uses_speaker_path(
    monkeypatch: pytest.MonkeyPatch,
    instructions: str | None,
    speech_input_tokens: int,
) -> None:
    calls: list[tuple[str, object]] = []

    class FakeWrapper:
        def _build_assistant_text(self, text):
            return f"assistant:{text}"

        def _build_instruct_text(self, text):
            return f"instruct:{text}"

        def _tokenize_texts(self, texts):
            return [
                torch.arange(len(text), dtype=torch.long).unsqueeze(0) for text in texts
            ]

        def _merge_generate_kwargs(self, **kwargs):
            return kwargs

        def create_voice_clone_prompt(self, **kwargs):
            calls.append(("base", kwargs))
            return []

    class FakeModel:
        tts_model_type = "custom_voice"
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(4, 4))

        def build_custom_voice_inputs(self, **kwargs):
            calls.append(("custom", kwargs))
            return (
                torch.ones(1, 3, 4),
                torch.ones(1, 3, dtype=torch.long),
                torch.ones(1, 1, 4),
                None,
            )

    payload = make_payload(
        inputs="target",
        params={"max_new_tokens": 64},
        tts_params={
            "task_type": "CustomVoice",
            "voice": "Ryan",
            "instructions": instructions,
        },
    )
    prepared = qwen3_request_builders.prepare_qwen3_tts_request(
        payload,
        model=FakeModel(),
        wrapper=FakeWrapper(),
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )

    assert prepared.state.task_type == "CustomVoice"
    assert prepared.state.voice == "Ryan"
    assert prepared.state.speech_input_tokens == speech_input_tokens
    assert [name for name, _ in calls] == ["custom"]
    kwargs = calls[0][1]
    assert kwargs["voice"] == "Ryan"
    assert (kwargs["instruct_id"] is not None) == bool(
        instructions and instructions.strip()
    )


def test_qwen3_tts_prepare_voice_design_uses_instruction_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict] = []

    class FakeWrapper:
        def _build_assistant_text(self, text):
            return f"assistant:{text}"

        def _build_instruct_text(self, text):
            return f"instruct:{text}"

        def _tokenize_texts(self, texts):
            return [torch.arange(8, dtype=torch.long).unsqueeze(0) for _ in texts]

        def _merge_generate_kwargs(self, **kwargs):
            return kwargs

    class FakeModel:
        tts_model_type = "voice_design"
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(4, 4))

        def build_voice_design_inputs(self, **kwargs):
            calls.append(kwargs)
            return (
                torch.ones(1, 3, 4),
                torch.ones(1, 3, dtype=torch.long),
                torch.ones(1, 1, 4),
                None,
            )

    prepared = qwen3_request_builders.prepare_qwen3_tts_request(
        make_payload(
            inputs="target",
            tts_params={
                "task_type": "VoiceDesign",
                "instructions": "A warm adult voice.",
            },
        ),
        model=FakeModel(),
        wrapper=FakeWrapper(),
        prompt_constants=placeholder_prompt_constants(),
        prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
    )

    assert prepared.state.task_type == "VoiceDesign"
    assert prepared.state.instructions == "A warm adult voice."
    assert len(calls) == 1
    assert calls[0]["instruct_id"] is not None


@pytest.mark.parametrize(
    ("model_type", "tts_params", "message"),
    [
        ("base", {}, "Base requires ref_audio or references"),
        ("base", {"task_type": "Base"}, "Base requires reference audio"),
        (
            "base",
            {"task_type": "Base", "ref_audio": "ref.wav", "x_vector_only_mode": False},
            "Base requires non-empty ref_text",
        ),
        ("base", {"task_type": "CustomVoice"}, "Base checkpoint does not support"),
        ("base", {"task_type": "Clone"}, "task_type must be one of"),
        ("voice_design", {}, "VoiceDesign checkpoint does not support"),
        (
            "voice_design",
            {"task_type": "VoiceDesign"},
            "VoiceDesign requires instructions",
        ),
        (
            "voice_design",
            {
                "task_type": "VoiceDesign",
                "instructions": "A warm voice.",
                "ref_text": "hi",
            },
            "VoiceDesign does not accept ref_text",
        ),
    ],
)
def test_qwen3_tts_request_contract_errors_are_bad_requests(
    model_type: str, tts_params: dict[str, str | bool], message: str
) -> None:
    class FakeWrapper:
        def _merge_generate_kwargs(self, **kwargs):
            return kwargs

    model = SimpleNamespace(tts_model_type=model_type)

    with pytest.raises(ValueError, match=message) as raised:
        qwen3_request_builders.prepare_qwen3_tts_request(
            make_payload(inputs="target", tts_params=tts_params),
            model=model,
            wrapper=FakeWrapper(),
            prompt_constants=placeholder_prompt_constants(),
            prompt_row_cache_keys=placeholder_prompt_row_cache_keys(),
        )

    assert is_bad_request_error(raised.value)


def test_qwen3_tts_preprocessing_abort_cleans_prepared_state() -> None:
    """Aborting after preprocessing stored tensors must release the handoff."""
    from sglang_omni.models.qwen3_tts import stages

    request_id = "req-prepared-abort"
    try:
        with (
            qwen3_request_builders._PREPARED_REQUESTS_LOCK
        ):  # noqa: leading-underscore  # production name
            qwen3_request_builders._PREPARED_REQUESTS[request_id] = (
                object()
            )  # noqa: leading-underscore  # production name

        scheduler = stages.create_preprocessing_executor("model")
        scheduler.abort(request_id)

        with (
            qwen3_request_builders._PREPARED_REQUESTS_LOCK
        ):  # noqa: leading-underscore  # production name
            assert (
                request_id not in qwen3_request_builders._PREPARED_REQUESTS
            )  # noqa: leading-underscore  # production name
    finally:
        qwen3_request_builders.cleanup_prepared_qwen3_tts_request(request_id)


def test_qwen3_tts_preprocessing_abort_race_cleans_late_prepared_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If preprocessing finishes after abort, its late prepared tensors are dropped."""
    from sglang_omni.models.qwen3_tts import stages

    request_id = "req-preprocess-race"
    started = threading.Event()
    release = threading.Event()

    def fake_preprocess(payload: StagePayload, **_: object) -> StagePayload:
        started.set()
        assert release.wait(timeout=2.0)
        with (
            qwen3_request_builders._PREPARED_REQUESTS_LOCK
        ):  # noqa: leading-underscore  # production name
            qwen3_request_builders._PREPARED_REQUESTS[payload.request_id] = (
                object()
            )  # noqa: leading-underscore  # production name
        return payload

    monkeypatch.setattr(stages, "preprocess_qwen3_tts_payload", fake_preprocess)
    scheduler = stages.create_preprocessing_executor("model")
    payload = make_payload(inputs="target")
    payload.request_id = request_id

    thread = threading.Thread(target=scheduler.start, daemon=True)
    try:
        thread.start()
        scheduler.inbox.put(
            IncomingMessage(
                request_id=request_id,
                type="new_request",
                data=payload,
            )
        )
        assert started.wait(timeout=2.0)

        scheduler.abort(request_id)
        release.set()

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with (
                qwen3_request_builders._PREPARED_REQUESTS_LOCK
            ):  # noqa: leading-underscore  # production name
                if (
                    request_id not in qwen3_request_builders._PREPARED_REQUESTS
                ):  # noqa: leading-underscore  # production name
                    break
            time.sleep(0.01)

        assert scheduler.outbox.empty()
        with (
            qwen3_request_builders._PREPARED_REQUESTS_LOCK
        ):  # noqa: leading-underscore  # production name
            assert (
                request_id not in qwen3_request_builders._PREPARED_REQUESTS
            )  # noqa: leading-underscore  # production name
    finally:
        release.set()
        scheduler.stop()
        thread.join(timeout=2.0)
        qwen3_request_builders.cleanup_prepared_qwen3_tts_request(request_id)


def test_qwen3_tts_ar_scheduler_abort_cleans_prepared_state() -> None:
    """The AR scheduler abort path also owns the prepared handoff cleanup."""
    request_id = "req-ar-abort"
    try:
        with (
            qwen3_request_builders._PREPARED_REQUESTS_LOCK
        ):  # noqa: leading-underscore  # production name
            qwen3_request_builders._PREPARED_REQUESTS[request_id] = (
                object()
            )  # noqa: leading-underscore  # production name

        scheduler = object.__new__(OmniScheduler)
        scheduler.enable_overlap = False
        scheduler.inflight_steps = InflightSteps()
        scheduler.abort_callback = (
            qwen3_request_builders.cleanup_prepared_qwen3_tts_request
        )
        scheduler.aborted_request_ids = set()
        scheduler.aborted_request_id_order = deque()
        scheduler.pending_stream_ingress = {}
        scheduler.deferred_request_payloads = {}
        scheduler.dirty_deferred_request_ids = set()
        scheduler.first_emit_done = set()
        scheduler.prefill_start_done = set()
        scheduler.prefill_end_done = set()
        scheduler.waiting_queue = []
        scheduler.request_admission_lock = threading.RLock()
        scheduler.request_build_executor = None
        scheduler.request_build_max_pending = 0
        scheduler.pending_request_builds = {}
        scheduler.pending_request_admissions = {}
        scheduler.backlogged_request_build_payloads = []
        scheduler.request_build_max_pending_observed = 0
        scheduler.running_batch = SimpleNamespace(reqs=[], batch_is_full=False)
        scheduler.cur_batch = None
        scheduler.last_batch = None
        scheduler.async_pending = None
        scheduler.inbox = Queue()

        scheduler.abort(request_id)

        with (
            qwen3_request_builders._PREPARED_REQUESTS_LOCK
        ):  # noqa: leading-underscore  # production name
            assert (
                request_id not in qwen3_request_builders._PREPARED_REQUESTS
            )  # noqa: leading-underscore  # production name
    finally:
        qwen3_request_builders.cleanup_prepared_qwen3_tts_request(request_id)


def test_qwen3_tts_prefill_attaches_runner_composed_embeddings_to_sidecar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefill conditioning stays outside upstream graph-admission fields."""
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts.model_runner import Qwen3TTSModelRunner

    calls: list[str] = []
    input_embeds = torch.ones(3, 2)
    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    runner.model = SimpleNamespace(
        prepare_decode_buffers=lambda requests: calls.append("prepare")
    )
    runner.build_prefill_input_embeds = (
        lambda forward_batch, requests: calls.append("embeds") or input_embeds
    )
    mm_inputs = [object()]
    forward_batch = SimpleNamespace(
        input_ids=torch.zeros(3, dtype=torch.long),
        input_embeds=None,
        replace_embeds=None,
        mm_inputs=mm_inputs,
        positions=torch.arange(3),
        mrope_positions=None,
    )

    runner.before_prefill(forward_batch, object(), [object()])

    sidecar = get_omni_prefill_inputs(forward_batch)
    assert sidecar is not None
    assert sidecar.input_embeds is input_embeds
    assert forward_batch.input_embeds is None
    assert forward_batch.mm_inputs is mm_inputs
    assert calls == ["prepare", "embeds"]
    assert forward_batch.mrope_positions is None


def test_qwen3_tts_prefill_uses_shared_late_bound_forward_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The standard generation path late-binds Qwen conditioning and request ids."""
    install_fake_sglang(monkeypatch)
    from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner
    from sglang_omni.models.qwen3_tts.model_runner import Qwen3TTSModelRunner

    input_embeds = torch.arange(6, dtype=torch.float32).view(3, 2)
    received: dict[str, object] = {}

    class FakeTalker:
        def prepare_decode_buffers(self, requests) -> None:
            received["prepared_requests"] = requests

        def __call__(self, **kwargs):
            received.update(kwargs)
            return "logits"

    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    runner.model = FakeTalker()
    runner.build_prefill_input_embeds = lambda _batch, _requests: input_embeds

    shared_runner = SGLModelRunner.__new__(SGLModelRunner)
    shared_runner.support_pp = False
    shared_runner.is_generation = True
    shared_runner.dtype = torch.float32

    def forward_batch_generation(forward_batch):
        kwargs = shared_runner._extend_forward_kwargs(
            forward_batch, object()
        )  # noqa: leading-underscore  # production name
        logits_output = runner.model(
            input_ids=forward_batch.input_ids,
            positions=forward_batch.positions,
            forward_batch=forward_batch,
            **kwargs,
        )
        return SimpleNamespace(logits_output=logits_output, next_token_ids=None)

    runner.tp_worker = SimpleNamespace(
        forward_batch_generation=forward_batch_generation,
        model_runner=SimpleNamespace(prefill_cuda_graph_runner=None),
    )
    requests = [SimpleNamespace(request_id="request-a")]
    forward_batch = SimpleNamespace(
        input_ids=torch.zeros(3, dtype=torch.long),
        input_embeds=None,
        replace_embeds=None,
        replace_positions=None,
        mm_inputs=[None],
        batch_size=1,
        rids=["request-a"],
        positions=torch.arange(3),
    )
    schedule_batch = SimpleNamespace(is_prefill_only=True)

    result = runner.prepare_and_forward(
        forward_batch,
        schedule_batch,
        requests,
        is_prefill=True,
    )

    assert result.logits_output == "logits"
    assert received["input_embeds"] is input_embeds
    assert received["omni_prefill_rids"] is forward_batch.rids
    assert forward_batch.input_embeds is None
    assert get_omni_prefill_inputs(forward_batch) is None


@pytest.mark.parametrize(
    ("preset_seeds", "request_seeds", "sampled_seeds"),
    [
        (None, (123, None), [101, 202]),
        (None, (None, None), None),
        (torch.tensor([42, 42]), (None, None), [101, 202]),
    ],
    ids=["request_seed", "unseeded", "deterministic_inference"],
)
def test_qwen3_tts_sampling_installs_semantic_seeds_for_a_seeded_batch(
    monkeypatch: pytest.MonkeyPatch,
    preset_seeds: torch.Tensor | None,
    request_seeds: tuple[int | None, int | None],
    sampled_seeds: list[int] | None,
) -> None:
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts.model_runner import Qwen3TTSModelRunner

    sample_calls: list[list[int] | None] = []

    def sample(logits_output, forward_batch):
        del logits_output
        sampling_seeds = forward_batch.sampling_info.sampling_seeds
        sample_calls.append(None if sampling_seeds is None else sampling_seeds.tolist())
        return torch.tensor([2, 3], dtype=torch.long)

    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    runner.model = SimpleNamespace(
        semantic_sampling_seed_tensor=torch.tensor([101, 202], dtype=torch.long),
        config=SimpleNamespace(vocab_size=1200, codec_eos_token_id=1100),
    )
    runner.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(sample=sample))
    forward_batch = SimpleNamespace(
        sampling_info=SimpleNamespace(
            sampling_seeds=preset_seeds,
            penalties=None,
            facts=SamplingFacts(need_top_k=True),
        )
    )
    logits_output = SimpleNamespace(next_token_logits=torch.zeros((2, 4)))
    requests = [
        SimpleNamespace(
            data=SimpleNamespace(
                req=SimpleNamespace(
                    sampling_params=SimpleNamespace(
                        repetition_penalty=1.0, sampling_seed=request_seed
                    ),
                    output_ids=[],
                ),
                return_logprob=False,
            )
        )
        for request_seed in request_seeds
    ]

    token_ids = runner.sample_next_token_ids(
        logits_output,
        forward_batch,
        object(),
        requests,
    )

    assert token_ids.tolist() == [2, 3]
    assert sample_calls == [sampled_seeds]


def test_qwen3_tts_collect_codes_excludes_semantic_eos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts.model_runner import Qwen3TTSModelRunner

    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    runner.has_pending_code_step = False

    def code_predictor_forward(layer0_codes, hidden, semantic_positions=None):
        assert layer0_codes.tolist() == [[7], [42]]
        assert hidden.shape == (2, 1, 4)
        assert semantic_positions.tolist() == [3, 3]

    runner.model = SimpleNamespace(
        config=SimpleNamespace(codec_eos_token_id=42),
        code_predictor_forward=code_predictor_forward,
        output_codes=torch.tensor([[1, 2], [3, 4]], dtype=torch.long),
        output_embeds=torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
    )
    result = SimpleNamespace(
        next_token_ids=torch.tensor([7, 42], dtype=torch.long),
        logits_output=SimpleNamespace(hidden_states=torch.ones((2, 4))),
    )
    schedule_batch = SimpleNamespace(output_ids=None)
    forward_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: True),
        positions=torch.tensor([3, 3], dtype=torch.long),
    )
    requests = [
        SimpleNamespace(
            request_id="active",
            data=Qwen3TTSSGLangRequestData(req=SimpleNamespace()),
        ),
        SimpleNamespace(
            request_id="eos",
            data=Qwen3TTSSGLangRequestData(req=SimpleNamespace()),
        ),
    ]
    scheduler_output = SimpleNamespace(requests=requests, chunked_request=None)

    runner.collect_codes(result, forward_batch, schedule_batch, requests)

    assert requests[0].data.output_codes == []
    assert requests[1].data.output_codes == []

    runner.post_process_outputs(
        result,
        scheduler_output,
        {
            "active": RequestOutput("active", data=7),
            "eos": RequestOutput("eos", data=42),
        },
    )

    assert [chunk.tolist() for chunk in requests[0].data.output_codes] == [[1, 2]]
    assert requests[0].data.latest_stream_code_chunk.tolist() == [1, 2]
    assert len(requests[0].data.pending_feedback_queue) == 1
    assert requests[1].data.output_codes == []
    assert len(requests[1].data.pending_feedback_queue) == 0

    runner.post_process_outputs(result, scheduler_output, {})
    assert len(requests[0].data.output_codes) == 1


def test_qwen3_tts_steady_decode_reports_cuda_graph_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decode should use SGLang's graph-capable forward result."""
    install_fake_sglang(monkeypatch)
    from sglang.srt.model_executor import forward_batch_info

    from sglang_omni.models.qwen3_tts.model_runner import Qwen3TTSModelRunner

    fake_forward_batch = SimpleNamespace(
        input_ids=torch.tensor([1]),
        forward_mode=SimpleNamespace(is_decode=lambda: True),
        positions=torch.tensor([0]),
        mrope_positions=None,
    )
    monkeypatch.setattr(
        forward_batch_info.ForwardBatch,
        "init_new",
        staticmethod(
            lambda model_worker_batch, model_runner, *, capture_hidden_mode=None, return_hidden_states_before_norm: fake_forward_batch
        ),
    )

    class FakeQwenModel:
        config = SimpleNamespace(codec_eos_token_id=-1)

        def __init__(self) -> None:
            self.decode_feedback_embedding = torch.nn.Embedding(1, 4)
            self.output_codes = torch.ones(1, 2)
            self.output_embeds = torch.ones(1, 4)
            self.prepare_calls = 0

        def prepare_decode_buffers(self, requests) -> None:
            del requests
            self.prepare_calls += 1

        def code_predictor_forward(
            self,
            layer0_codes,
            hidden,
            semantic_positions=None,
        ) -> None:
            del layer0_codes, hidden, semantic_positions

    class FakeTPWorker:
        gpu_id = 0
        model_runner = SimpleNamespace(model=FakeQwenModel())

        def forward_batch_generation(self, forward_batch):
            del forward_batch
            return SimpleNamespace(
                logits_output=SimpleNamespace(hidden_states=torch.ones(1, 4)),
                next_token_ids=torch.tensor([7]),
                can_run_cuda_graph=True,
            )

    class FakeOutputProcessor:
        capture_hidden = False

        def process(self, model_output, scheduler_output, host_token_ids=None):
            del model_output, host_token_ids
            return {
                req.request_id: RequestOutput(req.request_id, data=7)
                for req in scheduler_output.requests
            }

    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    runner.tp_worker = FakeTPWorker()
    runner.output_processor = FakeOutputProcessor()
    runner.device = torch.device("cpu")
    runner.row_ids_cache = None
    runner.model = runner.tp_worker.model_runner.model
    runner.bind_execution_bridge(FakeExecutionBridge())

    data = SimpleNamespace(
        req=SimpleNamespace(
            sampling_params=SimpleNamespace(repetition_penalty=1.0),
        ),
        output_codes=[],
        pending_feedback_queue=[torch.ones(4)],
        pending_text_queue=[torch.zeros(4)],
        decode_input_embeds=[],
        generation_steps=0,
        speech_output_tokens=0,
        extra_model_outputs={},
    )
    request = SimpleNamespace(request_id="req", data=data)
    schedule_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend=lambda: False),
        is_prefill_only=False,
    )

    output = runner.execute(
        SchedulerOutput(requests=[request], batch_data=schedule_batch)
    )

    assert output.can_run_cuda_graph is True
    assert data.speech_output_tokens == 1
    assert runner.model.prepare_calls == 1
    assert fake_forward_batch.input_ids.tolist() == [0]
    assert torch.equal(runner.model.decode_feedback_embedding.weight[0], torch.ones(4))


def test_qwen3_tts_decode_feedback_empty_batch_noops() -> None:
    from sglang_omni.models.qwen3_tts.model_runner import Qwen3TTSModelRunner

    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    runner.model = SimpleNamespace(
        decode_feedback_embedding=torch.nn.Embedding(1, 4),
    )
    forward_batch = SimpleNamespace(input_ids=torch.empty(0, dtype=torch.long))

    runner.write_feedback_buffers(forward_batch, [])

    assert forward_batch.input_ids.numel() == 0


def layerless_qwen3_tts_text_model(decode_rows: int) -> torch.nn.Module:
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalkerTextModel

    class IdentityNorm(torch.nn.Module):
        def forward(self, hidden_states, residual=None):
            if residual is None:
                return hidden_states
            return hidden_states, residual

    model = Qwen3TTSTalkerTextModel.__new__(Qwen3TTSTalkerTextModel)
    torch.nn.Module.__init__(model)
    model.codec_embedding = torch.nn.Embedding(8, 4)
    model.layers = torch.nn.ModuleList([])
    model.cutedsl_layers = None
    model.start_layer = 0
    model.end_layer = 0
    model.norm = IdentityNorm()
    model.decode_feedback_embedding = torch.nn.Embedding(decode_rows, 4)
    model.decode_feedback_embedding.weight.requires_grad_(False)
    return model


def test_qwen3_tts_decode_forward_reads_the_decode_feedback_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    model = layerless_qwen3_tts_text_model(decode_rows=1)
    with torch.no_grad():
        model.decode_feedback_embedding.weight[0].fill_(7.0)

    output = model.forward(
        input_ids=torch.tensor([0]),
        positions=torch.tensor([0]),
        forward_batch=SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode=lambda: True),
        ),
    )

    assert torch.equal(output, model.decode_feedback_embedding.weight[:1])


def test_qwen3_tts_extend_forward_reads_its_input_embeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    model = layerless_qwen3_tts_text_model(decode_rows=1)
    input_embeds = torch.arange(20, dtype=torch.float32).reshape(5, 4)

    output = model.forward(
        input_ids=torch.tensor([3, 1, 4, 1, 5]),
        positions=torch.arange(5),
        forward_batch=SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode=lambda: False),
        ),
        input_embeds=input_embeds,
    )

    assert torch.equal(output, input_embeds)


def test_qwen3_tts_prepare_decode_buffers_collects_private_subtalker_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = Qwen3TTSTalker.__new__(Qwen3TTSTalker)
    talker.config = SimpleNamespace(
        code_predictor_config=SimpleNamespace(vocab_size=2048)
    )
    talker.model = SimpleNamespace(
        codec_embedding=SimpleNamespace(weight=torch.empty(1, device="cpu"))
    )
    talker.sub_temperature_tensor = torch.empty(2, dtype=torch.float32)
    talker.sub_top_p_tensor = torch.empty(2, dtype=torch.float32)
    talker.sub_top_k_tensor = torch.empty(2, dtype=torch.long)
    talker.semantic_sampling_seed_tensor = torch.empty(2, dtype=torch.long)
    talker.sub_sampling_seed_tensor = torch.empty(2, dtype=torch.long)
    talker.sub_do_sample_tensor = torch.empty(2, dtype=torch.bool)
    talker.decode_prep_rids = None
    talker.decode_prep_epoch = 0
    requests = [
        SimpleNamespace(
            data=Qwen3TTSSGLangRequestData(
                semantic_sampling_seed=5,
                subtalker_dosample=True,
                subtalker_temperature=0.8,
                subtalker_top_p=0.9,
                subtalker_top_k=40,
                subtalker_sampling_seed=7,
            )
        ),
        SimpleNamespace(
            data=Qwen3TTSSGLangRequestData(
                semantic_sampling_seed=9,
                subtalker_dosample=False,
                subtalker_temperature=1.0,
                subtalker_top_p=1.0,
                subtalker_top_k=-1,
                subtalker_sampling_seed=11,
            )
        ),
    ]

    Qwen3TTSTalker.prepare_decode_buffers(talker, requests)

    assert talker.sub_batch_size == 2
    assert talker.semantic_sampling_seed_tensor[:2].tolist() == [5, 9]
    assert talker.sub_sampling_seed_tensor[:2].tolist() == [7, 11]
    assert talker.sub_temperature_tensor[:2].tolist() == pytest.approx([0.8, 1.0])
    assert talker.sub_top_k_tensor[:2].tolist() == [40, 1]
    assert talker.sub_do_sample_tensor[:2].tolist() == [True, False]
    assert talker.sub_has_sampled_rows is True
    assert talker.sub_has_argmax_rows is True
    assert talker.sub_sampled_has_top_p is True
    # top_k=40 ladder-quantizes to 50 (shared predictor-graph key width).
    assert talker.sub_sampled_max_top_k == 50
    assert talker.sub_sampled_has_unbounded_top_k is False


def test_qwen3_tts_prepare_decode_buffers_stages_the_temperature_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    import sglang_omni.models.qwen3_tts.sglang_model as sglang_model_module
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    sampled_temperatures = [0.0, 1e-12, 9.999999e-6, 1e-5, 1.0000001e-5, 0.9]
    sampled_rows = len(sampled_temperatures)
    batch_size = sampled_rows + 1
    vocab_size = 64
    talker = Qwen3TTSTalker.__new__(Qwen3TTSTalker)
    talker.config = SimpleNamespace(
        num_code_groups=16,
        code_predictor_config=SimpleNamespace(vocab_size=vocab_size),
    )
    talker.sub_temperature_tensor = torch.empty(batch_size, dtype=torch.float32)
    talker.sub_top_p_tensor = torch.empty(batch_size, dtype=torch.float32)
    talker.sub_top_k_tensor = torch.empty(batch_size, dtype=torch.long)
    talker.semantic_sampling_seed_tensor = torch.empty(batch_size, dtype=torch.long)
    talker.sub_sampling_seed_tensor = torch.empty(batch_size, dtype=torch.long)
    talker.sub_do_sample_tensor = torch.empty(batch_size, dtype=torch.bool)
    talker.decode_prep_rids = None
    talker.decode_prep_epoch = 0
    talker.sub_seed_offsets = torch.arange(1, 16, dtype=torch.long)

    def data(temperature: float, dosample: bool) -> Qwen3TTSSGLangRequestData:
        return Qwen3TTSSGLangRequestData(
            semantic_sampling_seed=1,
            subtalker_dosample=dosample,
            subtalker_temperature=temperature,
            subtalker_top_p=1.0,
            subtalker_top_k=50,
            subtalker_sampling_seed=2,
        )

    requests = [
        SimpleNamespace(data=data(temperature, True))
        for temperature in sampled_temperatures
    ]
    requests.append(SimpleNamespace(data=data(1e-7, False)))

    Qwen3TTSTalker.prepare_decode_buffers(talker, requests)

    staged = talker.sub_temperature_tensor
    expected = torch.tensor(sampled_temperatures, dtype=torch.float32).clamp_min(1e-5)
    assert torch.equal(
        staged[:sampled_rows].view(torch.int32), expected.view(torch.int32)
    )
    assert staged[sampled_rows].item() == 1.0

    received: list[torch.Tensor] = []

    def record_logprobs(logprobs, seeds, positions):
        del seeds, positions
        received.append(logprobs.detach().clone())
        return torch.zeros((logprobs.shape[0], 1), dtype=torch.long)

    monkeypatch.setattr(sglang_model_module, "multinomial_with_seed", record_logprobs)
    pattern = torch.linspace(-1.0, 1.0, vocab_size, dtype=torch.float32)
    logits = (
        torch.tensor(sampled_temperatures, dtype=torch.float32).unsqueeze(1) * pattern
    )
    tokens = Qwen3TTSTalker.sample_subtalker_token_seeded(
        talker,
        logits,
        sub_positions=torch.arange(sampled_rows, dtype=torch.long),
    )

    assert tokens.shape == (sampled_rows,)
    (logprobs,) = received
    top_scores, _ = torch.topk(logits / expected.unsqueeze(1), 50, dim=-1)
    assert torch.isfinite(logprobs).all()
    assert torch.allclose(logprobs, torch.log_softmax(top_scores, dim=-1), atol=1e-6)


def test_qwen3_tts_prepare_decode_buffers_requires_owned_request_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = Qwen3TTSTalker.__new__(Qwen3TTSTalker)
    talker.sub_temperature_tensor = torch.empty(1, dtype=torch.float32)
    requests = [SimpleNamespace(data=SimpleNamespace())]

    with pytest.raises(TypeError, match="request data with"):
        Qwen3TTSTalker.prepare_decode_buffers(talker, requests)


def test_qwen3_tts_subtalker_sampling_batches_argmax_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = Qwen3TTSTalker.__new__(Qwen3TTSTalker)
    talker.sub_batch_size = 2
    talker.sub_has_sampled_rows = False

    tokens = Qwen3TTSTalker.sample_subtalker_token(
        talker,
        torch.tensor([[0.1, 0.9], [0.7, 0.2]]),
        sub_positions=None,
    )

    assert tokens.tolist() == [1, 0]


def test_qwen3_tts_subtalker_sampling_batches_sampled_path_without_global_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts import sglang_model
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = Qwen3TTSTalker.__new__(Qwen3TTSTalker)
    talker.config = SimpleNamespace(num_code_groups=4)
    talker.sub_batch_size = 2
    talker.sub_temperature_tensor = torch.tensor([1.0, 1.0])
    talker.sub_top_p_tensor = torch.tensor([1.0, 1.0])
    talker.sub_top_k_tensor = torch.tensor([-1, -1])
    talker.sub_sampling_seed_tensor = torch.tensor([17, 23])
    talker.sub_seed_offsets = torch.arange(1, 4)
    talker.sub_has_sampled_rows = True
    talker.sub_has_argmax_rows = False
    talker.sub_sampled_has_top_p = False
    talker.sub_sampled_max_top_k = 0
    talker.sub_sampled_has_unbounded_top_k = True

    sampler_calls = []

    def fake_multinomial_with_seed(logprobs, seed, positions):
        assert torch.all(logprobs <= 0)
        assert torch.allclose(logprobs.exp().sum(dim=1), torch.ones(logprobs.shape[0]))
        sampler_calls.append(
            {
                "logprobs": logprobs.detach().clone(),
                "seed": seed.detach().clone(),
                "positions": positions.detach().clone(),
            }
        )
        return torch.zeros(
            (logprobs.shape[0], 1), device=logprobs.device, dtype=torch.long
        )

    monkeypatch.setattr(
        sglang_model, "multinomial_with_seed", fake_multinomial_with_seed
    )

    def fail_multinomial(*args, **kwargs):
        del args, kwargs
        raise AssertionError("sampled subtalker path must not use global RNG")

    monkeypatch.setattr(torch, "multinomial", fail_multinomial)

    sub_positions = talker.sub_seed_positions(torch.tensor([3, 3]))
    tokens = Qwen3TTSTalker.sample_subtalker_token(
        talker,
        torch.tensor([[0.0, 0.0], [0.0, 0.0]]),
        sub_positions=sub_positions[0],
    )

    assert tokens.shape == (2,)
    assert tokens.dtype == torch.long
    assert set(tokens.tolist()) <= {0, 1}
    assert sampler_calls[0]["seed"].tolist() == [17, 23]
    assert sampler_calls[0]["positions"].tolist() == [10, 10]

    Qwen3TTSTalker.sample_subtalker_token(
        talker,
        torch.tensor([[0.0, 0.0], [0.0, 0.0]]),
        sub_positions=sub_positions[1],
    )

    assert sampler_calls[1]["positions"].tolist() == [11, 11]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qwen3_tts_predictor_overwrites_reused_outputs(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = Qwen3TTSTalker.__new__(Qwen3TTSTalker)
    talker.config = SimpleNamespace(num_code_groups=4)
    talker.predictor_k_cache = torch.empty(0, dtype=dtype)
    talker.output_codes = torch.full((5, 4), -1, dtype=torch.long)
    talker.output_embeds = torch.full((5, 8), float("nan"), dtype=dtype)
    talker.predictor_projected_embeddings = None
    talker.sub_has_sampled_rows = False
    talker.sub_batch_size = 5
    embeddings = [
        torch.nn.Embedding.from_pretrained(
            (torch.arange(64).reshape(8, 8) / 16 + group).to(dtype)
        )
        for group in range(4)
    ]
    projection_inputs = []

    def project_input(hidden_states):
        projection_inputs.append(hidden_states.clone())
        return hidden_states * 2

    def predictor_forward_tokens(*, token_embeds, batch_size, cache_len):
        assert token_embeds.shape[0] == batch_size
        assert cache_len in (0, 2, 3)
        return token_embeds.clone()

    class FixedHead:
        def __init__(self, token: int) -> None:
            self.token = token

        def __call__(self, hidden_states):
            logits = torch.zeros((*hidden_states.shape[:2], 8), dtype=dtype)
            logits[..., self.token] = 1
            return logits, None

    talker.get_input_embeddings = lambda: embeddings[0]
    talker.predictor_forward_tokens = predictor_forward_tokens
    talker.code_predictor = SimpleNamespace(
        model=SimpleNamespace(
            codec_embedding=SimpleNamespace(
                weight=torch.stack([embedding.weight for embedding in embeddings[1:]])
            )
        ),
        lm_head=[FixedHead(token) for token in (1, 2, 3)],
        project_input=project_input,
    )
    for step, batch_size in enumerate((3, 1, 4)):
        layer0 = (torch.arange(batch_size) + step).remainder(8).unsqueeze(1)
        expected_codes = torch.cat(
            (layer0, torch.tensor([[1, 2, 3]]).expand(batch_size, -1)), dim=1
        )
        expected_embeds = embeddings[0](layer0[:, 0]).clone()
        for group in range(1, 4):
            expected_embeds.add_(embeddings[group](expected_codes[:, group]))
        inactive_codes = talker.output_codes[batch_size:].clone()
        inactive_embeds = talker.output_embeds[batch_size:].clone()
        projection_inputs.clear()
        actual_codes, actual_embeds = talker.code_predictor_forward_incremental(
            layer0, torch.zeros((batch_size, 1, 8), dtype=dtype)
        )
        torch.testing.assert_close(actual_codes[..., 0], expected_codes, rtol=0, atol=0)
        torch.testing.assert_close(actual_embeds[:, 0], expected_embeds, rtol=0, atol=0)
        torch.testing.assert_close(talker.output_codes[batch_size:], inactive_codes)
        torch.testing.assert_close(
            talker.output_embeds[batch_size:], inactive_embeds, equal_nan=True
        )
        assert len(projection_inputs) == 3


def test_qwen3_tts_npu_topp_sampling_stays_device_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts import sampling_kernels
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker
    from sglang_omni.platforms import current_platform

    if not current_platform.is_npu():
        pytest.skip("requires Ascend NPU")
    else:
        pass

    talker = Qwen3TTSTalker.__new__(Qwen3TTSTalker)
    talker.sub_temperature_tensor = torch.tensor([1.0], device="npu")
    talker.sub_top_p_tensor = torch.tensor([0.8], device="npu")
    talker.sub_top_k_tensor = torch.tensor([-1], device="npu")
    talker.sub_sampling_seed_tensor = torch.tensor([17], device="npu")
    talker.sub_sampled_has_top_p = True
    talker.sub_sampled_max_top_k = 0
    talker.sub_sampled_has_unbounded_top_k = True

    def fail_cpu_hash(*args, **kwargs):
        del args, kwargs
        raise AssertionError("NPU Top-P sampling must not call the CPU hash path")

    monkeypatch.setattr(sampling_kernels, "murmur_hash32_pytorch_impl", fail_cpu_hash)
    token = Qwen3TTSTalker.sample_subtalker_token_seeded(
        talker,
        torch.tensor([[2.0, 1.0, 0.0, -1.0]], device="npu"),
        sub_positions=torch.tensor([10], device="npu"),
    )
    torch.npu.synchronize()

    assert token.device.type == "npu"
    assert 0 <= int(token.cpu()[0]) < 4


def test_qwen3_tts_subtalker_top_p_keeps_threshold_crossing_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts import sglang_model
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = Qwen3TTSTalker.__new__(Qwen3TTSTalker)
    talker.config = SimpleNamespace(num_code_groups=4)
    talker.sub_temperature_tensor = torch.tensor([1.0])
    talker.sub_top_p_tensor = torch.tensor([0.5])
    talker.sub_top_k_tensor = torch.tensor([-1])
    talker.sub_sampling_seed_tensor = torch.tensor([17])
    talker.sub_sampled_has_top_p = True
    talker.sub_sampled_max_top_k = 0
    talker.sub_sampled_has_unbounded_top_k = True
    sampler_calls = []

    def fake_multinomial_with_seed(logprobs, seed, positions):
        del seed, positions
        sampler_calls.append(logprobs.detach().clone())
        return torch.ones((1, 1), dtype=torch.long)

    monkeypatch.setattr(
        sglang_model, "multinomial_with_seed", fake_multinomial_with_seed
    )

    token = Qwen3TTSTalker.sample_subtalker_token_seeded(
        talker,
        torch.log(torch.tensor([[0.4, 0.35, 0.25]])),
        sub_positions=torch.tensor([1]),
    )

    assert torch.isfinite(sampler_calls[0]).tolist() == [[True, True, False]]
    assert torch.allclose(sampler_calls[0][0, :2].exp(), torch.tensor([0.4, 0.35]))
    assert token.item() == 1


@pytest.mark.parametrize(
    ("is_xpu", "device", "overrides", "expected"),
    [
        (True, "xpu:0", {}, {"attention_backend": "intel_xpu"}),
        (
            True,
            "xpu:1",
            {
                "attention_backend": None,
                "prefill_attention_backend": None,
                "decode_attention_backend": None,
            },
            {
                "attention_backend": "intel_xpu",
                "prefill_attention_backend": None,
                "decode_attention_backend": None,
            },
        ),
        (True, "cpu", {}, {}),
        (False, "xpu:0", {}, {}),
        (
            True,
            "xpu:0",
            {"attention_backend": "triton"},
            {"attention_backend": "triton"},
        ),
        (
            True,
            "xpu:0",
            {"prefill_attention_backend": "triton"},
            {"prefill_attention_backend": "triton"},
        ),
        (
            True,
            "xpu:0",
            {"decode_attention_backend": "triton"},
            {"decode_attention_backend": "triton"},
        ),
    ],
)
def test_qwen3_tts_engine_selects_xpu_attention_only_without_an_override(
    monkeypatch: pytest.MonkeyPatch,
    is_xpu: bool,
    device: str,
    overrides: dict[str, str | None],
    expected: dict[str, str | None],
) -> None:
    monkeypatch.setattr(qwen3_stages.current_platform, "is_xpu", lambda: is_xpu)
    builder = Qwen3TtsEngineBuilder()
    builder.device = device

    builder.adjust_overrides(overrides)

    assert overrides == expected


@pytest.mark.parametrize("value", [True, 1, "1", "true", " yes ", "on"])
def test_qwen3_tts_engine_rejects_torch_compile(value) -> None:
    from sglang_omni.models.qwen3_tts.engine_builder import Qwen3TtsEngineBuilder

    with pytest.raises(ValueError, match="Qwen3-TTS torch.compile is not supported"):
        Qwen3TtsEngineBuilder().adjust_overrides({"enable_torch_compile": value})


@pytest.mark.parametrize("value", [False, 0, "no", None])
def test_qwen3_tts_engine_accepts_disabled_torch_compile(value) -> None:
    from sglang_omni.models.qwen3_tts.engine_builder import Qwen3TtsEngineBuilder

    builder = Qwen3TtsEngineBuilder()
    builder.device = "cpu"
    builder.adjust_overrides({"enable_torch_compile": value})


def test_qwen3_tts_engine_accepts_64_batch_policy_and_enables_cuda_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    monkeypatch.setattr("sglang_omni.platforms.current_platform.is_cpu", lambda: False)
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    from transformers.utils import generic

    from sglang_omni.models.qwen3_tts import engine_builder
    from sglang_omni.models.qwen3_tts import engine_builder as engine_builder_mod
    from sglang_omni.models.qwen3_tts import request_builders as request_builders_mod
    from sglang_omni.models.qwen3_tts import stages
    from sglang_omni.models.qwen3_tts.request_builders import (
        clear_qwen3_tts_preprocessing_context,
    )
    from sglang_omni.scheduling import bootstrap as bootstrap_mod
    from sglang_omni.scheduling import omni_scheduler as scheduler_mod
    from sglang_omni.scheduling import sglang_backend

    check_model_inputs_calls = []
    expected_cuda_graph_bs = [
        1,
        2,
        4,
        8,
        12,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
    ]

    def transformers_56_check_model_inputs(func):
        check_model_inputs_calls.append(func)
        return f"wrapped:{func.__name__}"

    monkeypatch.setattr(
        generic, "check_model_inputs", transformers_56_check_model_inputs
    )
    monkeypatch.delitem(ROPE_INIT_FUNCTIONS, "default", raising=False)

    build_kwargs: dict = {}
    infrastructure_saw_deferred_capture: list[bool] = []
    init_graph_calls: list[bool] = []
    predictor_captures: list[tuple] = []
    events: list[str] = []

    class FakeModel:
        frame_state = None
        vocab_size = 3072
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4))
        speaker_encoder_graph_runner = None
        tts_model_type = "base"

        def build_prompt_constants(self):
            return placeholder_prompt_constants()

        def load_speech_tokenizer(self, tokenizer) -> None:
            self.speech_tokenizer = tokenizer

        def capture_predictor_graphs(
            self, *, do_sample: bool, top_k: int, top_p: float, semantic_top_k: int
        ) -> int:
            events.append("predictor_capture")
            predictor_captures.append((do_sample, top_k, top_p, semantic_top_k))
            return 6

    class FakePool:
        def get_kv_size_bytes(self):
            return 64 * 8192 * 1024, 64 * 8192 * 1024

    class FakeSGLangRunner:
        def __init__(self, server_args) -> None:
            self.server_args = server_args
            self.model = FakeModel()
            self.token_to_kv_pool = FakePool()

        def init_cuda_graphs(self) -> None:
            assert self.server_args.enable_torch_compile is False
            assert self.server_args.torch_compile_max_bs == 64
            events.append("init_graphs")
            init_graph_calls.append(True)

    class FakeWorker:
        speculative_worker = None

        def __init__(self, server_args) -> None:
            self.model_runner = FakeSGLangRunner(server_args)
            self.enable_prefill_input_embeds = False

    class FakeQwen3TTSModel:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def _merge_generate_kwargs(self, **kwargs):
            return {**self.kwargs["generate_defaults"], **kwargs}

    qwen_tts_module = types.ModuleType("qwen_tts")
    qwen_tts_module.Qwen3TTSModel = FakeQwen3TTSModel
    monkeypatch.setitem(sys.modules, "qwen_tts", qwen_tts_module)

    from sglang_omni.scheduling import engine_factory
    from sglang_omni.scheduling.generation_batch_policy import (
        validate_generation_batch_policy as validate_generation_batch_policy_impl,
    )

    monkeypatch.setattr(stages, "register_qwen3_tts_hf_config", lambda: None)
    monkeypatch.setattr(stages, "_resolve_checkpoint", lambda model_path: model_path)
    monkeypatch.setattr(
        engine_factory, "_resolve_checkpoint", lambda model_path: model_path
    )
    monkeypatch.setattr(
        engine_builder,
        "load_qwen3_tts_checkpoint_config",
        lambda model_path: {"tts_model_type": "base"},
    )

    validation_state: dict[str, object] = {}

    def record_generation_batch_validation(
        *, model_name, server_args, model_buffer_bs=None, allowed_prefill_backends=()
    ):
        decode_config = server_args.cuda_graph_config.decode
        validation_state.update(
            {
                "model_name": model_name,
                "max_running_requests": server_args.max_running_requests,
                "cuda_graph_max_bs": decode_config.max_bs,
                "cuda_graph_bs": list(decode_config.bs),
                "torch_compile_max_bs": server_args.torch_compile_max_bs,
                "enable_torch_compile": server_args.enable_torch_compile,
                "allowed_prefill_backends": tuple(allowed_prefill_backends),
            }
        )
        return validate_generation_batch_policy_impl(
            model_name=model_name,
            server_args=server_args,
            model_buffer_bs=model_buffer_bs,
            allowed_prefill_backends=allowed_prefill_backends,
        )

    monkeypatch.setattr(
        engine_factory,
        "validate_generation_batch_policy",
        record_generation_batch_validation,
    )
    monkeypatch.setattr(
        stages,
        "load_qwen3_tts_tokenizer",
        lambda *args, **kwargs: SimpleNamespace(
            feature_extractor=SimpleNamespace(sampling_rate=24000),
            get_encode_downsample_rate=lambda: 1920,
            model=fake_speech_tokenizer().model,
        ),
    )
    monkeypatch.setattr(
        AutoProcessor,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: object()),
    )
    monkeypatch.setattr(
        request_builders_mod,
        "make_qwen3_tts_scheduler_adapters",
        lambda **kwargs: (
            lambda payload: payload,
            lambda data: data,
            lambda request_id, data, output: [],
        ),
    )

    def fake_build_sglang_server_args(model_path, context_length, **kwargs):
        del model_path
        build_kwargs.update(kwargs)
        return SimpleNamespace(
            context_length=context_length,
            mem_fraction_static=kwargs["mem_fraction_static"],
            cuda_graph_bs=kwargs["cuda_graph_bs"],
            cuda_graph_max_bs=kwargs["cuda_graph_max_bs"],
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(
                    max_bs=kwargs["cuda_graph_max_bs"],
                    bs=kwargs["cuda_graph_bs"],
                ),
                prefill=SimpleNamespace(backend="disabled", bs=None, max_bs=None),
            ),
            disable_cuda_graph=kwargs["disable_cuda_graph"],
            disable_overlap_schedule=kwargs["disable_overlap_schedule"],
            enable_deterministic_inference=kwargs.get(
                "enable_deterministic_inference", False
            ),
            enable_torch_compile=kwargs["enable_torch_compile"],
            page_size=1,
            chunked_prefill_size=0,
            max_prefill_tokens=kwargs["max_prefill_tokens"],
            max_running_requests=kwargs["max_running_requests"],
            torch_compile_max_bs=kwargs["torch_compile_max_bs"],
        )

    published: list = []

    def fake_create_sglang_infrastructure(server_args, gpu_id, **kwargs):
        del gpu_id
        infrastructure_saw_deferred_capture.append(
            bool(kwargs.get("defer_cuda_graph_capture"))
        )
        slot = get_context().override_server_args(
            max_running_requests=server_args.max_running_requests,
            context_length=server_args.context_length,
            mem_fraction_static=server_args.mem_fraction_static,
        )
        slot.install()
        published.append(slot)
        worker = FakeWorker(server_args)
        kwargs["before_memory_pool"](worker)
        events.append("memory_pool")
        return (
            worker,
            object(),
            object(),
            object(),
            SimpleNamespace(),
        )

    monkeypatch.setattr(
        sglang_backend,
        "build_sglang_server_args",
        fake_build_sglang_server_args,
    )
    monkeypatch.setattr(
        bootstrap_mod,
        "create_sglang_infrastructure",
        fake_create_sglang_infrastructure,
    )
    monkeypatch.setattr(
        sglang_backend,
        "SGLangOutputProcessor",
        lambda **kwargs: SimpleNamespace(**kwargs),
    )
    monkeypatch.setattr(
        engine_builder_mod,
        "Qwen3TTSModelRunner",
        lambda *args, **kwargs: SimpleNamespace(args=args, kwargs=kwargs),
    )
    monkeypatch.setattr(
        scheduler_mod,
        "OmniScheduler",
        lambda **kwargs: SimpleNamespace(max_total_num_tokens=579894, **kwargs),
    )

    try:
        scheduler = stages.create_sglang_tts_engine_executor(
            "model",
            device=None,
            leading_silence_mask_frames=0,
            async_decode=False,
            server_args_overrides={
                "cuda_graph_max_bs": 64,
                "torch_compile_max_bs": 64,
                "mem_fraction_static": 0.7,
                "max_running_requests": 64,
            },
        )
    finally:
        while published:
            published.pop().restore()

    assert build_kwargs["disable_cuda_graph"] is False
    assert build_kwargs["cuda_graph_bs"] == expected_cuda_graph_bs
    assert build_kwargs["cuda_graph_max_bs"] == 64
    assert build_kwargs["enable_torch_compile"] is False
    assert build_kwargs["mem_fraction_static"] == 0.7
    assert build_kwargs["max_running_requests"] == 64
    assert build_kwargs["torch_compile_max_bs"] == 64
    assert validation_state == {
        "model_name": "Qwen3-TTS",
        "max_running_requests": 64,
        "cuda_graph_max_bs": 64,
        "cuda_graph_bs": expected_cuda_graph_bs,
        "torch_compile_max_bs": 64,
        "enable_torch_compile": False,
        # note (luojiaxuan): the builder widens the policy from the capability.
        "allowed_prefill_backends": ("breakable", "full"),
    }

    def target():
        return None

    decorator = generic.check_model_inputs()
    assert decorator(target) == "wrapped:target"
    assert generic.check_model_inputs(target) == "wrapped:target"
    assert check_model_inputs_calls == [target, target]

    inv_freq, attention_scaling = ROPE_INIT_FUNCTIONS["default"](
        SimpleNamespace(
            rope_theta=10000.0,
            hidden_size=8,
            num_attention_heads=2,
        ),
        None,
    )
    assert attention_scaling == 1.0
    torch.testing.assert_close(
        inv_freq,
        torch.tensor([1.0, 0.01], dtype=torch.float32),
    )

    assert infrastructure_saw_deferred_capture == [True]
    assert init_graph_calls == [True]
    assert predictor_captures == [(True, 50, 1.0, 50)]
    assert events == ["predictor_capture", "memory_pool", "init_graphs"]
    assert scheduler.server_args.cuda_graph_bs == expected_cuda_graph_bs
    assert scheduler.server_args.cuda_graph_max_bs == 64
    assert scheduler.server_args.disable_cuda_graph is False
    assert scheduler.server_args.enable_torch_compile is False
    assert scheduler.server_args.torch_compile_max_bs == 64
    clear_qwen3_tts_preprocessing_context()


def test_qwen3_tts_engine_probes_runtime_before_checkpoint_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.models.qwen3_tts import engine_builder as engine_builder_mod
    from sglang_omni.scheduling import engine_factory

    checkpoint_resolutions: list[str] = []

    def fake_resolve_checkpoint(model_path: str) -> str:
        checkpoint_resolutions.append(model_path)
        raise AssertionError("_resolve_checkpoint should not run before qwen_tts probe")

    original_import_module = engine_builder_mod.importlib.import_module

    def fake_import_module(name: str, package: str | None = None):
        if name == "qwen_tts":
            raise ImportError("missing qwen_tts")
        return original_import_module(name, package)

    monkeypatch.setattr(engine_factory, "_resolve_checkpoint", fake_resolve_checkpoint)
    monkeypatch.setattr(
        engine_builder_mod.importlib, "import_module", fake_import_module
    )

    with pytest.raises(ImportError, match="missing qwen_tts"):
        engine_builder_mod.Qwen3TtsEngineBuilder().resolve_checkpoint(
            "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
        )

    assert checkpoint_resolutions == []


def test_qwen3_tts_cli_mem_fraction_static_pins_tts_engine() -> None:
    from sglang_omni.cli.serve import patches_from_broadcast_flags
    from sglang_omni.config.resolver import ConfigResolver

    config = Qwen3TTSPipelineConfig(model_path="fake-model")

    resolved = (
        ConfigResolver(config)
        .resolve(
            patches_from_broadcast_flags(
                config,
                mem_fraction_static=0.27,
            )
        )
        .config
    )

    tts_engine = resolved.stage_named("tts_engine")
    assert tts_engine.engine.mem_fraction_static == 0.27
    assert all(
        s.engine is None or s.engine.mem_fraction_static is None
        for s in resolved.stages
        if s.name != "tts_engine"
    )


def test_qwen3_tts_dotted_mem_fraction_wins_over_the_broadcast() -> None:
    from sglang_omni.cli.serve import patches_from_broadcast_flags
    from sglang_omni.config.manager import ConfigManager

    config = Qwen3TTSPipelineConfig(model_path="fake-model")
    patches = patches_from_broadcast_flags(
        config,
        mem_fraction_static=0.27,
    )
    merged = ConfigManager(config).merge_config(
        [("tts_engine.engine.mem_fraction_static", "0.3")],
        extra_patches=patches,
    )

    assert merged.stage_named("tts_engine").engine.mem_fraction_static == 0.3


def test_qwen3_tts_cli_rejects_out_of_range_mem_fraction() -> None:
    from sglang_omni.cli.serve import patches_from_broadcast_flags
    from sglang_omni.config.manager import ConfigManager

    config = Qwen3TTSPipelineConfig(model_path="fake-model")

    # Range is the schema's rule: the flag builds patches, resolution refuses.
    patches = patches_from_broadcast_flags(config, mem_fraction_static=1.5)
    with pytest.raises(ValueError, match="mem_fraction_static"):
        ConfigManager(config).merge_config([], extra_patches=patches)


def test_qwen3_tts_talker_forward_accepts_shared_prefill_request_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared request-id transport does not alter Talker prefill results."""
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    input_embeds = torch.arange(6, dtype=torch.float32).view(3, 2)
    received: dict[str, object] = {}

    def backbone(**kwargs):
        received.update(kwargs)
        return kwargs["input_embeds"]

    talker = Qwen3TTSTalker.__new__(Qwen3TTSTalker)
    talker.model = backbone
    talker.codec_head = lambda hidden_states: (hidden_states + 1, None)
    forward_batch = SimpleNamespace(
        input_ids=torch.zeros(3, dtype=torch.long),
        mrope_positions=None,
        forward_mode=SimpleNamespace(is_extend=lambda: True),
        extend_seq_lens=torch.tensor([3]),
    )
    request_ids = ["request-a"]

    result = Qwen3TTSTalker.forward(
        talker,
        input_ids=forward_batch.input_ids,
        positions=torch.arange(3),
        forward_batch=forward_batch,
        input_embeds=input_embeds,
        omni_prefill_rids=request_ids,
    )

    assert received["input_embeds"] is input_embeds
    torch.testing.assert_close(
        result.next_token_logits,
        input_embeds[-1:] + 1,
    )


def make_prep_talker(monkeypatch, device=None, max_batch=2):
    install_fake_sglang(monkeypatch)
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = Qwen3TTSTalker.__new__(Qwen3TTSTalker)
    talker.config = SimpleNamespace(
        code_predictor_config=SimpleNamespace(vocab_size=2048)
    )
    talker.sub_temperature_tensor = torch.empty(
        max_batch, dtype=torch.float32, device=device
    )
    talker.sub_top_p_tensor = torch.empty(max_batch, dtype=torch.float32, device=device)
    talker.sub_top_k_tensor = torch.empty(max_batch, dtype=torch.long, device=device)
    talker.semantic_sampling_seed_tensor = torch.empty(
        max_batch, dtype=torch.long, device=device
    )
    talker.sub_sampling_seed_tensor = torch.empty(
        max_batch, dtype=torch.long, device=device
    )
    talker.sub_do_sample_tensor = torch.empty(
        max_batch, dtype=torch.bool, device=device
    )
    talker.decode_prep_rids = None
    talker.decode_prep_epoch = 0
    return Qwen3TTSTalker, talker


def prep_request(
    request_id,
    temperature,
    *,
    top_k=40,
    top_p=0.9,
    do_sample=True,
    seeds=(5, 7),
):
    return SimpleNamespace(
        request_id=request_id,
        data=Qwen3TTSSGLangRequestData(
            semantic_sampling_seed=seeds[0],
            subtalker_dosample=do_sample,
            subtalker_temperature=temperature,
            subtalker_top_p=top_p,
            subtalker_top_k=top_k,
            subtalker_sampling_seed=seeds[1],
        ),
    )


def test_qwen3_tts_prepare_decode_buffers_reuses_unchanged_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    talker_cls, talker = make_prep_talker(monkeypatch)
    requests = [prep_request("req-a", 0.8)]
    talker_cls.prepare_decode_buffers(talker, requests)
    assert talker.sub_temperature_tensor[:1].tolist() == pytest.approx([0.8])

    # Unchanged batch: staging is skipped, so a manual poke survives.
    talker.sub_temperature_tensor[0] = 0.123
    talker_cls.prepare_decode_buffers(talker, requests)
    assert talker.sub_temperature_tensor[:1].tolist() == pytest.approx([0.123])


def test_qwen3_tts_prepare_decode_buffers_restages_on_request_id_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed request's id may be legally reused by a new request."""
    talker_cls, talker = make_prep_talker(monkeypatch)
    talker_cls.prepare_decode_buffers(talker, [prep_request("req-a", 0.8)])
    assert talker.sub_temperature_tensor[:1].tolist() == pytest.approx([0.8])

    # Same request id, brand-new request data: must restage, not reuse.
    talker_cls.prepare_decode_buffers(talker, [prep_request("req-a", 0.4)])
    assert talker.sub_temperature_tensor[:1].tolist() == pytest.approx([0.4])


def test_qwen3_tts_prepare_decode_buffers_pairs_each_column_with_its_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reordering the batch must move every column, not only the temperature."""
    talker_cls, talker = make_prep_talker(monkeypatch)
    batch = [
        prep_request("a", 0.8),
        prep_request("b", 0.6, top_k=20, top_p=0.5, seeds=(11, 12)),
    ]

    talker_cls.prepare_decode_buffers(talker, batch)
    talker_cls.prepare_decode_buffers(talker, list(reversed(batch)))

    assert talker.sub_temperature_tensor[:2].tolist() == pytest.approx([0.6, 0.8])
    assert talker.sub_top_p_tensor[:2].tolist() == pytest.approx([0.5, 0.9])
    assert talker.sub_top_k_tensor[:2].tolist() == [20, 40]
    assert talker.semantic_sampling_seed_tensor[:2].tolist() == [11, 5]
    assert talker.sub_sampling_seed_tensor[:2].tolist() == [12, 7]


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_prepare_decode_buffers_lands_each_restage_behind_a_busy_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restage must not read back a source the next restage already rewrote."""
    device = torch.device("cuda")
    talker_cls, talker = make_prep_talker(monkeypatch, device=device, max_batch=4)
    batches = [
        [prep_request("a", 0.8, seeds=(11, 12))],
        [
            prep_request("b", 0.5, do_sample=False),
            prep_request("c", 0.2, top_k=0, top_p=0.7, seeds=(31, 32)),
        ],
        [prep_request("c", 0.2, top_k=0, top_p=0.7, seeds=(31, 32))],
    ]

    torch.cuda._sleep(1_000_000_000)  # noqa: leading-underscore  # upstream name
    landed = []
    for batch in batches:
        talker_cls.prepare_decode_buffers(talker, batch)
        landed.append(talker.sub_temperature_tensor[: len(batch)].clone())
    torch.cuda.synchronize()

    assert landed[0].tolist() == pytest.approx([0.8])
    assert landed[1].tolist() == pytest.approx([1.0, 0.2])
    assert landed[2].tolist() == pytest.approx([0.2])


def test_qwen3_tts_stream_prune_matches_full_history_windows() -> None:
    """Pruned decode windows must be byte-identical to full-history slicing."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        stream_left_context_frames=6,
        initial_chunk_frames=4,
        stream_stride=4,
        stream_followup_stride=3,
    )
    state = scheduler.create_stream_state("request")
    full_history: list[torch.Tensor] = []
    frame = 0
    for step in range(30):
        chunk = torch.arange(frame, frame + 2, dtype=torch.long).reshape(2, 1)
        frame += 2
        full_history.append(chunk.clone())
        scheduler.ingest("request", state, chunk)
        plan = scheduler.build_decode_plan(state, is_final=False)
        if plan is None:
            continue
        codes_full = torch.cat(full_history, dim=0)
        window_end = state.ref_frames + plan.generated_frames
        expected = (
            codes_full[plan.window_start : window_end].transpose(0, 1).unsqueeze(0)
        )
        assert torch.equal(plan.decoder_input, expected), step
        # commit bookkeeping only (no real decode on the fake tokenizer path)
        state.emitted_generated_frames = plan.generated_frames
        state.decoded_chunks += 1
        state.next_decode_generated_frames = plan.generated_frames + 3

    assert state.pruned_frames > 0, "long stream should have pruned dead chunks"
    assert len(state.code_chunks) < len(full_history)


@pytest.mark.parametrize("deterministic", [False, True])
def test_qwen3_tts_decode_isolates_rows_with_out_of_range_codes(
    deterministic: bool,
) -> None:
    """A bad row fails alone and the decoder only ever sees in-range ids."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        enable_deterministic_inference=deterministic,
    )
    seen: list[torch.Tensor] = []

    def decode(x):
        seen.append(x.clone())
        return torch.zeros(x.shape[0], 1, 16, dtype=torch.float32)

    scheduler.decoder = SimpleNamespace(chunked_decode=decode)

    def plan(code):
        return Qwen3TTSDecodePlan(
            decoder_input=torch.tensor([[[code]]], dtype=torch.long),
            absolute_emitted_frames=0,
            generated_frames=1,
            window_start=0,
            emitted_generated_frames=0,
        )

    with pytest.raises(ValueError) as excinfo:
        scheduler.launch_decode_plans([plan(7), plan(2150)], stream=None)
    assert excinfo.value.indices == (1,)
    assert seen == [], "decoder must not run while a row is out of range"

    scheduler.launch_decode_plans([plan(7), plan(8)], stream=None).resolve()
    assert [int(item.max()) for item in seen] == ([7, 8] if deterministic else [8])


def test_qwen3_tts_codec_slot_is_released_when_the_stream_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _ = stateful_qwen3_tts_scheduler(monkeypatch)
    arena = scheduler.codec_arena
    assert arena is not None
    state = scheduler.create_stream_state("request")
    scheduler.stream_states["request"] = state
    state.initial_chunk_frames = 2
    state.code_chunks.append(torch.tensor([[10, 1], [20, 2]], dtype=torch.long))
    state.total_frames = 2

    plan, incremental = scheduler.plan_stream_decode(
        "request", state, is_final=False, max_generated_frames=2
    )
    assert incremental is True
    assert plan is not None
    slot = state.codec_slot
    assert slot is not None
    assert arena.active_slots() == 1

    scheduler.finish_codec_slots([slot])
    scheduler.clear_stream_state("request")
    assert state.codec_slot is None
    assert arena.active_slots() == 0
    assert arena.acquire() == slot


def test_qwen3_tts_codec_slot_release_waits_for_an_in_flight_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slot must not be recycled while the decode that owns it may still run."""
    scheduler, _ = stateful_qwen3_tts_scheduler(monkeypatch)
    arena = scheduler.codec_arena
    assert arena is not None
    state = scheduler.create_stream_state("request")
    scheduler.stream_states["request"] = state
    state.initial_chunk_frames = 2
    state.code_chunks.append(torch.tensor([[10, 1], [20, 2]], dtype=torch.long))
    state.total_frames = 2
    plan, _ = scheduler.plan_stream_decode(
        "request", state, is_final=False, max_generated_frames=2
    )
    assert plan is not None
    slot = state.codec_slot
    assert slot is not None
    assert slot in scheduler.codec_slots_in_flight

    scheduler.clear_stream_state("request")
    assert arena.acquire() != slot

    scheduler.finish_codec_slots([slot])
    assert slot in arena.free


def test_qwen3_tts_incremental_cohorts_group_by_fresh_frames() -> None:
    def plan(fresh: int, slot: int):
        return qwen3_streaming_vocoder.IncrementalDecodePlan(
            decoder_input=torch.zeros(1, 2, fresh, dtype=torch.long),
            slot=slot,
            fresh_frames=fresh,
            reference_trim_frames=0,
            generated_frames=fresh,
            emitted_generated_frames=0,
        )

    planned = [
        ("a", None, plan(8, 0)),
        ("b", None, plan(4, 1)),
        ("c", None, plan(8, 2)),
    ]
    groups = (
        qwen3_streaming_vocoder.Qwen3TTSStreamingVocoderScheduler.group_decode_plans(
            planned
        )
    )

    assert sorted(len(group) for group in groups) == [1, 2]
    for group in groups:
        assert len({entry[2].fresh_frames for entry in group}) == 1


def test_qwen3_tts_incremental_failure_requeues_instead_of_aborting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A non-code decode failure degrades the stream, it does not kill it."""
    scheduler, _ = stateful_qwen3_tts_scheduler(monkeypatch)
    state_lock = TrackedStateLock()
    scheduler.state_lock = state_lock
    flush_under_state_lock: list[bool] = []
    recorder = get_recorder()
    original_flush = RequestEventBuffer.flush

    def flush_events(
        event_buffer: RequestEventBuffer,
        *,
        stage: str | None,
    ) -> None:
        flush_under_state_lock.append(state_lock.is_held_by_current_thread())
        original_flush(event_buffer, stage=stage)

    monkeypatch.setattr(RequestEventBuffer, "flush", flush_events)
    arena = scheduler.codec_arena
    assert arena is not None
    state = scheduler.create_stream_state("request")
    scheduler.stream_states["request"] = state
    state.decoded_chunks = 1
    state.followup_pending = True
    state.codec_slot = arena.acquire()
    scheduler.followup_worker = object()

    path = recorder.start("fallback", str(tmp_path), "vocoder")
    try:
        scheduler.fallback_incremental_stream(
            "request", state, RuntimeError("injected decode failure")
        )
    finally:
        recorder.stop(wait=True)

    assert state.incremental_codec_fallback is True
    assert state.codec_slot is None
    assert arena.active_slots() == 0
    assert "request" in scheduler.stream_states
    assert state.followup_pending is True
    assert scheduler.followup_queue.qsize() == 1
    assert scheduler.codec_state_stats()["left_context_fallbacks"] == 1
    assert flush_under_state_lock == [False]
    events = [json.loads(line) for line in Path(path).read_text().splitlines()]
    assert [event["event_name"] for event in events] == [
        "qwen3_tts_vocoder_decode_enqueued"
    ]
    assert events[0]["request_id"] == "request"


def prepared_request_fixture(*, dtype: torch.dtype) -> Qwen3TTSPreparedRequest:
    prompt = torch.randn(5, 4).to(dtype)
    return Qwen3TTSPreparedRequest(
        state=Qwen3TTSState(text="hello", seed=3),
        input_ids_list=[11, 12, 13, 14, 15],
        input_ids=torch.tensor([11, 12, 13, 14, 15], dtype=torch.long),
        attention_mask=torch.ones((1, 5), dtype=torch.long),
        trailing_text_hidden=torch.randn(2, 4).to(dtype),
        ref_code=torch.tensor([[1, 2000], [3, 4]], dtype=torch.long),
        prompt_input_embeds=prompt,
        tts_pad_embed=torch.randn(4).to(dtype),
        gen_kwargs={"max_new_tokens": 8, "top_k": 7},
    )


def test_qwen3_tts_prepared_payload_drops_the_consumed_reference_clip() -> None:
    prepared = prepared_request_fixture(dtype=torch.bfloat16)
    prepared.state.ref_audio = "data:audio/wav;base64,UklGRiQ="
    stored = qwen3_request_builders.store_prepared_qwen3_tts_payload(
        make_payload(inputs="target"), prepared
    )
    assert stored.data.get("ref_audio") is None


def test_qwen3_tts_prepared_payload_round_trips_tensors_and_clears_fields() -> None:
    prepared = prepared_request_fixture(dtype=torch.bfloat16)
    payload = make_payload(inputs="target")
    stored = qwen3_request_builders.store_prepared_qwen3_tts_payload(payload, prepared)
    assert (
        qwen3_request_builders._QWEN3_TTS_PREPARED_MARKER not in stored.data
    )  # noqa: leading-underscore  # production name
    # tensor_cpu keeps the tensor on the relay in its own dtype instead of widening
    # it and packing it into the control-plane message.
    shipped = stored.data["prepared_prompt_embeds"]
    assert isinstance(shipped, torch.Tensor)
    assert shipped.dtype == torch.bfloat16 and shipped.device.type == "cpu"
    assert stored.data["prepared_input_ids"] == [11, 12, 13, 14, 15]

    engine_model = SimpleNamespace(
        model=SimpleNamespace(
            codec_embedding=torch.nn.Embedding(1, 4, dtype=torch.bfloat16)
        )
    )
    loaded = qwen3_request_builders.load_prepared_qwen3_tts_request(
        stored,
        model=engine_model,
        keeps_codes_on_host=False,
    )
    assert loaded is not None
    assert loaded.prompt_input_embeds.dtype == torch.bfloat16
    assert torch.equal(loaded.prompt_input_embeds, prepared.prompt_input_embeds)
    assert torch.equal(loaded.trailing_text_hidden, prepared.trailing_text_hidden)
    assert torch.equal(loaded.tts_pad_embed, prepared.tts_pad_embed)
    assert loaded.ref_code.dtype == torch.long
    assert torch.equal(loaded.ref_code, prepared.ref_code)
    assert loaded.input_ids_list == prepared.input_ids_list
    assert torch.equal(loaded.input_ids, prepared.input_ids)
    assert loaded.attention_mask.shape == (1, 5)
    assert loaded.gen_kwargs == prepared.gen_kwargs
    assert loaded.state.text == "hello" and loaded.state.seed == 3
    assert loaded.state.prepared_input_ids is None
    assert not [key for key in stored.data if key.startswith("prepared_")]
    assert (
        qwen3_request_builders.load_prepared_qwen3_tts_request(
            stored,
            model=engine_model,
            keeps_codes_on_host=False,
        )
        is None
    )


def test_qwen3_tts_request_builder_consumes_prepared_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sglang(monkeypatch)
    prepared = prepared_request_fixture(dtype=torch.float32)
    prepared.ref_code = None
    payload = qwen3_request_builders.store_prepared_qwen3_tts_payload(
        make_payload(inputs="target"), prepared
    )
    data = build_sglang_qwen3_tts_request(
        payload,
        model=SimpleNamespace(
            config=SimpleNamespace(codec_eos_token_id=42, vocab_size=1200),
            model=SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4)),
        ),
        wrapper=object(),
        samples_on_device=False,
    )
    assert torch.equal(data.prompt_input_embeds, prepared.prompt_input_embeds)
    assert data.prefill_input_embeds is data.prompt_input_embeds
    assert data.ref_code is None and data.ref_code_len == 0
    assert list(data.req.origin_input_ids) == [11, 12, 13, 14, 15]
    assert data.max_new_tokens == 8
    assert data.req.sampling_params.top_k == 7
    assert torch.equal(data.pending_text_queue.rows, prepared.trailing_text_hidden)
    assert not [key for key in payload.data if key.startswith("prepared_")]


@pytest.mark.parametrize(
    ("sampling_overrides", "expected_do_sample", "expected_temperature"),
    [
        ({"temperature": 0.0, "repetition_penalty": 1.0}, False, 0.9),
        ({"temperature": 0.4}, True, 0.9),
        ({"temperature": 0.0, "subtalker_temperature": 0.4}, True, 0.4),
        ({"temperature": 0.0, "subtalker_dosample": True}, True, 0.9),
        ({"temperature": 0.0, "subtalker_dosample": False}, False, 0.9),
        ({"do_sample": False}, False, 0.9),
        (
            {
                "temperature": 0.0,
                "subtalker_dosample": True,
                "subtalker_temperature": 0.4,
            },
            True,
            0.4,
        ),
        ({}, True, 0.9),
    ],
)
def test_qwen3_tts_subtalker_follows_greedy_talker(
    sampling_overrides: dict[str, float | bool],
    expected_do_sample: bool,
    expected_temperature: float,
) -> None:
    """A greedy speech request left the residual codebooks sampling at 0.9."""
    prepared = prepared_request_fixture(dtype=torch.float32)
    prepared.state.generation_kwargs = sampling_overrides
    prepared.gen_kwargs = {
        **prepared.gen_kwargs,
        "temperature": 0.9,
        "subtalker_dosample": True,
        "subtalker_temperature": 0.9,
        **sampling_overrides,
    }
    payload = qwen3_request_builders.store_prepared_qwen3_tts_payload(
        make_payload(inputs="target"), prepared
    )
    request_data = build_sglang_qwen3_tts_request(
        payload,
        model=SimpleNamespace(
            config=SimpleNamespace(codec_eos_token_id=42, vocab_size=1200),
            model=SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4)),
        ),
        wrapper=object(),
        samples_on_device=False,
    )

    assert request_data.subtalker_dosample is expected_do_sample
    assert request_data.subtalker_temperature == expected_temperature
    assert (
        request_data.req.sampling_params.repetition_penalty
        == sampling_overrides.get("repetition_penalty", 1.05)
    )
    if (
        sampling_overrides.get("temperature") == 0.0
        or sampling_overrides.get("do_sample") is False
    ):
        assert request_data.req.sampling_params.top_k == 1
    else:
        pass


def test_qwen3_tts_standalone_preprocessing_ships_tensors_without_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    get_speaker_artifact_cache().clear()
    qwen3_request_builders.clear_qwen3_tts_preprocessing_context()

    class FakeWrapper:
        def _tokenize_texts(self, texts):
            return [torch.arange(len(texts[0]), dtype=torch.long).unsqueeze(0)]

        def _build_assistant_text(self, text):
            return text

        def _build_ref_text(self, text):
            return text

        def _merge_generate_kwargs(self, **kwargs):
            return kwargs

    class FakeModel:
        device = torch.device("cpu")
        tts_model_type = "base"
        root_config = SimpleNamespace(tts_pad_token_id=0)
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4))
        speech_tokenizer = object()
        speaker_encoder_sample_rate = 24000

        def build_prompt_constants(self):
            return placeholder_prompt_constants()

        def build_voice_clone_inputs(self, **kwargs):
            del kwargs
            return (
                torch.arange(8, dtype=torch.float32).view(1, 2, 4),
                torch.ones((1, 2), dtype=torch.long),
                torch.ones((1, 1, 4)),
                torch.tensor([[1, 2], [3, 4]], dtype=torch.long),
            )

    monkeypatch.setattr(
        qwen3_request_builders,
        "get_qwen3_tts_adhoc_reference_service_locked",
        lambda model, wrapper, *, graph_bucket_frames: None,
    )
    monkeypatch.setattr(
        qwen3_request_builders,
        "prepare_qwen3_tts_base_request",
        lambda *, state, model, wrapper, prompt_constants: (
            model.build_voice_clone_inputs()
        ),
    )
    qwen3_request_builders.set_qwen3_tts_preprocessing_context(
        model=FakeModel(), wrapper=FakeWrapper(), standalone=True
    )
    try:
        payload = make_payload(
            inputs="target",
            tts_params={"ref_audio": "ref.wav", "ref_text": "ref"},
        )
        out = qwen3_request_builders.preprocess_qwen3_tts_payload(payload)
        with (
            qwen3_request_builders._PREPARED_REQUESTS_LOCK
        ):  # noqa: leading-underscore  # production name
            assert (
                not qwen3_request_builders._PREPARED_REQUESTS
            )  # noqa: leading-underscore  # production name
    finally:
        qwen3_request_builders.clear_qwen3_tts_preprocessing_context()

    assert (
        qwen3_request_builders._QWEN3_TTS_PREPARED_MARKER not in out.data
    )  # noqa: leading-underscore  # production name
    assert qwen3_request_builders.pop_prepared_qwen3_tts_request(out) is None
    loaded = qwen3_request_builders.load_prepared_qwen3_tts_request(
        out,
        model=FakeModel(),
        keeps_codes_on_host=False,
    )
    assert loaded is not None
    assert torch.equal(
        loaded.prompt_input_embeds, torch.arange(8, dtype=torch.float32).view(2, 4)
    )
    assert torch.equal(loaded.ref_code, torch.tensor([[1, 2], [3, 4]]))
    assert len(loaded.input_ids_list) == 2


def test_qwen3_tts_config_loads_frontend_only_outside_engine_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.config.placement import build_stage_placement_plan
    from tests.unit_test.pipeline.helpers import build_compiled_process_topology

    # This covers the frontend split, so pin the vocoder's platform default and
    # leave the engine stage defaults empty whatever host runs the test.
    monkeypatch.setattr(
        qwen3_tts_config.current_platform,
        "enable_tts_vocoder_fast_path",
        lambda: True,
        raising=False,
    )
    config = Qwen3TTSPipelineConfig(model_path="model")
    assert Qwen3TTSPipelineConfig.process_local_edges() == frozenset()
    assert config.preprocessing_in_own_process() is False
    assert config.stage_factory_kwargs("preprocessing") == {}

    split = config.model_copy(deep=True)
    # A split frontend declares its own gpu, the way the documented recipe does.
    fractions = {"preprocessing": 0.05, "tts_engine": 0.75, "vocoder": 0.12}
    for index, stage in enumerate(split.stages):
        update = {}
        if not current_platform.is_cpu():
            update["gpu_memory_fraction"] = fractions[stage.name]
        if stage.name == "preprocessing":
            update["process"] = "tts_frontend"
            if not current_platform.is_cpu():
                update["gpu"] = 0
        split.stages[index] = stage.model_copy(update=update)
    assert split.preprocessing_in_own_process() is True
    assert split.stage_factory_kwargs("preprocessing") == {"load_frontend": True}
    assert split.stage_factory_kwargs("tts_engine") == {"shares_vocoder_process": True}
    # The edge this change unpins: compiling it used to raise because
    # process_local_edges pinned preprocessing to the engine process.
    topology = build_compiled_process_topology(split)
    assert topology.stage_to_process == {
        "preprocessing": "tts_frontend",
        "tts_engine": "pipeline",
        "vocoder": "pipeline",
    }
    placement = build_stage_placement_plan(split)
    if current_platform.is_cpu():
        assert placement.gpus == {}
    else:
        assert placement.gpus[0].total_gpu_memory_fraction == pytest.approx(0.92)
        assert placement.gpus[0].missing_fraction_stage_names == ()
    split.enable_deterministic_inference = True
    assert split.stage_factory_kwargs("preprocessing") == {
        "load_frontend": True,
        "max_concurrency": 1,
    }


@pytest.mark.parametrize(
    ("model_type", "expect_tokenizer"),
    [
        ("base", True),
        ("custom_voice", False),
        ("voice_design", False),
        ("CustomVoice", False),
        (" Voice-Design ", False),
        ("future_variant", True),
        (None, True),
    ],
)
def test_qwen3_tts_split_preprocessing_loads_the_frontend_on_the_placed_gpu(
    monkeypatch: pytest.MonkeyPatch, model_type: str | None, expect_tokenizer: bool
) -> None:
    """Split preprocessing used to load a reference tokenizer even for text-only prompts."""
    seen: dict[str, object] = {}

    class FakeFrontend:
        speaker_encoder_graph_runner = None
        tts_model_type = model_type

        def load_speech_tokenizer(self, tokenizer) -> None:
            seen["tokenizer"] = tokenizer

    monkeypatch.setattr(current_platform, "device_type", "cuda", raising=False)
    monkeypatch.setattr(qwen3_stages, "register_qwen3_tts_hf_config", lambda: None)
    monkeypatch.setattr(qwen3_stages, "_resolve_checkpoint", lambda model_path: "ckpt")
    monkeypatch.setattr(
        prompt_frontend,
        "load_qwen3_tts_prompt_frontend",
        lambda checkpoint_dir, *, device, dtype: seen.update(device=device, dtype=dtype)
        or FakeFrontend(),
    )
    monkeypatch.setattr(
        qwen3_stages,
        "load_qwen3_tts_tokenizer",
        lambda checkpoint_dir, *, device, dtype, attn_implementation, float32_encoder: (
            seen.update(float32_encoder=float32_encoder) or ("tok", device)
        ),
    )
    monkeypatch.setattr(
        qwen3_stages, "load_qwen3_tts_generate_defaults", lambda ckpt: {}
    )
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *a, **k: "processor")
    monkeypatch.setitem(
        sys.modules,
        "qwen_tts",
        types.SimpleNamespace(Qwen3TTSModel=lambda **kwargs: SimpleNamespace(**kwargs)),
    )
    monkeypatch.setattr(
        qwen3_request_builders,
        "set_qwen3_tts_preprocessing_context",
        lambda **kwargs: seen.update(context=kwargs),
    )

    qwen3_stages.create_preprocessing_executor("model", gpu_id=1, load_frontend=True)

    assert seen["device"] == "cuda:1"
    assert seen["dtype"] is torch.bfloat16
    assert seen["context"]["standalone"] is True
    if expect_tokenizer:
        assert seen["tokenizer"] == ("tok", "cuda:1")
        assert seen["float32_encoder"] is (model_type == "base")
    else:
        assert "tokenizer" not in seen
        assert "float32_encoder" not in seen


@pytest.mark.skipif(current_platform.is_cpu(), reason="GPU placement test")
def test_qwen3_tts_shared_gpu_layout_demands_no_preprocessing_fraction() -> None:
    """Sharing the engine's process, preprocessing has no GPU budget to declare.

    Declaring one would make every layout that puts a second process group on the
    card refuse to start until preprocessing is given a fraction it does not use.
    """
    from sglang_omni.config.placement import build_stage_placement_plan

    config = Qwen3TTSPipelineConfig(model_path="model")
    shared = config.model_copy(deep=True)
    shared.stages = [
        (
            stage.model_copy(update={"process": "vocoder"})
            if stage.name == "vocoder"
            else stage
        )
        for stage in shared.stages
    ]

    placement = build_stage_placement_plan(shared)
    assert placement.gpus[0].missing_fraction_stage_names == ("tts_engine", "vocoder")


def make_prompt_frontend() -> Qwen3TTSPromptFrontend:
    talker = SimpleNamespace(
        vocab_size=12,
        hidden_size=8,
        text_vocab_size=12,
        text_hidden_size=6,
        num_code_groups=3,
        code_predictor_config=SimpleNamespace(vocab_size=7),
        spk_id={"Vivian": 9},
        codec_language_id={"english": 6, "chinese": 7},
        codec_pad_id=0,
        codec_bos_id=1,
        codec_nothink_id=2,
        codec_think_id=3,
        codec_think_bos_id=4,
        codec_think_eos_id=5,
    )
    root = SimpleNamespace(
        talker_config=talker,
        tts_model_type="custom_voice",
        speaker_encoder_config=SimpleNamespace(sample_rate=24000),
        tts_bos_token_id=0,
        tts_eos_token_id=1,
        tts_pad_token_id=2,
    )
    return Qwen3TTSPromptFrontend(root, device="cpu", dtype=torch.float32)


def embed_text_rows(frontend: Qwen3TTSPromptFrontend, ids: list[int]) -> torch.Tensor:
    return frontend.text_projection(frontend.get_text_embeddings()(torch.tensor([ids])))


def embed_codec_rows(frontend: Qwen3TTSPromptFrontend, ids: list[int]) -> torch.Tensor:
    return frontend.get_input_embeddings()(torch.tensor([ids]))


def test_qwen3_tts_custom_voice_prompts_match_fresh_embeddings() -> None:
    frontend = make_prompt_frontend()
    prompt_constants = frontend.build_prompt_constants()
    input_ids = [3, 4, 5, 6, 7, 8, 9, 10, 11, 3, 4]
    for non_streaming_mode, text_ids, codec_ids, trailing_ids in (
        (False, [6], [1], [7, 8, 1]),
        (True, [6, 7, 8, 1, 2], [0, 0, 0, 0, 1], [2]),
    ):
        embeds, _, trailing, _ = frontend.build_custom_voice_inputs(
            input_id=torch.tensor([input_ids]),
            voice="VIVIAN",
            language="english",
            non_streaming_mode=non_streaming_mode,
            prompt_constants=prompt_constants,
        )
        expected = torch.cat(
            [
                embed_text_rows(frontend, input_ids[:3]),
                embed_text_rows(frontend, [2, 2, 2, 2, 2, 0, *text_ids])
                + embed_codec_rows(frontend, [3, 4, 6, 5, 9, 0, *codec_ids]),
            ],
            dim=1,
        )
        torch.testing.assert_close(embeds, expected)
        torch.testing.assert_close(trailing, embed_text_rows(frontend, trailing_ids))
    assert torch.equal(
        prompt_constants.feedback_pad_embed, embed_text_rows(frontend, [2])[0, 0]
    )


def test_qwen3_tts_icl_prompts_match_fresh_embeddings() -> None:
    frontend = make_prompt_frontend()
    prompt_constants = frontend.build_prompt_constants()
    code_tables = [
        frontend.get_input_embeddings().weight,
        *frontend.code_predictor.model.codec_embedding.weight,
    ]
    input_ids = [3, 4, 5, 6, 7, 8, 9, 10, 11, 3, 4]
    ref_ids = [3, 4, 5, 10, 11, 9, 10]
    speaker_embed = torch.randn(8)
    for non_streaming_mode, frames, text_ids, codec_pads, trailing_ids in (
        (False, 3, [10, 11, 6, 7], 0, [8, 1]),
        (False, 7, [10, 11, 6, 7, 8, 1, 2, 2], 0, [2]),
        (True, 3, [10, 11, 6, 7, 8, 1, 2, 2, 2, 2], 6, [2]),
    ):
        ref_code = torch.randint(0, 7, (frames, 3))
        embeds, _, trailing, _ = frontend.build_voice_clone_inputs(
            input_id=torch.tensor([input_ids]),
            ref_id=torch.tensor([ref_ids]),
            voice_clone_prompt={
                "ref_spk_embedding": [speaker_embed],
                "ref_code": [ref_code],
                "icl_mode": [True],
            },
            language="auto",
            non_streaming_mode=non_streaming_mode,
            prompt_constants=prompt_constants,
        )
        frame_rows = sum(
            torch.nn.functional.embedding(ref_code[:, group], table)
            for group, table in enumerate(code_tables)
        )
        expected = torch.cat(
            [
                embed_text_rows(frontend, input_ids[:3]),
                embed_text_rows(frontend, [2, 2, 2, 2, 0])
                + torch.cat(
                    [
                        embed_codec_rows(frontend, [2, 4, 5]),
                        speaker_embed.view(1, 1, -1),
                        embed_codec_rows(frontend, [0]),
                    ],
                    dim=1,
                ),
                embed_text_rows(frontend, text_ids)
                + torch.cat(
                    [
                        embed_codec_rows(frontend, [0] * codec_pads + [1]),
                        frame_rows.unsqueeze(0),
                    ],
                    dim=1,
                ),
            ],
            dim=1,
        )
        torch.testing.assert_close(embeds, expected)
        torch.testing.assert_close(trailing, embed_text_rows(frontend, trailing_ids))


def test_qwen3_tts_prompt_frontend_loads_only_prompt_weights(tmp_path) -> None:
    from safetensors.torch import save_file

    talker = SimpleNamespace(
        vocab_size=6,
        hidden_size=4,
        text_vocab_size=9,
        text_hidden_size=3,
        num_code_groups=3,
        code_predictor_config=SimpleNamespace(vocab_size=5),
    )
    root = SimpleNamespace(
        talker_config=talker,
        tts_model_type="custom_voice",
        speaker_encoder_config=SimpleNamespace(sample_rate=24000),
    )
    frontend = prompt_frontend.Qwen3TTSPromptFrontend(
        root, device="cpu", dtype=torch.float32
    )
    assert frontend.speaker_encoder is None
    assert frontend.device.type == "cpu" and frontend.dtype == torch.float32
    assert frontend.model.codec_embedding.weight.shape == (6, 4)

    names = frontend.checkpoint_weight_names()
    assert names == {
        "talker.model.codec_embedding.weight",
        "talker.model.text_embedding.weight",
        "talker.text_projection.linear_fc1.weight",
        "talker.text_projection.linear_fc1.bias",
        "talker.text_projection.linear_fc2.weight",
        "talker.text_projection.linear_fc2.bias",
        "talker.code_predictor.model.codec_embedding.0.weight",
        "talker.code_predictor.model.codec_embedding.1.weight",
    }
    params = dict(frontend.named_parameters())
    tensors = {
        name: torch.randn(
            params[name[len("talker.") :]].shape
            if name[len("talker.") :] in params
            else frontend.code_predictor.model.codec_embedding.weight.shape[1:]
        )
        for name in names
    }
    tensors["talker.model.layers.0.self_attn.q_proj.weight"] = torch.zeros(2, 2)
    save_file(tensors, str(tmp_path / "model.safetensors"))

    frontend.load_weights(prompt_frontend.iter_checkpoint_tensors(str(tmp_path), names))
    assert torch.equal(
        frontend.model.text_embedding.weight,
        tensors["talker.model.text_embedding.weight"],
    )
    for codebook_index in range(2):
        assert torch.equal(
            frontend.code_predictor.model.codec_embedding.weight[codebook_index],
            tensors[
                f"talker.code_predictor.model.codec_embedding.{codebook_index}.weight"
            ],
        )
    hidden = torch.randn(1, 2, 3)
    fc1 = tensors["talker.text_projection.linear_fc1.weight"]
    fc2 = tensors["talker.text_projection.linear_fc2.weight"]
    expected = (
        torch.nn.functional.silu(
            hidden @ fc1.T + tensors["talker.text_projection.linear_fc1.bias"]
        )
        @ fc2.T
        + tensors["talker.text_projection.linear_fc2.bias"]
    )
    assert torch.allclose(frontend.text_projection(hidden), expected)

    for absent in (
        "talker.model.text_embedding.weight",
        "talker.code_predictor.model.codec_embedding.1.weight",
    ):
        with pytest.raises(RuntimeError, match="missing 1 weights"):
            frontend.load_weights(
                prompt_frontend.iter_checkpoint_tensors(str(tmp_path), names - {absent})
            )


def test_qwen3_tts_vocoder_in_flight_worker_commits_while_sibling_holds_collect_lock() -> (
    None
):
    """A worker owing a commit must not wait on a sibling's idle collect."""
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        followup_worker_count=2,
        followup_batch_wait_ms=5,
    )

    idle_holds_lock = threading.Event()
    release_idle = threading.Event()
    drained = threading.Event()
    served = threading.Event()

    def worker(index):
        scheduler.worker_ctx.index = index
        scheduler.run_followup_worker(index)

    idle = threading.Thread(target=worker, args=(0,))

    def collect(**kwargs):
        if scheduler.worker_ctx.index == 0:
            idle_holds_lock.set()
            release_idle.wait(5)
            return None
        if not served.is_set():
            served.set()
            return [("req", object())]
        release_idle.wait(5)
        return None

    def run_batch(batch):
        # note (luojiaxuan): the cohort is now in flight; hand the collect
        # lock to the idle sibling before this worker loops back for it.
        still_decoding = SimpleNamespace(
            slot=SimpleNamespace(output_transfer=SimpleNamespace(query=lambda: False))
        )
        scheduler.pending_incremental().append(
            qwen3_streaming_vocoder.PendingIncrementalGroup(
                group=[], handle=still_decoding, claimed_slots=[]
            )
        )
        idle.start()
        assert idle_holds_lock.wait(5)

    def drain(*, keep):
        del scheduler.pending_incremental()[keep:]
        if keep == 0:
            drained.set()

    scheduler.collect_followup_batch = collect
    scheduler.run_followup_batch = run_batch
    scheduler.drain_pending_incremental = drain

    busy = threading.Thread(target=worker, args=(1,))
    busy.start()
    # note (luojiaxuan): the idle sibling holds the lock throughout, so the
    # only way this fires is the bounded lock wait falling through to the
    # drain instead of blocking behind the sibling.
    assert drained.wait(2)
    assert scheduler.followup_collect_lock.locked()

    release_idle.set()
    idle.join(5)
    busy.join(5)
    assert not idle.is_alive() and not busy.is_alive()


def test_qwen3_tts_scheduler_adopts_prepared_tensors_after_the_preprocessing_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The AR side orders its stream after preprocessing and pins the tensors."""
    waited: list[object] = []
    recorded: list[tuple[object, object]] = []

    class SchedulerStream:
        def wait_event(self, event):
            waited.append(event)

    scheduler_stream = SchedulerStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: scheduler_stream)
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda tensor, stream: recorded.append((tensor, stream)),
    )
    monkeypatch.setattr(
        torch.Tensor, "device", property(lambda tensor: torch.device("cuda"))
    )
    monkeypatch.setattr(torch, "get_device_module", lambda device: torch.cuda)

    ready = object()
    embeds = torch.zeros((3, 4))
    prepared = qwen3_request_builders.Qwen3TTSPreparedRequest(
        state=object(),
        input_ids_list=[1, 2, 3],
        input_ids=torch.tensor([1, 2, 3]),
        attention_mask=torch.ones((1, 3), dtype=torch.long),
        trailing_text_hidden=torch.zeros((1, 4)),
        ref_code=None,
        prompt_input_embeds=embeds,
        tts_pad_embed=torch.zeros(4),
        gen_kwargs={},
        ready_event=ready,
    )
    qwen3_request_builders.adopt_prepared_tensors(prepared)

    assert waited == [ready]
    assert [stream for _, stream in recorded] == [scheduler_stream] * 4
    assert any(tensor is embeds for tensor, _ in recorded)


@pytest.mark.parametrize(
    ("max_in_flight", "warning_parts"),
    [
        (None, ("no in-flight cap", "64 Codec slots")),
        (64, ()),
        (65, ("64 Codec slots", "65 requests", "codec_state_slots to at least 65")),
    ],
)
def test_qwen3_tts_vocoder_warns_when_streams_can_outnumber_codec_slots(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    max_in_flight: int | None,
    warning_parts: tuple[str, ...],
) -> None:
    """A server with no in-flight cap got 64 slots and no warning, so past 64 live streams the left-context decoder took over unannounced."""
    scheduler, _ = stateful_qwen3_tts_scheduler(monkeypatch)

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=qwen3_streaming_vocoder.logger.name):
        scheduler.log_cuda_graph_coverage(max_in_flight)

    info_messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.INFO
    ]
    warning_messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert any(
        message.startswith("Qwen3-TTS vocoder CUDA graphs: cold ")
        and message.endswith("; Codec slots 64")
        for message in info_messages
    )
    assert len(warning_messages) == (1 if warning_parts else 0)
    assert all(part in warning_messages[0] for part in warning_parts)


def test_qwen3_tts_vocoder_lists_every_decode_graph_runner(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    scheduler, _ = stateful_qwen3_tts_scheduler(monkeypatch)
    two_graphs = {
        "enabled": True,
        "disable_reason": None,
        "build": {"captured_keys": [{"batch": 1}, {"batch": 2}]},
    }
    one_graph = {
        "enabled": True,
        "disable_reason": None,
        "build": {"captured_keys": [{"batch": 4}]},
    }
    failed_capture = {
        "enabled": False,
        "disable_reason": "capture_failed: out of memory",
        "build": {"captured_keys": []},
    }
    monkeypatch.setattr(
        scheduler,
        "codec_state_stats",
        lambda: {
            "enabled": True,
            "slots": 8,
            "cuda_graphs": {
                "cold": two_graphs,
                "window": {"enabled": False},
                "tail": failed_capture,
                "warm": [two_graphs, one_graph],
            },
        },
    )

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=qwen3_streaming_vocoder.logger.name):
        scheduler.log_cuda_graph_coverage(8)

    assert [record.getMessage() for record in caplog.records] == [
        "Qwen3-TTS vocoder CUDA graphs: cold 2 captured, window off (not built), "
        "tail off (capture_failed: out of memory), warm0 2 captured, "
        "warm1 1 captured; Codec slots 8"
    ]


@pytest.mark.parametrize(
    ("is_stateful", "message"),
    [
        (
            False,
            "Qwen3-TTS vocoder: stateful Codec decoder off, so every stream decodes on "
            "the left-context path",
        ),
        (
            True,
            "Qwen3-TTS vocoder decodes synchronously, each stream on its own Codec "
            "state, so it holds no Codec slots",
        ),
    ],
)
def test_qwen3_tts_vocoder_without_an_arena_names_its_decode_path(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    is_stateful: bool,
    message: str,
) -> None:
    monkeypatch.setattr(
        qwen3_streaming_vocoder,
        "Qwen3TTSIncrementalDecoder",
        FakeIncrementalQwen3TTSDecoder,
    )
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        FakeQwen3TTSSpeechTokenizer(),
        device="cpu",
        enable_stateful_codec_decoder=is_stateful,
    )

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=qwen3_streaming_vocoder.logger.name):
        scheduler.log_cuda_graph_coverage(None)

    assert [record.getMessage() for record in caplog.records] == [message]


def test_qwen3_tts_vocoder_factory_checks_coverage_against_the_in_flight_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert vocoder_factory_capture(monkeypatch, max_in_flight=96)["max_in_flight"] == 96
    assert (
        vocoder_factory_capture(monkeypatch, max_in_flight=None)["max_in_flight"]
        is None
    )


def configured_vocoder(
    monkeypatch: pytest.MonkeyPatch,
    vocoder_overrides: dict[str, bool | int | float | None],
    is_deterministic: bool,
    max_queued_requests: int | None,
    has_checkpoint: bool = True,
) -> Qwen3TTSStreamingVocoderScheduler:
    """Build the vocoder through the config, factory and real scheduler; None queued requests leaves admission without a cap, and without a checkpoint its load fails."""

    def load_checkpoint_config(model_path: str) -> dict[str, str]:
        if has_checkpoint:
            return {"tts_model_type": "custom_voice"}
        else:
            raise FileNotFoundError(model_path)

    config = Qwen3TTSPipelineConfig(model_path="model")
    config.enable_deterministic_inference = is_deterministic
    config.stage_named("tts_engine").engine = EngineArgs(
        max_queued_requests=max_queued_requests
    )
    config.stage_named("vocoder").factory = FactoryArgs(
        dtype="bfloat16", **vocoder_overrides
    )
    factory_args = resolve_stage_factory_args(
        config.stage_named("vocoder"), config, gpu_id=0
    )
    monkeypatch.setattr(
        qwen3_stages,
        "load_qwen3_tts_tokenizer",
        lambda *args, **kwargs: FakeQwen3TTSSpeechTokenizer(),
    )
    monkeypatch.setattr(
        qwen3_stages, "load_qwen3_tts_checkpoint_config", load_checkpoint_config
    )
    monkeypatch.setattr(
        qwen3_streaming_vocoder,
        "Qwen3TTSIncrementalDecoder",
        FakeIncrementalQwen3TTSDecoder,
    )
    monkeypatch.setattr(
        Qwen3TTSStreamingVocoderScheduler, "warmup_now", lambda scheduler: None
    )
    return qwen3_stages.create_vocoder_executor(**{**factory_args, "device": "cpu"})


@pytest.mark.parametrize(
    ("vocoder_overrides", "is_deterministic", "slots"),
    [
        ({"enable_stateful_codec_decoder": False, "async_decode": True}, False, None),
        ({"async_decode": False}, False, None),
        ({"async_decode": True}, True, None),
        ({"async_decode": True, "codec_state_slots": 8}, False, 8),
    ],
    ids=["stateful_decoder_off", "synchronous", "deterministic", "explicit_slots"],
)
def test_qwen3_tts_uncapped_server_builds_rows_only_for_the_async_workers(
    monkeypatch: pytest.MonkeyPatch,
    vocoder_overrides: dict[str, bool | int | float | None],
    is_deterministic: bool,
    slots: int | None,
) -> None:
    scheduler = configured_vocoder(
        monkeypatch, vocoder_overrides, is_deterministic, max_queued_requests=None
    )

    assert (
        scheduler.codec_arena.num_slots if scheduler.codec_arena is not None else None
    ) == slots


@pytest.mark.parametrize(
    ("vocoder_overrides", "max_queued_requests"),
    [
        ({"async_decode": True}, None),
        ({"async_decode": True, "codec_state_slots": None}, 64),
    ],
    ids=["uncapped", "slots_set_to_none"],
)
def test_qwen3_tts_async_vocoder_needs_a_slot_count(
    monkeypatch: pytest.MonkeyPatch,
    vocoder_overrides: dict[str, bool | int | float | None],
    max_queued_requests: int | None,
) -> None:
    """An asynchronous vocoder with no slot count fails before its checkpoint loads."""
    with pytest.raises(ValueError, match="no Codec state slot count"):
        configured_vocoder(
            monkeypatch,
            vocoder_overrides,
            is_deterministic=False,
            max_queued_requests=max_queued_requests,
            has_checkpoint=False,
        )


@pytest.mark.parametrize(
    "vocoder_overrides",
    [
        {"async_decode": True, "codec_state_slots": 0.5},
        {"async_decode": True, "codec_state_slots": 0},
        {"async_decode": True, "codec_state_slots": True},
        {"async_decode": False, "codec_state_slots": -5},
    ],
    ids=["fraction", "zero", "boolean", "negative_synchronous"],
)
def test_qwen3_tts_vocoder_refuses_a_slot_count_that_is_not_a_positive_integer(
    monkeypatch: pytest.MonkeyPatch,
    vocoder_overrides: dict[str, bool | int | float | None],
) -> None:
    """A slot count that is not a positive integer fails before the checkpoint loads."""
    with pytest.raises(ValueError, match="must be a positive integer"):
        configured_vocoder(
            monkeypatch,
            vocoder_overrides,
            is_deterministic=False,
            max_queued_requests=64,
            has_checkpoint=False,
        )


def test_qwen3_tts_vocoder_codec_state_reaches_model_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _ = stateful_qwen3_tts_scheduler(monkeypatch)

    model_info = scheduler.admin("model_info", {})
    pause = scheduler.admin("pause_generation", {"mode": "abort"})

    stage_infos = extract_model_info_stage_data(
        {
            "success": True,
            "results": [{"stage": "vocoder", "success": True, **model_info}],
        }
    )
    assert stage_infos == [
        {
            "codec_state": scheduler.codec_state_stats(),
            "stage": "vocoder",
            "success": True,
        }
    ]
    assert stage_infos[0]["codec_state"]["enabled"] is True
    assert pause["data"] == {"skipped": True, "unsupported": True}


def test_qwen3_tts_model_runner_reports_the_predictor_graphs() -> None:
    predictor_stats = {"enabled": True, "replays": 5, "eager_runs": 1}
    runner = object.__new__(Qwen3TTSModelRunner)
    runner.model = SimpleNamespace(predictor_graph_stats=lambda: predictor_stats)

    assert runner.model_info() == {"predictor_cuda_graph": predictor_stats}


@pytest.mark.benchmark
@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("frame_lengths", [(301,), (325, 299)])
@pytest.mark.parametrize("capture_tail", [False, True])
def test_real_small_base_chunked_vocoder_matches_tokenizer_decode(
    frame_lengths: tuple[int, ...], capture_tail: bool
) -> None:
    checkpoint = os.environ.get("QWEN3_TTS_BASE_0_6B_PATH")
    if checkpoint is None:
        pytest.skip("Set QWEN3_TTS_BASE_0_6B_PATH to run the real checkpoint gate")
    else:
        pass
    checkpoint_config = qwen3_tts_config.load_qwen3_tts_checkpoint_config(checkpoint)
    assert checkpoint_config["tts_model_size"] == "0b6"
    assert checkpoint_config["tts_model_type"] == "base"
    tokenizer = qwen3_stages.load_qwen3_tts_tokenizer(
        checkpoint,
        device="cuda:0",
        dtype="bfloat16",
        attn_implementation="sdpa",
        float32_encoder=False,
    )
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer, device="cuda:0", tts_model_size="0b6"
    )
    assert scheduler.full_decode_chunk_frames == 300
    assert scheduler.full_decode_context_frames == 25
    generator = torch.Generator().manual_seed(42)
    audio_codes = [
        torch.randint(
            scheduler.decoder.config.codebook_size,
            (frames, scheduler.decoder.config.num_quantizers),
            generator=generator,
        )
        for frames in frame_lengths
    ]
    expected_waveforms, sample_rate = tokenizer.decode(
        [{"audio_codes": codes} for codes in audio_codes]
    )
    graph = scheduler.full_decode_graphs
    tail_frames = max(frame_lengths) - 300 + 25
    graph.input_frames = (tail_frames, 300) if capture_tail else (300,)
    graph.batch_sizes = (len(frame_lengths),)
    assert not graph.pad_frames
    graph.capture()
    assert (300, len(frame_lengths)) in graph.graphs
    if capture_tail:
        assert (tail_frames, len(frame_lengths)) in graph.graphs
    else:
        pass
    reference_frame_lengths = (19, 31)[: len(frame_lengths)]
    payloads = []
    for index, (codes, reference_frames) in enumerate(
        zip(audio_codes, reference_frame_lengths)
    ):
        payload = make_payload(inputs=str(index))
        payload.data = Qwen3TTSState(
            audio_codes=codes, ref_code_len=reference_frames
        ).to_dict()
        payloads.append(payload)
    results = asyncio.run(scheduler.vocode_payloads(payloads))
    for result, expected, frames, reference_frames in zip(
        results, expected_waveforms, frame_lengths, reference_frame_lengths
    ):
        trim_samples = reference_frames * tokenizer.model.decode_upsample_rate
        expected = expected[trim_samples:]
        actual = np.frombuffer(result.data["audio_waveform"], dtype=np.float32)
        assert result.data["sample_rate"] == sample_rate
        assert actual.size == (frames - reference_frames) * scheduler.samples_per_frame
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.benchmark
@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("frame_lengths", [(1,), (15, 17), (37, 200, 255)])
@pytest.mark.parametrize(
    "checkpoint_variable,model_size",
    [("QWEN3_TTS_BASE_0_6B_PATH", "0b6"), ("QWEN3_TTS_BASE_1_7B_PATH", "1b7")],
)
def test_real_base_padded_decoder_graph_matches_padded_eager(
    frame_lengths: tuple[int, ...],
    checkpoint_variable: str,
    model_size: Literal["0b6", "1b7"],
) -> None:
    checkpoint = os.environ.get(checkpoint_variable)
    if checkpoint is None:
        pytest.skip(f"Set {checkpoint_variable} to run the real checkpoint gate")
    else:
        pass
    tokenizer = qwen3_stages.load_qwen3_tts_tokenizer(
        checkpoint,
        device="cuda:0",
        dtype="bfloat16",
        attn_implementation="sdpa",
        float32_encoder=False,
    )
    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer, device="cuda:0", tts_model_size=model_size
    )
    graph = scheduler.full_decode_graphs
    assert graph.pad_frames == (model_size == "1b7")
    graph.pad_frames = True
    graph.input_frames = (16, 48, 256)
    graph.batch_sizes = (len(frame_lengths),)
    graph.capture()
    generator = torch.Generator().manual_seed(42)
    codes = torch.randint(
        scheduler.decoder.config.codebook_size,
        (
            len(frame_lengths),
            scheduler.decoder.config.num_quantizers,
            max(frame_lengths),
        ),
        generator=generator,
    ).to("cuda:0")
    padded_frames = min(
        frames for frames in graph.input_frames if frames >= codes.shape[2]
    )
    with torch.inference_mode():
        expected = scheduler.decoder(
            torch.nn.functional.pad(codes, (0, padded_frames - codes.shape[2]))
        )[..., : codes.shape[2] * scheduler.decoder.total_upsample]
        actual = graph.decode(codes)
    assert actual is not None
    assert torch.equal(actual, expected)


def assert_whole_requests_decode_on_reserved_rows_beside_a_stream(
    scheduler: Qwen3TTSStreamingVocoderScheduler,
) -> None:
    """Three whole requests share the two reserved rows of a two-slot vocoder while a live stream keeps a stream row, and each matches one stateful decode."""
    assert scheduler.decodes_whole_requests
    assert scheduler.max_batch_wait_s == 0.0
    assert not scheduler.full_decode_graphs.graphs
    assert sorted(scheduler.idle_whole_request_slots) == [2, 3]
    generator = torch.Generator().manual_seed(42)
    lengths = {"tail": (700, 150), "padded": (0, 37), "reused": (30, 100)}
    codes = {
        name: torch.randint(
            scheduler.decoder.config.codebook_size,
            (reference + generated, scheduler.decoder.config.num_quantizers),
            generator=generator,
        )
        for name, (reference, generated) in lengths.items()
    }

    def message(name: str) -> IncomingMessage:
        payload = make_payload(inputs=name)
        payload.request_id = name
        payload.data = Qwen3TTSState(
            audio_codes=codes[name], ref_code_len=lengths[name][0]
        ).to_dict()
        return IncomingMessage(name, "new_request", payload)

    scheduler.initial_worker = threading.current_thread()
    scheduler.followup_worker = scheduler.initial_worker
    stream_codes = torch.randint(
        scheduler.decoder.config.codebook_size,
        (64, scheduler.decoder.config.num_quantizers),
        generator=generator,
    )
    stream_slots: set[int | None] = set()
    with torch.cuda.stream(scheduler.decode_stream):
        stream = admit_reference_stream(
            scheduler, "stream", stream_codes, ref_code_len=0
        )
        scheduler.initial_queue.put(("stream", stream))
        scheduler.run_non_streaming_batch(
            [message(name) for name in lengths], asyncio.new_event_loop()
        )
        while not scheduler.initial_queue.empty() or scheduler.whole_requests:
            scheduler.run_initial_pass()
            stream_slots.add(stream.codec_slot)
            whole_slots = {request.slot for request in scheduler.whole_requests}
            assert whole_slots <= {None, *scheduler.codec_arena.reserved_slots}
        scheduler.abort("stream")
    results: dict[str, OutgoingMessage] = {}
    while not scheduler.outbox.empty():
        result = scheduler.outbox.get_nowait()
        results[result.request_id] = result

    assert len(stream_slots) == 1
    assert stream_slots <= set(range(scheduler.codec_arena.num_slots))
    assert stream.incremental_codec_fallback is False
    assert scheduler.codec_arena.active_slots() == 0
    graph_stats = scheduler.codec_state_stats()["cuda_graphs"]
    assert graph_stats["tail"]["runtime"]["replays"] > 0
    assert graph_stats["window"]["runtime"]["replays"] > 0
    assert sorted(scheduler.idle_whole_request_slots) == [2, 3]
    for name, (reference, generated) in lengths.items():
        assert results[name].type == "result"
        data = results[name].data.data
        assert data["sample_rate"] == scheduler.sample_rate
        assert data["audio_waveform_shape"] == [generated * scheduler.samples_per_frame]
        with torch.inference_mode():
            expected = Qwen3TTSIncrementalDecoder(scheduler.decoder).decode(
                codes[name].T.unsqueeze(0).to(scheduler.device),
                Qwen3TTSIncrementalCodecState(),
            )
        expected = expected.flatten()[reference * scheduler.samples_per_frame :].cpu()
        actual = torch.from_numpy(
            np.frombuffer(data["audio_waveform"], dtype=np.float32).copy()
        )
        assert actual.shape == expected.shape
        assert torch.linalg.vector_norm(
            actual - expected
        ) < 1e-4 * torch.linalg.vector_norm(expected)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen3_tts_whole_requests_decode_on_reserved_rows_beside_a_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    torch.manual_seed(31)
    decoder = qwen3_tts_codec.Decoder().to("cuda:0").eval()
    decoder.config = SimpleNamespace(codebook_size=16, num_quantizers=2)
    tokenizer = SimpleNamespace(
        model=SimpleNamespace(
            decoder=decoder, config=SimpleNamespace(decoder_config=decoder.config)
        ),
        get_output_sample_rate=lambda: 24000,
    )
    monkeypatch.setattr(
        qwen3_stages, "load_qwen3_tts_tokenizer", lambda *args, **kwargs: tokenizer
    )
    monkeypatch.setattr(
        qwen3_stages,
        "load_qwen3_tts_checkpoint_config",
        lambda model_path: {"tts_model_type": "base"},
    )
    scheduler = qwen3_stages.create_vocoder_executor(
        "model",
        device="cuda",
        gpu_id=0,
        dtype="float32",
        fused_snake_activation=False,
        codec_state_slots=2,
        followup_worker_count=1,
        incremental_codec_compile=False,
        max_in_flight=2,
        shares_engine_speech_tokenizer=False,
    )

    assert_whole_requests_decode_on_reserved_rows_beside_a_stream(scheduler)


@pytest.mark.benchmark
@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_real_base_whole_requests_on_reserved_slots_match_one_stateful_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = os.environ.get("QWEN3_TTS_BASE_1_7B_PATH")
    if checkpoint is None:
        pytest.skip("Set QWEN3_TTS_BASE_1_7B_PATH to run the real checkpoint gate")
    else:
        pass
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    scheduler = qwen3_stages.create_vocoder_executor(
        checkpoint,
        device="cuda",
        gpu_id=0,
        dtype="float32",
        codec_state_slots=2,
        followup_worker_count=1,
        incremental_codec_compile=False,
        max_in_flight=2,
        shares_engine_speech_tokenizer=False,
    )

    assert_whole_requests_decode_on_reserved_rows_beside_a_stream(scheduler)


@pytest.mark.parametrize("frame_lengths", [(1,), (3, 7), (8, 6), (4, 8, 5)])
def test_qwen3_tts_chunked_whole_utterance_graph_preserves_context_and_trim(
    monkeypatch: pytest.MonkeyPatch, frame_lengths: tuple[int, ...]
) -> None:
    tokenizer = FakeQwen3TTSSpeechTokenizer()
    tokenizer.model.decode_upsample_rate = 4

    class ContextDecoder(FakeQwen3TTSDecoder):
        def __call__(self, codes: torch.Tensor) -> torch.Tensor:
            padded = torch.nn.functional.pad(codes[:, :1].float(), (2, 0))
            samples = padded[..., :-2] + padded[..., 1:-1] + padded[..., 2:]
            return samples.repeat_interleave(4, dim=-1)

    decoder = ContextDecoder()
    tokenizer.model.decoder = decoder
    scheduler = Qwen3TTSStreamingVocoderScheduler(tokenizer, device="cpu")
    scheduler.full_decode_chunk_frames = 3
    scheduler.full_decode_context_frames = 2
    scheduler.full_decode_stream = SimpleNamespace(wait_stream=lambda producer: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    graph = scheduler.full_decode_graphs
    graph.batch_sizes = (1, 2)
    request_count = len(frame_lengths)
    for frames in range(1, 6):
        shape = (frames, request_count)
        if request_count > 2:
            continue
        else:
            pass
        inputs = torch.zeros((request_count, 2, frames), dtype=torch.long)
        outputs = torch.zeros((request_count, 1, frames * 4))

        class Replay:
            def __init__(self, inputs: torch.Tensor, outputs: torch.Tensor) -> None:
                self.inputs = inputs
                self.outputs = outputs

            def replay(self) -> None:
                self.outputs.copy_(decoder(self.inputs))

        graph.graphs[shape] = Replay(inputs, outputs)
        graph.inputs[shape] = inputs
        graph.outputs[shape] = outputs
    if request_count > 2:
        graph.graphs[(1, 1)] = SimpleNamespace(replay=lambda: None)
    else:
        pass
    payloads = []
    expected = []
    for index, frames in enumerate(frame_lengths):
        codes = torch.arange(frames * 2).reshape(frames, 2) + index
        payload = make_payload(inputs=str(index))
        reference_frames = 1 if frames > 1 else 0
        payload.data = Qwen3TTSState(
            audio_codes=codes, ref_code_len=reference_frames
        ).to_dict()
        payloads.append(payload)
        expected.append(
            decoder(codes.T.unsqueeze(0))[0, 0, reference_frames * 4 :]
            .numpy()
            .tobytes()
        )
    results = asyncio.run(scheduler.vocode_payloads(payloads))
    assert [result.data["audio_waveform"] for result in results] == expected
    for output in graph.outputs.values():
        output.fill_(-100)
    assert [result.data["audio_waveform"] for result in results] == expected


@pytest.mark.parametrize(
    "model_type,model_size,device,batch_size,wait_ms",
    [
        ("base", "0b6", "cuda:0", 2, 0),
        ("base", "1b7", "cuda:0", 8, 2),
        ("base", "0b6", "cpu", 8, 2),
        ("custom_voice", "0b6", "cuda:0", 8, 2),
        ("base", None, "cuda:0", 8, 2),
    ],
)
def test_base_vocoder_policy_keeps_model_device_and_explicit_overrides(
    monkeypatch: pytest.MonkeyPatch,
    model_type: str,
    model_size: str | None,
    device: str,
    batch_size: int,
    wait_ms: int,
) -> None:
    monkeypatch.setattr(
        qwen3_stages,
        "resolve_concrete_device",
        lambda device, gpu_id: torch.device(device),
    )
    captured = vocoder_factory_capture(
        monkeypatch,
        tts_model_type=model_type,
        tts_model_size=model_size,
        device=device,
    )
    assert captured["max_batch_size"] == batch_size
    assert captured["max_batch_wait_ms"] == wait_ms
    assert captured["tts_model_size"] == (model_size if model_type == "base" else None)
    overridden = vocoder_factory_capture(
        monkeypatch,
        tts_model_type=model_type,
        tts_model_size=model_size,
        device=device,
        max_batch_size=6,
        max_batch_wait_ms=5,
    )
    assert overridden["max_batch_size"] == 6
    assert overridden["max_batch_wait_ms"] == 5


def reference_graph_stats(
    *, captured: list[int], disable_reason: str | None = None
) -> dict[str, object]:
    return {
        "enabled": bool(captured),
        "disable_reason": disable_reason,
        "bucket_frames": [32, 64, 256],
        "captured": captured,
        "replays": 3,
        "misses": 1,
    }


def test_qwen3_tts_switch_to_custom_voice_releases_reference_service() -> None:
    """Switching to CustomVoice must retire the old reference worker and reject encoding."""
    previous = make_prompt_frontend()
    previous.load_speech_tokenizer(fake_speech_tokenizer())
    frontend = make_prompt_frontend()
    wrapper = SimpleNamespace()
    qwen3_request_builders.clear_qwen3_tts_preprocessing_context()
    try:
        service = qwen3_request_builders.get_qwen3_tts_adhoc_reference_service(
            previous, wrapper
        )
        worker = service.hook.ref_code_batcher.thread
        assert worker.is_alive()
        qwen3_request_builders.set_qwen3_tts_preprocessing_context(
            model=frontend, wrapper=wrapper
        )
        assert not worker.is_alive()
        context = qwen3_request_builders.get_qwen3_tts_preprocessing_context()
        assert context.model is frontend
        with pytest.raises(RuntimeError, match="reference encoding.*speech tokenizer"):
            qwen3_request_builders.get_qwen3_tts_adhoc_reference_service(
                frontend, wrapper
            )
        restored = qwen3_request_builders.get_qwen3_tts_adhoc_reference_service(
            previous, wrapper
        )
        assert restored.hook.ref_code_batcher.thread.is_alive()
    finally:
        qwen3_request_builders.clear_qwen3_tts_preprocessing_context()


def test_qwen3_tts_reference_encoder_stats_read_the_encoders_preprocessing_uses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRefCodeBatcher:
        def __init__(self, speech_tokenizer, *, graph_bucket_frames) -> None:
            self.graph_runner = None

        def close(self) -> None:
            pass

    class FakeModel:
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4))
        speech_tokenizer = object()
        tts_model_type = "base"
        speaker_encoder_graph_runner = None

        def build_prompt_constants(self):
            return placeholder_prompt_constants()

    monkeypatch.setattr(
        qwen3_request_builders, "Qwen3TTSRefCodeBatcher", FakeRefCodeBatcher
    )
    model, wrapper = FakeModel(), SimpleNamespace()
    qwen3_request_builders.clear_qwen3_tts_preprocessing_context()
    assert qwen3_request_builders.qwen3_tts_reference_encoder_stats() is None
    qwen3_request_builders.set_qwen3_tts_preprocessing_context(
        model=model, wrapper=wrapper
    )
    try:
        assert qwen3_request_builders.qwen3_tts_reference_encoder_stats() == {
            "codec": None,
            "speaker": None,
        }

        codec_stats = reference_graph_stats(captured=[32, 64, 256])
        speaker_stats = reference_graph_stats(
            captured=[], disable_reason="capture_failed: RuntimeError: boom"
        )
        hook = qwen3_request_builders.get_qwen3_tts_adhoc_reference_service(
            model, wrapper
        ).hook
        hook.ref_code_batcher.graph_runner = SimpleNamespace(stats=lambda: codec_stats)
        model.speaker_encoder_graph_runner = SimpleNamespace(
            stats=lambda: speaker_stats
        )

        assert qwen3_request_builders.qwen3_tts_reference_encoder_stats() == {
            "codec": codec_stats,
            "speaker": speaker_stats,
        }

        model.tts_model_type = "custom_voice"
        assert qwen3_request_builders.qwen3_tts_reference_encoder_stats() is None
    finally:
        qwen3_request_builders.clear_qwen3_tts_preprocessing_context()


@pytest.mark.parametrize(
    ("tts_model_type", "has_tokenizer", "expected_captures"),
    [
        ("base", True, [(32, 64)]),
        ("future_variant", True, [()]),
        ("custom_voice", True, [()]),
        ("custom_voice", False, []),
        ("voice_design", False, []),
    ],
)
def test_qwen3_tts_only_base_captures_reference_encoder_graphs(
    monkeypatch: pytest.MonkeyPatch,
    tts_model_type: str,
    has_tokenizer: bool,
    expected_captures: list[tuple[int, ...]],
) -> None:
    requested_bucket_frames: list[tuple[int, ...]] = []

    class FakeModel:
        model = SimpleNamespace(codec_embedding=torch.nn.Embedding(1, 4))
        speech_tokenizer = fake_speech_tokenizer() if has_tokenizer else None

        def build_prompt_constants(self) -> Qwen3TTSPromptConstants:
            return placeholder_prompt_constants()

    model = FakeModel()
    model.tts_model_type = tts_model_type
    monkeypatch.setattr(
        qwen3_request_builders,
        "get_qwen3_tts_adhoc_reference_service_locked",
        lambda model, wrapper, *, graph_bucket_frames: requested_bucket_frames.append(
            tuple(graph_bucket_frames)
        ),
    )
    qwen3_request_builders.clear_qwen3_tts_preprocessing_context()
    try:
        qwen3_request_builders.set_qwen3_tts_preprocessing_context(
            model=model,
            wrapper=SimpleNamespace(),
            reference_encoder_graph_bucket_frames=(32, 64),
        )
    finally:
        qwen3_request_builders.clear_qwen3_tts_preprocessing_context()

    assert requested_bucket_frames == expected_captures


@pytest.mark.parametrize(
    ("encoder_stats", "messages"),
    [
        (None, []),
        (
            {
                "codec": reference_graph_stats(captured=[32, 64, 256]),
                "speaker": reference_graph_stats(captured=[240, 480, 1920]),
            },
            [
                "Qwen3-TTS reference encoder CUDA graphs: codec 3 graphs up to 256 "
                "codec frames, speaker 3 graphs up to 1920 mel frames; longer "
                "references and encoders without graphs run eagerly"
            ],
        ),
        (
            {
                "codec": None,
                "speaker": reference_graph_stats(
                    captured=[], disable_reason="capture_failed: RuntimeError: boom"
                ),
            },
            [
                "Qwen3-TTS reference encoder CUDA graphs: codec off (not built), "
                "speaker off (capture_failed: RuntimeError: boom); longer "
                "references and encoders without graphs run eagerly"
            ],
        ),
        (
            {"codec": None, "speaker": reference_graph_stats(captured=[])},
            [
                "Qwen3-TTS reference encoder CUDA graphs: codec off (not built), "
                "speaker off (not captured); longer references and encoders "
                "without graphs run eagerly"
            ],
        ),
    ],
    ids=["no_base_context", "base", "speaker_capture_failed", "graphs_disabled"],
)
def test_qwen3_tts_preprocessing_logs_the_reference_encoder_coverage(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    encoder_stats: dict[str, object] | None,
    messages: list[str],
) -> None:
    monkeypatch.setattr(
        qwen3_stages, "qwen3_tts_reference_encoder_stats", lambda: encoder_stats
    )
    scheduler = qwen3_stages.create_preprocessing_executor("model")

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=qwen3_stages.logger.name):
        scheduler.log_reference_encoder_coverage()

    assert [record.getMessage() for record in caplog.records] == messages


def test_qwen3_tts_preprocessing_stage_reports_ready_after_the_coverage_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The preprocessing stage reported ready before it logged the reference
    encoder coverage."""
    stats_threads: list[str] = []
    monkeypatch.setattr(
        qwen3_stages,
        "qwen3_tts_reference_encoder_stats",
        lambda: stats_threads.append(threading.current_thread().name),
    )
    scheduler = qwen3_stages.create_preprocessing_executor("model")
    # note (Haoling Pu): with no serving loop, only work done before the stage
    # reports ready can read the stats.
    monkeypatch.setattr(scheduler, "start", lambda: None)

    async def run() -> None:
        stage_obj = make_stage(name="preprocessing", scheduler=scheduler)
        await stage_obj.start()
        assert stats_threads == ["scheduler-preprocessing"]
        await stage_obj.stop()

    asyncio.run(run())


def test_qwen3_tts_preprocessing_reference_encoders_reach_model_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder_stats = {
        "codec": reference_graph_stats(captured=[32, 64, 256]),
        "speaker": None,
    }
    monkeypatch.setattr(
        qwen3_stages, "qwen3_tts_reference_encoder_stats", lambda: encoder_stats
    )
    scheduler = qwen3_stages.create_preprocessing_executor("model")

    model_info = scheduler.admin("model_info", {})
    pause = scheduler.admin("pause_generation", {"mode": "abort"})

    assert extract_model_info_stage_data(
        {
            "success": True,
            "results": [{"stage": "preprocessing", "success": True, **model_info}],
        }
    ) == [
        {
            "reference_encoders": encoder_stats,
            "stage": "preprocessing",
            "success": True,
        }
    ]
    assert pause["data"] == {"skipped": True, "unsupported": True}


def test_qwen3_tts_generation_defaults_apply_platform_attention_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qwen3-TTS Talker generation defaults delegate consumer RDNA attention policy to the active platform."""
    rocm_platform = ROCMOmniPlatform()
    monkeypatch.setattr(platforms, "current_platform", rocm_platform)
    monkeypatch.setattr(qwen3_engine_builder, "current_platform", rocm_platform)
    queried_gpu_ids = fake_gcn_arch_name(monkeypatch, "gfx1100")

    builder = Qwen3TtsEngineBuilder()
    builder.gpu_id = 1
    defaults = builder.generation_defaults(dtype="bfloat16")

    assert defaults["attention_backend"] == "triton"
    assert defaults["enable_lean_attention"] is False
    assert defaults["sampling_backend"] == "pytorch"
    assert queried_gpu_ids == [1]
