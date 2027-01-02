# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import importlib
import io
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import av
import numpy as np
import numpy.typing as npt
import pytest
import soundfile
import torch
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.runtime_context import get_context, get_exec, publish
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.models.fishaudio_s2_pro import stages as s2pro_stages
from sglang_omni.models.fishaudio_s2_pro.config import S2ProPipelineConfig
from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic.audio_decoder import (
    FishQwen3AudioDecoder,
)
from sglang_omni.models.fishaudio_s2_pro.fish_speech.tokenizer import (
    IM_END_TOKEN,
    IM_START_TOKEN,
    MODALITY_VOICE_TOKEN,
)
from sglang_omni.models.fishaudio_s2_pro.model_runner import (
    FishS2ProModelRunner,
    collect_s2pro_step_outputs,
)
from sglang_omni.models.fishaudio_s2_pro.payload_types import S2ProState
from sglang_omni.models.fishaudio_s2_pro.request_builders import (
    S2ProSGLangRequestData,
    apply_tts_result,
    build_sglang_tts_request,
    make_tts_scheduler_adapters,
)
from sglang_omni.models.fishaudio_s2_pro.sglang_model import S2ProSGLangTextModel
from sglang_omni.models.fishaudio_s2_pro.stages import (
    FishReferenceEncodeHook,
    FishReferenceInput,
)
from sglang_omni.models.fishaudio_s2_pro.tokenizer import (
    Reference,
    S2ProTokenizerAdapter,
)
from sglang_omni.scheduling.reference_encoder import ReferenceEncodeService
from sglang_omni.scheduling.types import SchedulerRequest
from sglang_omni.serve.openai_errors import is_bad_request_error
from tests.unit_test.fixtures.fish_fakes import (
    FakeFishReq,
    FakeFishTokenizer,
    make_s2pro_payload,
    make_s2pro_state,
)
from tests.unit_test.fixtures.mini_checkpoint import write_mini_llama_checkpoint
from tests.unit_test.pipeline.helpers import build_compiled_process_topology
from tests.unit_test.scheduling.test_reference_encoder import wait_for_merged

REAL_SAMPLING_VERIFY = SamplingParams.verify


@pytest.fixture(autouse=True)
def fast_sampling_params(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sglang.srt.sampling.sampling_params.SamplingParams.normalize",
        lambda self, tokenizer: None,
    )
    monkeypatch.setattr(
        "sglang.srt.sampling.sampling_params.SamplingParams.verify",
        lambda self, vocab_size: None,
    )


@pytest.fixture(autouse=True)
def cuda_platform_for_engine_builder_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pin the engine-builder platform to non-NPU for SM-validated CUDA tests.

    On Ascend hosts torch.npu is available, so current_platform resolves to
    NPU and these CUDA SM-scope tests would route into the NPU branch instead
    of the SM-validated path they assert on.
    """
    from sglang_omni.models.fishaudio_s2_pro import engine_builder as fish_engine

    monkeypatch.setattr(
        fish_engine,
        "current_platform",
        SimpleNamespace(
            is_cpu=lambda: False,
            is_musa=lambda: False,
            is_npu=lambda: False,
            is_xpu=lambda: False,
        ),
    )


def test_fish_config_state_and_tokenizer_prompt_contracts() -> None:
    """Preserves S2-Pro topology, state tensor round-trip, and prompt VQ layout."""
    config = S2ProPipelineConfig(model_path="model")
    assert [stage.name for stage in config.stages] == [
        "preprocessing",
        "tts_engine",
        "vocoder",
    ]
    assert [stage.process for stage in config.stages] == [
        "preprocessing",
        "pipeline",
        "pipeline",
    ]
    assert [
        stage.gpu_memory_fraction for stage in config.stages if stage.gpu is not None
    ] == [None, None, None]
    assert config.stage_named("preprocessing").total_reserve_bytes == 6 << 30
    build_compiled_process_topology(config)
    assert config.terminal_stages == ["vocoder"]
    assert config.gpu_placement == {"preprocessing": 0, "tts_engine": 0, "vocoder": 0}
    assert config.supports_uploaded_voice_references() is True

    state = S2ProState(
        input_ids=torch.tensor([1, 2, 3]),
        vq_mask_tokens=torch.tensor([False, True, False]),
        vq_parts=[torch.tensor([[10, 11], [20, 21]])],
        output_codes=torch.tensor([[100, 101], [1, 2], [3, 4]]),
    )
    restored = S2ProState.from_dict(state.to_dict())
    assert restored.input_ids == [1, 2, 3]
    assert restored.vq_parts is not None
    assert isinstance(restored.vq_parts[0], torch.Tensor)
    assert torch.equal(restored.vq_parts[0], torch.tensor([[10, 11], [20, 21]]))
    assert torch.equal(
        restored.output_codes, torch.tensor([[100, 101], [1, 2], [3, 4]])
    )

    tokenizer = FakeFishTokenizer()
    adapter = S2ProTokenizerAdapter(tokenizer)
    prompt = adapter.build_prompt(
        "target",
        references=[
            Reference(
                audio_bytes=b"",
                text="ref",
                vq_codes=torch.tensor([[0, 1], [10, 11]], dtype=torch.long),
            )
        ],
        num_codebooks=2,
        speaker="alice",
    )
    assert adapter.eos_token_ids == [99]
    assert prompt["vq_mask_tokens"].dtype == torch.bool
    assert prompt["vq_mask_tokens"].sum().item() == 2
    assert torch.equal(prompt["vq_parts"][0], torch.tensor([[0, 1], [10, 11]]))
    assert any("<|speaker:alice|>target" in text for text in tokenizer.encoded_texts)


@pytest.mark.parametrize(
    "gpu_id,expected_device,expected_tf32",
    [(0, "cuda:0", False), (1, "cuda:1", False), (None, "cpu", True)],
)
def test_fish_preprocessing_encodes_references_on_the_placement_device(
    monkeypatch: pytest.MonkeyPatch,
    gpu_id: int | None,
    expected_device: str,
    expected_tf32: bool,
) -> None:
    codec = SimpleNamespace(sample_rate=44100)
    loaded_on: list[str] = []
    warmups: list[tuple[str, int]] = []
    monkeypatch.setattr(s2pro_stages, "_resolve_checkpoint", lambda path: path)
    monkeypatch.setattr(
        s2pro_stages,
        "load_codec",
        lambda checkpoint_dir, device: loaded_on.append(device) or codec,
    )
    monkeypatch.setattr(
        s2pro_stages.FishReferenceEncodeHook,
        "encode_reference_waveform",
        lambda self, audio, sr: warmups.append((str(self.device), sr)),
    )
    monkeypatch.setattr(
        "transformers.PreTrainedTokenizerFast.from_pretrained",
        lambda path: FakeFishTokenizer(),
    )
    monkeypatch.setattr(
        s2pro_stages,
        "resolve_concrete_device",
        lambda device, index: torch.device(device or "cuda", index),
    )
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)

    s2pro_stages.create_preprocessing_executor("ckpt", gpu_id=gpu_id, max_concurrency=1)

    assert loaded_on == [expected_device]
    assert warmups == ([] if expected_device == "cpu" else [(expected_device, 44100)])
    assert torch.backends.cudnn.allow_tf32 is expected_tf32


def test_fish_gpu_preprocessing_rejects_a_shared_process() -> None:
    stages = [
        (
            stage.model_copy(update={"process": "pipeline"})
            if stage.name == "preprocessing"
            else stage
        )
        for stage in S2ProPipelineConfig(model_path="model").stages
    ]
    with pytest.raises(ValueError, match="GPU preprocessing needs its own process"):
        S2ProPipelineConfig(model_path="model", stages=stages)

    stages[0] = stages[0].model_copy(update={"gpu": None, "total_reserve_bytes": None})
    S2ProPipelineConfig(model_path="model", stages=stages)


@pytest.mark.parametrize(
    "cpu_count,expected_intraop_threads",
    [(4, 1), (32, 4), (224, 8)],
)
def test_fish_preprocessing_uses_bounded_cpu_threads(
    monkeypatch: pytest.MonkeyPatch,
    cpu_count: int,
    expected_intraop_threads: int,
) -> None:
    stages = importlib.import_module("sglang_omni.models.fishaudio_s2_pro.stages")

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(
        stages.os,
        "sched_getaffinity",
        lambda _pid: set(range(cpu_count)),
        raising=False,
    )
    configured_threads: list[int] = []
    monkeypatch.setattr(stages.torch, "set_num_threads", configured_threads.append)

    intraop_threads = stages.configure_preprocessing_threads(worker_count=8)

    assert configured_threads == [expected_intraop_threads]
    assert intraop_threads == expected_intraop_threads


def run_configure_preprocessing_threads(
    env_overrides: dict[str, str], *, worker_count: int = 8
) -> tuple[int, int, int]:
    """Run _configure_preprocessing_threads in a fresh interpreter and return
    (returned_value, real_get_num_threads, cap)."""
    snippet = (
        "import torch\n"
        "from sglang_omni.models.fishaudio_s2_pro.stages import (\n"
        "    configure_preprocessing_threads as configure,\n"
        "    _MAX_PREPROCESSING_INTRAOP_THREADS as cap,\n"
        ")\n"
        f"returned = configure({worker_count})\n"
        "print(returned, torch.get_num_threads(), cap)\n"
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "SGLANG_OMNI_OMP_FROM_CPU_PLAN",
        )
    }
    env.update(env_overrides)
    stdout = subprocess.check_output(
        [sys.executable, "-c", snippet], env=env, text=True
    )
    returned, effective, cap = (int(token) for token in stdout.split()[-3:])
    return returned, effective, cap


@pytest.mark.parametrize(
    "env_overrides,worker_count,expected_threads",
    [
        (
            {"OMP_NUM_THREADS": "32", "SGLANG_OMNI_OMP_FROM_CPU_PLAN": "1"},
            4,
            8,
        ),
        (
            {"OMP_NUM_THREADS": "32", "SGLANG_OMNI_OMP_FROM_CPU_PLAN": "1"},
            8,
            4,
        ),
        (
            {"OMP_NUM_THREADS": "2", "SGLANG_OMNI_OMP_FROM_CPU_PLAN": "1"},
            4,
            1,
        ),
        ({"OMP_NUM_THREADS": "32"}, 4, 32),
    ],
)
def test_fish_preprocessing_composes_cpu_plan_with_worker_policy(
    env_overrides: dict[str, str], worker_count: int, expected_threads: int
) -> None:
    returned, effective, _ = run_configure_preprocessing_threads(
        env_overrides, worker_count=worker_count
    )

    assert returned == effective == expected_threads


@pytest.mark.parametrize(
    "env_overrides",
    [{"OMP_NUM_THREADS": "0"}, {"OMP_NUM_THREADS": ""}],
)
def test_fish_preprocessing_thread_bound_holds_in_real_process(
    env_overrides: dict[str, str],
) -> None:
    """Effective torch intra-op pool matches the returned value and stays bounded.
    Verified in a real subprocess."""
    returned, effective, cap = run_configure_preprocessing_threads(env_overrides)
    assert returned == effective
    assert 1 <= effective <= cap


@pytest.mark.parametrize(
    "references,expected_text_segments,expected_codes,vq_insert_at",
    [
        pytest.param(
            None,
            [
                f"{IM_START_TOKEN}user\n",
                "<|speaker:alice|>target",
                f"{IM_END_TOKEN}\n",
                f"{IM_START_TOKEN}assistant\n{MODALITY_VOICE_TOKEN}",
            ],
            None,
            None,
            id="no-reference",
        ),
        pytest.param(
            [
                Reference(
                    audio_bytes=b"",
                    text="ref",
                    vq_codes=torch.tensor([[0, 1], [10, 11]]),
                )
            ],
            [
                f"{IM_START_TOKEN}system\n",
                "convert the provided text to speech reference to the following:\n\nText:\n",
                "<|speaker:alice|>ref",
                "\n\nSpeech:\n",
                f"{IM_END_TOKEN}\n",
                f"{IM_START_TOKEN}user\n",
                "<|speaker:alice|>target",
                f"{IM_END_TOKEN}\n",
                f"{IM_START_TOKEN}assistant\n{MODALITY_VOICE_TOKEN}",
            ],
            torch.tensor([[0, 1], [10, 11]]),
            4,
            id="single-reference",
        ),
        pytest.param(
            [
                Reference(
                    audio_bytes=b"",
                    text="one",
                    vq_codes=torch.tensor([[0], [10]]),
                ),
                Reference(
                    audio_bytes=b"",
                    text="two",
                    vq_codes=torch.tensor([[1, 2], [11, 12]]),
                ),
            ],
            [
                f"{IM_START_TOKEN}system\n",
                "convert the provided text to speech reference to the following:\n\nText:\n",
                "<|speaker:alice|>one",
                "<|speaker:alice|>two",
                "\n\nSpeech:\n",
                f"{IM_END_TOKEN}\n",
                f"{IM_START_TOKEN}user\n",
                "<|speaker:alice|>target",
                f"{IM_END_TOKEN}\n",
                f"{IM_START_TOKEN}assistant\n{MODALITY_VOICE_TOKEN}",
            ],
            torch.tensor([[0, 1, 2], [10, 11, 12]]),
            5,
            id="multiple-references",
        ),
        pytest.param(
            [Reference(audio_bytes=b"", text="ref text")],
            [
                f"{IM_START_TOKEN}system\n",
                "convert the provided text to speech reference to the following:\n\nText:\n",
                "<|speaker:alice|>ref text",
                "\n\nSpeech:\n",
                f"{IM_END_TOKEN}\n",
                f"{IM_START_TOKEN}user\n",
                "<|speaker:alice|>target",
                f"{IM_END_TOKEN}\n",
                f"{IM_START_TOKEN}assistant\n{MODALITY_VOICE_TOKEN}",
            ],
            None,
            None,
            id="reference-text-only",
        ),
        pytest.param(
            [
                Reference(
                    audio_bytes=b"",
                    text="",
                    vq_codes=torch.tensor([[3, 4], [13, 14]]),
                )
            ],
            [
                f"{IM_START_TOKEN}system\n",
                "convert the provided text to speech reference to the following:\n\nText:\n",
                "\n\nSpeech:\n",
                f"{IM_END_TOKEN}\n",
                f"{IM_START_TOKEN}user\n",
                "<|speaker:alice|>target",
                f"{IM_END_TOKEN}\n",
                f"{IM_START_TOKEN}assistant\n{MODALITY_VOICE_TOKEN}",
            ],
            torch.tensor([[3, 4], [13, 14]]),
            3,
            id="reference-codes-only",
        ),
    ],
)
def test_fish_inference_prompt_preserves_segment_and_vq_layout(
    references: list[Reference] | None,
    expected_text_segments: list[str],
    expected_codes: torch.Tensor | None,
    vq_insert_at: int | None,
) -> None:
    tokenizer = FakeFishTokenizer()
    prompt = S2ProTokenizerAdapter(tokenizer).build_prompt(
        "target", references=references, num_codebooks=2, speaker="alice"
    )

    assert tokenizer.encoded_texts == expected_text_segments

    expected_tokenizer = FakeFishTokenizer()
    expected_ids: list[int] = []
    expected_mask: list[bool] = []
    for index, segment in enumerate(expected_text_segments):
        if index == vq_insert_at:
            assert expected_codes is not None
            semantic_ids = expected_tokenizer.convert_tokens_to_ids(
                [f"<|semantic:{int(code)}|>" for code in expected_codes[0]]
            )
            expected_ids.extend(semantic_ids)
            expected_mask.extend([True] * len(semantic_ids))
        text_ids = expected_tokenizer.encode(segment)
        expected_ids.extend(text_ids)
        expected_mask.extend([False] * len(text_ids))

    assert prompt["input_ids"].dtype == torch.int
    assert torch.equal(prompt["input_ids"], torch.tensor(expected_ids, dtype=torch.int))
    assert prompt["vq_mask_tokens"].dtype == torch.bool
    assert torch.equal(prompt["vq_mask_tokens"], torch.tensor(expected_mask))

    if expected_codes is None:
        assert prompt["vq_parts"] == []
    else:
        assert len(prompt["vq_parts"]) == 1
        assert prompt["vq_parts"][0].dtype == torch.int
        assert torch.equal(prompt["vq_parts"][0], expected_codes.to(torch.int))


def test_fish_inference_prompt_preserves_zero_length_vq_codes() -> None:
    prompt = S2ProTokenizerAdapter(FakeFishTokenizer()).build_prompt(
        "target",
        references=[
            Reference(
                audio_bytes=b"",
                text="",
                vq_codes=torch.empty((2, 0), dtype=torch.long),
            )
        ],
        num_codebooks=2,
    )

    assert not prompt["vq_mask_tokens"].any()
    assert len(prompt["vq_parts"]) == 1
    assert prompt["vq_parts"][0].shape == (2, 0)
    assert prompt["vq_parts"][0].dtype == torch.int


@pytest.mark.parametrize(
    "references,expected_error",
    [
        pytest.param(
            [Reference(audio_bytes=b"", text="", vq_codes=torch.zeros((3, 1)))],
            "Reference 0 VQ codes must have shape (2, T); got (3, 1)",
            id="single-wrong-codebook-count",
        ),
        pytest.param(
            [
                Reference(audio_bytes=b"", text="", vq_codes=torch.zeros((3, 1))),
                Reference(audio_bytes=b"", text="", vq_codes=torch.zeros((3, 2))),
            ],
            "Reference 0 VQ codes must have shape (2, T); got (3, 1)",
            id="multiple-same-wrong-codebook-count",
        ),
        pytest.param(
            [
                Reference(audio_bytes=b"", text="", vq_codes=torch.zeros((2, 1))),
                Reference(audio_bytes=b"", text="", vq_codes=torch.zeros((3, 1))),
            ],
            "Reference 1 VQ codes must have shape (2, T); got (3, 1)",
            id="later-reference-wrong-codebook-count",
        ),
        pytest.param(
            [Reference(audio_bytes=b"", text="", vq_codes=torch.zeros((2,)))],
            "Reference 0 VQ codes must have shape (2, T); got (2,)",
            id="rank-one-codes",
        ),
    ],
)
def test_fish_inference_prompt_rejects_invalid_reference_codebook_shapes(
    references: list[Reference], expected_error: str
) -> None:
    with pytest.raises(ValueError) as exc_info:
        S2ProTokenizerAdapter(FakeFishTokenizer()).build_prompt(
            "target", references=references, num_codebooks=2
        )

    assert str(exc_info.value) == expected_error


def test_fish_tts_request_and_result_adapters_preserve_tensor_contracts() -> None:
    """Preserves TTS request tensor fields and result adapter output-code shape."""
    tokenizer = FakeFishTokenizer()
    state = make_s2pro_state(
        input_ids=[10, 11, 12],
        vq_mask_tokens=[False, True, True],
        vq_parts=[[[1, 2], [3, 4]]],
        max_new_tokens=6,
        temperature=0.6,
    )

    req_data = build_sglang_tts_request(state, tokenizer, request_id="req-1")
    assert torch.equal(req_data.input_ids, torch.tensor([10, 11, 12]))
    assert isinstance(req_data.vq_mask_tokens, torch.Tensor)
    assert req_data.vq_mask_tokens.dtype == torch.bool
    assert torch.equal(req_data.vq_parts[0], torch.tensor([[1, 2], [3, 4]]))
    assert req_data.req.eos_token_ids == {99}

    req_data.output_codes = [
        torch.tensor([[100], [1], [2]], dtype=torch.long),
        torch.tensor([[101], [3], [4]], dtype=torch.long),
    ]
    apply_tts_result(state, req_data)
    assert torch.equal(
        state.output_codes,
        torch.tensor([[100, 101], [1, 3], [2, 4]], dtype=torch.long),
    )
    assert state.prompt_tokens == 3
    assert state.completion_tokens == 2

    payload = make_s2pro_payload(request_id="req-2")
    request_builder, result_adapter, _ = make_tts_scheduler_adapters(
        tokenizer=tokenizer
    )
    adapted = request_builder(payload)
    adapted.output_codes = [torch.tensor([[100], [1], [2]], dtype=torch.long)]
    result_payload = result_adapter(adapted)
    assert adapted.stage_payload is payload
    assert result_payload.request is payload.request
    assert result_payload.data["output_codes"] == [[100], [1], [2]]


class RecordingFishTokenizer(FakeFishTokenizer):
    vocab_size = 512

    def __init__(self) -> None:
        super().__init__()
        del self.additional_stop_token_ids
        self.metadata_calls: list[str] = []
        self.added_vocab = {"<|semantic:4095|>": 639}
        self.im_end_lookups = 0

    def convert_tokens_to_ids(self, token):
        if token == IM_END_TOKEN:
            self.im_end_lookups += 1
        return super().convert_tokens_to_ids(token)

    def get_added_vocab(self) -> dict[str, int]:
        self.metadata_calls.append("get_added_vocab")
        return dict(self.added_vocab)

    def __len__(self) -> int:
        self.metadata_calls.append("len")
        return 640


def attach_recording_stop_token_ids(tokenizer: RecordingFishTokenizer) -> None:
    tokenizer.additional_stop_token_ids = list(tokenizer.get_added_vocab().values())


def test_fish_direct_builder_resolves_tokenizer_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "sglang_omni.models.fishaudio_s2_pro.request_builders.attach_additional_stop_token_ids",
        attach_recording_stop_token_ids,
    )
    tokenizer = RecordingFishTokenizer()
    original_added_vocab = dict(tokenizer.added_vocab)

    req_data = build_sglang_tts_request(
        make_s2pro_state(), tokenizer, request_id="direct"
    )

    assert tokenizer.metadata_calls == ["get_added_vocab", "len"]
    assert tokenizer.added_vocab == original_added_vocab
    assert req_data.req.vocab_size == 640
    assert req_data.req.eos_token_ids == {99}


def test_fish_scheduler_reuses_caller_supplied_im_end_token_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "sglang_omni.models.fishaudio_s2_pro.request_builders.attach_additional_stop_token_ids",
        attach_recording_stop_token_ids,
    )
    tokenizer = RecordingFishTokenizer()

    request_builder, _, _ = make_tts_scheduler_adapters(
        tokenizer=tokenizer, im_end_token_id=np.int64(99)
    )

    # The engine builder already owns an S2ProTokenizerAdapter, so no second
    # adapter (and no extra <|im_end|> lookup) is built here.
    assert tokenizer.im_end_lookups == 0
    req_data = request_builder(make_s2pro_payload(request_id="req-1"))
    assert tokenizer.im_end_lookups == 0
    assert req_data.req.eos_token_ids == {99}
    assert all(type(token_id) is int for token_id in req_data.req.eos_token_ids)
    assert req_data.req.sampling_params.stop_token_ids == {99}


def test_fish_direct_builder_normalizes_explicit_tokenizer_invariants() -> None:
    tokenizer = FakeFishTokenizer()

    req_data = build_sglang_tts_request(
        make_s2pro_state(),
        tokenizer,
        request_id="explicit",
        im_end_token_id=np.int64(99),
        vocab_size=np.int64(640),
    )

    assert type(req_data.req.vocab_size) is int
    assert all(type(token_id) is int for token_id in req_data.req.eos_token_ids)


@pytest.mark.parametrize("top_k", [-2, 0, 31])
def test_fish_tts_rejects_top_k_outside_graph_width(
    top_k: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(SamplingParams, "verify", REAL_SAMPLING_VERIFY)
    tokenizer = FakeFishTokenizer()
    state = make_s2pro_state(top_k=top_k)

    with pytest.raises(
        ValueError, match="S2-Pro top_k must be -1 or between 1 and 30"
    ) as refusal:
        build_sglang_tts_request(state, tokenizer, request_id="bad-top-k")

    assert is_bad_request_error(RuntimeError(str(refusal.value)))

    with pytest.raises(ValueError, match="S2-Pro top_k must be -1 or between 1 and 30"):
        S2ProSGLangRequestData(
            input_ids=torch.tensor([], dtype=torch.long),
            req=object(),
            top_k=top_k,
        )


def test_fish_tts_accepts_graph_top_k_width() -> None:
    tokenizer = FakeFishTokenizer()
    state = make_s2pro_state(top_k=30)

    req_data = build_sglang_tts_request(state, tokenizer, request_id="top-k-30")

    assert req_data.top_k == 30


def test_fish_tts_accepts_default_top_k_sentinel() -> None:
    tokenizer = FakeFishTokenizer()
    state = make_s2pro_state(top_k=-1)

    req_data = build_sglang_tts_request(state, tokenizer, request_id="top-k-default")

    assert req_data.top_k == -1


def test_s2pro_torch_compile_max_bs_rejects_non_positive() -> None:
    from sglang_omni.config.manager import ConfigManager

    config = S2ProPipelineConfig(model_path="model")

    with pytest.raises(ValueError, match="torch_compile_max_bs"):
        ConfigManager(config).merge_config(
            [("tts_engine.engine.torch_compile_max_bs", "0")]
        )


def test_s2pro_compile_helper_targets_forward_kvcached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", "/tmp")
    stages = importlib.import_module("sglang_omni.models.fishaudio_s2_pro.stages")

    fake_runner = ModuleType("sglang.srt.compilation.torch_compile_decoration")
    fake_runner.set_torch_compile_config = lambda: None
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.compilation.torch_compile_decoration",
        fake_runner,
    )

    compile_calls: list[tuple[object, str | None, dict[str, object]]] = []

    def fake_compile(
        target: object, *, mode: str | None = None, **kwargs: object
    ) -> object:
        compile_calls.append((target, mode, kwargs))
        return f"compiled-{len(compile_calls)}"

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setenv("SGLANG_TORCH_COMPILE_MODE", "reduce-overhead")
    warmup_calls: list[tuple[object, int]] = []
    monkeypatch.setattr(
        stages,
        "warmup_s2pro_codebook_decoder",
        lambda model, *, max_batch_size: warmup_calls.append((model, max_batch_size)),
    )

    class Layer:
        def forward_kvcached(
            self,
            x: torch.Tensor,
            freqs_cis: torch.Tensor,
            cache_seqlens: torch.Tensor,
            cache_position: int,
        ) -> torch.Tensor:
            del freqs_cis, cache_seqlens, cache_position
            return x

    class AudioDecoder:
        def __init__(self) -> None:
            self.layers = [Layer()]

        def set_compiled_forward_kvcached_layers(
            self,
            forward_kvcached_layers: list[object],
            *,
            max_batch_size: int,
        ) -> None:
            self.compiled_forward_kvcached_layers = forward_kvcached_layers
            self.compiled_forward_kvcached_max_bs = max_batch_size

    audio_decoder = AudioDecoder()
    model = SimpleNamespace(audio_decoder=audio_decoder)

    stages.compile_s2pro_codebook_decoder(model, max_batch_size=2)

    assert len(compile_calls) == 1
    target, mode, kwargs = compile_calls[0]
    assert getattr(target, "__self__", None) is audio_decoder.layers[0]
    assert getattr(target, "__name__", "") == "forward_kvcached"
    assert mode == "reduce-overhead"
    assert kwargs == {"dynamic": True}
    assert audio_decoder.compiled_forward_kvcached_layers == ["compiled-1"]
    assert audio_decoder.compiled_forward_kvcached_max_bs == 2
    assert warmup_calls == [(model, 2)]


def test_s2pro_compile_warmup_covers_batches_codebooks_and_resets() -> None:
    stages = importlib.import_module("sglang_omni.models.fishaudio_s2_pro.stages")

    class AudioDecoder:
        def __init__(self) -> None:
            self.embeddings = torch.nn.Embedding(32, 4, dtype=torch.bfloat16)
            self.project_in = torch.nn.Identity()
            self.config = SimpleNamespace(num_codebooks=10)
            self.calls: list[tuple[int, int, torch.dtype, torch.device]] = []
            self.reset_calls = 0

        def reset_caches(self) -> None:
            self.reset_calls += 1

        def forward_kvcached(
            self, decoder_input: torch.Tensor, *, codebook_idx: int
        ) -> torch.Tensor:
            self.calls.append(
                (
                    int(decoder_input.shape[0]),
                    codebook_idx,
                    decoder_input.dtype,
                    decoder_input.device,
                )
            )
            return decoder_input

    audio_decoder = AudioDecoder()
    model = SimpleNamespace(audio_decoder=audio_decoder)

    stages.warmup_s2pro_codebook_decoder(model, max_batch_size=20)

    expected = [
        (batch_size, codebook_idx)
        for _ in range(2)
        for batch_size in (1, 2, 4, 8, 16, 20)
        for codebook_idx in range(10)
    ]
    assert [
        (batch_size, codebook_idx)
        for batch_size, codebook_idx, _, _ in audio_decoder.calls
    ] == expected
    assert all(dtype is torch.bfloat16 for _, _, dtype, _ in audio_decoder.calls)
    assert all(
        device == audio_decoder.embeddings.weight.device
        for _, _, _, device in audio_decoder.calls
    )
    assert audio_decoder.reset_calls == 2


def test_s2pro_compile_warmup_failure_rolls_back_to_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stages = importlib.import_module("sglang_omni.models.fishaudio_s2_pro.stages")

    fake_runner = ModuleType("sglang.srt.compilation.torch_compile_decoration")
    fake_runner.set_torch_compile_config = lambda: None
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.compilation.torch_compile_decoration",
        fake_runner,
    )
    monkeypatch.setattr(
        torch,
        "compile",
        lambda target, **kwargs: target,
    )

    class Layer:
        def forward_kvcached(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class AudioDecoder:
        def __init__(self) -> None:
            self.layers = [Layer()]
            self.embeddings = torch.nn.Embedding(32, 4)
            self.config = SimpleNamespace(num_codebooks=10)
            self.eager_forward_kvcached_layers = ["eager"]
            self.compiled_forward_kvcached_layers = None
            self.compiled_forward_kvcached_max_bs = 0
            self.reset_calls = 0

        def set_compiled_forward_kvcached_layers(
            self,
            forward_kvcached_layers: list[object],
            *,
            max_batch_size: int,
        ) -> None:
            self.compiled_forward_kvcached_layers = forward_kvcached_layers
            self.compiled_forward_kvcached_max_bs = max_batch_size

        def reset_caches(self) -> None:
            self.reset_calls += 1

        def forward_kvcached(
            self, decoder_input: torch.Tensor, *, codebook_idx: int
        ) -> torch.Tensor:
            del decoder_input, codebook_idx
            raise RuntimeError("injected warmup failure")

        def select_forward_kvcached_layers(self) -> list[object]:
            return (
                self.compiled_forward_kvcached_layers
                if self.compiled_forward_kvcached_layers is not None
                else self.eager_forward_kvcached_layers
            )

    audio_decoder = AudioDecoder()
    stages.compile_s2pro_codebook_decoder(
        SimpleNamespace(audio_decoder=audio_decoder),
        max_batch_size=8,
    )

    assert audio_decoder.compiled_forward_kvcached_layers is None
    assert audio_decoder.compiled_forward_kvcached_max_bs == 0
    assert audio_decoder.select_forward_kvcached_layers() == ["eager"]
    assert audio_decoder.reset_calls == 3


@pytest.fixture
def run_s2pro_engine(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """The engine build with fakes around a real, resolved and published record."""
    checkpoint = write_mini_llama_checkpoint(tmp_path)
    published: list = []

    def run(**kwargs):
        return run_s2pro_engine_with_fake_buffers(
            monkeypatch, checkpoint=checkpoint, published=published, **kwargs
        )

    yield run
    while published:
        published.pop().restore()


def run_s2pro_engine_with_fake_buffers(
    monkeypatch: pytest.MonkeyPatch,
    *,
    checkpoint: str,
    published: list,
    text_buffer_bs: int = 64,
    audio_buffer_bs: int = 64,
    sm_version: int | None = 90,
    flashinfer_available: bool = True,
    server_args_overrides: dict[str, object] | None = None,
    enable_async_decode: bool = False,
) -> SimpleNamespace:
    stages = importlib.import_module("sglang_omni.models.fishaudio_s2_pro.stages")
    from sglang_omni.models.fishaudio_s2_pro import bootstrap as fish_bootstrap
    from sglang_omni.models.fishaudio_s2_pro import (
        engine_builder as fish_engine_builder,
    )
    from sglang_omni.platforms import current_platform
    from sglang_omni.scheduling import bootstrap as scheduler_bootstrap
    from sglang_omni.scheduling import engine_factory, sglang_backend

    monkeypatch.setattr(current_platform, "device_type", "cuda", raising=False)
    monkeypatch.setattr(
        fish_engine_builder,
        "get_visible_gpu_sm_version",
        lambda _gpu_id: sm_version,
    )
    monkeypatch.setattr(
        fish_engine_builder,
        "is_flashinfer_available",
        lambda: flashinfer_available,
        raising=False,
    )
    monkeypatch.setattr(
        engine_factory, "_resolve_checkpoint", lambda model_path: checkpoint
    )

    build_kwargs: dict[str, object] = {}
    infrastructure_saw_deferred_capture: list[bool] = []
    compile_calls: list[tuple[object, int]] = []
    init_graph_calls: list[bool] = []

    class FakeSGLangRunner:
        def __init__(self, server_args: SimpleNamespace) -> None:
            self.server_args = server_args
            self.model = SimpleNamespace()

        def init_cuda_graphs(self) -> None:
            assert get_exec().graph.enable_torch_compile is False
            assert get_exec().graph.torch_compile_max_bs == 64
            assert self.model.async_decode_state_enabled is enable_async_decode
            init_graph_calls.append(True)

    class FakeWorker:
        speculative_worker = None

        def __init__(self, server_args: SimpleNamespace) -> None:
            self.model_runner = FakeSGLangRunner(server_args)
            self.enable_prefill_input_embeds = False

    monkeypatch.setattr(fish_bootstrap, "patch_fish_config_for_sglang", lambda: None)
    monkeypatch.setattr(fish_bootstrap, "truncate_rope_to_bf16", lambda model: None)
    monkeypatch.setattr(
        fish_bootstrap,
        "load_audio_decoder",
        lambda checkpoint_dir, device: (
            SimpleNamespace(kv_cache_max_batch_size=-1),
            10,
            4096,
            FakeFishTokenizer(),
        ),
    )

    def fake_bootstrap_text_model_for_decode(**kwargs: object) -> None:
        text_model = kwargs["text_model"]
        audio_decoder = kwargs["audio_decoder"]
        text_model.vq_decode_max_batch_size = text_buffer_bs
        text_model.audio_decoder = audio_decoder
        audio_decoder.kv_cache_max_batch_size = audio_buffer_bs

    monkeypatch.setattr(
        fish_bootstrap,
        "bootstrap_text_model_for_decode",
        fake_bootstrap_text_model_for_decode,
    )

    real_build_sglang_server_args = sglang_backend.build_sglang_server_args

    def recording_build_sglang_server_args(
        model_path: str,
        context_length: int,
        **kwargs: object,
    ):
        build_kwargs.update(kwargs)
        return real_build_sglang_server_args(model_path, context_length, **kwargs)

    def fake_create_sglang_infrastructure(
        server_args,
        gpu_id: int,
        *,
        defer_cuda_graph_capture: bool = False,
        before_memory_pool=None,
    ) -> tuple[object, object, object, object, object]:
        assert gpu_id == 0
        infrastructure_saw_deferred_capture.append(defer_cuda_graph_capture)
        slot = get_context().override_server_args()
        slot.install()
        published.append(slot)
        publish(server_args, role="scheduler")
        worker = FakeWorker(server_args)
        if before_memory_pool is not None:
            before_memory_pool(worker)
        return (
            worker,
            object(),
            object(),
            object(),
            SimpleNamespace(),
        )

    monkeypatch.setattr(
        scheduler_bootstrap,
        "create_sglang_infrastructure",
        fake_create_sglang_infrastructure,
    )

    def fake_create_sglang_infrastructure_defer_cuda_graph(
        server_args,
        gpu_id: int,
        **kwargs,
    ) -> tuple[bool, tuple[object, object, object, object, object]]:
        want_cuda_graph = not bool(resolution_result(server_args, "disable_cuda_graph"))
        infrastructure = fake_create_sglang_infrastructure(
            server_args,
            gpu_id,
            defer_cuda_graph_capture=want_cuda_graph,
            **kwargs,
        )
        return want_cuda_graph, infrastructure

    monkeypatch.setattr(
        scheduler_bootstrap,
        "create_sglang_infrastructure_defer_cuda_graph",
        fake_create_sglang_infrastructure_defer_cuda_graph,
    )

    monkeypatch.setattr(
        sglang_backend,
        "build_sglang_server_args",
        recording_build_sglang_server_args,
    )
    monkeypatch.setattr(
        sglang_backend,
        "SGLangOutputProcessor",
        lambda **kwargs: SimpleNamespace(**kwargs),
    )

    from sglang_omni.scheduling import omni_scheduler

    class FakeOmniScheduler:
        def __init__(self, **kwargs: object) -> None:
            self.__dict__.update(kwargs)

    monkeypatch.setattr(omni_scheduler, "OmniScheduler", FakeOmniScheduler)

    fake_model_runner = ModuleType("sglang_omni.models.fishaudio_s2_pro.model_runner")
    fake_model_runner.FishS2ProModelRunner = lambda *args, **kwargs: SimpleNamespace(
        args=args, kwargs=kwargs
    )

    monkeypatch.setitem(
        sys.modules,
        "sglang_omni.models.fishaudio_s2_pro.model_runner",
        fake_model_runner,
    )

    def fake_compile(model: object, *, max_batch_size: int) -> None:
        compile_calls.append((model, max_batch_size))

    monkeypatch.setattr(stages, "compile_s2pro_codebook_decoder", fake_compile)

    scheduler = stages.create_sglang_tts_engine_executor(
        "model",
        device="cuda",
        gpu_id=0,
        server_args_overrides=server_args_overrides,
        enable_async_decode=enable_async_decode,
    )
    return SimpleNamespace(
        scheduler=scheduler,
        build_kwargs=build_kwargs,
        infrastructure_saw_deferred_capture=infrastructure_saw_deferred_capture,
        compile_calls=compile_calls,
        init_graph_calls=init_graph_calls,
    )


@pytest.mark.parametrize("enable_async_decode", [False, True])
def test_s2pro_engine_disables_generic_compile_after_local_compile(
    run_s2pro_engine,
    enable_async_decode: bool,
) -> None:
    result = run_s2pro_engine(enable_async_decode=enable_async_decode)
    scheduler = result.scheduler
    build_kwargs = result.build_kwargs

    # note (Gaokai): the Fish migration hinges on make_adapters() saving the
    # third adapter and extra_scheduler_kwargs() passing it into OmniScheduler.
    assert callable(scheduler.stream_output_builder)
    assert scheduler.enable_async_decode is enable_async_decode
    assert scheduler.async_decode_resolve_before_prefill is True
    assert build_kwargs["attention_backend"] == "fa3"
    assert build_kwargs["enable_torch_compile"] is True
    assert build_kwargs["max_running_requests"] == 64
    assert build_kwargs["cuda_graph_max_bs"] == 64
    assert build_kwargs["cuda_graph_bs"] == [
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
    assert build_kwargs["torch_compile_max_bs"] == 64
    assert result.infrastructure_saw_deferred_capture == [True]
    assert result.compile_calls == [
        (scheduler.model_runner.args[0].model_runner.model, 64)
    ]
    assert result.init_graph_calls == [True]
    graph = get_exec().graph
    assert graph.disable_cuda_graph is False
    assert graph.enable_torch_compile is False
    assert graph.cuda_graph_config.decode.max_bs == 64
    assert graph.cuda_graph_config.decode.bs == [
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
    assert graph.torch_compile_max_bs == 64


@pytest.mark.parametrize(
    ("sm_version", "expected_backend"),
    [
        (89, "flashinfer"),
        (100, "flashinfer"),
        (120, "flashinfer"),
    ],
)
def test_s2pro_engine_selects_model_local_attention_backend(
    run_s2pro_engine,
    sm_version: int | None,
    expected_backend: str,
) -> None:
    result = run_s2pro_engine(
        sm_version=sm_version,
    )

    assert (
        resolution_result(result.scheduler.server_args, "attention_backend")
        == expected_backend
    )


def test_s2pro_engine_preserves_explicit_attention_backend(
    run_s2pro_engine,
) -> None:
    result = run_s2pro_engine(
        sm_version=89,
        flashinfer_available=True,
        server_args_overrides={"attention_backend": "triton"},
    )

    assert (
        resolution_result(result.scheduler.server_args, "attention_backend") == "triton"
    )


@pytest.mark.parametrize(
    ("sm_version", "expected_error"),
    [
        (None, "cannot validate Fast-AR attention.*gpu_id=0"),
        (80, "Fast-AR does not support SM80"),
    ],
)
def test_s2pro_engine_rejects_explicit_override_on_unvalidated_fast_ar_architecture(
    run_s2pro_engine,
    sm_version: int | None,
    expected_error: str,
) -> None:
    with pytest.raises(RuntimeError, match=expected_error):
        run_s2pro_engine(
            sm_version=sm_version,
            server_args_overrides={"attention_backend": "fa3"},
        )


def test_s2pro_engine_rejects_explicit_override_without_fast_ar_flashinfer(
    run_s2pro_engine,
) -> None:
    with pytest.raises(
        RuntimeError,
        match="Fast-AR requires FlashInfer.*SGLANG_IS_FLASHINFER_AVAILABLE",
    ):
        run_s2pro_engine(
            sm_version=89,
            flashinfer_available=False,
            server_args_overrides={"attention_backend": "fa3"},
        )


@pytest.mark.parametrize("sm_version", [89])
def test_s2pro_engine_compile_default_follows_validation_scope(
    run_s2pro_engine,
    sm_version: int,
) -> None:
    result = run_s2pro_engine(
        sm_version=sm_version,
    )

    assert result.build_kwargs["enable_torch_compile"] is False
    assert result.compile_calls == []
    assert result.init_graph_calls == [True]


@pytest.mark.parametrize(
    "text_buffer_bs,audio_buffer_bs",
    [
        (32, 64),
        (64, 32),
    ],
)
def test_s2pro_engine_validates_allocated_decode_buffers(
    run_s2pro_engine,
    text_buffer_bs: int,
    audio_buffer_bs: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="model_buffer_bs must cover max_running_requests",
    ):
        run_s2pro_engine(
            text_buffer_bs=text_buffer_bs,
            audio_buffer_bs=audio_buffer_bs,
        )


def test_fish_reference_encode_service_same_key_concurrent_merge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.models.fishaudio_s2_pro.stages import FishReferenceEncodeHook

    release = threading.Event()
    entered = threading.Event()

    def parse_wav_bytes(
        data: bytes, source: str
    ) -> tuple[npt.NDArray[np.float32], int]:
        assert data == b"ref"
        return np.zeros(12, dtype=np.float32), 16000

    class Codec:
        sample_rate = 16000

        def __init__(self) -> None:
            self.calls = 0

        def encode(self, audios: torch.Tensor, audio_lengths: torch.Tensor):
            del audios, audio_lengths
            entered.set()
            assert release.wait(timeout=5)
            self.calls += 1
            return torch.tensor([[1, 2, 3]], dtype=torch.long), None

    monkeypatch.setattr(s2pro_stages, "parse_wav_bytes", parse_wav_bytes)
    monkeypatch.setitem(
        sys.modules,
        "torchaudio",
        SimpleNamespace(
            functional=SimpleNamespace(
                resample=lambda audio, sr, target_sr: audio,
            )
        ),
    )

    codec = Codec()
    worker_count = 4
    gate = threading.Barrier(worker_count)

    class GatedFishReferenceEncodeHook(FishReferenceEncodeHook):
        def normalize_input(self, raw_input):
            item = super().normalize_input(raw_input)
            gate.wait(timeout=5)
            return item

    service = ReferenceEncodeService(
        GatedFishReferenceEncodeHook(codec=codec, checkpoint_id="ckpt"),
        max_items=16,
        max_bytes=1024,
    )
    results: list[torch.Tensor | None] = [None] * worker_count
    errors: list[Exception] = []

    def worker(index: int) -> None:
        try:
            results[index] = service.get_or_encode({"bytes": b"ref"})
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(results))]
    for thread in threads:
        thread.start()
    assert entered.wait(timeout=5)
    wait_for_merged(service, 3)
    release.set()
    for thread in threads:
        thread.join(timeout=5)

    assert not errors
    assert codec.calls == 1
    assert all(result is not None for result in results)
    assert all(torch.equal(result, torch.tensor([[1, 2, 3]])) for result in results)
    assert service.stats()["merged"] == 3


def test_fish_reference_path_mutation_returns_but_does_not_cache(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sglang_omni.models.fishaudio_s2_pro.stages import FishReferenceEncodeHook

    ref_path = tmp_path / "ref.wav"
    ref_path.write_bytes(b"version-a")

    def load_audio(path: str, *, target_sample_rate: int, mono: bool):
        assert path == str(ref_path)
        assert target_sample_rate == 16000
        assert mono is True
        return np.zeros(8, dtype=np.float32)

    monkeypatch.setattr(s2pro_stages, "load_audio", load_audio)

    class Codec:
        sample_rate = 16000

        def __init__(self) -> None:
            self.calls = 0

        def encode(self, audios: torch.Tensor, audio_lengths: torch.Tensor):
            del audios, audio_lengths
            self.calls += 1
            if self.calls == 1:
                ref_path.write_bytes(b"version-b")
            return torch.tensor([[self.calls, self.calls + 1]], dtype=torch.long), None

    codec = Codec()
    service = ReferenceEncodeService(
        FishReferenceEncodeHook(codec=codec, checkpoint_id="ckpt"),
        max_items=16,
        max_bytes=1024,
    )

    first = service.get_or_encode({"audio_path": str(ref_path)})
    assert torch.equal(first, torch.tensor([[1, 2]], dtype=torch.long))
    assert service.stats()["entries"] == 0

    second = service.get_or_encode({"audio_path": str(ref_path)})
    assert torch.equal(second, torch.tensor([[2, 3]], dtype=torch.long))
    assert service.stats()["entries"] == 1

    third = service.get_or_encode({"audio_path": str(ref_path)})
    assert torch.equal(third, torch.tensor([[2, 3]], dtype=torch.long))
    assert codec.calls == 2


def test_fish_reference_data_url_path_is_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.models.fishaudio_s2_pro.stages import FishReferenceEncodeHook

    payload = base64.b64encode(b"uploaded-voice").decode("ascii")
    data_url = f"data:audio/wav;base64,{payload}"

    def load_audio(path: str, *, target_sample_rate: int, mono: bool):
        assert path == data_url
        return np.zeros(8, dtype=np.float32)

    monkeypatch.setattr(s2pro_stages, "load_audio", load_audio)

    class Codec:
        sample_rate = 16000

        def __init__(self) -> None:
            self.calls = 0

        def encode(self, audios: torch.Tensor, audio_lengths: torch.Tensor):
            del audios, audio_lengths
            self.calls += 1
            return torch.tensor([[5, 6]], dtype=torch.long), None

    codec = Codec()
    service = ReferenceEncodeService(
        FishReferenceEncodeHook(codec=codec, checkpoint_id="ckpt"),
        max_items=16,
        max_bytes=1024,
    )

    # The speech service sends an uploaded voice as a data URL in audio_path.
    reference = {"audio_path": data_url, "data": payload, "media_type": "audio/wav"}
    first = service.get_or_encode(reference)
    second = service.get_or_encode(reference)

    assert torch.equal(first, second)
    assert service.stats()["entries"] == 1
    assert codec.calls == 1


def tiny_fish_omni_config(*, with_audio_decoder: bool = True):
    from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic.configuration import (
        FishQwen3AudioDecoderConfig,
        FishQwen3Config,
        FishQwen3OmniConfig,
    )

    text_config = FishQwen3Config(
        vocab_size=32,
        n_layer=1,
        n_head=2,
        n_local_heads=1,
        dim=8,
        head_dim=4,
        intermediate_size=16,
    )
    audio_decoder_config = None
    if with_audio_decoder:
        audio_decoder_config = FishQwen3AudioDecoderConfig(
            vocab_size=16,
            n_layer=1,
            n_head=2,
            n_local_heads=1,
            dim=8,
            head_dim=4,
            intermediate_size=16,
            text_dim=8,
            num_codebooks=2,
        )
    return FishQwen3OmniConfig(
        text_config=text_config,
        audio_decoder_config=audio_decoder_config,
    )


def build_fish_replay_case(
    monkeypatch: pytest.MonkeyPatch, with_reference: bool, dtype: torch.dtype
) -> SimpleNamespace:
    """A tiny Fish runner holding four committed frames and their decode-side state."""
    model = object.__new__(S2ProSGLangTextModel)
    torch.nn.Module.__init__(model)
    model.vocab_size = 640
    model.embed_tokens = torch.nn.Embedding(model.vocab_size, 8, dtype=dtype)
    decoder = FishQwen3AudioDecoder(tiny_fish_omni_config().audio_decoder_config).to(
        dtype
    )
    model.setup_vq_decode(
        decoder,
        num_codebooks=2,
        codebook_size=16,
        semantic_begin_id=200,
        semantic_end_id=215,
        im_end_token_id=99,
        max_batch_size=8,
        rep_history_len=3,
    )
    # note (0xtoward): retain the production decode fusion and stop before attention.
    model.start_layer = model.end_layer = 0
    model.tie_word_embeddings = True
    model.norm = lambda hidden, residual: (hidden, residual)
    monkeypatch.setattr(model, "decode_codebooks", lambda logits, hidden: None)
    runner = object.__new__(FishS2ProModelRunner)
    runner.model = model

    prompt_ids = torch.tensor([10, 201, 202, 11])
    reference_mask = torch.tensor([False, True, True, False])
    reference_codes = torch.tensor([[1, 2], [7, 8]])
    generated_codes = torch.tensor(
        [[203, 3, 9], [204, 4, 10], [205, 5, 11], [206, 6, 12]]
    )
    data = S2ProSGLangRequestData(
        req=FakeFishReq(extend_len=len(prompt_ids)),
        input_ids=prompt_ids,
        vq_mask_tokens=reference_mask if with_reference else None,
        vq_parts=(
            [reference_codes[:, :1], reference_codes[:, 1:]] if with_reference else None
        ),
        num_codebooks=2,
        seed=123,
    )
    request = SchedulerRequest(request_id="retracted", data=data)
    for codes in generated_codes:
        collect_s2pro_step_outputs(
            SimpleNamespace(next_token_ids=None),
            [request],
            chunked_request=None,
            output_codes=codes.unsqueeze(0),
            output_semantic_ids=codes[:1],
            im_end_token_id=99,
            rep_history_len=3,
        )
    return SimpleNamespace(
        runner=runner,
        model=model,
        data=data,
        request=request,
        reference_mask=reference_mask,
        reference_codes=reference_codes,
        generated_codes=generated_codes,
        full_ids=torch.cat([prompt_ids, generated_codes[:, 0]]),
    )


@pytest.mark.parametrize("with_reference", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fish_retract_replays_decode_inputs_at_absolute_positions(
    monkeypatch: pytest.MonkeyPatch, with_reference: bool, dtype: torch.dtype
) -> None:
    case = build_fish_replay_case(monkeypatch, with_reference, dtype)
    model, data, generated_codes, full_ids = (
        case.model,
        case.data,
        case.generated_codes,
        case.full_ids,
    )
    model.vq_mask.zero_()
    if with_reference:
        model.vq_mask[:4].copy_(case.reference_mask)
        model.vq_codes[1:3].copy_(case.reference_codes.T)
    else:
        pass
    model.vq_mask[4:].fill_(True)
    model.vq_codes[4:].copy_(generated_codes[:, 1:])
    expected = (
        model.forward(
            full_ids,
            torch.arange(len(full_ids)),
            SimpleNamespace(
                input_embeds=None,
                forward_mode=SimpleNamespace(is_extend=lambda: False),
            ),
        )
        .hidden_states.detach()
        .clone()
    )
    plain_ids = torch.tensor([20, 21])
    plain_request = SchedulerRequest(
        request_id="plain",
        data=S2ProSGLangRequestData(req=FakeFishReq(extend_len=2), input_ids=plain_ids),
    )
    history = data.semantic_history_tokens.clone()
    for start in range(len(full_ids)):
        for end in range(start + 1, len(full_ids) + 1):
            data.req.prefix_len = start
            data.req.extend_len = end - start
            model.step_count.fill_(999)
            forward_batch = SimpleNamespace(
                input_ids=torch.cat([plain_ids, full_ids[start:end]])
            )
            case.runner.before_prefill(
                forward_batch, None, [plain_request, case.request]
            )
            torch.testing.assert_close(
                forward_batch.input_embeds,
                torch.cat([model.embed_tokens(plain_ids), expected[start:end]]),
            )
            assert int(model.step_count[1]) == len(generated_codes)
            torch.testing.assert_close(model.prev_tokens[1], history)
    assert data.semantic_history_count == len(generated_codes)
    torch.testing.assert_close(data.last_codebook_values, generated_codes[-1, 1:])


def test_fish_middle_prefill_chunk_does_not_commit_codes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = build_fish_replay_case(monkeypatch, False, torch.float32)
    data, generated_codes = case.data, case.generated_codes
    history = data.semantic_history_tokens.clone()

    collect_s2pro_step_outputs(
        SimpleNamespace(next_token_ids=None),
        [case.request],
        chunked_request=data.req,
        output_codes=torch.tensor([[207, 7, 13]]),
        output_semantic_ids=torch.tensor([207]),
        im_end_token_id=99,
        rep_history_len=3,
    )

    assert len(data.output_codes) == len(generated_codes)
    assert data.semantic_history_count == len(generated_codes)
    torch.testing.assert_close(data.semantic_history_tokens, history)
    torch.testing.assert_close(data.last_codebook_values, generated_codes[-1, 1:])


def test_fish_reprefill_rejects_mismatched_replay_token_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = build_fish_replay_case(monkeypatch, False, torch.float32)
    case.data.output_codes[0][0, 0] += 1
    case.data.req.prefix_len = 4
    case.data.req.extend_len = 1

    with pytest.raises(AssertionError, match="do not match replay token IDs"):
        case.runner.build_prefill_input_embeds(
            SimpleNamespace(input_ids=case.full_ids[4:5]), [case.request]
        )


def test_fish_reprefill_without_generated_codes_fails_loudly() -> None:
    runner = object.__new__(FishS2ProModelRunner)
    runner.model = SimpleNamespace(
        get_embed_tokens=lambda: (lambda ids: ids.float().unsqueeze(1))
    )
    data = SimpleNamespace(
        req=FakeFishReq(prefix_len=0, extend_len=5),
        input_ids=[1, 2, 3],
        vq_mask_tokens=None,
        vq_parts=None,
        output_codes=[],
    )
    batch = SimpleNamespace(input_ids=torch.tensor([1, 2, 3, 201, 202]))

    with pytest.raises(AssertionError):
        runner.build_prefill_input_embeds(batch, [SimpleNamespace(data=data)])


def test_fish_identical_reference_shares_prompt_key() -> None:
    tokenizer = FakeFishTokenizer()
    first = build_sglang_tts_request(make_s2pro_state(), tokenizer, request_id="first")
    second = build_sglang_tts_request(
        make_s2pro_state(), tokenizer, request_id="second"
    )
    assert first.req.use_private_radix_on_retract
    assert (
        first.req._omni_prompt_only_radix
    )  # noqa: leading-underscore  # Existing request or scheduler interface.
    assert first.req.extra_key == second.req.extra_key


def write_tiny_audio_decoder_checkpoint(tmp_path, *, drop_key: str | None = None):
    from safetensors.torch import save_file

    config = tiny_fish_omni_config()
    config.save_pretrained(tmp_path)
    source = FishQwen3AudioDecoder(config.audio_decoder_config)
    with torch.no_grad():
        for index, parameter in enumerate(source.parameters(), start=1):
            parameter.fill_(index / 16)
    state_dict = {
        f"audio_decoder.{name}": tensor.detach().contiguous()
        for name, tensor in source.state_dict().items()
        if name != drop_key
    }
    save_file(state_dict, tmp_path / "model.safetensors")
    return source


def test_load_audio_decoder_strictly_loads_only_fast_path_on_meta(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sglang_omni.models import weight_loader
    from sglang_omni.models.fishaudio_s2_pro import bootstrap

    source = write_tiny_audio_decoder_checkpoint(tmp_path)
    tokenizer = object()
    monkeypatch.setattr(
        "transformers.PreTrainedTokenizerFast.from_pretrained",
        lambda checkpoint_dir: tokenizer,
    )

    original_load_module = weight_loader.load_module

    def checked_load_module(module, *args, **kwargs):
        assert all(parameter.is_meta for parameter in module.parameters())
        return original_load_module(module, *args, **kwargs)

    monkeypatch.setattr(weight_loader, "load_module", checked_load_module)

    decoder, num_codebooks, codebook_size, loaded_tokenizer = (
        bootstrap.load_audio_decoder(str(tmp_path), device="cpu")
    )

    assert loaded_tokenizer is tokenizer
    assert num_codebooks == 2
    assert codebook_size == 16
    assert all(not parameter.is_meta for parameter in decoder.parameters())
    assert {parameter.dtype for parameter in decoder.parameters()} == {torch.bfloat16}
    for name, expected in source.state_dict().items():
        assert torch.equal(decoder.state_dict()[name], expected.to(torch.bfloat16))
    assert torch.equal(decoder.codebook_offsets, torch.tensor([0, 16]))
    assert decoder.freqs_cis.device.type == "cpu"


def test_load_audio_decoder_rejects_missing_decoder_config(tmp_path) -> None:
    from sglang_omni.models.fishaudio_s2_pro import bootstrap

    tiny_fish_omni_config(with_audio_decoder=False).save_pretrained(tmp_path)

    with pytest.raises(RuntimeError, match="config does not define an audio decoder"):
        bootstrap.load_audio_decoder(str(tmp_path), device="cpu")


def test_load_audio_decoder_rejects_incomplete_decoder_weights(tmp_path) -> None:
    from sglang_omni.models.fishaudio_s2_pro import bootstrap

    write_tiny_audio_decoder_checkpoint(
        tmp_path,
        drop_key="output.weight",
    )

    with pytest.raises(RuntimeError, match="Missing key.*output.weight"):
        bootstrap.load_audio_decoder(str(tmp_path), device="cpu")


def test_fish_checkpoint_config_remains_registered_without_hf_slow_model(
    tmp_path,
) -> None:
    from transformers import AutoConfig

    from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic.configuration import (
        FishQwen3OmniConfig,
    )

    tiny_fish_omni_config().save_pretrained(tmp_path)

    loaded = AutoConfig.from_pretrained(tmp_path)
    assert isinstance(loaded, FishQwen3OmniConfig)
    assert loaded.audio_decoder_config.num_codebooks == 2


@pytest.mark.parametrize(
    "capability,expected",
    [((8, 9), False), ((9, 0), True), ((10, 0), False), ((12, 0), False)],
)
def test_fast_ar_fa3_selection_follows_compute_capability(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    expected: bool,
) -> None:
    from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic import (
        audio_decoder,
    )

    audio_decoder.fast_ar_uses_fa3.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index: capability)

    assert audio_decoder.fast_ar_uses_fa3(0) is expected


def test_fast_ar_rejects_unsupported_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic import (
        audio_decoder,
    )

    audio_decoder.fast_ar_uses_fa3.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index: (8, 0))

    with pytest.raises(RuntimeError, match="Fast-AR does not support SM80"):
        audio_decoder.fast_ar_uses_fa3(0)


@pytest.mark.accelerator
def test_fa3_fast_ar_attends_over_the_rows_it_appends() -> None:
    """Fast-AR on SM90 raises at its first attention call when the kernel is asked to append the new rows."""
    from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_with_kvcache

    from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic import (
        audio_decoder,
    )

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        pytest.skip("FA3 Fast-AR attention runs on SM90 only")
    else:
        pass
    audio_decoder.fast_ar_uses_fa3.cache_clear()
    torch.manual_seed(3)
    device = torch.device("cuda", 0)
    batch, cache_rows, query_heads, kv_heads, head_dim = 3, 12, 8, 2, 64
    lengths = torch.tensor([0, 4, 7], dtype=torch.int32, device=device)
    k_cache = torch.randn(
        batch, cache_rows, kv_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    v_cache = torch.randn_like(k_cache)
    q = torch.randn(
        batch, 1, query_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    k = torch.randn(batch, 1, kv_heads, head_dim, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    requests = torch.arange(batch, device=device)
    extended_k, extended_v = k_cache.clone(), v_cache.clone()
    extended_k[requests, lengths.long()] = k[:, 0]
    extended_v[requests, lengths.long()] = v[:, 0]
    over_extended_cache = flash_attn_with_kvcache(
        q=q,
        k_cache=extended_k,
        v_cache=extended_v,
        cache_seqlens=lengths + 1,
        causal=True,
        num_splits=1,
    )

    output = audio_decoder.cuda_kvcache_attention(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        k=k,
        v=v,
        cache_seqlens=lengths,
        causal=True,
        num_splits=1,
        cache_position=-1,
    )

    assert torch.equal(k_cache, extended_k)
    assert torch.equal(v_cache, extended_v)
    assert torch.equal(output, over_extended_cache)
    torch.testing.assert_close(
        output[0, 0], v[0, 0].repeat_interleave(query_heads // kv_heads, dim=0)
    )


def test_flashinfer_fast_ar_updates_kv_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic import (
        audio_decoder,
    )

    def single_prefill(
        q: torch.Tensor,
        _k: torch.Tensor,
        _v: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        del kwargs
        return q

    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(single_prefill_with_kv_cache=single_prefill),
    )
    q = torch.randn(2, 1, 4, 8)
    k = torch.randn(2, 1, 2, 8)
    v = torch.randn(2, 1, 2, 8)
    k_cache = torch.randn(2, 5, 2, 8)
    v_cache = torch.randn(2, 5, 2, 8)
    expected_k_cache = k_cache.clone()
    expected_v_cache = v_cache.clone()
    expected_k_cache[:, 2] = k[:, 0]
    expected_v_cache[:, 2] = v[:, 0]

    output = audio_decoder.flashinfer_kvcache_attention(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        k=k,
        v=v,
        causal=True,
        cache_position=2,
    )

    assert torch.equal(output, q)
    assert torch.equal(k_cache, expected_k_cache)
    assert torch.equal(v_cache, expected_v_cache)


def test_decoder_forward_kvcached_obeys_compiled_batch_size_cap() -> None:
    from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic.audio_decoder import (
        FishQwen3AudioDecoder,
    )

    class EagerLayer:
        def forward_kvcached(
            self,
            x: torch.Tensor,
            freqs_cis: torch.Tensor,
            cache_seqlens: torch.Tensor,
            cache_position: int,
        ) -> torch.Tensor:
            del freqs_cis, cache_seqlens, cache_position
            seen_calls.append("eager")
            return x + 10

    decoder = object.__new__(FishQwen3AudioDecoder)
    decoder.input_pos = torch.zeros(1, dtype=torch.long)
    decoder.freqs_cis = torch.zeros(8, 1, 1, dtype=torch.float32)
    decoder.layers = [EagerLayer()]
    decoder.eager_forward_kvcached_layers = [
        layer.forward_kvcached for layer in decoder.layers
    ]
    decoder.norm = lambda x: x
    decoder.output = lambda x: x

    seen_calls: list[str] = []

    def compiled(
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cache_position: int,
    ) -> torch.Tensor:
        del freqs_cis, cache_seqlens, cache_position
        seen_calls.append("compiled")
        return x + 1

    decoder.compiled_forward_kvcached_layers = [compiled]
    decoder.compiled_forward_kvcached_max_bs = 2

    x = torch.zeros((2, 1, 4), dtype=torch.float32)
    out = FishQwen3AudioDecoder.forward_kvcached(decoder, x=x, codebook_idx=2)

    assert torch.equal(out, torch.ones_like(x))
    assert seen_calls == ["compiled"]

    seen_calls.clear()
    x = torch.zeros((3, 1, 4), dtype=torch.float32)
    out = FishQwen3AudioDecoder.forward_kvcached(decoder, x=x, codebook_idx=2)

    assert torch.equal(out, torch.full_like(x, 10.0))
    assert seen_calls == ["eager"]


class WaveformBitsCodec:
    sample_rate: int = 44100

    def encode(
        self, audios: torch.Tensor, audio_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return audios.contiguous().view(torch.int32).long(), audio_lengths


def test_an_uploaded_reference_encodes_like_the_same_file_by_path(
    tmp_path: Path,
) -> None:
    sample_rate = 16000
    times = np.arange(sample_rate, dtype=np.float32) / sample_rate
    noise = np.random.default_rng(0).standard_normal(sample_rate).astype(np.float32)
    waveform = 0.3 * np.sin(2 * np.pi * 220 * times) + 0.05 * noise
    reference_path = tmp_path / "reference.wav"
    soundfile.write(reference_path, waveform, sample_rate, subtype="PCM_16")
    reference_bytes = reference_path.read_bytes()
    hook = FishReferenceEncodeHook(codec=WaveformBitsCodec(), checkpoint_id="codec")

    by_path = hook.encode_one(FishReferenceInput("path", str(reference_path)))
    by_bytes = hook.encode_one(FishReferenceInput("bytes", reference_bytes))
    by_base64 = hook.encode_one(
        FishReferenceInput(
            "base64", base64.b64encode(reference_bytes).decode(), "audio/wav"
        )
    )

    assert by_path.shape == (1, 44100)
    assert torch.equal(by_bytes, by_path)
    assert torch.equal(by_base64, by_path)


@pytest.mark.parametrize(
    ("container_format", "codec_name", "sample_rate"),
    [("webm", "libopus", 48000)],
    ids=["webm-opus"],
)
def test_an_uploaded_reference_in_a_compressed_format_encodes(
    container_format: str, codec_name: str, sample_rate: int
) -> None:
    samples = 0.3 * np.sin(
        2 * np.pi * 220 * np.arange(sample_rate, dtype=np.float32) / sample_rate
    )
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format=container_format) as container:
        stream = container.add_stream(codec_name, rate=sample_rate, layout="mono")
        frame = av.AudioFrame.from_ndarray(
            samples.reshape(1, -1), format="flt", layout="mono"
        )
        frame.sample_rate = sample_rate
        resampler = av.AudioResampler(
            format=stream.codec_context.format, layout="mono", rate=sample_rate
        )
        for resampled_frame in resampler.resample(frame):
            for packet in stream.encode(resampled_frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    reference_bytes = buffer.getvalue()
    hook = FishReferenceEncodeHook(codec=WaveformBitsCodec(), checkpoint_id="codec")

    by_bytes = hook.encode_one(FishReferenceInput("bytes", reference_bytes))
    by_base64 = hook.encode_one(
        FishReferenceInput("base64", base64.b64encode(reference_bytes).decode())
    )

    assert by_bytes.shape[0] == 1
    assert by_bytes.shape[1] >= WaveformBitsCodec.sample_rate
    assert torch.equal(by_base64, by_bytes)


class EncodeConditionsCodec:
    sample_rate: int = 44100

    def __init__(self) -> None:
        self.conditions: list[tuple[float, bool, torch.dtype]] = []

    def encode(
        self, audios: torch.Tensor, audio_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.conditions.append(
            (
                float(audios.abs().max()),
                torch.is_autocast_enabled(audios.device.type),
                torch.get_autocast_dtype(audios.device.type),
            )
        )
        return torch.zeros((1, 10, 1), dtype=torch.long), audio_lengths


def test_a_default_encode_keeps_the_waveform_and_full_precision() -> None:
    codec = EncodeConditionsCodec()
    hook = FishReferenceEncodeHook(codec=codec, checkpoint_id="codec")

    hook.encode_reference_waveform(torch.full((1, 4410), 1.5), 44100)

    assert [condition[:2] for condition in codec.conditions] == [(1.5, False)]


def test_a_bfloat16_encode_clamps_the_waveform_and_runs_under_autocast() -> None:
    codec = EncodeConditionsCodec()
    hook = FishReferenceEncodeHook(
        codec=codec, checkpoint_id="codec", autocast_dtype=torch.bfloat16
    )

    hook.encode_reference_waveform(torch.full((1, 4410), 1.5), 44100)

    assert codec.conditions == [(1.0, True, torch.bfloat16)]


class OverlapCountingCodec:
    sample_rate: int = 44100

    def __init__(self, all_inside: threading.Barrier | None) -> None:
        self.all_inside = all_inside
        self.lock = threading.Lock()
        self.inside = 0
        self.most_inside = 0

    def encode(
        self, audios: torch.Tensor, audio_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with self.lock:
            self.inside += 1
            self.most_inside = max(self.most_inside, self.inside)
        if self.all_inside is not None:
            self.all_inside.wait(timeout=5)
        else:
            time.sleep(0.05)
        with self.lock:
            self.inside -= 1
        return torch.zeros((1, 10, 1), dtype=torch.long), audio_lengths


def encode_from_threads(hook: FishReferenceEncodeHook, thread_count: int) -> None:
    threads = [
        threading.Thread(
            target=hook.encode_reference_waveform,
            args=(torch.zeros((1, 441)), 44100),
        )
        for _ in range(thread_count)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)


def test_encodes_on_the_cpu_run_concurrently() -> None:
    codec = OverlapCountingCodec(threading.Barrier(4))
    hook = FishReferenceEncodeHook(codec=codec, checkpoint_id="codec")

    encode_from_threads(hook, 4)

    assert codec.most_inside == 4


@pytest.mark.accelerator
def test_encodes_on_a_gpu_run_one_at_a_time() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    else:
        pass
    codec = OverlapCountingCodec(None)
    hook = FishReferenceEncodeHook(codec=codec, checkpoint_id="codec", device="cuda")

    encode_from_threads(hook, 4)

    assert codec.most_inside == 1
