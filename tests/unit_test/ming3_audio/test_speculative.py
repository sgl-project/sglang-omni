# SPDX-License-Identifier: Apache-2.0
"""Ming 3 audio thinker with a separate DFlash draft."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from pydantic import JsonValue
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

import sglang_omni.platforms as platforms
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.models.ming3_audio import stages
from sglang_omni.models.ming3_audio.config import Ming3AudioPipelineConfig
from sglang_omni.modules.ming_audio.hf_config import Ming3AudioConfig
from sglang_omni.modules.ming_audio.thinker import (
    Ming3AudioModelRunner,
    Ming3AudioThinker,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.speculative.dflash_draft import ReducedVocabularyDFlashWorker

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def isolate_model_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        stages.ModelRegistry, "models", dict(stages.ModelRegistry.models)
    )


def write_dflash_checkpoint(directory: Path, **config_fields: JsonValue) -> None:
    source_config = {
        "speculators_model_type": "dflash",
        "sample_from_anchor": False,
        "sliding_window_non_causal": False,
        "dtype": "bfloat16",
        "draft_vocab_size": 48000,
        "aux_hidden_state_layer_ids": [2, 21, 39],
        "mask_token_id": 156910,
        "block_size": 16,
        "transformer_layer_config": {"hidden_size": 2560, "vocab_size": 157184},
        **config_fields,
    }
    (directory / "config.json").write_text(json.dumps(source_config))
    (directory / "model.safetensors").touch()


def test_dflash_draft_is_served_synchronously_from_a_loadable_copy(
    tmp_path: Path,
) -> None:
    write_dflash_checkpoint(tmp_path)
    overrides: dict[str, JsonValue] = {
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": str(tmp_path),
        "speculative_draft_model_revision": "unused-for-a-local-path",
    }
    draft_checkpoint, speculative_worker_class = stages.prepare_draft_checkpoint(
        overrides
    )
    copy = Path(draft_checkpoint.name)
    assert speculative_worker_class is ReducedVocabularyDFlashWorker
    config = json.loads((copy / "config.json").read_text())
    assert config["architectures"] == ["ReducedVocabularyDFlashDraftModel"]
    # note (wilsonzheng0327): speculators aux id i is the stream entering layer i, the output of layer i - 1.
    assert config["dflash_config"]["target_layer_ids"] == [1, 20, 38]
    assert overrides["speculative_draft_model_path"] == str(copy)
    assert overrides["speculative_draft_model_revision"] is None
    assert overrides["disable_overlap_schedule"] is True
    assert overrides["enable_mixed_chunk"] is False
    draft_checkpoint.cleanup()
    assert not copy.exists()


@pytest.mark.parametrize(
    ("draft_overrides", "expected_replay", "expected_ring_length"),
    [
        ({}, True, 16),
        ({"speculative_num_draft_tokens": 12}, True, 16),
        ({"speculative_num_draft_tokens": 8}, True, 8),
        (
            {"speculative_dflash_block_size": 32, "speculative_num_draft_tokens": 8},
            True,
            32,
        ),
        ({"enable_linear_replayssm_spec": False}, False, None),
    ],
    ids=[
        "checkpoint-block",
        "non-power-of-two",
        "smaller-block",
        "dflash-block-size-wins",
        "operator-off",
    ],
)
def test_dflash_verify_replays_accepted_inputs_with_a_ring_that_fits_the_block(
    tmp_path: Path,
    draft_overrides: dict[str, JsonValue],
    expected_replay: bool,
    expected_ring_length: int | None,
) -> None:
    """DFlash defaults to ReplaySSM verify with a power-of-two ring holding one verify window, while honoring explicit overrides."""
    write_dflash_checkpoint(tmp_path)
    overrides: dict[str, JsonValue] = {
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": str(tmp_path),
        **draft_overrides,
    }
    draft_checkpoint, _ = stages.prepare_draft_checkpoint(overrides)
    draft_checkpoint.cleanup()
    assert overrides["enable_linear_replayssm_spec"] is expected_replay
    assert overrides.get("linear_replayssm_cache_len") == expected_ring_length


def test_a_selector_draft_runs_under_sglangs_dflash_worker(tmp_path: Path) -> None:
    """A DFlash2 draft proposes through the target head, which the reduced-vocabulary worker does not have."""
    write_dflash_checkpoint(
        tmp_path,
        speculators_model_type="dflash2",
        draft_vocab_size=157184,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
    )
    overrides: dict[str, JsonValue] = {
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": str(tmp_path),
    }
    draft_checkpoint, speculative_worker_class = stages.prepare_draft_checkpoint(
        overrides
    )
    draft_checkpoint.cleanup()
    assert speculative_worker_class is DFlashWorkerV2


def test_dflash_draft_keeps_its_own_architecture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The thinker's architecture must not reach the draft's config, and the draft copy goes once loaded."""
    checkpoint = tmp_path / "thinker"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text((FIXTURES / "config.json").read_text())
    draft = tmp_path / "draft"
    draft.mkdir()
    write_dflash_checkpoint(draft)
    draft_copies: list[Path] = []
    draft_configs: list[dict[str, JsonValue]] = []
    requested_overrides: list[dict[str, JsonValue]] = []

    class InfrastructureReached(Exception):
        pass

    def server_args(
        model_path: str, context_length: int | None, **overrides: JsonValue
    ) -> MagicMock:
        # note (wilsonzheng0327): SGLang refuses DFLASH on a CPU device, so record what the stage asks for.
        requested_overrides.append(overrides)
        draft_copy = Path(str(overrides["speculative_draft_model_path"]))
        draft_copies.append(draft_copy)
        draft_configs.append(json.loads((draft_copy / "config.json").read_text()))
        return MagicMock()

    infrastructure = Mock(side_effect=InfrastructureReached)
    monkeypatch.setattr(stages, "build_sglang_server_args", server_args)
    monkeypatch.setattr(stages, "create_sglang_infrastructure", infrastructure)
    manager = ConfigManager(Ming3AudioPipelineConfig(model_path=str(checkpoint)))
    pipeline = manager.merge_config(
        manager.parse_extra_args(
            [
                "--thinker.factory.device",
                "cpu",
                "--thinker.engine.device",
                "cpu",
                "--thinker.engine.speculative_algorithm",
                "DFLASH",
                "--thinker.engine.speculative_draft_model_path",
                str(draft),
            ]
        )
    )
    with pytest.raises(InfrastructureReached):
        stages.create_thinker_executor(
            **resolve_stage_factory_args(pipeline.stage_named("thinker"), pipeline)
        )
    [server_overrides] = requested_overrides
    assert "json_model_override_args" not in server_overrides
    assert server_overrides["speculative_algorithm"] == "DFLASH"
    assert server_overrides["disable_overlap_schedule"] is True
    [draft_config] = draft_configs
    assert draft_config["architectures"] == ["ReducedVocabularyDFlashDraftModel"]
    assert (
        infrastructure.call_args.kwargs["speculative_worker_class"]
        is ReducedVocabularyDFlashWorker
    )
    assert infrastructure.call_args.kwargs["supports_speculative_decoding"] is True
    [draft_copy] = draft_copies
    assert not draft_copy.exists()


@pytest.mark.parametrize(
    ("params", "refused"),
    [
        ({"temperature": 0.7, "seed": 42, "max_new_tokens": 32}, True),
        ({"temperature": 0.0, "seed": 42, "max_new_tokens": 32}, False),
        ({"temperature": 0.7, "seed": 42, "max_new_tokens": 1}, False),
    ],
    ids=["sampled", "greedy", "one-token"],
)
def test_dflash_admission_refuses_a_seed_the_verify_would_ignore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, JsonValue],
    refused: bool,
) -> None:
    """A seeded sampled request was accepted under DFLASH, though the verify draws every later token without its seed."""
    write_dflash_checkpoint(tmp_path)
    monkeypatch.setattr(
        platforms.current_platform, "get_device", lambda index: "cpu", raising=False
    )
    monkeypatch.setattr(stages, "build_sglang_server_args", MagicMock())
    monkeypatch.setattr(
        stages,
        "create_sglang_infrastructure",
        Mock(
            return_value=(
                Mock(gpu_id=0),
                None,
                None,
                None,
                SimpleNamespace(vocab_size=157184),
            )
        ),
    )
    monkeypatch.setattr(
        stages, "get_tokenizer", Mock(return_value=SimpleNamespace(eos_token_id=1))
    )
    scheduler_factory = Mock()
    monkeypatch.setattr(stages, "OmniScheduler", scheduler_factory)
    stages.create_thinker_executor(
        "unused",
        max_seq_len=8192,
        enable_async_decode=False,
        device="cpu",
        server_args_overrides={
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        },
    )
    scheduler_kwargs = scheduler_factory.call_args.kwargs
    request_data = scheduler_kwargs["request_builder"](
        StagePayload(
            request_id="audio-chat",
            request=OmniRequest(inputs="", params=params),
            data={
                "input_ids": torch.tensor([3, 4, 5]),
                "audio_positions": torch.tensor([1]),
                "audio_embeddings": torch.zeros(1, 2560),
            },
        )
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.draft_worker = Mock()
    scheduler.spec_algorithm = scheduler.draft_algorithm = SpeculativeAlgorithm.DFLASH
    scheduler.model_runner = scheduler_kwargs["model_runner"]

    error = scheduler.speculative_request_error(request_data.req, request_data)

    if refused:
        assert error is not None and "seed" in error
    else:
        assert error is None


@pytest.mark.parametrize(
    ("algorithm", "is_cuda", "penalty_owner"),
    [
        ("NEXTN", True, "verify_logits"),
        ("NEXTN", False, None),
        ("DFLASH", True, "verify_logits"),
        ("DFLASH", False, None),
        (None, True, None),
    ],
)
def test_speculative_thinker_applies_repetition_penalty_in_verify_on_cuda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    algorithm: str | None,
    is_cuda: bool,
    penalty_owner: str | None,
) -> None:
    """MTP verifies one topk-1 chain and DFlash verifies one linear block per request, so the shared verify rows apply the penalty exactly."""
    if algorithm == "DFLASH":
        write_dflash_checkpoint(tmp_path)
        overrides: dict[str, JsonValue] = {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        }
    elif algorithm == "NEXTN":
        monkeypatch.setattr(
            stages.Ming3AudioConfig,
            "from_pretrained",
            lambda model_path, revision: SimpleNamespace(
                use_kda=True, num_nextn_predict_layers=1, mtp_use_kda=False
            ),
        )
        overrides = {"speculative_algorithm": "NEXTN"}
    else:
        overrides = {}
    monkeypatch.setattr(
        platforms.current_platform, "get_device", lambda index: "cpu", raising=False
    )
    monkeypatch.setattr(stages.current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(stages, "build_sglang_server_args", MagicMock())
    monkeypatch.setattr(
        stages,
        "create_sglang_infrastructure",
        Mock(
            return_value=(
                Mock(gpu_id=0),
                None,
                None,
                None,
                SimpleNamespace(vocab_size=157184),
            )
        ),
    )
    monkeypatch.setattr(
        stages, "get_tokenizer", Mock(return_value=SimpleNamespace(eos_token_id=1))
    )
    scheduler_factory = Mock()
    monkeypatch.setattr(stages, "OmniScheduler", scheduler_factory)
    stages.create_thinker_executor(
        "unused",
        max_seq_len=8192,
        enable_async_decode=False,
        device="cpu",
        server_args_overrides=overrides,
    )
    scheduler_kwargs = scheduler_factory.call_args.kwargs
    model_runner = scheduler_kwargs["model_runner"]
    assert model_runner.speculative_repetition_penalty_owner == penalty_owner

    request_data = scheduler_kwargs["request_builder"](
        StagePayload(
            request_id="audio-chat",
            request=OmniRequest(
                inputs="",
                params={"repetition_penalty": 1.2, "max_new_tokens": 32},
            ),
            data={
                "input_ids": torch.tensor([3, 4, 5]),
                "audio_positions": torch.tensor([1]),
                "audio_embeddings": torch.zeros(1, 2560),
            },
        )
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.draft_worker = None if algorithm is None else Mock()
    scheduler.spec_algorithm = scheduler.draft_algorithm = (
        SpeculativeAlgorithm.from_string(algorithm)
    )
    scheduler.model_runner = model_runner

    error = scheduler.speculative_request_error(request_data.req, request_data)
    if algorithm is None or penalty_owner == "verify_logits":
        assert error is None
    else:
        assert error is not None and "repetition_penalty" in error


def test_overlapped_draft_reaches_the_scheduler_with_its_synchronous_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Overlap and its synchronous batch-size threshold must reach the thinker scheduler."""
    write_dflash_checkpoint(tmp_path)
    monkeypatch.setattr(
        platforms.current_platform, "get_device", lambda index: "cpu", raising=False
    )
    monkeypatch.setattr(stages, "build_sglang_server_args", MagicMock())
    infrastructure = Mock(
        return_value=(
            Mock(gpu_id=0),
            None,
            None,
            None,
            SimpleNamespace(vocab_size=157184),
        )
    )
    monkeypatch.setattr(stages, "create_sglang_infrastructure", infrastructure)
    monkeypatch.setattr(
        stages, "get_tokenizer", Mock(return_value=SimpleNamespace(eos_token_id=1))
    )
    scheduler_factory = Mock()
    monkeypatch.setattr(stages, "OmniScheduler", scheduler_factory)
    stages.create_thinker_executor(
        "unused",
        max_seq_len=8192,
        enable_async_decode=True,
        async_decode_min_batch_size=4,
        device="cpu",
        server_args_overrides={
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        },
    )
    scheduler_kwargs = scheduler_factory.call_args.kwargs
    assert infrastructure.call_args.kwargs["enable_async_decode"] is True
    assert scheduler_kwargs["enable_async_decode"] is True
    assert scheduler_kwargs["async_decode_min_batch_size"] == 4
    assert scheduler_kwargs["model_runner"].supports_speculative_async_decode


def test_dflash_capture_reuses_the_layer_output_capture() -> None:
    captured: list[list[int]] = []
    thinker = SimpleNamespace(set_dspark_layers_to_capture=captured.append)
    Ming3AudioThinker.set_dflash_layers_to_capture(thinker, [1, 20, 38])
    assert captured == [[1, 20, 38]]


def test_config_names_the_thinker_architecture_not_the_checkpoint_wrapper() -> None:
    config = Ming3AudioConfig(
        text_config={"hidden_size": 2560, "num_hidden_layers": 42},
        architectures=["BailingMoeV3AudioForConditionalGeneration"],
    )
    assert config.architectures == ["BailingMoeV3ForCausalLM"]


def test_ming3_audio_runner_keeps_dspark_seed_guard_and_scopes_dflash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shared Ming3AudioModelRunner keeps native DSpark guarded while scoping seed support to DFlash."""
    runner = Ming3AudioModelRunner.__new__(Ming3AudioModelRunner)
    assert runner.speculative_ignores_request_seed is True

    scheduler = object.__new__(OmniScheduler)
    scheduler.draft_worker = object()
    scheduler.draft_algorithm = SpeculativeAlgorithm.DSPARK
    scheduler.model_runner = runner
    dspark_req = Req(
        "ming3-asr-dspark",
        "",
        [1],
        SamplingParams(temperature=0.7, sampling_seed=7, max_new_tokens=8),
    )
    error = scheduler.speculative_request_error(
        dspark_req, SGLangARRequestData(req=dspark_req)
    )
    assert error is not None and "seed" in error

    write_dflash_checkpoint(tmp_path)
    monkeypatch.setattr(
        platforms.current_platform, "get_device", lambda index: "cpu", raising=False
    )
    monkeypatch.setattr(stages, "build_sglang_server_args", MagicMock())
    monkeypatch.setattr(
        stages, "get_tokenizer", Mock(return_value=SimpleNamespace(eos_token_id=1))
    )
    for supports_seed, expected_ignores in ((True, False), (False, True)):
        draft_worker = object.__new__(ReducedVocabularyDFlashWorker)
        monkeypatch.setattr(
            ReducedVocabularyDFlashWorker,
            "supports_request_seed",
            property(lambda self, enabled=supports_seed: enabled),
        )
        worker = Mock(gpu_id=0, speculative_worker=draft_worker)
        monkeypatch.setattr(
            stages,
            "create_sglang_infrastructure",
            Mock(
                return_value=(
                    worker,
                    None,
                    None,
                    None,
                    SimpleNamespace(vocab_size=157184),
                )
            ),
        )
        scheduler_factory = Mock()
        monkeypatch.setattr(stages, "OmniScheduler", scheduler_factory)
        stages.create_thinker_executor(
            "unused",
            max_seq_len=8192,
            enable_async_decode=False,
            device="cpu",
            server_args_overrides={
                "speculative_algorithm": "DFLASH",
                "speculative_draft_model_path": str(tmp_path),
            },
        )
        assert (
            scheduler_factory.call_args.kwargs[
                "model_runner"
            ].speculative_ignores_request_seed
            is expected_ignores
        )
