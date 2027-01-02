# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang_omni.model_runner.base import ModelRunner, PendingStep
from sglang_omni.models.dots_tts.engine_builder import DotsTTSEngineBuilder
from sglang_omni.models.dots_tts.flow_head import (
    DotsBatchedEosHandle,
    DotsFlowState,
    DotsFlowStep,
    DotsTTSFlowHead,
)
from sglang_omni.models.dots_tts.model_runner import (
    DotsFlowLaunchBuf,
    DotsTTSModelRunner,
)
from sglang_omni.models.dots_tts.request_builders import (
    DotsFlowResume,
    DotsTTSSGLangRequestData,
)
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.omni_scheduler import OmniScheduler, PendingDecode
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import SchedulerOutput, SchedulerRequest
from tests.unit_test.fixtures.accelerator import require_device_streams

LLM_HIDDEN = 48
FM_HIDDEN = 32
LATENT_DIM = 6
PATCH_SIZE = 2
NFE = 2


def flow_head(tmp_path: Path, *, meanflow: bool = True) -> DotsTTSFlowHead:
    torch.save(
        {"mean": torch.zeros(LATENT_DIM), "var": torch.ones(LATENT_DIM)},
        tmp_path / "latent_stats.pt",
    )
    config = {
        "latent_dim": LATENT_DIM,
        "patch_size": PATCH_SIZE,
        "PatchEncoder": {
            "num_layers": 1,
            "num_heads": 2,
            "hidden_size": FM_HIDDEN,
            "ffn_hidden_size": 64,
            "causal": True,
        },
        "DiT": {
            "num_layers": 2,
            "num_heads": 2,
            "hidden_size": FM_HIDDEN,
            "ffn_hidden_size": 64,
            "modulation": True,
            "qk_norm": True,
            "rotary_bias": True,
        },
        "vocoder": {"sample_rate": 48000},
        "meanflow": {"enabled": meanflow, "use_duration_embedding": meanflow},
    }
    flow = DotsTTSFlowHead(
        config,
        llm_hidden_size=LLM_HIDDEN,
        latent_stats_path=str(tmp_path / "latent_stats.pt"),
        optimize=False,
    )
    with torch.no_grad():
        for parameter in flow.parameters():
            parameter.normal_(0.0, 0.2)
    return flow.eval()


def test_single_stream_decode_batch_accepts_2d_hidden(tmp_path: Path) -> None:
    torch.manual_seed(1234)
    flow = flow_head(tmp_path)
    state, prompt_embeddings = flow.new_request(
        max_audio_patch_count=8,
        prompt_latents=None,
        speaker_embedding=torch.randn(1, 512),
        speaker_scale=1.5,
        rng=None,
    )
    assert prompt_embeddings is None
    flow.append_hidden(state, torch.randn(1, 1, LLM_HIDDEN))

    def decode(*, append_hidden: bool) -> list[DotsFlowStep]:
        # The model runner passes rank-2 [batch, hidden] rows for decode.
        return flow.decode_batch(
            [state],
            hidden_states=torch.randn(1, LLM_HIDDEN),
            num_steps=[NFE],
            ode_methods=["euler"],
            guidance_scales=[1.2],
            eos_thresholds=[2.0],
            append_hidden=append_hidden,
        )

    [first] = decode(append_hidden=False)
    [second] = decode(append_hidden=True)

    for step in (first, second):
        assert step.latent_patch.shape == (1, PATCH_SIZE, LATENT_DIM)
        assert step.feedback_embedding.shape[-1] == LLM_HIDDEN
        assert step.emit
        assert not step.finished
    assert state.decoded_patches == 2


def test_append_hidden_uses_bias_for_null_projection(tmp_path: Path) -> None:
    flow = flow_head(tmp_path)
    state, _ = flow.new_request(
        max_audio_patch_count=2,
        prompt_latents=None,
        speaker_embedding=None,
        speaker_scale=1.0,
        rng=None,
    )
    projection_calls = []
    hook = flow.hidden_proj.register_forward_hook(
        lambda _module, inputs, _output: projection_calls.append(inputs[0])
    )
    try:
        flow.append_hidden(state, torch.randn(1, 1, LLM_HIDDEN))
    finally:
        hook.remove()

    assert len(projection_calls) == 1
    torch.testing.assert_close(
        state.fm_cfg_sequence[0, 0], flow.hidden_proj.bias, rtol=0, atol=0
    )


def test_single_stream_seed_survives_rematerialization(tmp_path: Path) -> None:
    assert_single_stream_seed_survives_rematerialization(
        tmp_path, device=torch.device("cpu"), dtype=torch.float32
    )


@pytest.mark.accelerator
def test_single_stream_seed_survives_accelerator_rematerialization(
    tmp_path: Path,
) -> None:
    device = require_device_streams()
    assert_single_stream_seed_survives_rematerialization(
        tmp_path, device=device, dtype=torch.bfloat16
    )


def assert_single_stream_seed_survives_rematerialization(
    tmp_path: Path, *, device: torch.device, dtype: torch.dtype
) -> None:
    torch.manual_seed(1618)
    flow = flow_head(tmp_path).to(device=device, dtype=dtype)
    prefill_hidden = torch.randn(1, 1, LLM_HIDDEN, device=device, dtype=dtype)
    next_hidden = torch.randn(1, LLM_HIDDEN, device=device, dtype=dtype)
    schedule = torch.tensor([[0, 1]], device=device)

    uninterrupted, _ = flow.new_request(
        max_audio_patch_count=6,
        prompt_latents=None,
        speaker_embedding=None,
        speaker_scale=1.0,
        rng=41,
    )
    retracted, _ = flow.new_request(
        max_audio_patch_count=6,
        prompt_latents=None,
        speaker_embedding=None,
        speaker_scale=1.0,
        rng=41,
    )
    for state in (uninterrupted, retracted):
        flow.initialize_history(
            state,
            hidden_states=prefill_hidden,
            prompt_span_positions=torch.empty(0, dtype=torch.long, device=device),
            audio_span_token_ids={1},
            generation_schedule=schedule,
            prefill_end=1,
            decoded_latent_patches=[],
        )

    [first_expected] = flow.decode_batch(
        [uninterrupted],
        hidden_states=prefill_hidden[:, -1],
        num_steps=[NFE],
        ode_methods=["euler"],
        guidance_scales=[1.0],
        eos_thresholds=[2.0],
        append_hidden=False,
    )
    [first_actual] = flow.decode_batch(
        [retracted],
        hidden_states=prefill_hidden[:, -1],
        num_steps=[NFE],
        ode_methods=["euler"],
        guidance_scales=[1.0],
        eos_thresholds=[2.0],
        append_hidden=False,
    )
    torch.testing.assert_close(first_actual.latent_patch, first_expected.latent_patch)

    rng_state = flow.suspend_request(retracted)
    assert rng_state is not None
    rematerialized, _ = flow.new_request(
        max_audio_patch_count=6,
        prompt_latents=None,
        speaker_embedding=None,
        speaker_scale=1.0,
        rng=rng_state,
    )
    flow.replay_feedback(rematerialized, [first_actual.latent_patch])
    flow.initialize_history(
        rematerialized,
        hidden_states=torch.cat([prefill_hidden, next_hidden.unsqueeze(1)], dim=1),
        prompt_span_positions=torch.empty(0, dtype=torch.long, device=device),
        audio_span_token_ids={1},
        generation_schedule=schedule,
        prefill_end=1,
        decoded_latent_patches=[first_actual.latent_patch],
    )
    [expected] = flow.decode_batch(
        [uninterrupted],
        hidden_states=next_hidden,
        num_steps=[NFE],
        ode_methods=["euler"],
        guidance_scales=[1.0],
        eos_thresholds=[2.0],
        append_hidden=True,
    )
    [actual] = flow.decode_batch(
        [rematerialized],
        hidden_states=next_hidden,
        num_steps=[NFE],
        ode_methods=["euler"],
        guidance_scales=[1.0],
        eos_thresholds=[2.0],
        append_hidden=False,
    )
    torch.testing.assert_close(actual.latent_patch, expected.latent_patch)
    torch.testing.assert_close(actual.feedback_embedding, expected.feedback_embedding)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16],
    ids=["float32", "bfloat16"],
)
@pytest.mark.parametrize("meanflow", [True, False], ids=["meanflow", "flow_matching"])
def test_flow_rematerialization_matches_uninterrupted_next_step(
    tmp_path: Path, dtype: torch.dtype, meanflow: bool
) -> None:
    torch.manual_seed(1618)
    flow = flow_head(tmp_path, meanflow=meanflow).to(dtype=dtype)
    flow.init_batched_tail(num_slots=2, nfe=NFE, max_audio_patches=8)
    prompt_latents = torch.randn(1, 2 * PATCH_SIZE, LATENT_DIM, dtype=dtype)
    prefill_hidden = torch.randn(1, 3, LLM_HIDDEN, dtype=dtype)
    speaker = torch.randn(1, 512, dtype=dtype)
    prompt_positions = torch.tensor([1, 2])
    schedule = torch.tensor([[0, 1, 1, 1]])
    tolerance = 3e-4 if dtype == torch.float32 else 2e-2

    uninterrupted, _ = flow.new_request(
        max_audio_patch_count=6,
        prompt_latents=prompt_latents,
        speaker_embedding=speaker,
        speaker_scale=1.5,
        rng=41,
    )
    retracted, _ = flow.new_request(
        max_audio_patch_count=6,
        prompt_latents=prompt_latents,
        speaker_embedding=speaker,
        speaker_scale=1.5,
        rng=41,
    )
    for state in (uninterrupted, retracted):
        flow.initialize_history(
            state,
            hidden_states=prefill_hidden,
            prompt_span_positions=prompt_positions,
            audio_span_token_ids={1},
            generation_schedule=schedule,
            prefill_end=3,
            decoded_latent_patches=[],
        )

    first_steps = flow.decode_batch(
        [uninterrupted, retracted],
        hidden_states=prefill_hidden[:, -1].expand(2, -1),
        num_steps=[NFE, NFE],
        ode_methods=["euler", "euler"],
        guidance_scales=[1.2, 1.2],
        eos_thresholds=[2.0, 2.0],
        append_hidden=False,
    )
    assert flow.resolve_batched_eos() == [False, False]
    torch.testing.assert_close(
        first_steps[0].latent_patch,
        first_steps[1].latent_patch,
        rtol=tolerance,
        atol=tolerance,
    )

    rng_state = flow.suspend_request(retracted)
    rematerialized, _ = flow.new_request(
        max_audio_patch_count=6,
        prompt_latents=prompt_latents,
        speaker_embedding=speaker,
        speaker_scale=1.5,
        rng=rng_state,
    )
    replayed_feedback = flow.replay_feedback(
        rematerialized,
        [first_steps[1].latent_patch],
    )
    torch.testing.assert_close(
        replayed_feedback[0],
        first_steps[1].feedback_embedding,
        rtol=tolerance,
        atol=tolerance,
    )

    next_hidden = torch.randn(1, LLM_HIDDEN, dtype=dtype)
    flow.initialize_history(
        rematerialized,
        hidden_states=torch.cat([prefill_hidden, next_hidden.unsqueeze(1)], dim=1),
        prompt_span_positions=prompt_positions,
        audio_span_token_ids={1},
        generation_schedule=schedule,
        prefill_end=3,
        decoded_latent_patches=[first_steps[1].latent_patch],
    )
    [expected] = flow.decode_batch(
        [uninterrupted],
        hidden_states=next_hidden,
        num_steps=[NFE],
        ode_methods=["euler"],
        guidance_scales=[1.2],
        eos_thresholds=[2.0],
        append_hidden=True,
    )
    assert flow.resolve_batched_eos() == [False]
    [actual] = flow.decode_batch(
        [rematerialized],
        hidden_states=next_hidden,
        num_steps=[NFE],
        ode_methods=["euler"],
        guidance_scales=[1.2],
        eos_thresholds=[2.0],
        append_hidden=False,
    )
    assert flow.resolve_batched_eos() == [False]

    torch.testing.assert_close(
        actual.latent_patch,
        expected.latent_patch,
        rtol=tolerance,
        atol=tolerance,
    )
    torch.testing.assert_close(
        actual.feedback_embedding,
        expected.feedback_embedding,
        rtol=tolerance,
        atol=tolerance,
    )


def test_validate_request_batched_gates_prompt_and_span_budget() -> None:
    flow = SimpleNamespace(
        is_batched=True,
        batched_nfe=4,
        tail=SimpleNamespace(spec=SimpleNamespace(patch_capacity=9)),
    )
    validate = DotsTTSFlowHead.validate_request

    validate(
        flow, num_steps=4, ode_method="euler", prompt_patch_count=3, total_span_count=9
    )

    for count in (0, -1):
        with pytest.raises(ValueError, match="reference audio"):
            validate(
                flow,
                num_steps=4,
                ode_method="euler",
                prompt_patch_count=count,
                total_span_count=9,
            )
    with pytest.raises(ValueError, match="audio spans"):
        validate(
            flow,
            num_steps=4,
            ode_method="euler",
            prompt_patch_count=3,
            total_span_count=10,
        )

    single = SimpleNamespace(is_batched=False)
    validate(
        single,
        num_steps=8,
        ode_method="rk4",
        prompt_patch_count=0,
        total_span_count=10**6,
    )


@pytest.mark.parametrize("cuda_alias", [False, True])
def test_flow_matching_checkpoint_runs_the_single_request_solver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cuda_alias: bool
) -> None:
    torch.save(
        {"mean": torch.zeros(LATENT_DIM), "var": torch.ones(LATENT_DIM)},
        tmp_path / "latent_stats.pt",
    )
    config = {
        "latent_dim": LATENT_DIM,
        "patch_size": PATCH_SIZE,
        "PatchEncoder": {
            "num_layers": 1,
            "num_heads": 2,
            "hidden_size": FM_HIDDEN,
            "ffn_hidden_size": 64,
            "causal": True,
        },
        "DiT": {
            "num_layers": 2,
            "num_heads": 2,
            "hidden_size": FM_HIDDEN,
            "ffn_hidden_size": 64,
            "modulation": True,
            "qk_norm": True,
            "rotary_bias": True,
        },
        "vocoder": {"sample_rate": 48000},
        # note (luojiaxuan): SOAR and base ship without a meanflow block.
        "meanflow": None,
    }
    flow = DotsTTSFlowHead(
        config,
        llm_hidden_size=LLM_HIDDEN,
        latent_stats_path=str(tmp_path / "latent_stats.pt"),
        optimize=False,
    )
    with torch.no_grad():
        for parameter in flow.parameters():
            parameter.normal_(0.0, 0.2)
    flow = flow.eval()

    assert flow.mode == "flow_matching"
    assert not flow.is_batched
    # note (luojiaxuan): single-request serving keeps per-request num_steps and CFG.
    flow.validate_request(num_steps=10, ode_method="euler")

    state, _ = flow.new_request(
        max_audio_patch_count=8,
        prompt_latents=None,
        speaker_embedding=torch.randn(1, 512),
        speaker_scale=1.5,
        rng=None,
    )
    flow.append_hidden(state, torch.randn(1, 1, LLM_HIDDEN))
    state.suppress_first_eos_check = False
    if cuda_alias:
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda tensor: True))
    else:
        pass
    for eos_threshold, expected_finished in ((2.0, False), (-1.0, True)):
        step = flow.decode_next(
            state,
            hidden_states=torch.randn(1, 1, LLM_HIDDEN),
            num_steps=2,
            ode_method="euler",
            guidance_scale=1.2,
            eos_threshold=eos_threshold,
        )
        assert step.latent_patch.shape == (1, PATCH_SIZE, LATENT_DIM)
        assert torch.isfinite(step.latent_patch).all()
        assert torch.isfinite(step.feedback_embedding).all()
        assert step.finished is expected_finished


def test_batched_eos_ignores_cuda_compatibility_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flow = flow_head(tmp_path)
    flow.prepare_batched_eos_staging(2, torch.device("cpu"))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda tensor: True))
    for flags in ([True, False], [False, True]):
        flow.stage_batched_eos(torch.tensor(flags))
        assert flow.resolve_batched_eos() == flags


@pytest.mark.accelerator
@pytest.mark.skipif(not current_platform.is_npu(), reason="requires NPU")
def test_batched_eos_staging_on_npu(tmp_path: Path) -> None:
    flow = flow_head(tmp_path)
    device = torch.device("npu")
    flow.prepare_batched_eos_staging(2, device)
    for flags in ([True, False], [False, True]):
        flow.stage_batched_eos(torch.tensor(flags, device=device))
        assert flow.resolve_batched_eos() == flags


def test_batched_eos_resolve_reads_staged_flags(tmp_path: Path) -> None:
    torch.manual_seed(7)
    flow = flow_head(tmp_path)
    flow.init_batched_tail(num_slots=2, nfe=NFE, max_audio_patches=8)
    prompt_latents = torch.randn(1, 2 * PATCH_SIZE, LATENT_DIM)
    states = []
    for seed in (11, 12):
        state, _ = flow.new_request(
            max_audio_patch_count=6,
            prompt_latents=prompt_latents,
            speaker_embedding=None,
            speaker_scale=1.0,
            rng=seed,
        )
        flow.initialize_history(
            state,
            hidden_states=torch.randn(1, 3, LLM_HIDDEN),
            prompt_span_positions=torch.tensor([1, 2]),
            audio_span_token_ids={1},
            generation_schedule=torch.tensor([[0, 1, 1, 1]]),
            prefill_end=3,
            decoded_latent_patches=[],
        )
        states.append(state)

    denormalize_shapes = []
    denormalize = flow.io.denormalize

    def record_denormalize(value: torch.Tensor) -> torch.Tensor:
        denormalize_shapes.append(tuple(value.shape))
        return denormalize(value)

    flow.io.denormalize = record_denormalize
    steps = flow.decode_batch(
        states,
        hidden_states=torch.randn(2, LLM_HIDDEN),
        num_steps=[NFE, NFE],
        ode_methods=["euler", "euler"],
        guidance_scales=[1.0, 1.0],
        eos_thresholds=[2.0, 2.0],
        append_hidden=False,
    )
    assert denormalize_shapes == [(2, PATCH_SIZE, LATENT_DIM)]
    assert all(not step.finished for step in steps)
    assert flow.has_pending_batched_eos
    assert flow.resolve_batched_eos() == [False, False]
    assert not flow.has_pending_batched_eos
    assert flow.resolve_batched_eos() == []


def test_batched_eos_staging_supports_two_inflight_steps_and_blocks_third(
    tmp_path: Path,
) -> None:
    torch.manual_seed(8)
    flow = flow_head(tmp_path)
    flow.init_batched_tail(num_slots=1, nfe=NFE, max_audio_patches=8)
    state, _ = flow.new_request(
        max_audio_patch_count=6,
        prompt_latents=torch.randn(1, 2 * PATCH_SIZE, LATENT_DIM),
        speaker_embedding=None,
        speaker_scale=1.0,
        rng=3,
    )
    flow.initialize_history(
        state,
        hidden_states=torch.randn(1, 3, LLM_HIDDEN),
        prompt_span_positions=torch.tensor([1, 2]),
        audio_span_token_ids={1},
        generation_schedule=torch.tensor([[0, 1, 1, 1]]),
        prefill_end=3,
        decoded_latent_patches=[],
    )
    flow.decode_batch(
        [state],
        hidden_states=torch.randn(1, LLM_HIDDEN),
        num_steps=[NFE],
        ode_methods=["euler"],
        guidance_scales=[1.0],
        eos_thresholds=[2.0],
        append_hidden=False,
    )
    flow.decode_batch(
        [state],
        hidden_states=torch.randn(1, LLM_HIDDEN),
        num_steps=[NFE],
        ode_methods=["euler"],
        guidance_scales=[1.0],
        eos_thresholds=[-1.0],
        append_hidden=True,
    )
    slot = state.slot
    assert slot is not None
    tail = flow.tail
    fm_seq_len = tail.fm_sequence_lengths[slot]
    encoder_seq_len = tail.encoder_seq_len[slot]
    rng_state = tail.slot_rng_state(slot)
    assert rng_state is not None
    decoded_patches = state.decoded_patches

    with pytest.raises(RuntimeError, match="before resolve_batched_eos"):
        flow.decode_batch(
            [state],
            hidden_states=torch.randn(1, LLM_HIDDEN),
            num_steps=[NFE],
            ode_methods=["euler"],
            guidance_scales=[1.0],
            eos_thresholds=[2.0],
            append_hidden=True,
        )
    assert tail.fm_sequence_lengths[slot] == fm_seq_len
    assert tail.encoder_seq_len[slot] == encoder_seq_len
    actual_rng_state = tail.slot_rng_state(slot)
    assert actual_rng_state is not None
    torch.testing.assert_close(actual_rng_state, rng_state, rtol=0, atol=0)
    assert state.decoded_patches == decoded_patches
    assert flow.resolve_batched_eos() == [False]
    assert flow.has_pending_batched_eos
    assert flow.resolve_batched_eos() == [True]
    assert not flow.has_pending_batched_eos


def test_batched_eos_handle_retire_preserves_earlier_launch_and_frees_slot(
    tmp_path: Path,
) -> None:
    torch.manual_seed(10)
    flow = flow_head(tmp_path)
    flow.init_batched_tail(num_slots=2, nfe=NFE, max_audio_patches=8)

    first = flow.stage_batched_eos(torch.tensor([True, False]))
    second = flow.stage_batched_eos(torch.tensor([False]))
    assert first is not None and second is not None
    flow.retire_batched_eos(second)
    flow.retire_batched_eos(second)

    third = flow.stage_batched_eos(torch.tensor([False, True]))
    assert third is not None

    assert flow.resolve_batched_eos(first) == [True, False]
    assert flow.resolve_batched_eos(third) == [False, True]
    assert not flow.has_pending_batched_eos


class AcousticBatch:
    """Tiny real tail with deterministic prompt and scheduler inputs."""

    def __init__(self, path: Path, slots: int, *, meanflow: bool = True) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            self.flow = flow_head(path, meanflow=meanflow)
            self.flow.init_batched_tail(num_slots=slots, nfe=NFE, max_audio_patches=8)
            self.prompt = torch.randn(1, 2 * PATCH_SIZE, LATENT_DIM)
            self.hidden = torch.randn(1, 5, LLM_HIDDEN)
        worker = SimpleNamespace(
            gpu_id=0,
            model_runner=SimpleNamespace(model=SimpleNamespace(flow=self.flow)),
        )
        with patch(
            "sglang_omni.model_runner.base.current_platform.get_device",
            return_value=torch.device("cpu"),
        ):
            self.runner = DotsTTSModelRunner(worker, Mock(spec=SGLangOutputProcessor))

    def start(
        self, rng: int | torch.Tensor = 42, history: list[torch.Tensor] | None = None
    ) -> DotsFlowState:
        patches = history or []
        state, _ = self.flow.new_request(
            max_audio_patch_count=6,
            prompt_latents=self.prompt,
            speaker_embedding=None,
            speaker_scale=1.0,
            rng=rng,
        )
        if patches:
            self.flow.replay_feedback(state, patches)
        else:
            pass
        self.flow.initialize_history(
            state,
            hidden_states=self.hidden[:, : 3 + len(patches)],
            prompt_span_positions=torch.tensor([1, 2]),
            audio_span_token_ids={1},
            generation_schedule=torch.tensor([[0, 1, 1, 1, 1]]),
            prefill_end=3,
            decoded_latent_patches=patches,
        )
        return state

    def request(self, token: int) -> SchedulerRequest:
        request_id = str(token)
        request = SimpleNamespace(
            rid=request_id, is_retracted=False, finished_reason=None
        )
        request.finished = lambda: request.finished_reason is not None
        data = DotsTTSSGLangRequestData(
            req=request, flow_state=self.start(), control_token_id=token
        )
        data.state.num_steps = NFE
        data.state.eos_threshold = 2.0
        data.state.guidance_scale = 1.0
        self.runner.request_data[request_id] = data
        return SchedulerRequest(request_id, data=data)

    def launch(self, requests: list[SchedulerRequest], index: int) -> DotsFlowLaunchBuf:
        hidden = self.hidden[:, index].expand(len(requests), -1)
        result = SimpleNamespace(logits_output=SimpleNamespace(hidden_states=hidden))
        if index == 2:
            launch = self.runner.launch_flow_batch(
                result, requests, hidden, append_hidden=False
            )
        else:
            launch = self.runner.post_decode_launch(result, None, requests)
        assert self.runner.resolve_host_token_ids(result).tolist() == [
            request.data.control_token_id for request in requests
        ]
        return launch

    def decode(self, state: DotsFlowState, index: int, *, append: bool) -> DotsFlowStep:
        [step] = self.flow.decode_batch(
            [state],
            hidden_states=self.hidden[:, index],
            num_steps=[NFE],
            ode_methods=["euler"],
            guidance_scales=[1.0],
            eos_thresholds=[2.0],
            append_hidden=append,
        )
        assert self.flow.resolve_batched_eos() == [False]
        return step


@pytest.mark.parametrize("meanflow", [True, False])
def test_async_retraction_reprefill_matches_uninterrupted_decode(
    tmp_path: Path, meanflow: bool
) -> None:
    baseline = AcousticBatch(tmp_path, 2, meanflow=meanflow)
    batch = AcousticBatch(tmp_path, 2, meanflow=meanflow)
    state = baseline.start()
    prefill = baseline.decode(state, 2, append=False)
    first = baseline.decode(state, 3, append=True)
    expected = baseline.decode(state, 4, append=True)
    request = batch.request(7)
    data = request.data
    runner = batch.runner

    runner.resolve_flow_finish(batch.launch([request], 2))
    committed = batch.launch([request], 3)
    retracted = batch.launch([request], 4)
    runner.resolve_flow_finish(committed)
    data.req.is_retracted = True
    runner.resolve_flow_finish(retracted)

    assert isinstance(data.flow_state, DotsFlowResume)
    assert len(data.decoded_latent_patches) == 2
    torch.testing.assert_close(
        data.decoded_latent_patches[0], prefill.latent_patch, rtol=0, atol=0
    )
    torch.testing.assert_close(
        data.decoded_latent_patches[1], first.latent_patch, rtol=0, atol=0
    )
    resumed = batch.start(data.flow_state.rng_state, data.decoded_latent_patches)
    actual = batch.decode(resumed, 4, append=False)
    torch.testing.assert_close(
        actual.latent_patch, expected.latent_patch, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        actual.feedback_embedding, expected.feedback_embedding, rtol=1e-5, atol=1e-5
    )


def test_async_eos_and_retraction_release_slots_after_the_last_reader(
    tmp_path: Path,
) -> None:
    batch = AcousticBatch(tmp_path, 3)
    runner, tail = batch.runner, batch.flow.tail
    finished, continuing, retracted = map(batch.request, (7, 8, 9))
    requests = [retracted, finished, continuing]
    runner.resolve_flow_finish(batch.launch(requests, 2))
    finished.data.state.eos_threshold = -1.0
    initial_rng = tail.slot_rng_state(2)
    committed = batch.launch(requests, 3)
    ahead = batch.launch(requests, 4)
    assert not any(request.data.latent_patches for request in requests)

    retracted.data.req.is_retracted = True
    runner.resolve_flow_finish(committed)
    runner.on_request_finished(finished.request_id, finished.data)
    assert not tail.free_slots
    runner.resolve_flow_finish(ahead)

    assert finished.data.req.finished_reason.matched == 7
    assert len(finished.data.latent_patches) == 1
    assert finished.data.latest_latent_patch is None
    assert len(continuing.data.latent_patches) == 2
    assert (
        continuing.data.latent_patches[-1].data_ptr()
        == ahead.steps[2].latent_patch.data_ptr()
    )
    assert len(retracted.data.decoded_latent_patches) == 1
    assert not retracted.data.latent_patches
    assert isinstance(retracted.data.flow_state, DotsFlowResume)
    assert torch.equal(retracted.data.flow_state.rng_state, initial_rng)
    assert sorted(tail.free_slots) == [0, 2]
    assert batch.start().slot in (0, 2)
    assert not batch.flow.has_pending_batched_eos


def test_async_launch_failure_preserves_the_older_eos_and_reuses_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    batch = AcousticBatch(tmp_path, 2)
    runner = batch.runner
    first, second = batch.request(7), batch.request(9)
    requests = [first, second]
    runner.resolve_flow_finish(batch.launch(requests, 2))
    second.data.state.eos_threshold = -1.0
    older = batch.launch(requests, 3)

    with monkeypatch.context() as patcher:
        patcher.setattr(
            runner,
            "stage_token_ids",
            Mock(
                spec=runner.stage_token_ids,
                side_effect=RuntimeError("control token staging failed"),
            ),
        )
        with pytest.raises(RuntimeError, match="control token staging failed"):
            batch.launch(requests, 4)
    assert batch.flow.pending_eos == [older.eos]
    assert runner.active_launches == [older]

    def fail_publish(runner: DotsTTSModelRunner, output: SchedulerOutput) -> None:
        batch.launch(output.requests, 4)
        raise RuntimeError("publish_next_tokens failed")

    monkeypatch.setattr(ModelRunner, "execute_launch", fail_publish)
    with pytest.raises(RuntimeError, match="publish_next_tokens failed"):
        runner.execute_launch(SchedulerOutput(requests, None))
    assert runner.active_launches == [older]
    assert batch.flow.pending_eos == [older.eos]
    runner.resolve_flow_finish(older)
    assert not first.data.req.finished() and second.data.req.finished()
    runner.on_request_finished(second.request_id, second.data)
    assert batch.flow.tail.free_slots == [1]
    runner.resolve_flow_finish(batch.launch([first], 4))
    assert not first.data.req.finished()
    assert len(first.data.latent_patches) == 2
    assert not batch.flow.has_pending_batched_eos


@pytest.mark.parametrize("suspend", [True, False])
def test_shutdown_drains_outstanding_reads_after_suspend_or_abort(
    tmp_path: Path, suspend: bool
) -> None:
    batch = AcousticBatch(tmp_path, 1)
    runner, tail = batch.runner, batch.flow.tail
    request = batch.request(7)
    saved = tail.slot_rng_state(0)
    batch.launch([request], 2)
    assert not torch.equal(saved, tail.slot_rng_state(0))

    if suspend:
        runner.release_flow(request.data, resume=True)
        assert torch.equal(request.data.flow_state.rng_state, saved)
    else:
        runner.reset_request(request.request_id)
        assert request.data.flow_state is None
    assert not tail.free_slots
    with patch.object(
        tail, "log_graph_counters", wraps=tail.log_graph_counters
    ) as logged:
        builder = DotsTTSEngineBuilder()
        builder.model_runner = runner
        builder.acoustic_tail = tail
        builder.extra_scheduler_callbacks()["shutdown_callback"]()

    assert tail.free_slots == [0]
    assert not batch.flow.has_pending_batched_eos
    assert not runner.active_launches
    logged.assert_called_once_with()


@pytest.mark.parametrize("async_decode", [False, True], ids=["sync", "async"])
def test_stop_releases_live_requests_after_the_last_flow_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, async_decode: bool
) -> None:
    batch = AcousticBatch(tmp_path, 8)
    request = batch.request(7)
    scheduler = object.__new__(OmniScheduler)
    scheduler.enable_overlap = False
    scheduler.enable_async_decode = async_decode
    scheduler.should_run_top_priority_stream = False
    scheduler.prefill_start_done = set()
    scheduler.request_build_executor = None
    scheduler.request_admission_lock = threading.RLock()
    scheduler.pending_request_admissions = {}
    scheduler.shutdown_lock = threading.Lock()
    scheduler.shutdown_callback = batch.runner.on_shutdown
    scheduler.async_d2h_worker = None
    scheduler.async_pending = None
    stage_eos = batch.flow.stage_batched_eos

    def stop_after_staging(flags: torch.Tensor) -> DotsBatchedEosHandle | None:
        handle = stage_eos(flags)
        pool.submit(scheduler.stop).result(timeout=5)
        return handle

    def run_sync_step() -> None:
        batch.runner.resolve_flow_finish(batch.launch([request], 3))

    def run_async_step() -> None:
        launch = batch.launch([request], 3)
        scheduler.async_pending = Mock(
            spec=PendingDecode, device_step=Mock(spec=PendingStep, launch_buf=launch)
        )
        pool.submit(scheduler.stop).result(timeout=5)

    if async_decode:
        scheduler.event_loop_async_decode = run_async_step
    else:
        monkeypatch.setattr(batch.flow, "stage_batched_eos", stop_after_staging)
        scheduler.event_loop_normal = run_sync_step

    with ThreadPoolExecutor(max_workers=1) as pool:
        scheduler.start()

    assert not batch.runner.active_launches
    assert not batch.flow.pending_eos
    assert not batch.runner.request_data
    assert scheduler.async_pending is None
    assert request.data.flow_state is None
    assert sorted(batch.flow.tail.free_slots) == list(
        range(batch.flow.tail.spec.num_slots)
    )


@pytest.mark.parametrize(
    "bad_positions",
    [torch.tensor([0, 2]), torch.tensor([-1, 2]), torch.tensor([1])],
)
def test_initialize_history_rejects_invalid_prompt_spans_on_host(
    tmp_path: Path, bad_positions: torch.Tensor
) -> None:
    batch = AcousticBatch(tmp_path, 1)
    state, _ = batch.flow.new_request(
        max_audio_patch_count=6,
        prompt_latents=batch.prompt,
        speaker_embedding=None,
        speaker_scale=1.0,
        rng=42,
    )

    with pytest.raises(RuntimeError, match="prompt spans do not match prompt latents"):
        batch.flow.initialize_history(
            state,
            hidden_states=batch.hidden[:, :3],
            prompt_span_positions=bad_positions,
            audio_span_token_ids={1},
            generation_schedule=torch.tensor([[0, 1, 1, 1, 1]]),
            prefill_end=3,
            decoded_latent_patches=[],
        )


def test_batched_eos_suppresses_first_check_until_resolve(tmp_path: Path) -> None:
    torch.manual_seed(9)
    flow = flow_head(tmp_path)
    flow.init_batched_tail(num_slots=1, nfe=NFE, max_audio_patches=8)
    state, _ = flow.new_request(
        max_audio_patch_count=6,
        prompt_latents=torch.randn(1, 2 * PATCH_SIZE, LATENT_DIM),
        speaker_embedding=None,
        speaker_scale=1.0,
        rng=5,
    )
    flow.initialize_history(
        state,
        hidden_states=torch.randn(1, 3, LLM_HIDDEN),
        prompt_span_positions=torch.tensor([1, 2]),
        audio_span_token_ids={1},
        generation_schedule=torch.tensor([[0, 1, 1, 1]]),
        prefill_end=3,
        decoded_latent_patches=[],
    )

    state.suppress_first_eos_check = True
    state.decoded_patches = 0
    with torch.no_grad():
        final = flow.eos_proj[-1]
        final.weight.zero_()
        final.bias[:] = torch.tensor([-10.0, 10.0])
    flow.decode_batch(
        [state],
        hidden_states=torch.randn(1, LLM_HIDDEN),
        num_steps=[NFE],
        ode_methods=["euler"],
        guidance_scales=[1.0],
        eos_thresholds=[0.1],
        append_hidden=False,
    )
    assert flow.resolve_batched_eos() == [False]
    flow.decode_batch(
        [state],
        hidden_states=torch.randn(1, LLM_HIDDEN),
        num_steps=[NFE],
        ode_methods=["euler"],
        guidance_scales=[1.0],
        eos_thresholds=[0.1],
        append_hidden=True,
    )
    assert flow.resolve_batched_eos() == [True]


def test_session_decode_batch_honors_check_eos_and_preroll_patches(
    tmp_path: Path,
) -> None:
    torch.manual_seed(11)
    flow = flow_head(tmp_path)
    flow.init_batched_tail(
        num_slots=2,
        nfe=NFE,
        max_audio_patches=8,
        dit_patch_capacity=4,
    )
    first_state, _ = flow.new_batched_request(
        prompt_latents=None,
        speaker_embedding=None,
        speaker_scale=1.0,
        rng=3,
    )
    second_state, _ = flow.new_batched_request(
        prompt_latents=None,
        speaker_embedding=None,
        speaker_scale=1.0,
        rng=4,
    )
    silence = torch.full((1, PATCH_SIZE, LATENT_DIM), 0.25)
    with torch.no_grad():
        final = flow.eos_proj[-1]
        final.weight.zero_()
        final.bias[:] = torch.tensor([-10.0, 10.0])

    first_steps = flow.decode_batch(
        [first_state, second_state],
        hidden_states=torch.randn(2, LLM_HIDDEN),
        num_steps=[NFE, NFE],
        ode_methods=["euler", "euler"],
        guidance_scales=[1.0, 1.0],
        eos_thresholds=[0.1, 0.1],
        check_eos=[False, True],
        append_hidden=False,
        preroll_patches={0: silence},
    )
    first_finished = flow.resolve_batched_eos()
    second_steps = flow.decode_batch(
        [first_state, second_state],
        hidden_states=torch.randn(2, LLM_HIDDEN),
        num_steps=[NFE, NFE],
        ode_methods=["euler", "euler"],
        guidance_scales=[1.0, 1.0],
        eos_thresholds=[0.1, 0.1],
        check_eos=[True, False],
        append_hidden=False,
        preroll_patches={1: silence},
    )
    second_finished = flow.resolve_batched_eos()

    expected_silence = flow.io.denormalize(silence)
    assert first_finished == [False, True]
    assert torch.equal(first_steps[0].latent_patch, expected_silence)
    assert second_finished == [True, False]
    assert torch.equal(second_steps[1].latent_patch, expected_silence)
    assert first_state.decoded_patches == 2
    assert second_state.decoded_patches == 2


@pytest.mark.accelerator
def test_rotary_angles_stay_fp32_under_accelerator_autocast(
    tmp_path: Path,
) -> None:
    device = require_device_streams()
    flow = flow_head(tmp_path).to(device=device, dtype=torch.bfloat16)
    rotary = flow.velocity_field_predictor.blocks[0].attn.rotary
    positions = torch.tensor(
        [0, 1, 255, 256, 257, 4095, 4096, 4097],
        device=device,
        dtype=torch.float32,
    )
    with torch.autocast(device_type=device.type, enabled=False):
        expected = rotary(positions)

    flow.solver()
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        actual = rotary(positions)
        assert torch.is_autocast_enabled(device.type)

    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_request_rng_replays_an_xpu_seed_on_the_xpu_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []
    seeded = torch.arange(16, dtype=torch.uint8)
    advanced = torch.full((16,), 7, dtype=torch.uint8)

    def fork_rng(
        devices: list[int], device_type: str | None = None
    ) -> nullcontext[None]:
        events.append(("fork", devices, device_type))
        return nullcontext()

    def cpu_untouched(state: torch.Tensor | None = None) -> None:
        raise AssertionError("an XPU seed must not reach the CPU generator")

    monkeypatch.setattr(torch.random, "fork_rng", fork_rng)
    monkeypatch.setattr(torch, "set_rng_state", cpu_untouched)
    monkeypatch.setattr(torch, "get_rng_state", cpu_untouched)
    monkeypatch.setattr(
        torch.xpu,
        "set_rng_state",
        lambda state, device: events.append(("set", state.tolist(), device)),
    )
    monkeypatch.setattr(torch.xpu, "get_rng_state", lambda device: advanced.clone())
    state = SimpleNamespace(
        rng_state=seeded,
        fm_sequence=SimpleNamespace(device=torch.device("xpu:1")),
    )

    with DotsTTSFlowHead.request_rng(SimpleNamespace(), state):
        events.append(("sample",))

    assert events == [("fork", [1], "xpu"), ("set", seeded.tolist(), 1), ("sample",)]
    assert torch.equal(state.rng_state, advanced)


@pytest.mark.parametrize("prompt_latents", [None, torch.empty(1, 0, LATENT_DIM)])
def test_batched_request_requires_prompt_latents(
    tmp_path: Path, prompt_latents: torch.Tensor | None
) -> None:
    flow = flow_head(tmp_path, meanflow=False)
    flow.init_batched_tail(num_slots=2, nfe=NFE, max_audio_patches=8)
    with pytest.raises(ValueError, match="reference audio"):
        flow.new_request(
            max_audio_patch_count=8,
            prompt_latents=prompt_latents,
            speaker_embedding=torch.randn(1, 512),
            speaker_scale=1.5,
            rng=75,
        )


@pytest.mark.parametrize("batch_size", [1, 4])
def test_prompted_flow_matching_matches_single_request_solver(
    tmp_path: Path, batch_size: int
) -> None:
    torch.manual_seed(912)
    reference = flow_head(tmp_path, meanflow=False)
    flow = copy.deepcopy(reference)
    flow.init_batched_tail(num_slots=batch_size, nfe=NFE, max_audio_patches=8)
    assert flow.tail is not None
    estimate = flow.tail.pool_memory_estimate(flow.tail.mods_width)
    assert estimate.total_bytes == flow.tail.allocated_pool_bytes()
    states = []
    references = []
    prefill_hidden = torch.randn(batch_size, 3, LLM_HIDDEN)
    for index in range(batch_size):
        speaker = torch.randn(1, 512)
        prompt_latents = torch.randn(1, 2 * PATCH_SIZE, LATENT_DIM)
        for model, requests in ((flow, states), (reference, references)):
            state, embeddings = model.new_request(
                max_audio_patch_count=8,
                prompt_latents=prompt_latents,
                speaker_embedding=speaker,
                speaker_scale=1.5,
                rng=75 + index,
            )
            assert embeddings is not None
            model.initialize_history(
                state,
                hidden_states=prefill_hidden[index],
                prompt_span_positions=torch.tensor([1, 2]),
                audio_span_token_ids={1},
                generation_schedule=torch.tensor([[0, 1, 1, 1]]),
                prefill_end=3,
                decoded_latent_patches=[],
            )
            requests.append(state)
    scales = [1.2 - index / 5 for index in range(batch_size)]
    for patch_index in range(5):
        hidden = (
            prefill_hidden[:, -1]
            if patch_index == 0
            else torch.randn(batch_size, LLM_HIDDEN)
        )
        actual = flow.decode_batch(
            states[::-1],
            hidden_states=hidden.flip(0),
            num_steps=[NFE] * batch_size,
            ode_methods=["euler"] * batch_size,
            guidance_scales=scales[::-1],
            eos_thresholds=[2.0] * batch_size,
            append_hidden=patch_index > 0,
        )
        assert flow.resolve_batched_eos() == [False] * batch_size
        for index, state in enumerate(references):
            [expected] = reference.decode_batch(
                [state],
                hidden_states=hidden[index : index + 1],
                num_steps=[NFE],
                ode_methods=["euler"],
                guidance_scales=[scales[index]],
                eos_thresholds=[2.0],
                append_hidden=patch_index > 0,
            )
            result = actual[batch_size - 1 - index]
            assert result.emit == expected.emit == (patch_index > 0)
            assert not result.finished and not expected.finished
            torch.testing.assert_close(
                result.latent_patch, expected.latent_patch, rtol=2e-4, atol=2e-4
            )
            torch.testing.assert_close(
                result.feedback_embedding.flatten(),
                expected.feedback_embedding.flatten(),
                rtol=2e-4,
                atol=2e-4,
            )
