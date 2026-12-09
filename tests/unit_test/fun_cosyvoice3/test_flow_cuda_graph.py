# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch

import sglang_omni.models.fun_cosyvoice3.stages as stages


@pytest.fixture
def cpu_autocast(monkeypatch) -> None:
    monkeypatch.setattr(
        torch, "autocast", lambda *args, **kwargs: contextlib.nullcontext()
    )


def make_flow(*, channels: int = 4, max_frames: int = 512) -> SimpleNamespace:
    parameter = torch.nn.Parameter(torch.zeros(1))
    return SimpleNamespace(
        parameters=lambda: iter((parameter,)),
        decoder=SimpleNamespace(
            t_scheduler="linear",
            inference_cfg_rate=0.0,
            rand_noise=torch.zeros(1, channels, max_frames),
            estimator=torch.nn.Identity(),
        ),
        output_size=channels,
        token_mel_ratio=1,
        spk_embed_affine_layer=torch.nn.Linear(3, 5),
        input_embedding=lambda token: torch.ones(*token.shape, channels),
        pre_lookahead_layer=lambda x, context=None: x,
        pre_lookahead_len=3,
        cuda_graph_runner=None,
    )


class ReplayGraph:
    def __init__(
        self,
        static_inputs: tuple[torch.Tensor, ...],
        static_output: torch.Tensor,
    ) -> None:
        self.captured_inputs = static_inputs
        self.static_output = static_output

    def replay(self) -> None:
        self.static_output.copy_(
            self.captured_inputs[0] + self.captured_inputs[2] + self.captured_inputs[5]
        )


def make_runner() -> stages.FlowCudaGraphRunner:
    runner = stages.FlowCudaGraphRunner(
        make_flow(), device=torch.device("cpu"), autocast_dtype=None
    )
    runner.device_module = SimpleNamespace(
        device=lambda device: contextlib.nullcontext()
    )
    return runner


def install(runner: stages.FlowCudaGraphRunner, key: tuple[int, int]) -> None:
    static_inputs = runner.capture_inputs(*key)
    static_output = torch.empty_like(static_inputs[0])
    runner.graphs[key] = stages.CapturedFlowCudaGraph(
        ReplayGraph(static_inputs, static_output),
        static_inputs,
        static_output,
    )


def solver_inputs(
    batch_size: int, mel_frame: int, channels: int = 4
) -> tuple[torch.Tensor, ...]:
    noisy_mel = torch.ones(batch_size, channels, mel_frame)
    return (
        noisy_mel,
        torch.linspace(0, 1, 11),
        torch.full_like(noisy_mel, 2),
        torch.ones(batch_size, 1, mel_frame),
        torch.zeros(batch_size, 5),
        torch.full_like(noisy_mel, 3),
    )


def packed_tokens(flow: SimpleNamespace, length: int = 17) -> stages.PackedFlowBatch:
    return stages.pack_flow_inputs(
        flow,
        [
            stages.FlowBatchInput(
                token=torch.ones(1, length, dtype=torch.int32),
                prompt_token=torch.zeros(1, 0, dtype=torch.int32),
                prompt_feat=torch.zeros(1, 0, 4),
                embedding=torch.ones(1, 3),
            )
        ],
    )


def test_verify_capture_shapes_rejects_unaligned_frames() -> None:
    with pytest.raises(ValueError, match="multiples"):
        stages.verify_flow_cuda_graph_capture_shapes(((1, 495),))


@pytest.mark.usefixtures("cpu_autocast")
def test_resident_replay_crops_to_actual_frames() -> None:
    runner = make_runner()
    install(runner, (2, 496))
    noisy_mel, time_span, token_condition, mel_mask, speaker_embedding, prompt_mel = (
        solver_inputs(2, 489)
    )
    output = runner.run(
        noisy_mel,
        time_span,
        token_condition,
        mel_mask,
        speaker_embedding,
        prompt_mel,
    )

    assert output is not None
    assert output.shape == (2, 4, 489)
    assert torch.equal(output, noisy_mel + token_condition + prompt_mel)


@pytest.mark.usefixtures("cpu_autocast")
def test_nonresident_shape_returns_none() -> None:
    runner = make_runner()
    # Only (1, 416) is captured; a rows=2 request has no enclosing shape.
    install(runner, (1, 416))
    assert runner.run(*solver_inputs(2, 1)) is None


def test_select_capture_shape_rounds_up_on_both_dims() -> None:
    shapes = ((1, 416), (2, 496), (3, 512))
    assert stages.select_flow_capture_shape(shapes, 2, 352) == (2, 496)
    assert stages.select_flow_capture_shape(shapes, 1, 112) == (1, 416)
    assert stages.select_flow_capture_shape(shapes, 3, 480) == (3, 512)
    assert stages.select_flow_capture_shape(shapes, 4, 480) is None
    assert stages.select_flow_capture_shape(shapes, 2, 800) is None


def test_select_capture_shape_prefers_smallest_area() -> None:
    assert stages.select_flow_capture_shape(((2, 512),), 2, 400) == (2, 512)
    # 3 * 512 = 1536 is less padded work than 5 * 496 = 2480.
    assert stages.select_flow_capture_shape(((5, 496), (3, 512)), 2, 400) == (
        3,
        512,
    )


def test_pad_flow_rows_repeats_last_row() -> None:
    value = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    padded = stages.pad_flow_rows(value, 2, 4)
    assert padded.shape == (4, 3, 4)
    assert torch.equal(padded[:2], value)
    assert torch.equal(padded[2], value[1])
    assert torch.equal(padded[3], value[1])


def test_pad_flow_rows_handles_two_dim_inputs() -> None:
    value = torch.arange(2 * 5, dtype=torch.float32).reshape(2, 5)
    padded = stages.pad_flow_rows(value, 2, 3)
    assert padded.shape == (3, 5)
    assert torch.equal(padded[2], value[1])


def test_pad_flow_rows_is_identity_at_target() -> None:
    value = torch.ones(2, 5)
    assert stages.pad_flow_rows(value, 2, 2) is value


@pytest.mark.usefixtures("cpu_autocast")
def test_replay_rounds_up_rows_and_crops_back() -> None:
    runner = make_runner()
    install(runner, (3, 512))
    inputs = solver_inputs(2, 352)
    output = runner.run(*inputs)

    assert output is not None
    assert output.shape == (2, 4, 352)
    assert torch.equal(output, inputs[0] + inputs[2] + inputs[5])

    # The padded row is a duplicate of the last real row; its output is
    # dropped by the caller's slice.
    static = runner.graphs[(3, 512)].static_output
    assert torch.equal(static[2], static[1])


def test_generate_flow_does_not_retry_eager_after_replay_failure(monkeypatch) -> None:
    eager_calls: list[object] = []
    monkeypatch.setattr(
        stages, "solve_flow_euler", lambda *args, **kwargs: eager_calls.append(args)
    )

    class FailingRunner:
        def run(self, *args, **kwargs):
            raise RuntimeError("replay failed")

    flow = make_flow(max_frames=64)
    flow.cuda_graph_runner = FailingRunner()
    with pytest.raises(RuntimeError, match="replay failed"):
        stages.generate_flow(flow, packed_tokens(flow))
    assert eager_calls == []


def accelerator_flow(
    device: torch.device, *, channels: int = 4, max_frames: int = 512
) -> SimpleNamespace:
    parameter = torch.nn.Parameter(torch.zeros(1, device=device))

    def forward_estimator(
        noisy_mel_cfg,
        mel_mask_cfg,
        token_condition_cfg,
        flow_time,
        speaker_embedding_cfg,
        prompt_mel_cfg,
        *,
        streaming=False,
    ):
        return token_condition_cfg + prompt_mel_cfg

    return SimpleNamespace(
        parameters=lambda: iter((parameter,)),
        decoder=SimpleNamespace(
            t_scheduler="linear",
            inference_cfg_rate=0.0,
            rand_noise=torch.zeros(1, channels, max_frames),
            estimator=torch.nn.Identity(),
            forward_estimator=forward_estimator,
        ),
        output_size=channels,
        token_mel_ratio=1,
        spk_embed_affine_layer=torch.nn.Linear(3, 5),
        input_embedding=lambda token: torch.ones(*token.shape, channels),
        pre_lookahead_layer=lambda x, context=None: x,
        pre_lookahead_len=3,
        cuda_graph_runner=None,
    )


@pytest.mark.accelerator
def test_capture_populates_graphs_and_replays_eager_equivalent() -> None:
    device = torch.device(stages.current_platform.device_type)
    if stages.current_platform.get_device_graph_backend(device) is None:
        pytest.skip(f"{device.type} records no Flow graphs")
    else:
        pass
    flow = accelerator_flow(device)
    runner = stages.FlowCudaGraphRunner(flow, device=device, autocast_dtype=None)
    shape = (1, 16)
    runner.capture((shape,))

    captured = runner.graphs.get(shape)
    assert captured is not None, "capture() must install a graph for each shape"
    for static in captured.static_inputs:
        assert static.device.type == device.type

    noisy_mel, time_span, token_condition, mel_mask, speaker, prompt_mel = (
        runner.capture_inputs(*shape)
    )
    noisy_mel = noisy_mel + 1.0
    token_condition = token_condition + 0.5
    prompt_mel = prompt_mel + 0.25

    replayed = runner.run(
        noisy_mel.clone(),
        time_span,
        token_condition.clone(),
        mel_mask,
        speaker,
        prompt_mel.clone(),
    )
    eager = stages.solve_flow_euler(
        flow.decoder,
        noisy_mel,
        time_span,
        token_condition,
        mel_mask,
        speaker,
        prompt_mel,
    )
    assert replayed is not None
    assert replayed.shape == eager.shape
    torch.testing.assert_close(replayed, eager, rtol=1e-4, atol=1e-4)
