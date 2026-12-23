# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import sglang_omni.models.fun_asr.encoder_cuda_graph as encoder_cuda_graph
from sglang_omni.models.fun_asr.encoder_cuda_graph import (
    FunASREncoderCudaGraphRunner,
    bucket_batch,
    bucket_t,
)
from sglang_omni.models.fun_asr.sglang_model import (
    FunAsrNanoAudioEncoder,
    FunAsrNanoForConditionalGeneration,
    MultiHeadedAttentionSANM,
    sanm_mask_from_lengths,
)
from sglang_omni.platforms import current_platform


def test_bucket_batch_rounds_up_within_max() -> None:
    assert bucket_batch(1, 8) == 1
    assert bucket_batch(2, 8) == 2
    assert bucket_batch(3, 8) == 4
    assert bucket_batch(5, 8) == 8
    assert bucket_batch(8, 8) == 8
    # max_batch not a power of two: fall through to max itself
    assert bucket_batch(5, 6) == 6
    # over the max -> no bucket
    assert bucket_batch(9, 8) is None


def test_bucket_t_rounds_up_to_step() -> None:
    assert bucket_t(1) == 64
    assert bucket_t(64) == 64
    assert bucket_t(65) == 128
    assert bucket_t(500) == 512
    # beyond the 30s ceiling -> no bucket
    assert bucket_t(513) is None


class EagerTower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.param = nn.Parameter(torch.zeros(1))
        self.calls: list[tuple] = []

    def forward(self, xs, mask):
        self.calls.append((xs.shape, None if mask is None else mask.shape))
        return xs


class EagerProjector(nn.Module):
    def __init__(self, llm_dim: int = 4) -> None:
        super().__init__()
        self.llm_dim = llm_dim

    def forward(self, enc_out, mask):
        b, t, _ = enc_out.shape
        t_out = t
        return torch.arange(b * t_out * self.llm_dim, dtype=torch.float32).reshape(
            b, t_out, self.llm_dim
        )


class PassThroughProjector(nn.Module):
    def forward(self, encoder_output, mask):
        return encoder_output


def model_with(runner) -> FunAsrNanoForConditionalGeneration:
    model = object.__new__(FunAsrNanoForConditionalGeneration)
    nn.Module.__init__(model)
    model.audio_tower = EagerTower()
    model.multi_modal_projector = EagerProjector()
    if runner is not None:
        model.encoder_cuda_graph_runner = runner
    return model


def item(num_frames: int) -> SimpleNamespace:
    return SimpleNamespace(
        feature=torch.randn(1, 560, num_frames),
        feature_attention_mask=torch.ones(1, num_frames, dtype=torch.long),
    )


def test_get_audio_feature_routes_through_graph_runner() -> None:
    observed = {}

    class Runner:
        def run(self, xs, lengths):
            observed["xs_shape"] = tuple(xs.shape)
            observed["lengths"] = list(lengths)
            b = xs.shape[0]
            t_out = xs.shape[1]
            return torch.ones(b, t_out, 4)

    model = model_with(Runner())
    out = model.get_audio_feature([item(17), item(9)])

    assert observed["xs_shape"] == (2, 17, 560)
    assert observed["lengths"] == [17, 9]
    expected_rows = 3 + 2  # ceil(17 / 8) + ceil(9 / 8)
    assert out.shape == (expected_rows, 4)
    # eager tower must not have run
    assert model.audio_tower.calls == []


def test_get_audio_feature_falls_back_to_eager_when_runner_declines() -> None:
    class DecliningRunner:
        def run(self, xs, lengths):
            return None

    model = model_with(DecliningRunner())
    out = model.get_audio_feature([item(17), item(9)])

    # eager path ran, with a mask (batched input)
    assert len(model.audio_tower.calls) == 1
    xs_shape, mask_shape = model.audio_tower.calls[0]
    assert tuple(xs_shape) == (2, 17, 560)
    assert tuple(mask_shape) == (2, 1, 17)
    expected_rows = 3 + 2  # ceil(17 / 8) + ceil(9 / 8)
    assert out.shape == (expected_rows, 4)


def test_get_audio_feature_without_runner_truncates_embeddings() -> None:
    model = model_with(None)
    out = model.get_audio_feature([item(12)])

    # single unpadded item keeps the maskless fast path
    assert model.audio_tower.calls == [((1, 12, 560), None)]
    assert out.shape == (2, 4)  # ceil(12 / 8)


class FakeGraph:
    def __init__(self, log: list[str]) -> None:
        self.replays = 0
        self.log = log

    def replay(self) -> None:
        self.replays += 1
        self.log.append("replay")


class InertStream:
    def wait_stream(self, other: "InertStream") -> None:
        pass

    def record(self, stream: "InertStream") -> None:
        pass

    def wait(self, stream: "InertStream") -> None:
        pass


class FakeGraphBackend:
    def __init__(
        self,
        log: list[str],
        capture_kwargs: list[dict[str, str | bool]],
        fail: bool = False,
    ) -> None:
        self.log = log
        self.capture_kwargs = capture_kwargs
        self.fail = fail

    @contextlib.contextmanager
    def capture(self, **kwargs):
        self.capture_kwargs.append(kwargs)
        self.log.append("capture:enter")
        yield FakeGraph(self.log)
        if self.fail:
            raise RuntimeError("capture_end exploded")
        self.log.append("capture:exit")


class FakeDeviceModule:
    def __init__(self, log: list[str]) -> None:
        self.log = log
        self.capture_kwargs: list[dict[str, str | bool]] = []
        self.entry_stream = InertStream()

    def Event(self) -> InertStream:  # noqa: N802 - mirrors the torch spelling
        return InertStream()

    def graph_pool_handle(self) -> str:
        return "pool-token"

    def Stream(self, device=None) -> InertStream:  # noqa: N802 - ditto
        return InertStream()

    def current_stream(self, device=None) -> InertStream:
        # One stable object per module: the entry stream a caller records has to
        # be distinguishable from the warmup stream, or restoring either passes.
        return self.entry_stream

    def set_stream(self, stream: InertStream) -> None:
        self.log.append(("set_stream", stream))

    @contextlib.contextmanager
    def stream(self, stream: InertStream):
        self.log.append("warmup-stream:enter")
        yield

    def synchronize(self, device=None) -> None:
        pass

    @contextlib.contextmanager
    def device(self, device):
        self.log.append("device:enter")
        yield
        self.log.append("device:exit")


def runner_on(
    module: FakeDeviceModule,
    monkeypatch,
    free_gb: float = 40.0,
    backend: FakeGraphBackend | None = None,
) -> FunASREncoderCudaGraphRunner:
    backend = backend or FakeGraphBackend(module.log, module.capture_kwargs)
    monkeypatch.setattr(
        encoder_cuda_graph,
        "get_available_gpu_memory",
        lambda device_type, gpu_id, **kwargs: free_gb,
    )
    monkeypatch.setattr(torch, "get_device_module", lambda device: module)
    return FunASREncoderCudaGraphRunner(
        EagerTower(), EagerProjector(), graph_backend=backend, max_batch_size=4
    )


def test_a_bucket_is_declined_when_the_card_is_below_the_headroom(monkeypatch) -> None:
    runner = runner_on(FakeDeviceModule([]), monkeypatch, free_gb=1.0)

    assert runner.run(torch.zeros(1, 17, 560), [17]) is None


def test_capture_warms_up_then_records_with_thread_local_errors(monkeypatch) -> None:
    log: list[str] = []
    module = FakeDeviceModule(log)
    runner = runner_on(module, monkeypatch)

    runner.run(torch.zeros(1, 17, 560), [17])

    assert log.index("warmup-stream:enter") < log.index("capture:enter")
    assert module.capture_kwargs == [
        {"pool": "pool-token", "thread_local_errors": True}
    ]


def test_replay_pads_the_bucket_and_captures_once(monkeypatch) -> None:
    log: list[str] = []
    module = FakeDeviceModule(log)
    runner = runner_on(module, monkeypatch)
    xs = torch.zeros(1, 17, 560)

    first = runner.run(xs, [17])
    runner.run(xs, [17])

    assert first is not None
    assert first.shape == (1, 64, 4)
    graph, _, static_ilens, _ = runner.graphs[(1, 64)]
    assert graph.replays == 2
    assert static_ilens.tolist() == [17]
    assert len(module.capture_kwargs) == 1


def test_a_failed_capture_restores_the_stream_it_was_entered_on(monkeypatch) -> None:
    log: list[str] = []
    module = FakeDeviceModule(log)
    runner = runner_on(
        module, monkeypatch, backend=FakeGraphBackend(log, [], fail=True)
    )

    assert runner.run(torch.zeros(1, 17, 560), [17]) is None

    restored = log.index(("set_stream", module.entry_stream))
    assert log.index("capture:enter") < restored
    assert runner.graphs == {}


def test_stacked_qkv_keeps_the_output_and_follows_weight_updates() -> None:
    """A stacked copy would keep the old weights after an update in place."""
    torch.manual_seed(0)
    attention = MultiHeadedAttentionSANM(
        n_head=2, in_feat=8, n_feat=8, dropout_rate=0.0
    ).eval()
    hidden_states = torch.randn(2, 5, 8)
    new_weight = torch.randn(8, 8)
    with torch.no_grad():
        expected_output, _ = attention(hidden_states)
        state_names = set(attention.state_dict())
        attention.stack_qkv()
        output, _ = attention(hidden_states)
        assert torch.equal(output, expected_output)
        assert set(attention.state_dict()) == state_names

        attention.v_proj.weight.copy_(new_weight)
        _, value = attention(hidden_states)
        expected_value = attention.v_proj(hidden_states)
    assert torch.allclose(value, expected_value, atol=1e-6)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_compiled_graphs_cover_every_bucket_and_match_eager(monkeypatch) -> None:
    """A bucket missing after startup would make its first request wait for a compile."""
    monkeypatch.setattr(encoder_cuda_graph, "_T_BUCKET_MAX", 64)
    torch.manual_seed(0)
    encoder = (
        FunAsrNanoAudioEncoder(
            input_size=16,
            output_size=64,
            attention_heads=2,
            linear_units=128,
            num_blocks=4,
            tp_blocks=2,
        )
        .to("cuda", torch.bfloat16)
        .eval()
    )
    projector = PassThroughProjector()
    runner = FunASREncoderCudaGraphRunner(
        encoder,
        projector,
        graph_backend=current_platform.get_device_graph_backend(torch.device("cuda:0")),
        is_encoder_compiled=True,
        max_batch_size=3,
        min_free_gb=0.0,
    )
    runner.precapture(16)
    assert runner.compiled_layers is not None
    assert set(runner.graphs) == {(1, 64), (2, 64), (3, 64)}

    features = torch.randn(3, 64, 16, device="cuda", dtype=torch.bfloat16)
    lengths = [64, 40, 7]
    mask = sanm_mask_from_lengths(
        torch.tensor(lengths, device="cuda"), 64, dtype=torch.bfloat16, device="cuda"
    )
    with torch.inference_mode():
        expected_output = encoder(features, mask).float()
        output = runner.run(features, lengths).float()
    relative_error = (output - expected_output).norm() / expected_output.norm()
    assert relative_error < 0.02
    assert set(runner.graphs) == {(1, 64), (2, 64), (3, 64)}


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_failed_compile_falls_back_to_uncompiled_graphs(monkeypatch) -> None:
    """Compile is on by default, so its failure must not stop the server from starting."""

    def fail(*args) -> torch.Tensor:
        raise RuntimeError("no compiler")

    monkeypatch.setattr(encoder_cuda_graph, "_T_BUCKET_MAX", 64)
    monkeypatch.setattr(
        encoder_cuda_graph, "compile_encoder_layers", lambda audio_tower: [fail]
    )
    encoder = (
        FunAsrNanoAudioEncoder(
            input_size=16,
            output_size=64,
            attention_heads=2,
            linear_units=128,
            num_blocks=2,
            tp_blocks=0,
        )
        .to("cuda", torch.bfloat16)
        .eval()
    )
    runner = FunASREncoderCudaGraphRunner(
        encoder,
        PassThroughProjector(),
        graph_backend=current_platform.get_device_graph_backend(torch.device("cuda:0")),
        is_encoder_compiled=True,
        max_batch_size=2,
        min_free_gb=0.0,
    )
    runner.precapture(16)
    assert runner.compiled_layers is None
    assert set(runner.graphs) == {(1, 64), (2, 64)}
