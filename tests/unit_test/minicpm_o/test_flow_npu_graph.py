# SPDX-License-Identifier: Apache-2.0
"""Exercise Speech graph ownership without an NPU."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.minicpm_o.components import flow_npu_graph
from sglang_omni.models.minicpm_o.components.token2wav.flow import RaggedLayout

try:
    import torch_npu
except ImportError:
    torch_npu = None


@pytest.mark.parametrize("graph_flag", [None, "0"])
def test_disabled_graph_allows_queue_level_two(
    monkeypatch: pytest.MonkeyPatch, graph_flag: str | None
) -> None:
    if graph_flag is None:
        monkeypatch.delenv("SPEECH_FLOW_NPU_GRAPH", raising=False)
    else:
        monkeypatch.setenv("SPEECH_FLOW_NPU_GRAPH", graph_flag)
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "2")
    forward_chunk = Mock()
    decoder = SimpleNamespace(forward_chunk=forward_chunk)
    flow_npu_graph.install_flow_npu_graph(
        SimpleNamespace(flow=SimpleNamespace(decoder=decoder))
    )
    assert decoder.forward_chunk is forward_chunk


def test_graph_rejects_queue_level_two_before_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SPEECH_FLOW_NPU_GRAPH", "1")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "2")
    model = SimpleNamespace(device=SimpleNamespace(type="npu"))
    with pytest.raises(ValueError, match="TASK_QUEUE_ENABLE unset, 0 or 1"):
        flow_npu_graph.install_flow_npu_graph(model)


@pytest.mark.parametrize("queue_level", [None, "0", "1"])
def test_graph_accepts_compatible_queue_levels(
    monkeypatch: pytest.MonkeyPatch, queue_level: str | None
) -> None:
    monkeypatch.setenv("SPEECH_FLOW_NPU_GRAPH", "1")
    if queue_level is None:
        monkeypatch.delenv("TASK_QUEUE_ENABLE", raising=False)
    else:
        monkeypatch.setenv("TASK_QUEUE_ENABLE", queue_level)
    flow_npu_graph.validate_flow_npu_graph_environment()


def test_graph_replays_on_owner_stream_and_returns_owned_outputs(monkeypatch):
    class FakeNpuTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("npu")

    owner_stream = Mock()
    other_stream = Mock()
    npu = SimpleNamespace(
        current_stream=Mock(return_value=owner_stream),
        Stream=Mock(),
        stream=lambda stream: nullcontext(),
        synchronize=Mock(),
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device: False)
    monkeypatch.setenv("SPEECH_FLOW_NPU_GRAPH", "1")
    monkeypatch.setenv("SPEECH_NPU_DISABLE_INTERNAL_FORMAT", "1")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    monkeypatch.setenv("SPEECH_FLOW_NPU_GRAPH_VERIFY", "0")
    monkeypatch.setattr(
        flow_npu_graph,
        "importlib",
        SimpleNamespace(
            import_module=lambda name: SimpleNamespace(
                _C=SimpleNamespace(_npu_getOption=lambda option: b"disable")
            )
        ),
    )

    capture_calls = []
    graph = SimpleNamespace(replay=Mock())
    captured_inputs = None
    captured_output = None

    @contextmanager
    def capture(*, pool):
        capture_calls.append(pool)
        yield graph

    def eager(*inputs):
        nonlocal captured_inputs, captured_output
        mu, _, _, _, _, _, attention_window, _ = inputs
        attention_window.add_(1)
        output = mu + 10
        if capture_calls and captured_inputs is None:
            captured_inputs, captured_output = inputs, output
        return output

    def replay():
        assert captured_inputs is not None and captured_output is not None
        captured_inputs[6].add_(1)
        captured_output.copy_(captured_inputs[0] + 10)

    graph.replay.side_effect = replay
    monkeypatch.setattr(
        flow_npu_graph,
        "NpuDeviceGraphBackend",
        lambda: SimpleNamespace(graph_pool_handle=lambda: (1, 2), capture=capture),
    )
    decoder = SimpleNamespace(forward_chunk=Mock(side_effect=eager), training=False)
    eager_forward = decoder.forward_chunk
    model = SimpleNamespace(
        device=torch.device("npu"), flow=SimpleNamespace(decoder=decoder)
    )
    flow_npu_graph.install_flow_npu_graph(model)

    def run(value, frames=6):
        mu = torch.full((1, 1, frames), value).as_subclass(FakeNpuTensor)
        attention_window = torch.zeros((1, 1, 1, 1, 408))
        with torch.no_grad():
            output = decoder.forward_chunk(
                mu,
                None,
                None,
                n_timesteps=5,
                convolution_cache=torch.zeros(1),
                attention_window=attention_window,
            )
        assert attention_window.eq(1).all()
        return output

    first_output = run(1.0)
    assert run(2.0).eq(12).all()
    assert first_output.eq(11).all()
    assert capture_calls == [(1, 2)]
    assert graph.replay.call_count == 2

    eager_forward.reset_mock()
    npu.current_stream.return_value = other_stream
    assert run(3.0).eq(13).all()
    eager_forward.assert_called_once()
    assert graph.replay.call_count == 2

    eager_forward.reset_mock()
    npu.current_stream.return_value = owner_stream
    assert run(4.0, frames=7).eq(14).all()
    eager_forward.assert_called_once()
    assert graph.replay.call_count == 2


@pytest.mark.accelerator
def test_real_npu_graph_replays_and_falls_back_across_streams(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    if torch_npu is None or not torch.npu.is_available():
        pytest.skip("Requires an Ascend NPU")
    else:
        pass
    monkeypatch.setenv("SPEECH_FLOW_NPU_GRAPH", "1")
    monkeypatch.setenv("SPEECH_NPU_DISABLE_INTERNAL_FORMAT", "1")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    monkeypatch.setenv("SPEECH_FLOW_NPU_GRAPH_VERIFY", "1")
    previous_format = torch_npu._C._npu_getOption(  # noqa: leading-underscore  # torch-npu 2.10 has no public getter.
        "ALLOW_INTERNAL_FORMAT"
    ).decode()
    torch.npu.config.allow_internal_format = False
    device = torch.device("npu", torch.npu.current_device())
    owner_stream = torch.npu.Stream(device=device)
    other_stream = torch.npu.Stream(device=device)
    eager_call_count = 0

    def eager(
        mu: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        mel_conditioning: torch.Tensor,
        n_timesteps: int,
        temperature: float,
        convolution_cache: torch.Tensor | None,
        attention_window: torch.Tensor | None,
        layout: RaggedLayout | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal eager_call_count
        eager_call_count += 1
        assert convolution_cache is not None and attention_window is not None
        attention_window.add_(1)
        return mu + 10, convolution_cache + 2, attention_window

    decoder = SimpleNamespace(forward_chunk=eager, training=False)
    model = SimpleNamespace(device=device, flow=SimpleNamespace(decoder=decoder))

    def run(stream: torch.Stream, value: float, frame_count: int = 6) -> torch.Tensor:
        with torch.no_grad(), torch.npu.stream(stream):
            mu = torch.full((1, 1, frame_count), value, device=device)
            speaker_embeddings = torch.zeros(1, device=device)
            mel_conditioning = torch.zeros(1, device=device)
            convolution_cache = torch.zeros(1, device=device)
            attention_window = torch.zeros((1, 1, 1, 1, 408), device=device)
            mel, next_convolution_cache, next_attention_window = decoder.forward_chunk(
                mu,
                speaker_embeddings,
                mel_conditioning,
                n_timesteps=5,
                convolution_cache=convolution_cache,
                attention_window=attention_window,
            )
            stream.synchronize()
            torch.testing.assert_close(
                mel.cpu(), torch.full((1, 1, frame_count), value + 10)
            )
            torch.testing.assert_close(
                next_convolution_cache.cpu(), torch.full((1,), 2.0)
            )
            torch.testing.assert_close(
                attention_window.cpu(), torch.ones(attention_window.shape)
            )
            torch.testing.assert_close(
                next_attention_window.cpu(), attention_window.cpu()
            )
        return mel

    try:
        flow_npu_graph.install_flow_npu_graph(model)
        first_mel = run(owner_stream, 1.0)
        previous_call_count = eager_call_count
        run(owner_stream, 2.0)
        assert eager_call_count == previous_call_count + 1  # eager verification only
        torch.testing.assert_close(first_mel.cpu(), torch.full((1, 1, 6), 11.0))

        previous_call_count = eager_call_count
        run(other_stream, 3.0)
        assert eager_call_count == previous_call_count + 1
        previous_call_count = eager_call_count
        run(owner_stream, 4.0, frame_count=7)
        assert eager_call_count == previous_call_count + 1
        assert "SPEECH_FLOW_GRAPH_CAPTURE" in caplog.text
        assert '"verify_pass": 2' in caplog.text
        assert "reason=different_stream" in caplog.text
        assert "reason=unsupported_shape" in caplog.text
    finally:
        torch.npu.synchronize()
        torch.npu.set_option({"ALLOW_INTERNAL_FORMAT": previous_format})
