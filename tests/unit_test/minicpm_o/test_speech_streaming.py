# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o speech routes and cross-process conditioning delivery."""

from __future__ import annotations

import asyncio
import multiprocessing
import threading
from multiprocessing.connection import Connection
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.comm import stage_io
from sglang_omni.models.minicpm_o.config import MiniCPMOSpeechPipelineConfig
from sglang_omni.models.minicpm_o.payload_types import SpeechCommit
from sglang_omni.models.minicpm_o.speech_talker_scheduler import (
    MiniCPMOSpeechTalkerScheduler,
)
from sglang_omni.models.minicpm_o.thinker_model_runner import MiniCPMOThinkerModelRunner
from sglang_omni.pipeline.stage.input import AggregatedInput
from sglang_omni.proto.messages import DirectCudaIpcStreamChunkRef
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.types import RequestOutput
from sglang_omni.utils.imports import import_string
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.unit_test.pipeline.helpers import make_stage


@pytest.mark.parametrize(
    "stream, modality, reference, destinations",
    [
        (True, "text", b"voice", ["thinker"]),
        (False, "audio", None, ["thinker"]),
        (True, "audio", None, ["thinker", "code2wav"]),
        (True, "audio", b"voice", ["thinker", "reference"]),
    ],
)
def test_only_streaming_speech_waits_for_conditioning(
    stream: bool,
    modality: str,
    reference: bytes | None,
    destinations: list[str],
) -> None:
    """Each stage waiting for a stream must have a producer sending its end signal."""
    config = MiniCPMOSpeechPipelineConfig(model_path="unused")
    stages = {stage.name: stage for stage in config.stages}
    request = OmniRequest(
        inputs="hello",
        params={"stream": stream, "ref_audio": reference},
        metadata={"output_modalities": [modality]},
    )
    payload = StagePayload("speech", request, {})
    route = import_string(stages["preprocessing"].route_fn)
    assert route("speech", payload) == destinations
    assert config.isolate_stream_request_ids
    terminals = ["decode", "code2wav"] if modality == "audio" else ["decode"]
    assert import_string(config.terminal_stages_fn)(request) == terminals
    streaming_speech = stream and modality == "audio"
    targets = {
        "thinker": ["decode", "talker"] if streaming_speech else ["decode"],
        "talker": ["code2wav"] if streaming_speech else [],
    }
    for source, expected in targets.items():
        stage = stages[source]
        assert import_string(stage.stream_done_to_fn)("speech", payload) == expected
        for target in expected:
            assert target in stage.stream_to
            assert stages[target].can_accept_stream_before_payload
    talker = object.__new__(MiniCPMOSpeechTalkerScheduler)
    ready = talker.is_request_build_ready(payload, pending_stream_done=False)
    assert ready is (not streaming_speech)
    assert talker.is_request_build_ready(payload, pending_stream_done=True)


@pytest.mark.parametrize("source", ["preprocessing", "reference"])
def test_reference_and_commit_reach_code2wav_independently(source: str) -> None:
    config = MiniCPMOSpeechPipelineConfig(model_path="unused")
    stages = {stage.name: stage for stage in config.stages}
    stage = stages["code2wav"]
    fan_in = AggregatedInput(
        set(stage.wait_for),
        import_string(stage.merge_fn),
        expected_sources_fn=import_string(stage.wait_for_fn),
    )
    reference = b"voice" if source == "reference" else None
    request = OmniRequest(
        inputs="hello", params={"stream": True, "ref_audio": reference}
    )
    raw = StagePayload("speech", request, {"prompt": {"input_ids": [1, 2]}})
    target = "reference" if reference else "code2wav"
    project = import_string(stages["preprocessing"].project_payload[target])
    seed = project(raw)
    assert seed.data == {} and seed.request.params["ref_audio"] == reference
    features = {"prompt_mel": torch.ones(1)}
    if reference:
        seed.data["reference_features"] = features
    commit = SpeechCommit(
        codec_count=2,
        speech_input_tokens=3,
        finish_reason="stop",
        spec_tokens_details=None,
    )
    raw.data["engine_outputs"] = {"talker": commit}
    project = import_string(stages["talker"].project_payload["code2wav"])
    terminal = project(raw)
    branches = [(source, seed), ("talker", terminal)]
    if reference:
        branches.reverse()
    for sender, payload in branches:
        delivered = fan_in.receive("speech", sender, payload)
        assert delivered is not None and delivered.request_id == "speech"
        if sender == "talker":
            assert delivered.data == {"engine_outputs": {"talker": commit}}
        elif sender == "reference":
            assert delivered.data == {"reference_features": features}
        else:
            assert delivered.data == {}
    assert not fan_in.pending


def read_condition_packet(
    packet: DirectCudaIpcStreamChunkRef, connection: Connection
) -> None:
    hidden_states, metadata = stage_io.deserialize_direct_cuda_ipc_stream_chunk(packet)
    connection.send((hidden_states.is_cuda, hidden_states.tolist(), metadata))
    connection.close()


@pytest.mark.accelerator
@pytest.mark.serial
def test_cuda_graph_replay_cannot_overwrite_exported_condition() -> None:
    require_cuda()
    runner = object.__new__(MiniCPMOThinkerModelRunner)
    runner.pending_hidden = {}
    runner.speculative_hidden_queue = {}
    runner.hands_hidden_to_talker = True
    payload = StagePayload(
        "speech", OmniRequest(inputs=None, params={"stream": True}), {}
    )
    request_data = SGLangARRequestData(stage_payload=payload, req=SimpleNamespace())
    schedule = SimpleNamespace(
        requests=[SimpleNamespace(request_id="speech", data=request_data)],
        chunked_request=None,
    )
    producer = torch.cuda.Stream()
    values = torch.tensor([[1.0, 2.0]], device="cuda")
    producer.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=producer):
        hidden_states = values + 1
    with torch.cuda.stream(producer):
        graph.replay()
        runner.post_process_outputs(
            None,
            schedule,
            {"speech": RequestOutput("speech", extra={"hidden_states": hidden_states})},
        )
        values.zero_()
        graph.replay()
        (condition,) = runner.flush_stream_output("speech", request_data)
    ready = condition.metadata["producer_ready"]
    assert isinstance(ready, torch.Event)
    sending_thread = threading.current_thread()

    def wait_for_producer() -> None:
        assert threading.current_thread() is not sending_thread
        assert not stage.control_plane.sent_to_stage
        ready.synchronize()

    # note (goldenfox2025): a tiny replay may finish before the first event query.
    pending = Mock(spec=torch.Event)
    pending.query.return_value = False
    pending.synchronize.side_effect = wait_for_producer
    device = torch.cuda.current_device()
    stage = make_stage(
        name="thinker",
        gpu_id=device,
        endpoints={"talker": "inproc://talker"},
        gpu_stage_names={"talker"},
        stage_gpu_ids={"talker": (device,)},
    )
    asyncio.run(
        stage.send_stream_to_target(
            "speech",
            condition.data,
            "talker",
            {**condition.metadata, "producer_ready": pending},
        )
    )
    pending.synchronize.assert_called_once_with()
    ((_, _, sent),) = stage.control_plane.sent_to_stage
    assert sent.data_ref["_type"] == "TorchCudaIpcStreamChunk"
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    worker = context.Process(target=read_condition_packet, args=(sent.data_ref, sender))
    worker.start()
    sender.close()
    try:
        with receiver:
            assert receiver.poll(30.0), "IPC worker timed out before replying"
            on_device, condition_rows, received_metadata = receiver.recv()
        worker.join(timeout=10.0)
        assert worker.exitcode == 0
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5.0)
    assert on_device and condition_rows == [[2.0, 3.0]]
    assert received_metadata == {"start": 0, "modality": "speech_condition"}
    producer.synchronize()
    assert hidden_states.tolist() == [[1.0, 1.0]]
