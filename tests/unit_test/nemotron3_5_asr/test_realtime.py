# SPDX-License-Identifier: Apache-2.0
"""WebSocket to coordinator, stage, and model engine integration."""

from __future__ import annotations

import asyncio
import base64
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang_omni.client.client import Client
from sglang_omni.config.session_audio import (
    REALTIME_MAX_PENDING_CHUNKS,
    REALTIME_OPERATION_TIMEOUT_S,
)
from sglang_omni.models.nemotron3_5_asr.config import Nemotron3_5ASRPipelineConfig
from sglang_omni.models.nemotron3_5_asr.realtime import create_realtime_deployment
from sglang_omni.models.nemotron3_5_asr.session import NemotronSessionScheduler
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.pipeline.stage_workers import StageLaunchConfig, construct_stage
from sglang_omni.platforms import current_platform
from sglang_omni.proto.session import SessionLimits
from sglang_omni.serve.openai_api import create_app
from sglang_omni.utils.imports import import_string
from tests.unit_test.nemotron3_5_asr.test_session import make_engine
from tests.unit_test.nemotron3_5_asr.test_streaming import FakeRunner


def create_fake_scheduler() -> NemotronSessionScheduler:
    return NemotronSessionScheduler(
        make_engine(FakeRunner()),
        max_concurrency=8,
        max_open_sessions=64,
        max_state_bytes=1 << 30,
    )


def test_realtime_session_limits_keep_the_non_npu_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(current_platform, "device_type", "cuda")
    pipeline_config = Nemotron3_5ASRPipelineConfig(model_path="nemotron-test")
    deployment = create_realtime_deployment(Mock(spec=Client), pipeline_config)
    adapter = deployment.adapter_factory()

    assert deployment.session_limits == SessionLimits()
    assert adapter.limits == SessionLimits()


def test_realtime_session_limits_cover_the_npu_first_window_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(current_platform, "device_type", "npu")
    pipeline_config = Nemotron3_5ASRPipelineConfig(model_path="nemotron-test")
    deployment = create_realtime_deployment(Mock(spec=Client), pipeline_config)
    adapter = deployment.adapter_factory()

    defaults = SessionLimits()
    assert deployment.session_limits == adapter.limits
    assert deployment.session_limits.operation_timeout_s == REALTIME_OPERATION_TIMEOUT_S
    assert deployment.session_limits.max_pending_chunks == REALTIME_MAX_PENDING_CHUNKS
    # Only the two first-window limits change; budgets and idle stay default.
    assert deployment.session_limits.idle_timeout_s == defaults.idle_timeout_s
    assert deployment.session_limits.max_output_chunks == defaults.max_output_chunks
    assert deployment.session_limits.max_output_bytes == defaults.max_output_bytes


@pytest.mark.parametrize("sample_count", [0, 4040, 10000])
def test_websocket_stage_final_drain_and_cleanup(
    tmp_path: Path, sample_count: int
) -> None:
    completion, abort, endpoint = [
        f"ipc://{tmp_path}/{name}" for name in ("done", "abort", "asr")
    ]
    coordinator = Coordinator(
        completion, abort, "asr", ["asr"], session_route=lambda: ["asr"]
    )
    client = Client(coordinator)
    pipeline_config = Nemotron3_5ASRPipelineConfig(model_path="nemotron-test")
    deployment_factory = import_string(pipeline_config.realtime_deployment_factory)
    app = create_app(
        client,
        model_name="nemotron-test",
        realtime_deployment=deployment_factory(client, pipeline_config),
    )
    owners = []

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        await coordinator.start()
        stage = construct_stage(
            StageLaunchConfig(
                stage_name="asr",
                factory=f"{__name__}.create_fake_scheduler",
                factory_kwargs={},
                next_stages=None,
                is_terminal=True,
                recv_endpoint=endpoint,
                coordinator_endpoint=completion,
                abort_endpoint=abort,
                stage_endpoints={"asr": endpoint},
            ),
            logging.getLogger(__name__),
        )
        owners.append(stage)
        await stage.start()
        coordinator.register_stage("asr", endpoint)
        tasks = [
            asyncio.create_task(stage.run()),
            asyncio.create_task(coordinator.run_completion_loop()),
        ]
        try:
            yield
        finally:
            await coordinator.shutdown_stages()
            await coordinator.stop()
            await stage.stop()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    app.router.lifespan_context = lifespan
    with (
        TestClient(app) as test_client,
        test_client.websocket_connect("/v1/realtime?model=nemotron-test") as websocket,
    ):
        assert websocket.receive_json()["type"] == "session.created"
        websocket.send_json(
            {
                "event_id": "update",
                "type": "session.update",
                "session": {"output_modalities": ["text"]},
            }
        )
        updated = websocket.receive_json()
        assert updated["type"] == "session.updated", updated
        if sample_count:
            websocket.send_json(
                {
                    "event_id": "append",
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(b"\0\0" * sample_count).decode(),
                    "sglang": {"seq": 0},
                }
            )
        else:
            pass
        websocket.send_json({"event_id": "end", "type": "sglang.input_audio.end"})
        events = []
        while not events or events[-1]["type"] != "sglang.input_audio.drained":
            event = websocket.receive_json()
            assert event["type"] != "error", event
            events.append(event)
        finals = [
            event for event in events if event["type"] == "response.output_text.done"
        ]
        assert len(finals) == 1
        deltas = [
            event for event in events if event["type"] == "response.output_text.delta"
        ]
        assert "".join(event["delta"] for event in deltas) == finals[0]["text"]
        assert len({event["response_id"] for event in deltas + finals}) == 1
        assert events[-1]["consumed_ms"] == sample_count / 16
        websocket.send_json({"event_id": "close", "type": "session.close"})
        while websocket.receive_json()["type"] != "session.closed":
            pass
    engine = owners[0].scheduler.engine
    assert not engine.states and not engine.tasks and not engine.thread.is_alive()
    if not sample_count:
        assert not engine.runner.batches
    else:
        pass
    assert not coordinator.sessions and not coordinator.requests
