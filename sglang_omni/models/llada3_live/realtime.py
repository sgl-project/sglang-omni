# SPDX-License-Identifier: Apache-2.0
"""Expose LLaDA3.0-Live sessions through the shared realtime protocol."""

from __future__ import annotations

import asyncio
import json
from functools import partial

from sglang_omni.client.client import Client
from sglang_omni.models.llada3_live.config import (
    INPUT_SAMPLE_RATE_HZ,
    NATIVE_UNIT_MILLISECONDS,
    LLaDA3LivePipelineConfig,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import OutputChunk, SessionLimits
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import (
    FunctionCallFinished,
    OutputEvent,
    ResponseFinished,
    ResponseStarted,
    ResponseStatus,
    TextDelta,
    TextFinished,
    TurnFailure,
)
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import Capabilities, Unit

# The tool a delegation tag names in the release's protocol: the client runs the goal as a background task.
DELEGATION_FUNCTION = "start_task"
SPEAKING_STATES = ("response", "backchannel")
UNIT_SAMPLES = INPUT_SAMPLE_RATE_HZ * NATIVE_UNIT_MILLISECONDS // 1000
PCM16_BYTES_PER_SAMPLE = 2
# The reference server steps five silent chunks at every session count before it admits calls.
WARM_UP_UNITS = 5


def build_session_request(session_config: SessionConfiguration) -> OmniRequest:
    return OmniRequest(
        inputs=None, params={"instructions": session_config.get("instructions")}
    )


class LLaDA3LiveOutput:
    """Turn the Thinker's decision for each 400 ms chunk into responses: one per spoken turn."""

    def __init__(self) -> None:
        self.response_id: str | None = None
        self.response_number = 0
        self.call_number = 0
        self.transcript = ""
        # The client stopped the reply: the rest of the Thinker's turn stays silent
        self.is_muted = False

    def __call__(self, output: OutputChunk) -> list[OutputEvent]:
        decision = output.payload
        assert isinstance(decision, dict)
        is_speaking = decision["state"] in SPEAKING_STATES
        is_turn_end = decision["turn_eos"] or decision["delegation_started"]
        if self.is_muted:
            self.is_muted = is_speaking and not is_turn_end
            if is_speaking:
                return []
            else:
                pass
        else:
            pass
        if decision["state"] == "listen":
            return self.finish("cancelled", "interrupted")
        else:
            pass
        events: list[OutputEvent] = []
        text, delegations = decision["text"], decision["delegations"]
        if (text or delegations) and self.response_id is None:
            identity = output.session_identity
            self.response_id = (
                f"{identity.id}-o{identity.open_index}-r{self.response_number}"
            )
            events.append(ResponseStarted(self.response_id))
        else:
            pass
        response_id = self.response_id
        if text:
            self.transcript += text
            events.append(TextDelta(response_id, f"{response_id}-message", text))
        else:
            pass
        for goal in delegations:
            self.call_number += 1
            call_id = f"{response_id}-call-{self.call_number}"
            events.append(
                FunctionCallFinished(
                    response_id=response_id,
                    item_id=call_id,
                    output_index=self.call_number,
                    call_id=call_id,
                    name=DELEGATION_FUNCTION,
                    arguments=json.dumps({"goal": goal}, ensure_ascii=False),
                )
            )
        if decision["turn_eos"]:
            events.extend(self.finish("completed", "stop"))
        else:
            pass
        return events

    def finish(self, status: ResponseStatus, reason: str) -> list[OutputEvent]:
        response_id = self.response_id
        if response_id is None:
            return []
        else:
            pass
        item_id = f"{response_id}-message"
        self.response_id = None
        self.response_number += 1
        self.call_number = 0
        transcript, self.transcript = self.transcript, ""
        return [
            TextFinished(response_id, item_id, transcript),
            ResponseFinished(
                response_id=response_id,
                item_id=item_id,
                text=transcript,
                has_audio=False,
                status=status,
                reason=reason,
            ),
        ]


class LLaDA3LiveRealtimeAdapter(CoordinatorAdapter):
    def __init__(
        self, client: Client, *, session_limits: SessionLimits | None = None
    ) -> None:
        self.decisions = LLaDA3LiveOutput()
        super().__init__(
            client,
            request_builder=build_session_request,
            output_converter=self.decisions,
            input_sample_rate_hz=INPUT_SAMPLE_RATE_HZ,
            atomic_consumption=True,
            limits=session_limits,
        )

    async def cancel(self) -> None:
        assert self.output_sink is not None
        self.decisions.is_muted = self.decisions.response_id is not None
        for event in self.decisions.finish("cancelled", "cancelled"):
            await self.output_sink(event)


async def warm_up(
    client: Client, pipeline_config: LLaDA3LivePipelineConfig, timeout_seconds: float
) -> None:
    """Step silent chunks at every session count up to max_sessions: the prefill kernels specialize by batch shape."""

    async def discard_output(event: OutputEvent, unit: Unit | None = None) -> None:
        if isinstance(event, TurnFailure):
            raise RuntimeError(event.message)
        else:
            pass

    session: SessionConfiguration = {
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": INPUT_SAMPLE_RATE_HZ}}
        }
    }
    pcm = bytes(UNIT_SAMPLES * PCM16_BYTES_PER_SAMPLE)
    for session_count in range(1, pipeline_config.max_sessions + 1):
        adapters = [
            LLaDA3LiveRealtimeAdapter(
                client,
                session_limits=SessionLimits(operation_timeout_s=timeout_seconds),
            )
            for _ in range(session_count)
        ]
        try:
            for index, adapter in enumerate(adapters):
                await adapter.open(
                    f"llada3-live-warmup-{session_count}-{index}",
                    session,
                    discard_output,
                )
            for unit_index in range(WARM_UP_UNITS):
                await asyncio.gather(
                    *(
                        adapter.process(
                            Unit(
                                index=unit_index,
                                start_sample=unit_index * UNIT_SAMPLES,
                                pcm=pcm,
                                real_samples=UNIT_SAMPLES,
                            )
                        )
                        for adapter in adapters
                    )
                )
        finally:
            for adapter in adapters:
                await adapter.close()


def create_realtime_deployment(
    client: Client, pipeline_config: LLaDA3LivePipelineConfig
) -> RealtimeDeployment:
    return RealtimeDeployment(
        capabilities=Capabilities(
            input_sample_rate_hz=INPUT_SAMPLE_RATE_HZ,
            native_unit_ms=NATIVE_UNIT_MILLISECONDS,
            tail_policy="pad",
            function_names=(DELEGATION_FUNCTION,),
            supports_cancel=True,
        ),
        adapter_factory=partial(LLaDA3LiveRealtimeAdapter, client),
        limits=runtime_limits_for_pipeline(pipeline_config),
        max_connections=pipeline_config.max_sessions,
        warmup=partial(warm_up, client, pipeline_config),
    )
