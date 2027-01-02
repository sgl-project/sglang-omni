# SPDX-License-Identifier: Apache-2.0
"""Project ATD decisions onto the client stream of the standalone model."""

from dataclasses import replace

from sglang_omni.models.fish_atd.node import (
    FISH_ATD_DECISION,
    FISH_ATD_DECISION_FORMAT,
)
from sglang_omni.models.fish_realtime.atd import FishAtdHooks
from sglang_omni.proto import StagePayload
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import control_type
from sglang_omni.scheduling.session import SessionContext


class FishAtdStandaloneHooks(FishAtdHooks):
    """Publish one decision per ATD chunk on the model's plugin port.

    The shared hooks also emit the PCM pass-through and the session_internal
    controls a Fish dialog node consumes. A standalone Session has no graph to
    route those, so they are dropped and only fish.atd decisions are
    translated into published chunks that the realtime bridge understands.
    """

    def append(
        self,
        chunk: TimedChunk,
        payload: StagePayload,
        context: SessionContext,
    ) -> StagePayload:
        decisions: list[TimedChunk] = []

        def project(output: TimedChunk) -> None:
            if control_type(output) == FISH_ATD_DECISION:
                decisions.append(replace(output, format=FISH_ATD_DECISION_FORMAT))
            else:
                pass

        result = super().append(chunk, payload, replace(context, emit=project))
        for decision in decisions:
            context.emit(decision)
        return result
