# SPDX-License-Identifier: Apache-2.0
"""The Sophon-Realtime component kinds of a realtime Session graph (sophon_policy, sophon_reply) and the pipeline config that serves such a graph.

The kinds are registered when this module is imported. The pipeline config is the Sophon-Realtime cascade variant (config_cls SophonRealtimeCascadePipelineConfig), so the server process imports this module when it reads the profile, and each spawned cascade stage starts from create_cascade_scheduler here, which a stage process would not import otherwise.
"""

from pydantic import model_validator

from sglang_omni.models.sophon_realtime.policy import SophonPolicy
from sglang_omni.models.sophon_realtime.policy_config import (
    SophonPolicyConfig,
    probe_sophon_policy,
)
from sglang_omni.models.sophon_realtime.speaker import SophonReply, SophonReplyConfig
from sglang_omni.models.streaming_cascade import session as cascade_session
from sglang_omni.models.streaming_cascade.base import (
    SPEECH_SAMPLE_RATE_HZ,
    probe_openai_service,
)
from sglang_omni.models.streaming_cascade.components import COMPONENTS
from sglang_omni.models.streaming_cascade.config import StreamingCascadePipelineConfig
from sglang_omni.proto.streams import (
    MESSAGES,
    PCM16,
    PCM_F32,
    REPLY_DELIVERED,
    SESSION_CONTROL,
    TEXT_DELTA,
    TRUNCATE,
)
from sglang_omni.scheduling.session import SessionScheduler

CASCADE_FACTORY = "sglang_omni.models.streaming_cascade.session.create_scheduler"
SOPHON_CASCADE_FACTORY = (
    "sglang_omni.models.sophon_realtime.cascade.create_cascade_scheduler"
)

COMPONENTS.register(
    SophonPolicyConfig,
    SophonPolicy,
    consumes=frozenset({PCM16, TEXT_DELTA, SESSION_CONTROL}),
    produces=frozenset({MESSAGES, SESSION_CONTROL}),
    opens_turns=True,
    optional=frozenset({TEXT_DELTA}),
    probe=probe_sophon_policy,
    reads_events=frozenset({REPLY_DELIVERED, TRUNCATE}),
)
COMPONENTS.register(
    SophonReplyConfig,
    SophonReply,
    consumes=frozenset({MESSAGES, SESSION_CONTROL}),
    produces=frozenset({PCM_F32, TEXT_DELTA, SESSION_CONTROL}),
    sample_rate_hz=SPEECH_SAMPLE_RATE_HZ,
    ends_turns=True,
    probe=probe_openai_service,
)


def create_cascade_scheduler(
    name: str, settings: dict[str, object], timeout_s: float, max_open_sessions: int
) -> SessionScheduler:
    """The cascade stage factory of a Sophon-Realtime Session; importing this module registers the Sophon kinds first."""
    return cascade_session.create_scheduler(
        name, settings, timeout_s, max_open_sessions
    )


class SophonRealtimeCascadePipelineConfig(StreamingCascadePipelineConfig):
    """A realtime Session graph with the Sophon-Realtime kinds, around the Sophon-Realtime speech server."""

    @model_validator(mode="after")
    def use_sophon_cascade_factory(self) -> "SophonRealtimeCascadePipelineConfig":
        """Start cascade stages from this module, which a spawned stage process would not import otherwise."""
        self.stages = [
            (
                stage.model_copy(update={"factory_path": SOPHON_CASCADE_FACTORY})
                if stage.factory_path == CASCADE_FACTORY
                else stage
            )
            for stage in self.stages
        ]
        return self
