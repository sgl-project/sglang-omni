# SPDX-License-Identifier: Apache-2.0
"""Exercise Magenta RT3's gather policy with a scripted clock and inbox."""

import asyncio
import time
from unittest.mock import Mock

import pytest

from sglang_omni.models.magenta_rt3.session_scheduler import MagentaRT3SessionScheduler
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.proto.streams import AUDIO, PCM16
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.session import BatchedSessionHooks, SessionAppend

FRAME_MS = 40.0
GATHER_MS = 10.0
FRAME_TIME_SECONDS = 100.0
ACTIVE = SessionIdentity("active")
PEER = SessionIdentity("peer")


class FrameHooks(BatchedSessionHooks):
    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        pass

    def close(self, session_identity: SessionIdentity) -> None:
        pass

    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        return [append.payload for append in appends]


@pytest.fixture
def scheduler() -> MagentaRT3SessionScheduler:
    scheduler = MagentaRT3SessionScheduler(
        FrameHooks(), max_open_sessions=2, gather_window_ms=GATHER_MS
    )
    for session_identity in (ACTIVE, PEER):
        scheduler.open_session(session_identity, OmniRequest(None))
    return scheduler


def frame(
    session_identity: SessionIdentity, sequence: int, *, eos: bool = False
) -> IncomingMessage:
    operation = SessionOperation(
        operation="append",
        session_identity=session_identity,
        stages=("mrt3",),
        chunk=TimedChunk(
            AUDIO, sequence * FRAME_MS, FRAME_MS, sequence, b"x", format=PCM16, eos=eos
        ),
    )
    request = OmniRequest(None, metadata={SESSION_METADATA_KEY: operation.to_dict()})
    request_id = f"{session_identity.id}-{sequence}"
    return IncomingMessage(
        request_id, "new_request", StagePayload(request_id, request, {})
    )


def deliver_peer_when_waiting(
    scheduler: MagentaRT3SessionScheduler,
    monkeypatch: pytest.MonkeyPatch,
    peer: IncomingMessage,
    *,
    already_registered: bool = False,
) -> None:
    take = scheduler.inbox.get

    def get(block: bool = True, timeout: float | None = None) -> IncomingMessage:
        if not block:
            return take(block=False)
        elif already_registered:
            return peer
        else:
            scheduler.inbox.put(peer)
            return take(block=False)

    monkeypatch.setattr(scheduler.inbox, "get", get)


@pytest.mark.parametrize(
    ("last_frame_age_ms", "eos", "waits"),
    [
        pytest.param(None, False, False, id="never-sent"),
        pytest.param(30, False, True, id="due-at-deadline"),
        pytest.param(25, False, False, id="due-after-deadline"),
        pytest.param(60, False, True, id="half-frame-overdue"),
        pytest.param(65, False, False, id="paused"),
        pytest.param(35, True, False, id="ended"),
    ],
)
def test_gathers_only_peers_with_a_frame_due_soon(
    scheduler: MagentaRT3SessionScheduler,
    monkeypatch: pytest.MonkeyPatch,
    last_frame_age_ms: int | None,
    eos: bool,
    waits: bool,
) -> None:
    clock = Mock(return_value=FRAME_TIME_SECONDS)
    monkeypatch.setattr(time, "monotonic", clock)
    active = frame(ACTIVE, 0)
    if last_frame_age_ms is not None:
        clock.return_value -= last_frame_age_ms / 1000
        scheduler.inbox.put(frame(PEER, 0, eos=eos))
        previous = scheduler.inbox.get_nowait()
        clock.return_value = FRAME_TIME_SECONDS
        scheduler.inbox.put(active)
        with asyncio.Runner() as runner:
            scheduler.run_batch([previous], runner.get_loop())
        assert scheduler.is_backlogged
    else:
        scheduler.inbox.put(active)

    peer = frame(PEER, 1)
    deliver_peer_when_waiting(scheduler, monkeypatch, peer)

    assert scheduler.collect_batch(scheduler.inbox.get_nowait()) == (
        [active, peer] if waits else [active]
    )


def test_gathers_a_peer_registered_before_its_append_is_visible(
    scheduler: MagentaRT3SessionScheduler,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active, peer = frame(ACTIVE, 0), frame(PEER, 0)
    scheduler.inbox.put(active)
    assert scheduler.register_operation(peer)
    deliver_peer_when_waiting(scheduler, monkeypatch, peer, already_registered=True)

    assert scheduler.collect_batch(scheduler.inbox.get_nowait()) == [active, peer]
