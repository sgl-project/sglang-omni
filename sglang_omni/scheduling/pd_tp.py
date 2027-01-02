# SPDX-License-Identifier: Apache-2.0
"""Single-host TP2 PD routing and scheduler tick decisions."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Literal

from sglang_omni.comm.data_ref import TransportKind
from sglang_omni.comm.engine import CommEngine
from sglang_omni.proto.kv_transfer import KVTransferPrepareMessage

RETIRED_LIMIT = 10000


@dataclass(frozen=True)
class ShardIdentity:
    request_id: str
    generation: int
    handoff: str
    continuation_digest: bytes
    bindings: tuple[tuple[str, int], ...]


@dataclass
class ShardVote:
    identity: ShardIdentity
    phase: Literal["copying", "copied", "prepared", "failed"] = "copying"
    error: str = ""


@dataclass
class DecodeTick:
    votes: dict[str, ShardVote]
    free_rows: int
    free_pages: int


@dataclass
class DecodePlan:
    free_pages: int
    prepare: list[str] = field(default_factory=list)
    admit: list[str] = field(default_factory=list)
    discard: dict[str, tuple[int, str]] = field(default_factory=dict)


class DecodeBarrier:
    """Exchange only metadata, once per planning tick regardless of request count."""

    def __init__(self, stage: str, partner: str, rank: int) -> None:
        self.stage = stage
        self.partner = partner
        self.rank = rank
        self.votes: dict[str, ShardVote] = {}
        self.retired: dict[str, int] = {}
        self.deadlines: dict[str, float] = {}
        self.timeout_seconds: float | None = None

    def begin(self, request: KVTransferPrepareMessage, normalized: bytes) -> None:
        metadata = request.metadata
        handoff = metadata.get("pd_handoff")
        generation = metadata.get("generation")
        request_id = request.request_id
        bindings = metadata.get("replica_bindings") or {}
        rank = metadata.get("pd_rank")
        if (
            self.timeout_seconds is None
            or type(rank) is not int
            or rank != self.rank
            or request.from_stage != self.partner
            or request.to_stage != self.stage
            or request.source_pool_id != f"{self.partner}:kv"
            or request.target_pool_id != f"{self.stage}:kv"
            or not isinstance(handoff, str)
            or not handoff
            or request.transfer_id != f"{handoff}:{rank}"
            or type(generation) is not int
            or generation < 0
            or not isinstance(bindings, dict)
            or any(
                not isinstance(name, str) or type(index) is not int
                for name, index in bindings.items()
            )
        ):
            raise ValueError("invalid TP2 KV route or identity")
        elif request_id in self.votes or generation <= self.retired.get(request_id, -1):
            raise ValueError("duplicate or stale TP2 KV request")
        else:
            identity = ShardIdentity(
                request_id,
                generation,
                handoff,
                hashlib.sha256(normalized).digest(),
                tuple(sorted(bindings.items())),
            )
            self.votes[request_id] = ShardVote(identity)
            self.deadlines[request_id] = time.monotonic() + self.timeout_seconds

    def matches(self, request: KVTransferPrepareMessage) -> bool:
        vote = self.votes.get(request.request_id)
        return (
            vote is not None
            and request.transfer_id == f"{vote.identity.handoff}:{self.rank}"
            and request.metadata.get("generation") == vote.identity.generation
            and request.metadata.get("pd_rank") == self.rank
        )

    def fail(self, request_id: str, error: BaseException) -> None:
        vote = self.votes[request_id]
        vote.phase = "failed"
        vote.error = str(error) or type(error).__name__

    def snapshot(
        self, free_rows: int, free_pages: int, aborted: set[str]
    ) -> DecodeTick:
        now = time.monotonic()
        for request_id, vote in self.votes.items():
            if request_id in aborted:
                self.fail(request_id, RuntimeError("request cancelled"))
            elif vote.phase != "failed" and now >= self.deadlines[request_id]:
                self.fail(request_id, TimeoutError("TP2 KV handoff timed out"))
            else:
                pass
        return DecodeTick(self.votes, free_rows, free_pages)

    def decide(self, ticks: list[DecodeTick]) -> DecodePlan:
        leader, follower = ticks
        rows = min(leader.free_rows, follower.free_rows)
        plan = DecodePlan(min(leader.free_pages, follower.free_pages))
        # Both ranks walk the leader's insertion order. A slow copy cannot block a ready sibling.
        for request_id in leader.votes | follower.votes:
            votes = [
                tick.votes[request_id] for tick in ticks if request_id in tick.votes
            ]
            identity = votes[0].identity
            error = next((vote.error for vote in votes if vote.error), "")
            if votes[-1].identity != identity:
                error = "TP2 KV handoff identities differ"
            else:
                pass
            if error:
                plan.discard[request_id] = (
                    max(vote.identity.generation for vote in votes),
                    error,
                )
            elif len(votes) < 2:
                continue
            elif all(vote.phase == "prepared" for vote in votes):
                plan.admit.append(request_id)
            elif rows and all(vote.phase == "copied" for vote in votes):
                plan.prepare.append(request_id)
                rows -= 1
                continue
            else:
                continue
            self.votes.pop(request_id, None)
            self.deadlines.pop(request_id, None)
            self.retired.pop(request_id, None)
            self.retired[request_id] = max(vote.identity.generation for vote in votes)
            if len(self.retired) > RETIRED_LIMIT:
                self.retired.pop(next(iter(self.retired)))
            else:
                pass
        return plan


def validate_pair(comm: CommEngine, stage: str, partner: str, rank: int) -> None:
    router = comm.router
    endpoints = comm.rank_endpoints
    devices = router.stage_gpu_ids
    if (
        comm.tp_size != 2
        or comm.tp_rank != rank
        or router.stage_name != stage
        or stage == partner
        or rank not in (0, 1)
        or any(
            len(endpoints.get(name, ())) != 2 or len(devices.get(name, ())) != 2
            for name in (stage, partner)
        )
        or len(set(endpoints[stage] + endpoints[partner])) != 4
        or len(set(devices[stage] + devices[partner])) != 4
        or router.gpu_id != devices[stage][rank]
        or router.placement_gpu_id != router.gpu_id
        or not math.isfinite(comm.ack_timeout_s)
        or comm.ack_timeout_s <= 0
        or router.outbound_kv(partner, rank) is not TransportKind.CUDA_IPC
    ):
        raise ValueError(
            "TP2 PD requires two distinct local TP2 stages on four visible CUDA IPC devices"
        )
    else:
        pass
